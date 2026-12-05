"""Three checks after the inventory is built and before the mapping questions are written. They only change the
inventory rows in the case file, never the LCI agent's result.

1. Request conditions: one model call turns the request into a table of conditions (excluded stages, given
   quantities, maintenance share); code then applies it to the inventory: an excluded stage is not counted at all,
   given quantities replace the listed ones, and when maintenance is a share, the inventory's own maintenance rows
   are not counted.
2. Row classification: one or a few model calls pick out rows that should not be looked up in the database --
   direct emissions (greenhouse gases converted with characterisation factors, other substances counted as zero),
   recovered products (not counted; the database gives no recycling credit), extra consumption on top of a given
   quantity, rows inside an excluded scope -- and split whole items that are too coarse into their materials.
3. Quantity plausibility: code checks each process's energy and material input against usual ranges; processes out
   of range go back to the model for one re-estimate, and those still out of range are recorded in the case file.

No rule mentions a product name. The thresholds in LIMITS are empirical upper bounds, meant only to catch
order-of-magnitude errors (such as one day of a production line's electricity written as one product's).
"""
import ast
import json
import operator
import re

import units

GWP = {"co2": 1.0, "ch4": 28.0, "n2o": 265.0}  # IPCC 2013 GWP100, same as rows.DIRECT_GWP
MATERIAL_FLOWS = {"auxiliary_material", "material"}
CHECKED_STAGES = ("manufacturing", "packaging", "end_of_life")
MIN_SPLIT_SHARE = 0.05  # when splitting a whole item, components below this share are merged into the largest one
LIMITS = {
    "energy_per_kg_processed": 30.0,   # sanity bound on a single process's energy per kg of processed material (kWh/kg)
    "process_energy_per_kg_product": 25.0,  # sanity bound on one process's energy per kg of product (kWh/kg)
    "stage_energy_per_kg_product": 50.0,    # sanity bound on a stage's total process energy per kg of product (kWh/kg)
    "stage_process_energy_per_kg_product": 5.0,  # threshold for flagging major contributors inside a high-energy stage
    "input_over_product": 2.0,         # sanity bound on one process's material input relative to the product mass
    "small_process_energy_per_kg_product": 0.5,  # processes below this kWh/kg skip the per-kg-processed check
}

# The prompts below are sent to the model and stay in Chinese.
CONDITIONS_PROMPT = """下面是一份产品碳足迹建模的需求。把其中写明的条件整理成 JSON。只整理需求里明确写了的，没写的不要补。
字段：
- "excluded_stages"：需求写明不计的生命周期阶段，从这些代码里选：upstream_transport（零部件和原料的运输）、distribution_transport（成品的分销运输）、packaging（产品包装）、use（使用）、end_of_life（报废处理）。“不含包装”“运输不计”都属于这种；只说“运输不计”而没有区分时，两种运输都列上。
- "excluded_items"：需求写明不计、但不是整个阶段的东西（如外围基础设施），用简短中文列出。
- "given_quantities"：需求直接给出、或可以由需求里的数直接算出的清单数量（整个功能单位的总量）。只列清单里要计入的量；推导用的中间量不要列。stage 除了上面的代码还可以填 manufacturing（制造）。每项 {"what": 中文短语, "stage": 阶段代码, "calculation": 只含数字和 + - * / ( ) 的算式, "unit": 单位, "basis": 需求里的原话}。例如“使用寿命 5 年，每年耗电 100 kWh”-> {"what": "使用阶段耗电", "stage": "use", "calculation": "5*100", "unit": "kWh"}。产品的整体质量不要列在这里。
- "only_items"：需求写明某个阶段“只计”哪几项时，列出 [{"stage": 阶段代码, "items": [中文短语, …]}]；没有这样写就给空列表。
- "maintenance_share"：需求写明维护按材料和制造投入的一个比例计时，填这个比例（5% 填 0.05），否则填 null。
- "production_place"、"use_place"：需求写明的生产地和使用地，没写填 null。
- "product_mass_kg"：需求写明的 1 件产品的质量（kg），没写填 null。
输出：{"excluded_stages": [], "excluded_items": [], "given_quantities": [], "only_items": [], "maintenance_share": null, "production_place": null, "use_place": null, "product_mass_kg": null}"""

CLASSIFY_PROMPT = """下面是一份产品生命周期清单里要计入碳排放的行。默认每一行都会去数据库里找一条记录（材料、能源、运输、废弃物处理），再乘以数量。有些行不该这样处理，请把它们挑出来。只列需要特殊处理的行，其余不要列。每一条都要把 row_id 和 name 原样抄回，name 对不上的判断会被丢弃。

流（flows）的特殊类别：
- "emission_ghg"：过程直接排到空气里的二氧化碳、甲烷或氧化亚氮（如燃料燃烧产生的尾气二氧化碳）。加 "gas": "co2"、"ch4" 或 "n2o"；生物源的二氧化碳再加 "biogenic": true。作为原料或保护气买来用的二氧化碳不是排放，保持默认。
- "emission_other"：过程直接排放的其他物质（一氧化碳、氮氧化物、碳氢化合物、颗粒物、挥发性有机物、水蒸气、废热）。
- "recovered"：过程产出的、被回收利用的材料或能量（回收得到的金属、再生料、回收的电和热、副产品）。送去处理的废弃物不属于这一类：“送去回收的废钢”是废弃物，保持默认；“回收得到的钢”才是 recovered。
- "excluded"：属于需求写明不计的东西（见条件里的 excluded_stages 和 excluded_items），包括被排除的东西在别的阶段留下的行（例如需求不含包装时，报废阶段的包装废弃物处理）。条件里 only_items 写明某个阶段只计哪几项时，这个阶段里不属于这几项的流也标 excluded（哪怕它的数量能由需求里的数算出来）；属于这几项的流保持默认或标 given，不能标 extra 或 excluded。
- "given"：这一行就是条件 given_quantities 里的第 i 项（i 从 0 起），加 "given_index": i。一项可以对应多行：题面给的是某个范围的合计（例如某个阶段的合计用电）时，该范围内所有对应工序的同种消耗行都要标 given，程序会把它们的合计对齐到题面的数；范围以外的工序保持默认。
- "extra"：需求已经给定了某项消耗总量，这一行是在它之上重复计入的同一种消耗。需求明确要求计入的项目不属于这一类。
- "treated_object"：报废阶段里，作为处理对象进入工序的产品本体、零件、包装或上一道工序送来的废料（direction 是 input 的物料，不是为处理而消耗的能源、药剂、燃料）。它不是新投入的材料，不能按材料生产去计；它的处理由送出它的那条废弃物流和本工序的能源、药剂代表。
- "maintenance"：使用阶段的维护、保养、更换件，以及与之相关的能源和废弃物。只有条件里 maintenance_share 不是 null 时才用这一类。

零件（parts）的特殊类别：
- "composite"：这一行是由几种不同材料组成的整件（如复合机电部件或组件），没有哪一种材料占到约八成以上。加 "split": [{"material": 英文的材料或外购元器件名称, "share": 质量比例}]，比例之和为 1，拆成 2 到 5 项。名称本身已经是单一材料或单一外购元器件的（钢管、铝轮毂、电路板、电池包、电缆）不要列。

输出：{"flows": [{"row_id": "…", "name": "…", "kind": "…", "reason": "一句话"}], "parts": [{"row_id": "…", "name": "…", "kind": "composite", "split": [], "reason": "一句话"}]}"""

REESTIMATE_PROMPT = """下面是一份产品清单里几个工序的能源和投料数量。程序检查发现它们超出了常见范围，原因写在每个工序的 problem 里。清单里的数量应当是“生产 1 件产品”分摊到这个工序的量，而不是整批、一天或一条产线的量。请逐个工序客观核对。
要求：
- 每个工序的投料量应当与它加工的零件质量相当（含合理的加工损耗），零件质量见 parts；
- 能源按该工艺加工对应质量的典型单位能耗核对（如芯片/电芯制造等高能耗工艺可据实保留或按单件实际能耗修正）；
- 只改确实不合理的行，核对后合理的行不要列；单位保持不变；每一条都要把 row_id 和 name 原样抄回，name 对不上的会被丢弃。
输出：{"rows": [{"row_id": "…", "name": "…", "amount": 数字, "reason": "一句话"}]}"""


def _calc(expression):
    """An expression of numbers and + - * / only -> its value; anything else is refused."""
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        raise ValueError("the expression contains something other than numbers and + - * /")
    return walk(ast.parse(str(expression).replace(",", "").replace("×", "*").replace("÷", "/"), mode="eval"))


def _dump(value):
    return json.dumps(value, ensure_ascii=False)


def _fold(text):
    return " ".join(str(text or "").split()).casefold()


def _aliases(rows, prefix="r"):
    """Inventory row ids are long and alike (e2_2_2_2...), and the model easily mixes them up in a long list. The model
    gets short ids and must copy the name back; a decision is used only after the name is checked.
    Returns {short id: row}."""
    return {f"{prefix}{n}": row for n, row in enumerate(rows, 1)}


def _pick(aliases, item):
    """One item of the model's reply -> its row; None for an unknown id or a name that does not match."""
    if not isinstance(item, dict):
        return None
    row = aliases.get(str(item.get("row_id")))
    if row is None or _fold(item.get("name")) != _fold(row["name"]):
        return None
    return row


def _mark(row, kind, reason):
    row.update(counted=False, not_counted_reason=reason, checked_kind=kind)


def extract_conditions(request_text, call):
    """Request -> table of conditions. call(text) returns the model's JSON object. On failure the table is empty
    (the same as skipping the condition check)."""
    empty = {"excluded_stages": [], "excluded_items": [], "given_quantities": [], "only_items": [], "maintenance_share": None,
             "production_place": None, "use_place": None}
    if not request_text:
        return {**empty, "status": "skipped", "note": "no request text"}
    try:
        answer = call(CONDITIONS_PROMPT + "\n\n需求：\n" + request_text)
    except Exception as exc:  # noqa: BLE001 - a failed extraction does not block later steps
        return {**empty, "status": "failed", "error": str(exc)[:300]}
    allowed = {"upstream_transport", "distribution_transport", "packaging", "use", "end_of_life"}
    given = []
    for item in answer.get("given_quantities") or []:
        if not isinstance(item, dict):
            continue
        try:
            amount = _calc(item.get("calculation"))
        except Exception:  # noqa: BLE001
            continue
        if amount > 0 and units.kind(item.get("unit")):
            given.append({"what": item.get("what"), "stage": item.get("stage"), "amount": amount, "unit": item.get("unit"),
                          "calculation": item.get("calculation"), "basis": item.get("basis")})
    share = answer.get("maintenance_share")
    share = float(share) if isinstance(share, (int, float)) and not isinstance(share, bool) and 0 < share < 1 else None
    stages = [s for s in answer.get("excluded_stages") or [] if s in allowed]
    items = [str(x) for x in answer.get("excluded_items") or []]
    # A request that literally says packaging or transport is excluded is recognised by code as well, whether or not the
    # model listed it this time (the patterns match Chinese request text)
    for pattern, codes in ((r"(不含|不计|不包括|不考虑)[^，。；,;]{0,6}包装|包装[^，。；,;]{0,6}(不计|不含|不考虑)", ("packaging",)),
                           (r"(不含|不计|不包括|不考虑)[^，。；,;]{0,8}运输|运输[^，。；,;]{0,8}(不计|不含|不考虑)",
                            ("upstream_transport", "distribution_transport"))):
        if re.search(pattern, request_text):
            stages += [c for c in codes if c not in stages]
    for item in items:  # the model sometimes lists packaging or transport as excluded items instead of stages
        for word, codes in (("包装", ("packaging",)), ("运输", ("upstream_transport", "distribution_transport"))):
            if word in item:
                stages += [c for c in codes if c not in stages]
    stages, rejected = _stages_with_evidence(stages, request_text)
    only = [{"stage": str(x.get("stage")), "items": [str(i) for i in x["items"]]} for x in answer.get("only_items") or []
            if isinstance(x, dict) and isinstance(x.get("items"), list) and x["items"]]
    return {"status": "done", "excluded_stages": stages,
            "excluded_stages_rejected": rejected,
            "excluded_items": items, "given_quantities": given, "only_items": only,
            "maintenance_share": share, "production_place": answer.get("production_place"), "use_place": answer.get("use_place"),
            "product_mass_kg": answer.get("product_mass_kg") if isinstance(answer.get("product_mass_kg"), (int, float)) else None}


# Words matched against the request text (Chinese and English).
STAGE_WORDS = {"packaging": ("包装", "packag"), "upstream_transport": ("运输", "物流", "transport", "freight"),
               "distribution_transport": ("运输", "物流", "配送", "分销", "transport", "freight", "distribution")}
NEGATIONS = ("不含", "不计", "不包括", "不考虑", "不包含", "不算", "排除", "除外", "忽略", "exclud", "not includ", "without", "omit", "neglect")
GATE_WORDS = ("出厂", "大门", "到门", "cradle-to-gate", "cradle to gate", "gate")
AFTER_GATE = ("packaging", "distribution_transport", "use", "end_of_life")
# Words ignored when comparing end-of-life row names.
COMMON_WORDS = {"input", "output", "intermediate", "product", "waste", "process", "treatment", "route", "from", "with", "into", "mass",
                "recycling", "recycled", "recovered", "recovery", "fraction", "parts", "separate", "disposal", "residue", "residues", "scrap",
                "material", "materials", "other", "mixed", "feed", "loss", "losses", "废弃", "处理", "回收", "投入",
                "landfill", "incineration", "incinerated", "shredding", "sorting", "energy", "removed", "remaining", "填埋", "焚烧"}


def _stages_with_evidence(stages, request_text):
    """When the model says the request excludes transport or packaging, the request must say so: one clause holding
    both a word for the stage and a negation, or a boundary that ends at the factory gate. Otherwise the exclusion is
    not used. Returns (kept, rejected)."""
    text = str(request_text or "").casefold()
    clauses = re.split(r"[，。；,;\n]|\. ", text)
    to_gate = any(word in text for word in GATE_WORDS)
    kept, rejected = [], []
    for stage in stages:
        words = STAGE_WORDS.get(stage)
        if words is None or (to_gate and stage in AFTER_GATE) or any(
                any(w in clause for w in words) and any(n in clause for n in NEGATIONS) for clause in clauses):
            kept.append(stage)
        else:
            rejected.append(stage)
    return kept, rejected


def structural_guards(rows):
    """Code-only guards (assembled products, no model): the product itself, or the same batch of waste, counted twice.
    Only the duplicate rows are marked as not counted, with the reason. Returns a record."""
    mass = product_mass(rows)
    found = []

    def kg(row):
        if row.get("amount") is None or units.kind(row.get("unit")) != "mass":
            return None
        return float(units.convert(row["amount"], row["unit"], "kg")[0])

    def words(row):
        return set(re.findall(r"[a-z]{4,}|[\u4e00-\u9fff]{2,}", str(row["name"]).casefold())) - COMMON_WORDS

    def same_thing(a, b):
        return any(x.startswith(y) or y.startswith(x) for x in words(a) for y in words(b))

    def stop(row, why, reason, **more):
        _mark(row, "treated_object", reason)
        found.append({"row_id": row["row_id"], "name": row["name"], "why": why, **more})

    flows = [r for r in rows if r["row_type"] == "flow" and kg(r)]
    eol = [r for r in flows if r.get("stage") == "end_of_life"]
    for row in flows:
        if (row["counted"] and row.get("stage") in ("packaging", "distribution_transport", "use") and row.get("direction") == "input"
                and mass > 0 and abs(kg(row) - mass) / mass <= 0.01):
            stop(row, "product", "this row is the product itself (same mass as the product), not a new material input; not counted")
    for index, row in enumerate(eol):
        if not row["counted"]:
            continue
        amount = kg(row)
        if mass > 0 and abs(amount - mass) / mass <= 0.01 and row.get("category") == "waste":  # waste rows only; chemicals or water that happen to equal the product mass do not count
            others = sum(kg(o) for o in eol if o is not row and o["counted"] and o.get("belongs_to") == row.get("belongs_to")
                         and o.get("category") == row.get("category"))
            if others >= 0.5 * mass:
                stop(row, "whole_and_fractions", "this whole-product row duplicates the fractions listed in the same process; not counted")
                continue
        says_input = bool(re.search(r"\binput\b|\bfeed\b|投入|进料", str(row["name"]).casefold()))
        source = next((o for o in eol[:index] if o.get("belongs_to") != row.get("belongs_to") and same_thing(o, row)
                       and (says_input or abs(kg(o) - amount) / amount <= 0.01)), None)
        if source is not None:
            stop(row, "repeat", f"the same batch as '{source['name']}' in an earlier process; not counted twice", **{"from": source["name"]})
    return {"status": "done", "product_mass_kg": round(mass, 3), "rows": found}


def apply_excluded_stages(rows, conditions):
    count = 0
    for row in rows:
        if row["counted"] and row.get("stage") in conditions.get("excluded_stages", ()):
            _mark(row, "excluded", "the request excludes this stage")
            count += 1
    return count


def classify(rows, conditions, product, call, batch=50):
    """Classify the rows and update them. Returns a record (rows per kind, split whole items, check of given
    quantities). May insert split-off part rows into rows."""
    parts = [r for r in rows if r["counted"] and r["row_type"] == "part"]
    flows = [r for r in rows if r["counted"] and r["row_type"] == "flow"]
    head = "\n\n".join([CLASSIFY_PROMPT, "产品：" + str(product), "条件：\n" + _dump({k: conditions.get(k) for k in (
        "excluded_stages", "excluded_items", "given_quantities", "only_items", "maintenance_share")})])
    answers, errors = {"flows": [], "parts": []}, []
    part_ids, flow_ids = _aliases(parts, "p"), _aliases(flows, "f")
    short = {id(row): alias for alias, row in {**part_ids, **flow_ids}.items()}
    chunks = [flows[i:i + batch] for i in range(0, len(flows), batch)] or [[]]
    for number, chunk in enumerate(chunks):
        text = head
        if number == 0:
            text += "\n\nparts：\n" + _dump([{"row_id": short[id(r)], "name": r["name"], "belongs_to": r.get("belongs_to"),
                                            "mass": f"{r['amount']:.4g} {r['unit']}"} for r in parts])
        text += "\n\nflows：\n" + _dump([{"row_id": short[id(r)], "name": r["name"], "stage": r.get("stage"),
                                        "process": r.get("belongs_to"), "category": r.get("category"),
                                        "direction": r.get("direction"), "amount": f"{r['amount']:.4g} {r['unit']}"} for r in chunk])
        try:
            answer = call(text)
        except Exception as exc:  # noqa: BLE001 - a failed batch keeps its rows at the default
            errors.append(f"batch {number + 1}: {str(exc)[:200]}")
            continue
        for name in answers:
            answers[name] += [x for x in answer.get(name) or [] if isinstance(x, dict)]
    record = {"status": "failed" if errors and len(errors) == len(chunks) else "done", "errors": errors, "rows_asked": len(parts) + len(flows),
              "kinds": {}, "splits": [], "given": [], "ignored": []}
    matched = {}
    for choice in answers["flows"]:
        row, kind, why = _pick(flow_ids, choice), choice.get("kind"), choice.get("reason") or ""
        if row is None or not row["counted"]:
            record["ignored"].append({"row_id": str(choice.get("row_id")), "name": choice.get("name"), "why": "id and name do not match"})
            continue
        if kind == "emission_ghg" and choice.get("gas") in GWP and units.kind(row.get("unit")) == "mass":
            row["direct_gwp"] = 0.0 if choice.get("biogenic") else GWP[choice["gas"]]
            row["checked_kind"] = kind
        elif kind == "emission_other":
            _mark(row, kind, "direct emission of a non-greenhouse gas, zero for the carbon footprint" + (f" ({why})" if why else ""))
        elif kind == "recovered":
            _mark(row, kind, "recovered product, not counted (the database gives no recycling credit)" + (f" ({why})" if why else ""))
        elif kind == "excluded":
            _mark(row, kind, "inside a scope the request excludes" + (f" ({why})" if why else ""))
        elif kind == "extra":
            _mark(row, kind, "the request already gives this quantity; this row is an addition" + (f" ({why})" if why else ""))
        elif kind == "treated_object" and row.get("stage") == "end_of_life" and row.get("direction") == "input":
            _mark(row, kind, "object treated at end of life, not a new material input; not counted" + (f" ({why})" if why else ""))
        elif kind == "maintenance" and conditions.get("maintenance_share"):
            _mark(row, kind, "maintenance is counted as the share given in the request; the inventory's own maintenance rows are not counted")
        elif kind == "given" and isinstance(choice.get("given_index"), int) and 0 <= choice["given_index"] < len(conditions["given_quantities"]):
            matched.setdefault(choice["given_index"], []).append(row)
            row["checked_kind"] = kind
        else:
            record["ignored"].append({"row_id": row["row_id"], "kind": kind})
            continue
        record["kinds"][kind] = record["kinds"].get(kind, 0) + 1
    # Given quantities: when the matching rows differ from the request by more than 1%, scale them to the request's number
    for index, given in enumerate(conditions.get("given_quantities") or []):
        found = matched.get(index) or []
        entry = {"what": given["what"], "given": given["amount"], "unit": given["unit"], "rows": [r["row_id"] for r in found]}
        values = [units.convert(r["amount"], r["unit"], given["unit"]) for r in found]
        if not found:
            entry["result"] = "no matching row in the inventory"
        elif any(v is None for v in values):
            entry["result"] = "the matching rows' unit cannot be converted to the request's unit; not changed"
        else:
            total = float(sum(v[0] for v in values))
            entry["listed"] = total
            if total > 0 and abs(total - given["amount"]) / given["amount"] > 0.01:
                for row in found:
                    row["amount_before_condition"] = row["amount"]
                    row["amount"] = row["amount"] * given["amount"] / total
                entry["result"] = "changed to the request's number"
            else:
                entry["result"] = "matches the request"
        record["given"].append(entry)
    # Whole items split into materials: the original row stays in the table but is not counted; the new rows follow it
    for choice in answers["parts"]:
        row = _pick(part_ids, choice)
        pieces = [p for p in choice.get("split") or [] if isinstance(p, dict) and p.get("material")
                  and isinstance(p.get("share"), (int, float)) and p["share"] > 0]
        if row is None or not row["counted"] or choice.get("kind") != "composite":
            continue
        total = sum(p["share"] for p in pieces)
        if 2 <= len(pieces) <= 6 and 0.9 <= total <= 1.1:
            small = [p for p in pieces if p["share"] / total < MIN_SPLIT_SHARE]
            pieces = [dict(p) for p in pieces if p["share"] / total >= MIN_SPLIT_SHARE]
            if small and pieces:
                max(pieces, key=lambda p: p["share"])["share"] += sum(p["share"] for p in small)
        if not 2 <= len(pieces) <= 6 or not 0.9 <= total <= 1.1:
            record["ignored"].append({"row_id": row["row_id"], "kind": "composite", "why": "malformed split"})
            continue
        children = [{"row_id": f"{row['row_id']}/{n}", "row_type": "part", "name": str(p["material"]), "belongs_to": row["name"],
                     "stage": row.get("stage"), "category": row.get("category"), "direction": "input",
                     "amount": row["amount"] * p["share"] / total, "unit": row["unit"], "amount_basis": "split", "counted": True,
                     "not_counted_reason": None, "split_from": row["row_id"]} for n, p in enumerate(pieces, 1)]
        _mark(row, "composite", f"whole item, split into {len(children)} material rows" + (f" ({choice.get('reason')})" if choice.get("reason") else ""))
        at = rows.index(row) + 1
        rows[at:at] = children
        record["splits"].append({"row_id": row["row_id"], "name": row["name"],
                                 "into": [{"name": c["name"], "amount": c["amount"]} for c in children]})
    return record


def _processes(rows):
    """Energy (kWh) and material input (kg) per process. Inputs include raw-material flows that are not counted
    because part rows represent them."""
    groups = {}
    for row in rows:
        if (row["row_type"] != "flow" or row.get("stage") not in CHECKED_STAGES or row.get("amount") is None
                or row.get("direction") != "input" or row.get("checked_kind") in ("excluded", "recovered", "emission_other", "extra", "given")):
            continue
        # "未注明" ("unspecified") becomes the process name sent to the model in the re-estimate prompt
        group = groups.setdefault((row["stage"], row.get("belongs_to") or "未注明"), {"energy": 0.0, "mass": 0.0, "rows": []})
        kind = units.kind(row.get("unit"))
        if kind == "energy":
            group["energy"] += float(units.convert(row["amount"], row["unit"], "kWh")[0])
            group["rows"].append(row)
        elif kind == "mass" and row.get("category") in MATERIAL_FLOWS:
            group["mass"] += float(units.convert(row["amount"], row["unit"], "kg")[0])
            group["rows"].append(row)
    return groups


def real_parts(rows):
    """Part rows of the product itself, excluding split-off child rows (the parent row carries the mass)."""
    return [r for r in rows if r["row_type"] == "part" and r.get("amount") is not None and not r.get("split_from")]


def product_mass(rows):
    total = 0.0
    for row in real_parts(rows):
        if units.kind(row.get("unit")) == "mass":
            total += float(units.convert(row["amount"], row["unit"], "kg")[0])
    return total


def quantity_flags(rows):
    """Processes out of the usual range: [{stage, process, energy_kwh, input_kg, problem}]. The problem text is sent
    to the model in the re-estimate prompt and stays in Chinese."""
    mass = product_mass(rows)
    if mass <= 0:
        return []
    groups = _processes(rows)
    stage_energy = {}
    for (stage, _), group in groups.items():
        stage_energy[stage] = stage_energy.get(stage, 0.0) + group["energy"]
    flags = []
    for (stage, process), group in groups.items():
        problems = []
        if (group["mass"] > 0 and group["energy"] / group["mass"] > LIMITS["energy_per_kg_processed"]
                and group["energy"] / mass > LIMITS["small_process_energy_per_kg_product"]):
            problems.append(f"能耗 {group['energy']:.4g} kWh、投料 {group['mass']:.4g} kg，相当于每公斤 {group['energy'] / group['mass']:.3g} kWh")
        if group["energy"] / mass > LIMITS["process_energy_per_kg_product"]:
            problems.append(f"这一个工序的能耗 {group['energy']:.4g} kWh，相当于整机每公斤 {group['energy'] / mass:.3g} kWh")
        elif (stage_energy[stage] / mass > LIMITS["stage_energy_per_kg_product"]
              and group["energy"] / mass > LIMITS["stage_process_energy_per_kg_product"]):
            problems.append(f"这个阶段全部工序合计 {stage_energy[stage]:.5g} kWh，相当于整机每公斤 {stage_energy[stage] / mass:.3g} kWh；"
                            f"这个工序占 {group['energy']:.4g} kWh")
        if group["mass"] / mass > LIMITS["input_over_product"]:
            problems.append(f"投料 {group['mass']:.4g} kg，是整机质量 {mass:.4g} kg 的 {group['mass'] / mass:.2g} 倍")
        if problems:
            over_input = group["mass"] / mass > LIMITS["input_over_product"]
            flags.append({"stage": stage, "process": process, "energy_kwh": round(group["energy"], 3), "input_kg": round(group["mass"], 3),
                          "problem": "；".join(problems),
                          "kinds": (["energy"] if len(problems) > over_input else []) + (["mass"] if over_input else [])})
    return flags


def check_quantities(rows, product, call, batch=8, rounds=2):
    """Quantity plausibility check; processes outside sanity bounds go back to the model for bidirectional verification,
    at most two rounds. Returns a record."""
    before = quantity_flags(rows)
    record = {"status": "done", "limits": LIMITS, "product_mass_kg": round(product_mass(rows), 3), "flagged_before": before,
              "changed": [], "errors": [], "rejected": 0}
    parts = [{"name": r["name"], "belongs_to": r.get("belongs_to"), "mass": f"{r['amount']:.4g} {r['unit']}"}
             for r in real_parts(rows)]
    flagged = before
    for _ in range(rounds):
        if not flagged:
            break
        _reestimate(rows, product, call, flagged, parts, record, batch)
        flagged = quantity_flags(rows)
    record["flagged_after"] = flagged
    for flag in flagged:
        for row in _processes(rows)[(flag["stage"], flag["process"])]["rows"]:
            row["quantity_flag"] = flag["problem"]
    return record


def _reestimate(rows, product, call, flagged, parts, record, batch):
    groups = _processes(rows)
    for start in range(0, len(flagged), batch):
        chunk = flagged[start:start + batch]
        members_all = []
        listing = []
        for flag in chunk:  # only rows of the quantity out of range: energy rows for energy, material rows for input
            members = [r for r in groups[(flag["stage"], flag["process"])]["rows"] if units.kind(r["unit"]) in flag["kinds"]]
            listing.append([flag, members])
            members_all += members
        aliases = _aliases(members_all, "q")
        short = {id(row): alias for alias, row in aliases.items()}
        listing = [{"process": flag["process"], "stage": flag["stage"], "problem": flag["problem"],
                    "rows": [{"row_id": short[id(r)], "name": r["name"], "amount": f"{r['amount']:.5g}", "unit": r["unit"]} for r in members]}
                   for flag, members in listing]
        text = "\n\n".join([REESTIMATE_PROMPT, f"产品：{product}，整机 {record['product_mass_kg']} kg。",
                            "parts：\n" + _dump(parts), "工序：\n" + _dump(listing)])
        try:
            answer = call(text)
        except Exception as exc:  # noqa: BLE001
            record["errors"].append(str(exc)[:200])
            continue
        for item in answer.get("rows") or []:
            row = _pick(aliases, item)
            amount = item.get("amount") if row is not None else None
            if row is None or not isinstance(amount, (int, float)) or isinstance(amount, bool) or amount <= 0 or amount == row["amount"]:
                record["rejected"] += 1
                continue
            row.setdefault("amount_before_check", row["amount"])
            record["changed"].append({"row_id": row["row_id"], "name": row["name"], "process": row.get("belongs_to"),
                                      "before": row["amount_before_check"], "after": float(amount), "unit": row["unit"],
                                      "reason": item.get("reason")})
            row["amount"] = float(amount)


# ---- End of life: mass balance (Allocation, cut-off) ---------------------------------------------------------------

EOL_TOLERANCE = 0.10  # the first-level end-of-life routes are adjusted when their total differs from the product mass by more

EOL_PROMPT = """下面是一份产品清单里报废阶段的输出流（废弃物），以及产品的零件清单。请逐条判断，每一条都把 row_id 和 name 原样抄回（name 对不上的会被丢弃）：
- "tier"："primary" 表示整机拆解后直接送去处理或回收的那一部分产品本体；"secondary" 表示处理过程中再产生的东西（炉渣、底灰、飞灰、破碎残渣、冶炼渣、中和污泥），或者同一批物料在下游工序里的再次出现。所有 primary 的质量加起来应当等于整机质量：产品里的每一种材料只进一个 primary 去向。
- "amount"（只对 primary）：按零件清单，这条去向应有的质量，单位 kg。
- "route"（只对 primary）："recycling"（材料回收）、"energy_recovery"（焚烧并回收能量）、"other"（填埋、不回收能量的焚烧、危险废物处理等）。
输出：{"flows": [{"row_id": "…", "name": "…", "tier": "primary", "amount": 数字, "route": "…"}]}"""


def check_end_of_life(rows, product, call):
    """End-of-life mass balance under Allocation, cut-off: the first-level routes after dismantling should add up
    to the product mass. The model identifies first-level routes and checks their mass against the part list; if
    total mass exceeds the product by more than 10%, it is reconciled to the product mass. Returns a record."""
    mass = product_mass(rows)
    flows = [r for r in rows if r["counted"] and r["row_type"] == "flow" and r.get("stage") == "end_of_life"
             and r.get("direction") == "output" and r.get("amount") is not None and units.kind(r.get("unit")) == "mass"]
    record = {"status": "skipped", "product_mass_kg": round(mass, 3)}
    if mass <= 0 or not flows:
        return record
    aliases = _aliases(flows, "w")
    short = {id(row): alias for alias, row in aliases.items()}
    parts = [{"name": r["name"], "belongs_to": r.get("belongs_to"), "mass": f"{r['amount']:.4g} {r['unit']}"}
             for r in real_parts(rows)]
    text = "\n\n".join([EOL_PROMPT, f"产品：{product}，整机 {mass:.4g} kg。", "parts：\n" + _dump(parts),
                        "flows：\n" + _dump([{"row_id": short[id(r)], "name": r["name"], "process": r.get("belongs_to"),
                                             "amount": f"{r['amount']:.4g} {r['unit']}"} for r in flows])])
    try:
        answer = call(text)
    except Exception as exc:  # noqa: BLE001
        record.update(status="failed", error=str(exc)[:300])
        return record
    primary, proposed = [], {}
    for item in answer.get("flows") or []:
        row = _pick(aliases, item)
        if row is None or item.get("tier") != "primary":
            continue
        primary.append(row)
        row["eol_route"] = item.get("route") if item.get("route") in ("recycling", "energy_recovery", "other") else "other"
        if isinstance(item.get("amount"), (int, float)) and not isinstance(item.get("amount"), bool) and item["amount"] > 0:
            proposed[id(row)] = float(item["amount"])
    in_kg = {id(r): float(units.convert(r["amount"], r["unit"], "kg")[0]) for r in primary}
    listed = sum(in_kg.values())
    record.update(status="done", primary_rows=len(primary), listed_kg=round(listed, 3))
    if not primary:
        record["result"] = "no first-level route recognised"
        return record
    if abs(listed - mass) / mass <= EOL_TOLERANCE:
        record["result"] = "matches the product mass"
    elif listed < mass:
        record["result"] = (f"the first-level routes cover only {listed:.4g} kg; {mass - listed:.4g} kg has no route, "
                            "so the end-of-life stage is underestimated")
    else:
        suggested = sum(proposed.get(id(r), in_kg[id(r)]) for r in primary)
        if len(proposed) == len(primary) and abs(suggested - mass) / mass <= EOL_TOLERANCE:
            new, record["result"] = {id(r): proposed[id(r)] for r in primary}, "masses corrected route by route from the part list"
        else:
            new, record["result"] = {id(r): in_kg[id(r)] * mass / listed for r in primary}, "scaled to the product mass"
        for row in primary:
            row["amount_before_eol_check"] = row["amount"]
            row["amount"] = float(units.convert(new[id(row)], "kg", row["unit"])[0])
        record["after_kg"] = round(sum(new.values()), 3)
    return record
