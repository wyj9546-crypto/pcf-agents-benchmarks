"""LCI result -> the row-by-row inventory in the case file -> mapping questions.

An LCI result (final_document.json) has two parts: the part tree (bom.nodes) and the flows of the processes
(lci.exchanges). They are flattened into one table; each row is decided as counted or not counted for the carbon
footprint, and a mapping question is written for every counted row.

Counting rules (all decided by code; the reason is written on each row):
- Assembled product: every leaf of the part tree is counted. A raw-material input flow of the manufacturing stage
  whose name names the same material as a part row is the same material and is not counted again (otherwise the
  material would be counted twice); all other flows (energy, transport, waste, packaging, auxiliaries) are counted.
- Process-type product (functional unit given by mass, e.g. 1 t of cement): the raw materials are in the process
  inputs and all of them are counted; the part tree only describes the composition and is not counted.
- Rows without an amount are not counted.
"""
import re

import units

# STAGES and CATEGORIES are written into the mapping questions (in Chinese, like the rest of the question);
# row_geography and build_questions also compare against the CATEGORIES values.
STAGES = {"materials": "原材料获取", "manufacturing": "制造", "upstream_transport": "上游运输",
          "distribution_transport": "分销运输", "packaging": "包装", "use": "使用", "end_of_life": "报废处理"}
CATEGORIES = {"auxiliary_material": "原材料或辅料", "material": "原材料或辅料", "energy": "能源", "waste": "废弃物处理",
              "transport_service": "运输服务", "transport": "运输服务", "packaging": "包装材料", "use": "使用阶段消耗",
              "other": "其他"}
MATERIAL_FLOWS = {"auxiliary_material", "material"}
# Words ignored when comparing names: they describe shape or position, or are generic, not a material
GENERIC = set("""part parts component components assembly assemblies module unit material materials input inputs sheet plate
    panel cover housing case frame body main inner outer upper lower front rear left right small large with and for the from
    other type grade stock raw primary secondary virgin finished semi product products process item items piece pieces
    injection moulded molded moulding molding stamped stamping formed forming cast casting machined rolled drawn extruded
    coated coating purchased assembled""".split())

# The second half of each question is copied word for word from the "pick the closest record" questions of the
# mapping benchmark, so the mapping agent reads the same answer instructions as in the benchmark.
TAIL = "\n".join((
    "请在 ecoinvent 3.7 cut-off 中选出最匹配或最接近的一条记录。只输出 JSON：{\"activity_name\":\"\",\"reference_product\":\"\",\"geography\":\"\",\"unit\":\"\"}",
    "注意：输出的 JSON 各字段值必须严格取自 ecoinvent 3.7 候选库检索结果中的同一行记录，直接照抄该行的英文原始字符串与标准地域代码（如 GLO、RoW、RER、CN），严禁跨行拼凑不同记录的字段（如将某行的活动名与另一行的地域混搭），也严禁将其翻译为中文或自行改写表述（例如不得将库内英文词条写成“塑料A”等中文名称）。",
    "只输出一个答案（一条记录），不要列出多个候选；请将最终答案写为一个独立 JSON 对象。",
    "unit 字段必须填写所选 ecoinvent 库记录自身的参考单位（如 kg、kWh、m2、unit 等），切勿直接填写题干中的清单活动单位。",
))


# Greenhouse gases emitted directly to air are not database activities: no record is looked up, they are converted
# with the IPCC 2013 GWP100 characterisation factors.
DIRECT_GWP = ((r"\b(carbon dioxide|co2)\b", 1.0), (r"\b(methane|ch4)\b", 28.0),
              (r"\b(dinitrogen monoxide|nitrous oxide|n2o)\b", 265.0))


def direct_gwp(row):
    """If the row is a directly emitted greenhouse gas (an output, by mass), return kg CO2e per kg; otherwise None."""
    if row.get("row_type") != "flow" or units.kind(row.get("unit")) != "mass":
        return None
    name = str(row.get("name") or "").casefold()
    # Inventories sometimes mark an emission as an input; a name that says exhaust or emission also counts
    if row.get("direction") != "output" and not re.search(r"exhaust|tailpipe|emission|emitted|flue gas|to air", name):
        return None
    if re.search(r"equivalent|co2[- ]?eq|co2e\b", name):
        return None
    for pattern, factor in DIRECT_GWP:
        if re.search(pattern, name):
            return 0.0 if "biogenic" in name else factor
    return None


def _fold(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _amount(value, low, high):
    """Use the value if given; with only a range, use its midpoint."""
    value, low, high = _number(value), _number(low), _number(high)
    if value is not None:
        return value, "value"
    if low is not None and high is not None:
        return (low + high) / 2, "range_midpoint"
    if low is not None or high is not None:
        return (low if high is None else high), "range_one_end"
    return None, None


def words(name):
    """Material words in a name: English words (without generic ones) and pairs of adjacent Chinese characters."""
    text = str(name or "").casefold()
    found = {w for w in re.findall(r"[a-z][a-z0-9]{1,}", text) if w not in GENERIC}
    for run in re.findall(r"[一-鿿]+", text):
        found.update(run[i:i + 2] for i in range(len(run) - 1))
    return found


def product_type(document, public_input=None):
    """Process-type ("process") or assembled ("assembled"). A functional unit given by mass means process-type."""
    unit = ((public_input or {}).get("public_task") or {}).get("functional_unit", {}).get("unit")
    if unit is None:
        text = str(document.get("functional_unit") or "").split()
        unit = text[1] if len(text) > 1 and _number(text[0]) is not None else None
    return "process" if units.kind(unit) == "mass" else "assembled"


def rows_from_document(document, kind):
    """LCI result -> row-by-row inventory. kind is the result of product_type()."""
    nodes = document["bom"]["nodes"]
    by_id = {n["node_id"]: n for n in nodes}
    parents = {n.get("parent_id") for n in nodes}
    lci = document.get("lci") or {}
    processes = {p["node_id"]: p for p in lci.get("foreground_processes") or []}
    owner, direction = {}, {}
    for relation in lci.get("relations") or []:
        if relation.get("relation_type") in ("input_to", "output_of"):
            owner[relation["subject_id"]] = relation["object_id"]
            direction[relation["subject_id"]] = "input" if relation["relation_type"] == "input_to" else "output"
    rows, used = [], set()

    def row_id(wanted):
        name, serial = str(wanted), 1
        while name in used:
            serial += 1
            name = f"{wanted}#{serial}"
        used.add(name)
        return name

    part_words = set()
    for node in nodes:
        if node["node_id"] in parents or not node.get("parent_id"):
            continue
        spread = node.get("quantity_range") or {}
        amount, basis = _amount(node.get("quantity_value"), spread.get("lower"), spread.get("upper"))
        unit = node.get("quantity_unit") if basis == "value" else spread.get("unit")
        parent = by_id.get(node.get("parent_id")) or {}
        row = {"row_id": row_id(node["node_id"]), "row_type": "part", "name": node.get("name"),
               "belongs_to": parent.get("name"), "stage": "materials", "category": node.get("kind"), "direction": "input",
               "amount": amount, "unit": unit, "amount_basis": basis, "counted": True, "not_counted_reason": None}
        if amount is None:
            row.update(counted=False, not_counted_reason="no amount in the inventory")
        elif kind == "process":
            row.update(counted=False, not_counted_reason="process-type product: the raw materials are listed as process inputs, "
                                                     "so composition rows are not counted")
        else:
            part_words |= words(node.get("name"))
        rows.append(row)

    for flow in lci.get("exchanges") or []:
        quantity = flow.get("quantity") or {}
        amount, basis = _amount(quantity.get("value"), quantity.get("minimum"), quantity.get("maximum"))
        process = processes.get(owner.get(flow.get("exchange_id"))) or {}
        way = direction.get(flow.get("exchange_id")) or flow.get("system_boundary_role") or "input"
        row = {"row_id": row_id(flow.get("exchange_id") or f"flow{len(rows) + 1}"), "row_type": "flow", "name": flow.get("name"),
               "belongs_to": process.get("name"), "stage": process.get("stage"), "category": flow.get("flow_category"),
               "direction": way, "amount": amount, "unit": quantity.get("unit"), "amount_basis": basis, "counted": True,
               "not_counted_reason": None}
        gas = direct_gwp(row)
        if gas is not None and amount is not None:
            row["direct_gwp"] = gas
        if amount is None:
            row.update(counted=False, not_counted_reason="no amount in the inventory")
        elif (kind == "assembled" and row["category"] in MATERIAL_FLOWS and way == "input"
              and row["stage"] in ("manufacturing", "materials") and words(row["name"]) & part_words):
            row.update(counted=False, not_counted_reason="same material as a part row, already counted with that row")
        rows.append(row)
    return rows


def reference_unit(unit):
    """Inventory unit -> the record reference unit written into the question; omitted for unrecognised units."""
    return units.library_unit(unit)


def question_text(row, product, geography):
    # The question text is the mapping agent's prompt and stays in Chinese.
    if row["row_type"] == "part":
        where = f"{row['belongs_to']}中的" if row.get("belongs_to") else ""
        head = f"所属产品：{product}。清单项及所属部件：{where}{row['name']}。该节点清单质量：{row['amount']:g} {row['unit']}。"
    else:
        head = (f"所属产品：{product}。生命周期阶段：{STAGES.get(row.get('stage'), row.get('stage') or '未注明')}。"
                f"过程/分组：{row.get('belongs_to') or '未注明'}。材料/过程名称：{row['name']}。"
                f"清单类型：{CATEGORIES.get(row.get('category'), row.get('category') or '其他')}。"
                f"方向：{'输出' if row.get('direction') == 'output' else '输入'}。活动单位：{row['unit']}。")
    unit = reference_unit(row.get("unit"))
    scope = f"查询地域：{geography}。数据环节：市场供应。" + (f"库记录参考单位：{unit}。" if unit else "")
    return head + "\n" + scope + "\n" + TAIL


def row_geography(row, default, production, use):
    """The geography used to map this row. Energy, waste treatment etc. of manufacturing and packaging use the
    production geography; use and end of life use the use geography; parts, materials, packaging materials and
    transport are sourced globally or across regions and use the default geography."""
    if row["row_type"] == "part" or CATEGORIES.get(row.get("category"), "其他") in ("运输服务", "原材料或辅料", "包装材料"):
        return default
    if row.get("stage") in ("manufacturing", "packaging"):
        return production or default
    if row.get("stage") in ("use", "end_of_life"):
        return use or default
    return default


def build_questions(rows, product, geography="GLO", production=None, use=None):
    """Write mapping questions for the counted rows. Rows with the same name, category, unit, direction and geography
    share one question (electricity appears in dozens of processes but is asked once). Writes question_id and
    geography on each row and returns the list of questions."""
    questions, seen = [], {}
    for row in rows:
        row["question_id"] = None
        row.pop("geography", None)
        if not row["counted"] or row.get("direct_gwp") is not None:  # no question for direct emissions
            continue
        where = row_geography(row, geography, production, use)
        row["geography"] = where
        key = (_fold(row["name"]), row["row_type"] == "part" or CATEGORIES.get(row.get("category"), "其他"),
               reference_unit(row.get("unit")) or _fold(row.get("unit")), row.get("direction"), where)
        if key not in seen:
            seen[key] = f"M{len(seen) + 1:03d}"
            questions.append({"question_id": seen[key], "prompt": question_text(row, product, where)})
        row["question_id"] = seen[key]
    return questions
