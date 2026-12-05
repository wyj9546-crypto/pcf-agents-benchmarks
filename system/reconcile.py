"""Inventory reconciliation: one model call before the mapping questions are written. It settles two things.

1. Materials that end up in the product are counted once, through the part tree. For an assembled product the part
   rows already stand for the materials in the product; the manufacturing stage lists the raw-material inputs of the
   same materials again (steel coil, plastic pellets, or the MDI and polyol for foaming). The model decides each
   raw-material input flow:
   - in_part: it ends up in the product and is already represented by a part row (including when it is that part's
     raw material or precursor) -> not counted;
   - auxiliary: an auxiliary or consumable that does not stay in the product, and no part row represents it -> counted.
   Extra material bought to cover processing losses is not counted separately.
2. Geography. The production and use locations are read from the product card and translated into geography codes
   that exist in the database. Energy and waste treatment of the manufacturing stage use the production geography,
   use and end of life use the use geography, materials and transport keep the default geography.

When the model does not answer, answers in the wrong shape or misses a flow, that flow falls back to the default
rule, and the geographies fall back to the default. Every decision and its reason is written to the case file.
"""
from contextlib import closing
import json
import sqlite3
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# SYSTEM and INSTRUCTIONS, and the section titles in reconcile(), are sent to the model and stay in Chinese.
SYSTEM = "你是生命周期评价（LCA）工程师，在为一份产品清单做碳足迹核算前的对账。只输出一个 JSON 对象，不要输出别的文字。"
INSTRUCTIONS = """任务一（材料只算一次）
“零件清单”里的每一行都会按质量计入原材料排放。“原料输入流”是制造阶段各工序列出的材料投入。逐条判断每条流属于哪一种：
- "in_part"：这种材料进入了产品，并且已经由零件清单里的某一行或几行代表。它可以就是那个零件的材料（钢卷之于钢板件、塑料粒子之于注塑件），也可以是那个零件的原料或前体（MDI、多元醇、发泡剂之于聚氨酯泡沫；树脂和固化剂之于涂层或胶层，只要零件清单里有那个涂层或胶层）。在 part_row_ids 里写出对应的零件行号。
- "auxiliary"：辅料或消耗品，不留在产品里（切削液、冷却液、保护气、清洗剂、脱模剂、压缩空气、工艺用水），或者留在产品里但零件清单里没有任何一行代表它。part_row_ids 留空。
拿不准时看零件清单里有没有能代表它的行：有就是 in_part，没有就是 auxiliary。每条流都要判断，row_id 和 name 原样抄回，name 对不上的判断会被丢弃。

任务二（地域）
根据“产品设定”，给出制造地和使用地在 ecoinvent 3.7 里的地域代码，只能从“可用的地域代码”里选。国家用两位国家代码（中国 CN、德国 DE、美国 US）；设定写的是欧洲用 RER，北美用 RNA，亚洲用 RAS；设定写的是全球、多个大洲或没有写时用 GLO。

输出格式：
{"production_geography": "代码", "use_geography": "代码", "geography_basis": "一句话说明依据",
 "flows": [{"row_id": "…", "name": "…", "decision": "in_part 或 auxiliary", "part_row_ids": ["…"], "reason": "一句话"}]}"""


def library_geographies(index_path):
    with closing(sqlite3.connect(index_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return sorted(g for g, in db.execute("SELECT DISTINCT geography FROM records WHERE database_name='ecoinvent'") if g)


def _loads(text):
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start:end + 1])


def ask(base_url, api_key, model, user_text, *, attempts=3, timeout=180, extra=None):
    body = {"model": model, "temperature": 0, "max_tokens": 16000,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}],
            **(extra or {})}  # extra: the parameters that switch off reasoning for this model
    last = None
    for attempt in range(attempts):
        request = Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(),
                          headers={"Content-Type": "application/json", "Authorization": "Bearer " + (api_key or "")})
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            return _loads(payload["choices"][0]["message"]["content"]), payload.get("usage")
        except HTTPError as exc:
            last = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:300]}"
            if exc.code in (400, 401, 402, 403):
                break
        except (URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(last or "no reply")


def material_input_flows(rows, material_categories):
    return [r for r in rows if r["row_type"] == "flow" and r.get("amount") is not None and r.get("direction") == "input"
            and r.get("category") in material_categories and r.get("stage") in ("manufacturing", "materials")]


def reconcile(rows, kind, card, geographies, default_geography, *, base_url, api_key, model, material_categories, extra=None):
    """Set counted / not counted on the raw-material input flows in rows; return the reconciliation record
    (geographies, each decision, token usage)."""
    parts = [r for r in rows if r["row_type"] == "part" and r.get("amount") is not None and r.get("checked_kind") != "replaced_by_given"]
    flows = material_input_flows(rows, material_categories) if kind == "assembled" else []
    # Inventory row ids are long and alike, and the model easily mixes them up: it gets short ids instead and must copy
    # the name back, which is checked
    part_alias = {id(r): f"p{n}" for n, r in enumerate(parts, 1)}
    flow_alias = {id(r): f"f{n}" for n, r in enumerate(flows, 1)}
    text = "\n\n".join([
        INSTRUCTIONS,
        "产品设定：\n" + json.dumps(card or {"note": "没有产品设定卡"}, ensure_ascii=False),
        "零件清单：\n" + json.dumps([{"row_id": part_alias[id(r)], "name": r["name"], "belongs_to": r.get("belongs_to"),
                                  "mass": f"{r['amount']:.4g} {r['unit']}"} for r in parts] if kind == "assembled" else [],
                                 ensure_ascii=False),
        "原料输入流：\n" + json.dumps([{"row_id": flow_alias[id(r)], "name": r["name"], "process": r.get("belongs_to"),
                                   "amount": f"{r['amount']:.4g} {r['unit']}"} for r in flows], ensure_ascii=False),
        "可用的地域代码：\n" + ", ".join(geographies),
    ])
    record = {"model": model, "flows_asked": len(flows), "default_geography": default_geography}
    try:
        answer, usage = ask(base_url, api_key, model, text, extra=extra)
    except Exception as exc:  # noqa: BLE001 - a failed reconciliation does not block later steps; fall back to the default rule
        record.update(status="failed", error=str(exc)[:300], production_geography=default_geography,
                      use_geography=default_geography, decided=0, fell_back=len(flows))
        return record
    known = set(geographies)
    for name in ("production_geography", "use_geography"):
        code = answer.get(name)
        record[name] = code if code in known else default_geography
        if code not in known:
            record[name + "_rejected"] = code
    record["geography_basis"] = answer.get("geography_basis")
    part_names = {part_alias[id(r)]: r["name"] for r in parts}
    real_id = {part_alias[id(r)]: r["row_id"] for r in parts}
    by_id = {str(d.get("row_id")): d for d in answer.get("flows") or [] if isinstance(d, dict)}
    decided, decisions = 0, []
    for row in flows:
        choice = by_id.get(flow_alias[id(row)]) or {}
        if " ".join(str(choice.get("name") or "").split()).casefold() != " ".join(str(row["name"]).split()).casefold():
            choice = {}
        verdict = choice.get("decision")
        targets = [p for p in choice.get("part_row_ids") or [] if p in part_names]
        if verdict == "in_part" and targets:
            row.update(counted=False, not_counted_reason="ends up in the product, represented by part rows: "
                       + ", ".join(part_names[p] for p in targets)
                       + (f" ({choice.get('reason')})" if choice.get("reason") else ""))
        elif verdict == "auxiliary":
            row.update(counted=True, not_counted_reason=None)
        else:
            # No usable decision: by default a raw-material flow is not counted. Missing it loses at most a little auxiliary
            # material, while double counting would add a whole material.
            row.update(counted=False, reconciled="default_in_part",
                       not_counted_reason="no usable reconciliation decision; by default the raw-material flow is treated as "
                                          "ending up in the product and represented by part rows, and is not counted, "
                                          "to avoid double counting")
            continue
        decided += 1
        row["reconciled"] = verdict
        decisions.append({"row_id": row["row_id"], "name": row["name"], "decision": verdict, "part_row_ids": [real_id[p] for p in targets],
                          "reason": choice.get("reason")})
    record.update(status="done", usage=usage, decided=decided, fell_back=len(flows) - decided, decisions=decisions)
    return record
