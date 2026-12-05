"""Offline check of the package: answers exist in the library the question is answered on, match the question's unit type and carry no numbers. No API calls.

The package ships no search tool. A tested system answers the masked questions on the masked copy of
the library (see "Masked questions" in README.md) and every other question on the original library.
Needs catalogue_records.jsonl next to this file; build it with build_catalogue.py.
"""
import json
import re
from collections import Counter
from pathlib import Path

from score import catalogue_path, evaluate, jsonl, visible_records

ROOT = Path(__file__).resolve().parent
EXPECTED = {'questions': 200, 'rough/dynamic_mask': 30, 'traps': 22, 'hidden_reference_products': 33}
NUMBER_FIELDS = ("gwp", "reference", "value", "enterprise_value", "enterprise_factor")
# Fixed parts of every (Chinese) prompt, compared byte for byte. JSON_SPEC: "Output JSON only: {...}".
# TAIL: "The unit field must be the reference unit of the chosen ecoinvent record itself (e.g. kg, kWh, m2,
# unit), never the inventory activity unit given in the question."
JSON_SPEC = "只输出 JSON：{\"activity_name\":\"\",\"reference_product\":\"\",\"geography\":\"\",\"unit\":\"\"}"
TAIL = "unit 字段必须填写所选 ecoinvent 库记录自身的参考单位（如 kg、kWh、m2、unit 等），切勿直接填写题干中的清单活动单位。"
UNIT_TYPE = {"kWh": "energy", "MJ": "energy", "metric ton*km": "transport", "kg": "material", "l": "volume", "m3": "volume", "m2": "material", "m": "material", "unit": "material"}


def check():
    questions = jsonl(ROOT / "questions.jsonl")
    answers = jsonl(ROOT / "answers.jsonl")
    masks = json.loads((ROOT / "masks.json").read_text(encoding="utf-8"))
    masked, hidden_products = set(masks["masked_questions"]), set(masks["hidden_reference_products"])
    full = visible_records("")  # an id that is not masked: the original library
    pairs = {(r["activity_name"], r["reference_product"]) for r in full}
    records = Counter((r["activity_name"], r["reference_product"], r["geography"],r["unit"]) for r in full)
    library = {False: set(records)}
    library[True] = {k for k in library[False] if k[1] not in hidden_products}
    errors = []
    groups = Counter(f"{a['category']}/{a['sub_category']}" for a in answers)
    if len(questions) != EXPECTED["questions"] or groups["rough/dynamic_mask"] != EXPECTED["rough/dynamic_mask"] \
            or len(masked) != EXPECTED["rough/dynamic_mask"] or sum(a["is_trap"] for a in answers) != EXPECTED["traps"] \
            or len(hidden_products) != EXPECTED["hidden_reference_products"]:
        errors.append(f"counts differ from {EXPECTED}: {len(questions)} questions, {groups['rough/dynamic_mask']} masked, {len(masked)} in masks.json, {len(hidden_products)} hidden products")
    if dict(groups) != {'exact/public_rewrite': 60, 'exact/enterprise_exact': 22, 'rough/absent_reliable': 56, 'rough/enterprise_proxy': 32, 'rough/dynamic_mask': 30}:
        errors.append("five question group counts differ from the published split")
    if masked != {a["question_id"] for a in answers if a["sub_category"] == "dynamic_mask"}:
        errors.append("masks.json does not list exactly the masked questions")
    for product in sorted(hidden_products - {r["reference_product"] for r in full}):
        errors.append(f"hidden product is not in the library: {product}")

    if [q["question_id"] for q in questions] != [a["question_id"] for a in answers]:
        errors.append("question and answer order differ")
    for q, a in zip(questions, answers):
        qid = a["question_id"]
        visible = library[qid in masked]
        seen_pairs = {k[:2] for k in visible}
        if any(k in a for k in NUMBER_FIELDS):
            errors.append(f"{qid}: numeric field")
        # Prompts must not contain the field label "活动名称（activity name）" ("activity name") or offer a search tool ("可使用检索工具").
        if q["prompt"].count(JSON_SPEC) != 1 or not q["prompt"].endswith(TAIL) or "活动名称（activity name）" in q["prompt"] or "可使用检索工具" in q["prompt"]:
            errors.append(f"{qid}: wrong prompt ending")
        if a["category"] == "exact":
            t = a["target"]
            key = (t["activity_name"], t["reference_product"], t["geography"], t["unit"])
            if qid in masked or records[key] != 1 or key not in visible:
                errors.append(f"{qid}: target is not one record of the original library with that unit")
            if t["activity_name"].casefold() in q["prompt"].casefold():
                errors.append(f"{qid}: prompt contains the target")
            continue
        entries = a["accepted_entries"]
        if not entries:
            errors.append(f"{qid}: nothing accepted")
        for e in entries:
            if not e["geographies"]:
                errors.append(f"{qid}: no geography: {e['activity_name']}")
            for g in e["geographies"]:
                if (e["activity_name"], e["reference_product"], g, e["unit"]) not in visible:
                    errors.append(f"{qid}: accepted record hidden, missing or wrong unit: {e['activity_name']} / {g}")
            if a["quantity_type"] != "any" and UNIT_TYPE.get(e["unit"]) != a["quantity_type"]:
                errors.append(f"{qid}: unit {e['unit']} does not fit {a['quantity_type']}")
        accepted = {(e["activity_name"], e["reference_product"]) for e in entries}
        bands = {m.group(1) for e in entries for m in [re.search(r"lorry (\S+) metric ton", e["reference_product"])] if m}
        if len(bands) > 1:
            errors.append(f"{qid}: lorry answers span several tonnage bands: {sorted(bands)}")
        # A lorry answer's tonnage band must be stated in the prompt, e.g. ">32" written as "32 吨以上" (32 t and above).
        if bands and not all(b.replace("-", " ") in q["prompt"].replace("-", " ") or f"{b.strip('>')} 吨以上" in q["prompt"] for b in bands):
            errors.append(f"{qid}: prompt does not state the tonnage band")
        if a["is_trap"] and len(a["distractors"]) < 2:
            errors.append(f"{qid}: fewer than 2 distractors")
        for d in a.get("distractors", []):
            key = (d["activity_name"], d["reference_product"])
            if key in accepted:
                errors.append(f"{qid}: distractor is accepted: {key}")
            if key not in pairs or key not in seen_pairs:
                errors.append(f"{qid}: distractor missing or hidden: {key}")
    if re.search(r"gwp100|kgco2", (ROOT / "questions.jsonl").read_text(encoding="utf-8"), re.I):
        errors.append("prompts mention a carbon value")

    def copy(a):
        if a["category"] == "exact":
            return a["target"]
        e = a["accepted_entries"][0]
        return {"activity_name": e["activity_name"], "reference_product": e["reference_product"], "geography": e["geographies"][0], "unit": e["unit"]}

    report, _ = evaluate(answers, [{"question_id": a["question_id"], "output": copy(a)} for a in answers])
    if report["exact_score"]["score"] != 100 or report["rough_score"]["score"] != 100:
        errors.append("copied answers do not score 100")

    rough = [a for a in answers if a["category"] == "rough"]
    left = {a["question_id"]: {(e["activity_name"], e["reference_product"]) for e in a["accepted_entries"]} for a in rough}
    picks = []
    for _ in range(10):
        if not any(left.values()):
            break
        entry, hits = Counter(x for s in left.values() for x in sorted(s)).most_common(1)[0]  # sorted: same result on every run
        picks.append(hits)
        left = {k: v for k, v in left.items() if entry not in v}
        if len(picks) == 1:
            floor = {"entry": list(entry), "rough_score": round(100 * hits / len(rough), 2)}
    return {"status": "FAIL" if errors else "PASS", "questions": len(answers), "groups": dict(groups), "traps": sum(a["is_trap"] for a in answers),
            "masked_questions": len(masked), "hidden_reference_products": len(hidden_products),
            "records_original_library": len(library[False]), "records_masked_library": len(library[True]),
            "quantity_types": dict(Counter(a["quantity_type"] for a in rough)), "accepted_pairs": sum(len(a["accepted_entries"]) for a in rough),
            "floor_one_answer": floor, "ten_answers_cover": sum(picks), "rough_questions": len(rough), "failures": errors}


if __name__ == "__main__":
    try:
        catalogue_path()
    except FileNotFoundError as error:
        raise SystemExit(f"error: {error}")
    result = check()
    print(json.dumps(result, ensure_ascii=False, indent=1))
    raise SystemExit(result["status"] != "PASS")
