"""Score mapping predictions 0/1 against catalogue records: one exact score, one rough score. No API calls.

python score.py --predictions predictions.jsonl --output scores.json
Each line: {"question_id": "...", "output": ...}. Output may be a dict, or text that contains a JSON object
with "activity_name". An explicit final-answer marker takes priority; otherwise the
first non-template record counts. Formatting tolerance never changes the answer list.
The tested system searches its own copy of the library; this package ships no search tool.
If a question has several prediction lines, the first line counts. Anything without an answer scores 0.
Needs catalogue_records.jsonl next to this file; build it with build_catalogue.py.
"""
import argparse
import ast
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path


ROOT = Path(__file__).resolve().parent
from mapping_fields import FIELDS, safe_endings, norm as normalize_text, norm_unit as normalize_unit
# Final-answer markers. "最终答案" means "final answer"; the prompts are in Chinese, so both languages are recognized.
FINAL_KEYS = {"final_answer", "answer", "最终答案"}
FINAL_TEXT = re.compile(r"最终答案|\bfinal\s+answer\b", re.I)
DIAGNOSES = ("correct", "unparsed_or_empty", "pair_match_wrong_geography", "not_in_visible_catalogue", "wrong_unit_field", "wrong_catalogue_entry")


CATALOGUE = ROOT / "catalogue_records.jsonl"


def catalogue_path():
    """The ecoinvent 3.7 catalogue is licensed content and is not shipped; it must be built locally."""
    if not CATALOGUE.is_file():
        raise FileNotFoundError(f"{CATALOGUE} is missing: build it with build_catalogue.py from your licensed "
                                "copy of activity_overview_3.7_allocation_cut_off_public.xlsx (see README.md)")
    return CATALOGUE


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def prediction_lines(path):
    """Predictions file: a byte-order mark is accepted; an unreadable line is reported and skipped."""
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            print(f"warning: prediction line {number} is not JSON and was skipped", file=sys.stderr)
    return rows


@lru_cache(maxsize=1)
def trailing_punctuation():
    """Strip a terminal mark only if it never ends a catalogue name or geography."""
    return safe_endings(jsonl(catalogue_path()))


def norm(value):
    return normalize_text(value, trailing_punctuation())


def norm_unit(value):
    return normalize_unit(value, trailing_punctuation())


def _key(value):
    return value.strip().casefold() if isinstance(value, str) else value


def _placeholder(value):
    if not isinstance(value, str):
        return False
    text = unicodedata.normalize("NFKC", value).strip()
    return not text or bool(re.fullmatch(r"\.{3,}|<\s*\.{3,}\s*>", text))


def _canon(data):
    if not isinstance(data, dict):
        return None
    fields = {}
    for k, value in data.items():
        if _key(k) in FIELDS:
            fields.setdefault(_key(k), value)
    if all(k in fields and _placeholder(fields[k]) for k in FIELDS):
        return None
    name = fields.get("activity_name")
    return fields if isinstance(name, str) and name.strip() else None


def _without_trailing_commas(text):
    """Remove commas before } or ], never commas inside quoted field values."""
    out, quote, escaped = [], None, False
    for i, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "," and re.match(r"\s*[}\]]", text[i + 1:]):
            continue
        out.append(char)
    return "".join(out)


def _load(text):
    for loader, value in ((json.loads, text), (json.loads, _without_trailing_commas(text)),
                          (ast.literal_eval, text)):
        try:
            return True, loader(value)
        except Exception:  # also unhashable literals, over-deep nesting: unreadable, never a crash
            pass
    return False, None


def _container(data):
    return isinstance(data, dict) or (isinstance(data, list) and all(isinstance(x, dict) for x in data))


def _data_events(data, markers_only=False):
    """Visit records and explicit markers in output order, without inspecting correctness."""
    if not _container(data):
        return
    if isinstance(data, list):
        for item in data:
            yield from _data_events(item, markers_only)
        return
    record = _canon(data)
    if record is not None and not markers_only:
        yield "record", record
    for key, value in data.items():
        if _key(key) in FINAL_KEYS:
            yield "marker", None
            if isinstance(value, str):
                yield from _text_events(value)
            else:
                yield from _data_events(value)
        elif _container(value):
            # An outer answer stays ahead of its nested candidates; explicit markers still count.
            yield from _data_events(value, markers_only or record is not None)


def _fragment_end(text, start):
    """End of the balanced JSON/Python dictionary or list that opens at start, or None."""
    stack, quote, escaped = [], None, False
    for j in range(start, len(text)):
        char = text[j]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in "[{":
            stack.append(char)
        elif char in "]}":
            if not stack or stack.pop() != {"}": "{", "]": "["}[char]:
                return None
            if not stack:
                return j + 1
    return None


def _text_events(text):
    cleaned = re.sub(r"^```(?:json|python)?\s*|\s*```$", "", text.strip(), flags=re.I)
    loaded, data = _load(cleaned)
    if loaded:
        yield from _data_events(data)
        return
    i = end = 0
    while i < len(text):
        stop = _fragment_end(text, i) if text[i] in "[{" else None
        loaded, data = _load(text[i:stop]) if stop else (False, None)
        if not loaded:
            # A bracketed span that cannot be read (prose brackets, apostrophes) must not
            # swallow a record inside or after it: look again from the next character.
            i += 1
            continue
        for _ in FINAL_TEXT.finditer(text[end:i]):
            yield "marker", None
        yield from _data_events(data)
        i = end = stop
    for _ in FINAL_TEXT.finditer(text[end:]):
        yield "marker", None


def _final_text_record(text):
    """Recognize a complete final JSON on its own, without looking at any gold data."""
    candidates = []
    for match in re.finditer(r"(?ims)^[ \t]*`{3}json[ \t]*\r?\n(.*?)^[ \t]*`{3}[ \t]*(?=\r?$)", text):
        ok, data = _load(match[1].strip())
        record = _canon(data) if ok else None
        if record and all(isinstance(record.get(k), str) and not _placeholder(record[k]) for k in FIELDS):
            candidates.append((match.start(), record))
    for match in re.finditer(r"(?m)^[ \t]*(?=\{)", text):
        start = match.end()
        end = _fragment_end(text, start)
        if not end or text[end:].strip():
            continue
        ok, data = _load(text[start:end])
        record = _canon(data) if ok else None
        if record and all(isinstance(record.get(k), str) and not _placeholder(record[k]) for k in FIELDS):
            candidates.append((start, record))
    return max(candidates, key=lambda pair: pair[0])[1] if candidates else None


def parse(output):
    events = _text_events(output) if isinstance(output, str) else _data_events(output)
    first, marked = None, False
    try:
        for kind, record in events:
            if kind == "marker":
                marked = True
            elif marked:
                return record
            elif first is None:
                first = record
    except RecursionError:  # absurdly nested output: unreadable, scores 0 like any unparsed answer
        return None
    # A marker is effective only when followed by a record; trailing prose is not an answer.
    return (_final_text_record(output) or first) if isinstance(output, str) else first


@lru_cache(maxsize=1)
def _library():
    masks = json.loads((ROOT / "masks.json").read_text(encoding="utf-8"))
    records = [{"activity_name": r["activity_name"], "reference_product": (r.get("reference_product") or r["product_name"]), "geography": r["geography"],
                "unit": r["unit"], "activity_type": r["activity_type"]} for r in jsonl(catalogue_path())]
    return records, set(masks["masked_questions"]), set(masks["hidden_reference_products"])


def visible_records(question_id):
    """The library a question is answered on: the whole one, or the masked copy for a masked question."""
    records, masked, hidden = _library()
    if question_id not in masked:
        return records
    return [r for r in records if r["reference_product"] not in hidden]


@lru_cache(maxsize=2)
def _visible(is_masked):
    records, masked, hidden = _library()
    return {(norm(r["activity_name"]), norm(r["reference_product"]), norm(r["geography"]), norm_unit(r["unit"]))
            for r in records if not (is_masked and r["reference_product"] in hidden)}


def visible_index(question_id):
    return _visible(question_id in _library()[1])


def score_one(answer, pred):
    qid = answer["question_id"]
    row = {"question_id": qid, "category": answer["category"], "sub_category": answer["sub_category"], "is_trap": answer["is_trap"], "parsed": pred is not None, "score": 0, "hit_distractor": False}
    if pred is None:
        row["diagnosis"] = "unparsed_or_empty"
        return row
    activity, product, geography = (norm(pred.get(k, "")) for k in FIELDS[:3])
    unit = norm_unit(pred.get("unit", ""))
    if answer["category"] == "exact":
        t = answer["target"]
        pair_ok = (activity, product) == (norm(t["activity_name"]), norm(t["reference_product"]))
        geo_ok, unit_ok = geography == norm(t["geography"]), bool(unit) and unit == norm_unit(t["unit"])
    else:
        pairs = [e for e in answer["accepted_entries"] if
                 (activity, product) == (norm(e["activity_name"]), norm(e["reference_product"]))]
        same_region = [e for e in pairs if geography in {norm(g) for g in e["geographies"]}]
        pair_ok, geo_ok = bool(pairs), bool(same_region)
        unit_ok = bool(unit) and any(unit == norm_unit(e["unit"]) for e in same_region)
    visible = (activity, product, geography, unit) in visible_index(qid)
    row["hit_distractor"] = any((activity, product) == (norm(d["activity_name"]), norm(d["reference_product"])) for d in answer.get("distractors", []))
    if pair_ok and geo_ok and unit_ok and visible:
        row["score"], row["diagnosis"] = 1, "correct"
    elif pair_ok and not geo_ok:
        row["diagnosis"] = "pair_match_wrong_geography"
    elif pair_ok and not unit_ok:
        row["diagnosis"] = "wrong_unit_field"
    elif not visible:
        row["diagnosis"] = "not_in_visible_catalogue"
    else:
        row["diagnosis"] = "wrong_catalogue_entry"
    return row


def summary(rows):
    correct = sum(r["score"] for r in rows)
    return {"questions": len(rows), "correct": correct, "score": round(100 * correct / len(rows), 2) if rows else None}


def evaluate(answers, predictions):
    latest = {}
    for p in predictions:
        # A line that is not {"question_id": "...", ...} is ignored; it must not stop the scoring.
        if isinstance(p, dict) and isinstance(p.get("question_id"), str):
            latest.setdefault(p["question_id"], p)  # first line per question counts
    rows = [score_one(a, parse(latest.get(a["question_id"], {}).get("output"))) for a in answers]
    groups = defaultdict(list)
    for r in rows:
        groups[r["sub_category"]].append(r)
    counts = Counter(r["diagnosis"] for r in rows)
    report = {"exact_score": summary([r for r in rows if r["category"] == "exact"]), "rough_score": summary([r for r in rows if r["category"] == "rough"]),
              "groups": {g: summary(v) for g, v in sorted(groups.items())}, "trap_subset": summary([r for r in rows if r["is_trap"]]),
              "diagnostics": {**{d: counts[d] for d in DIAGNOSES[1:]}, "trap_distractor_hits": sum(r["hit_distractor"] for r in rows)}}
    return report, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    try:
        catalogue_path()
    except FileNotFoundError as error:
        raise SystemExit(f"error: {error}")
    report, rows = evaluate(jsonl(ROOT / "answers.jsonl"), prediction_lines(a.predictions))
    a.output.write_text(json.dumps({"report": report, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
