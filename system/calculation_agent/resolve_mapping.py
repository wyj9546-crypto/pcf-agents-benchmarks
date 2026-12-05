"""Factor look-up after mapping: for each submitted record (four fields), fetch the catalogue row and its
IPCC 2013 GWP 100a factor from the ecoinvent index built under data/ecoinvent37."""

import argparse
from collections import defaultdict
from contextlib import closing
from decimal import Decimal
import json
from pathlib import Path
import re
import sqlite3

from .handoff import ENRICHED_MAPPING_FORMAT
from .mapping_fields import FIELDS, record_key, safe_endings

METHOD = ("IPCC 2013", "climate change", "GWP 100a", "kg CO2-Eq")
CATALOGUE = "catalogue_records.jsonl"
INDEX = "mapping_index.sqlite"


def _submitted_record(value):
    # The agent submits a dict; a plain model may wrap the same record in JSON text or a Markdown block.
    # "最终答案" is the Chinese marker for "final answer".
    if isinstance(value, str):
        marked = re.split(r"(?:^|\n)[ \t]*(?:最终答案|final\s+answer)[ \t]*[:：]", value, flags=re.I)
        value = marked[-1]
        decoder = json.JSONDecoder()
        for offset, char in enumerate(value):
            if char != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(value, offset)
            except ValueError:
                continue
            record = _submitted_record(obj)
            if record:
                return record
        return {}
    if isinstance(value, dict):
        value = {str(k).strip().casefold(): v for k, v in value.items()}
        for marker in ("final_answer", "最终答案", "answer"):
            if marker in value:
                return _submitted_record(value[marker])
        if any(k in value for k in FIELDS):
            return value
    return {}


def _catalogue(data_dir):
    path = Path(data_dir) / CATALOGUE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; build it with setup/build_data.py")
    with path.open(encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


def _factor(db, position, key, row):
    # One activity can have several reference products: join on the four fields and the activity UUID.
    rows = db.execute("""
        SELECT r.key, i.reference_amount, i.values_json
        FROM records AS r LEFT JOIN impacts AS i ON i.record_key = r.key
        WHERE r.database_name = 'ecoinvent' AND r.name = ? AND r.product = ?
          AND r.geography = ? AND r.unit = ?
          AND json_extract(r.payload, '$.activity_id') = ?
        """, (*key, row["activity_uuid"])).fetchall()
    if len(rows) != 1:
        return None, "index_row_not_found" if not rows else "ambiguous_index_row"
    record_key_, signed_amount, values = rows[0]
    raw = json.loads(values)[position] if values is not None else None
    if raw in ("", None) or signed_amount in ("", None) or Decimal(signed_amount) == 0:
        return None, "missing_factor_or_basis"
    return {
        "record_key": record_key_, "factor": raw,
        "reference_amount": str(abs(Decimal(signed_amount))), "reference_unit": row["unit"],
        "source_reference_amount": signed_amount,
    }, None


def resolve_mapping(predictions, data_dir, *, item_id=None):
    """Turn mapping submissions into items the calculation agent can read directly."""
    if isinstance(predictions, dict) and "items" in predictions:
        predictions = predictions["items"]
    entries = predictions if isinstance(predictions, list) else [predictions]
    if item_id is not None and len(entries) != 1:
        raise ValueError("item_id is only for a single submission")
    requests, results = [], []
    for entry in entries:
        wrapper = entry if isinstance(entry, dict) else {}
        qid = wrapper.get("question_id")
        ident = item_id if item_id is not None else wrapper.get("item_id", qid)
        if ident is None or ident == "":
            raise ValueError("every submission needs the item_id it shares with the inventory")
        result = {"item_id": ident, "library": "original"}
        if qid is not None:
            result["question_id"] = qid
        results.append(result)
        answer = _submitted_record(wrapper.get("output", entry))
        key = tuple(answer.get(field) for field in FIELDS)
        if all(isinstance(x, str) and x.strip() for x in key):
            requests.append((answer, result))
        else:
            result.update(reason="incomplete_submission", submitted=answer)

    if requests:
        rows = _catalogue(data_dir)
        endings = safe_endings(rows)
        found = defaultdict(list)
        normalised = [(record_key(answer, endings), result) for answer, result in requests]
        needed = {key for key, _ in normalised}
        for row in rows:
            key = record_key(row, endings)
            if key in needed:
                found[key].append(row)
        db_path = Path(data_dir) / INDEX
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            method = db.execute("SELECT position FROM methods WHERE method=? AND category=? "
                                "AND indicator=? AND unit=?", METHOD).fetchone()
            if method is None:
                raise ValueError(f"the index has no {METHOD}: {db_path}")
            for key, result in normalised:
                matches = found.get(key, [])
                if len(matches) != 1:
                    result.update(reason="not_found" if not matches else "ambiguous_overview_row",
                                  submitted=dict(zip(FIELDS, key)))
                    continue
                result["library_row"] = matches[0]
                factor, error = _factor(db, method[0], tuple(matches[0][f] for f in FIELDS), matches[0])
                if error:
                    result["reason"] = error
                else:
                    result.update(factor)

    return {
        "format": ENRICHED_MAPPING_FORMAT,
        "impact_method": dict(zip(("method", "category", "indicator", "unit"), METHOD)),
        "items": [r for r in results if "reason" not in r],
        "unresolved": [r for r in results if "reason" in r],
    }


def read_predictions(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig") as src:
        if path.suffix.lower() == ".jsonl":
            return [json.loads(line) for line in src if line.strip()]
        return json.load(src)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="mapping predictions (.jsonl), an items JSON or one submission")
    parser.add_argument("--data-dir", type=Path, required=True, help="folder holding mapping_index.sqlite and catalogue_records.jsonl")
    parser.add_argument("--item-id", help="inventory item id of a single submission")
    parser.add_argument("-o", "--out", type=Path, required=True, help="JSON file for the calculation agent")
    args = parser.parse_args(argv)
    handoff = resolve_mapping(read_predictions(args.predictions), args.data_dir, item_id=args.item_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(handoff, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{args.out}: {len(handoff['items'])} rows resolved, {len(handoff['unresolved'])} unresolved")


if __name__ == "__main__":
    main()
