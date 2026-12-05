"""Write reference inventories in the answer format, as a sanity check of the scorer and as format examples.

    python tools/reference_as_answer.py <out_dir> [ids ...]
    python score.py <out_dir>

Each reference becomes <out_dir>/<id>/final_document.json: the part tree with masses in kg, one process per
reference life-cycle process, and its flows attached with input_to / output_of relations (flows without a stated
direction are written as inputs). Scoring these files against the references should give close to full marks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def reference_as_answer(ref: dict) -> dict:
    nodes = [{"node_id": c["node_id"], "parent_id": c.get("parent_id"), "name": c["name"],
              "quantity_value": c.get("reference_mass_kg"), "quantity_unit": "kg" if c.get("reference_mass_kg") is not None else None}
             for c in ref["components"]]
    processes, exchanges, relations = [], [], []
    for i, p in enumerate(ref.get("lifecycle") or [], 1):
        pid = f"P{i}"
        processes.append({"node_id": pid, "name": p["name"], "stage": p.get("stage")})
        for k, f in enumerate(p.get("flows") or [], 1):
            eid = f"{pid}.F{k}"
            exchanges.append({"exchange_id": eid, "name": f["name"], "quantity": {"value": f.get("amount"), "unit": f.get("unit")}})
            relations.append({"relation_type": "output_of" if f.get("direction") == "out" else "input_to",
                              "subject_id": eid, "object_id": pid})
    return {"bom": {"nodes": nodes}, "lci": {"foreground_processes": processes, "exchanges": exchanges, "relations": relations}}


def main(argv):
    if not argv or argv[0].startswith("-"):
        raise SystemExit(__doc__)
    out = Path(argv[0])
    ids = argv[1:] or sorted(p.name for p in (HERE / "references").iterdir() if p.is_dir())
    for case_id in ids:
        ref = json.loads((HERE / "references" / case_id / "reference.json").read_text(encoding="utf-8"))
        folder = out / case_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "final_document.json").write_text(json.dumps(reference_as_answer(ref), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(ids)} answers to {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
