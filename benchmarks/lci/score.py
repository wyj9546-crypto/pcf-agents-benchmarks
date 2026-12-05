"""Score LCI benchmark answers.

    python score.py <answers_dir> [ids ...] [--offline] [--out scores.json]

Each answer is <answers_dir>/<id>/final_document.json (see README.md for the format). Without ids, every folder of
<answers_dir> named after a benchmark question is scored.

Judge settings (environment variables, or the matching options):
    JUDGE_API_KEY      API key of the OpenAI-compatible endpoint (not needed with --offline)
    JUDGE_BASE_URL     default https://aihubmix.com/v1
    JUDGE_MODEL        default claude-haiku-5-5
    JUDGE_EXTRA_BODY   JSON object added to every request body, default {"reasoning_effort": "none"}

Writes <answers_dir>/scores.json (one row per answer, merged with earlier rows), <answers_dir>/judge_pairs.json
(first-pass matches, for reading) and <answers_dir>/judge_cache/<id>.jsonl (every judge response; a re-run replays
them instead of calling the judge again).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
from pathlib import Path

from scoring.flows import score_flows
from scoring.inventory import score_parts
from scoring.judge import DEFAULT_BASE_URL, DEFAULT_EXTRA_BODY, DEFAULT_MODEL, CacheMiss, Judge

HERE = Path(__file__).resolve().parent

# Item weights of the total score. Keys: detail = end-row coverage (assembled) or product composition (process);
# outside = processes and flows (F1 of the structured check); material = material make-up; main = first-layer parts
# (assembled) or main composition items (process); quantity = mass balance and reasonableness;
# flow_amounts = key-flow amounts.
WEIGHTS_ASSEMBLED = {"detail": 30, "outside": 35, "material": 15, "main": 10, "quantity": 10}
WEIGHTS_PROCESS = {"outside": 55, "flow_amounts": 20, "detail": 10, "quantity": 10, "main": 5}
ITEM_NAMES = {
    "assembled": {"detail": "end_rows", "outside": "processes_and_flows", "material": "material_make_up",
                  "main": "first_layer_parts", "quantity": "mass_balance"},
    "process": {"detail": "product_composition", "outside": "processes_and_flows", "flow_amounts": "key_flow_amounts",
                "main": "main_components", "quantity": "mass_balance"},
}


def total_score(product_type, parts, f1, reference):
    """Weighted total (0-100) over the items that apply; items without a reference basis drop out of the weights."""
    weights = WEIGHTS_PROCESS if product_type == "process" else WEIGHTS_ASSEMBLED
    values = {**parts, "outside": f1 or 0.0}
    used = {k: w for k, w in weights.items() if values.get(k) is not None}
    # A reference that is one flat list of rows (every row directly under the product) has no first layer of
    # modules: its first-layer parts are its end rows, so the first-layer item would count them twice.
    components = reference.get("components") or []
    if product_type != "process" and len(components) > 1 and all(c.get("parent_id") == components[0]["node_id"] for c in components[1:]):
        used.pop("main", None)
    total = 100 * sum(w * values[k] for k, w in used.items()) / sum(used.values())
    return total, used, values


async def score_case(judge: Judge, answers_dir: Path, case_id: str, cases: dict, bench: Path):
    folder = answers_dir / case_id
    doc = json.loads((folder / "final_document.json").read_text(encoding="utf-8"))
    reference = json.loads((bench / "references" / case_id / "reference.json").read_text(encoding="utf-8"))
    total_kg = cases[case_id].get("total_mass_kg")
    cj = judge.for_case(case_id)
    tree, (flows, flow_pairs) = await asyncio.gather(score_parts(cj, doc, reference, total_kg), score_flows(cj, folder, doc, reference))
    product_type = "process" if tree["process_type"] else "assembled"
    total, used, values = total_score(product_type, tree["parts"], flows.get("f1"), reference)
    names = ITEM_NAMES[product_type]
    row = {"id": case_id, "product_type": product_type, "total": round(total, 2),
           "items": {names[k]: values[k] for k in used}, "weights": {names[k]: w for k, w in used.items()},
           "processes_and_flows_detail": flows,
           "mass_detail": {"matched_mass_within_1_5x": tree["tree"]["mass_all_layers"], "masses_add_up": tree["tree"]["mass_balance"]},
           "serious_errors": tree["tree"]["serious_errors"], "no_serious_error": tree["tree"]["no_serious_error"],
           "counts": tree["tree"]["counts"], "material_detail": tree["material_detail"], "key_flow_detail": tree["key_flow_detail"],
           "judge": {"model": judge.model, "failed": cj.failed, "calls": cj.calls, "replayed": cj.cached, "usage": cj.usage}}
    return row, {"tree": tree["pairs"], "processes_and_flows": flow_pairs}


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


async def main(args):
    bench = Path(args.benchmark_dir).resolve()
    cases = json.loads((bench / "cases.json").read_text(encoding="utf-8"))["cases"]
    answers_dir = Path(args.answers_dir).resolve()
    ids = args.ids or sorted(p.name for p in answers_dir.iterdir() if p.is_dir() and p.name in cases)
    unknown = [i for i in ids if i not in cases]
    if unknown:
        raise SystemExit(f"unknown question ids: {', '.join(unknown)}")
    missing = [i for i in ids if not (answers_dir / i / "final_document.json").exists()]
    if missing:
        raise SystemExit(f"no final_document.json for: {', '.join(missing)}")
    try:
        extra = json.loads(args.judge_extra_body) if args.judge_extra_body else {}
    except ValueError as exc:
        raise SystemExit(f"JUDGE_EXTRA_BODY is not valid JSON: {exc}")
    if not args.offline and not os.environ.get("JUDGE_API_KEY"):
        raise SystemExit("set JUDGE_API_KEY, or use --offline to re-score from the judge cache only")
    judge = Judge(args.judge_base_url, os.environ.get("JUDGE_API_KEY"), args.judge_model, extra,
                  cache_dir=None if args.no_cache else answers_dir / "judge_cache", offline=args.offline,
                  concurrency=args.concurrency)
    out = Path(args.out) if args.out else answers_dir / "scores.json"
    pairs_out = answers_dir / "judge_pairs.json"
    rows = {r["id"]: r for r in read_json(out, [])}
    pairs = read_json(pairs_out, {})
    slots = asyncio.Semaphore(4)
    errors = []

    async def one(case_id):
        async with slots:
            try:
                row, pair = await score_case(judge, answers_dir, case_id, cases, bench)
            except CacheMiss as exc:
                errors.append(str(exc))
                print(f"{case_id}: {exc}", flush=True)
                return
            rows[case_id], pairs[case_id] = row, pair
            print(f"{case_id}: {row['total']:.2f}  ({row['product_type']}; judge calls {row['judge']['calls']}, "
                  f"replayed {row['judge']['replayed']}{'; JUDGE FAILED' if row['judge']['failed'] else ''})", flush=True)

    try:
        await asyncio.gather(*(one(i) for i in dict.fromkeys(ids)))
    finally:
        await judge.aclose()
    out.write_text(json.dumps(sorted(rows.values(), key=lambda r: r["id"]), ensure_ascii=False, indent=1), encoding="utf-8")
    pairs_out.write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")
    scored = [rows[i] for i in ids if i in rows]
    for kind in ("assembled", "process"):
        xs = [r["total"] for r in scored if r["product_type"] == kind]
        if xs:
            print(f"{kind}: {len(xs)} answers, mean {statistics.mean(xs):.2f}")
    if scored:
        print(f"all: {len(scored)} answers, mean {statistics.mean(r['total'] for r in scored):.2f}  -> {out}")
    if errors:
        raise SystemExit(f"{len(errors)} answers not scored (missing judge responses in --offline mode)")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("answers_dir", help="folder with one sub-folder per question id")
    p.add_argument("ids", nargs="*", help="question ids to score (default: all answer folders)")
    p.add_argument("--benchmark-dir", default=str(HERE), help="folder holding cases.json and references/ (default: this folder)")
    p.add_argument("--out", help="score file (default: <answers_dir>/scores.json)")
    p.add_argument("--offline", action="store_true", help="never call the judge; replay stored responses only")
    p.add_argument("--no-cache", action="store_true", help="neither read nor write the judge cache")
    p.add_argument("--judge-base-url", default=os.environ.get("JUDGE_BASE_URL", DEFAULT_BASE_URL))
    p.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", DEFAULT_MODEL))
    p.add_argument("--judge-extra-body", default=os.environ.get("JUDGE_EXTRA_BODY", json.dumps(DEFAULT_EXTRA_BODY)),
                   help="JSON object added to every judge request body")
    p.add_argument("--concurrency", type=int, default=8, help="parallel judge requests (default 8)")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main(parse_args()))
