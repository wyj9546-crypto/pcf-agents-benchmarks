"""End to end: one-sentence request -> LCI agent -> review agent -> mapping agent -> calculation agent -> total CO2e.

  python -B system/run_system.py --out <folder> --model qwen3.8-flash --case A-APP01      a question of the LCI benchmark
  python -B system/run_system.py --out <folder> --model qwen3.8-flash --request "<request>" --mass 0.35
  python -B system/run_system.py --out <folder> --model qwen3.8-flash --from-lci <folder with an LCI result>
  Add --dry-run to stop after the mapping questions are written, without calling a model (needs --from-lci or an
  existing LCI result).

One folder per product. case.json is the case file shared by the four agents: one table with a row per inventory
item, where each step fills in its own columns; result.md is its readable version. Rerunning the same command
continues with the steps and questions that are not finished.

The steps:
- inventory and review: system/lci_agent, started through system/lci_stage.py;
- mapping: system/mapping_agent, called through the same attempt function its benchmark runner uses; it searches the
  full ecoinvent 3.7 cut-off database (19,128 activities) and submits four fields;
- factor look-up: calculation_agent.resolve_mapping finds the submitted record and its IPCC 2013 GWP 100a factor;
- calculation: calculation_agent (the model turns the inventory and the factors into one tool call; the calculator
  does the unit conversion, multiplication and summing).
"""
import subprocess
import sys

if not sys.flags.utf8_mode:  # some agent code opens files without an encoding; run in UTF-8 mode everywhere
    raise SystemExit(subprocess.run([sys.executable, "-X", "utf8", "-B", *sys.argv]).returncode)

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
import os
from pathlib import Path
import shutil
import socket
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LCI_AGENT = HERE / "lci_agent"
MAPPING_AGENT = HERE / "mapping_agent"
DATA_DIR = Path(os.environ.get("PCF_DATA_DIR") or REPO / "data") / "ecoinvent37"
sys.path[:0] = [str(HERE), str(MAPPING_AGENT / "runner"), str(MAPPING_AGENT)]
import rows as rowlib  # noqa: E402
import report  # noqa: E402
import reconcile  # noqa: E402
import checks as checklib  # noqa: E402
import units as unitlib  # noqa: E402
import checkpoints as cp  # noqa: E402
import attempt as mapping_attempt  # noqa: E402
from timeouts import timeout_result  # noqa: E402
from calculation_agent import run_from_results  # noqa: E402
from calculation_agent.calculator import MASS_IN_KG, _activity, _number, _unit, calculate_pcf  # noqa: E402
from calculation_agent.resolve_mapping import _submitted_record, resolve_mapping  # noqa: E402

# One model name -> how each agent spells it: the LCI agent's endpoint table, the mapping agent's gateway alias and the
# model name on the OpenAI-compatible endpoint (used by the reconciliation, the checks and the calculation agent).
# All steps go through the same endpoint, LLM_BASE_URL.
BASE_URL = os.environ.get("LLM_BASE_URL", "https://aihubmix.com/v1")
MODELS = {
    "deepseek-v4-flash": {"lci": "deepseek/deepseek-v4-flash", "mapping": "gateway:deepseek-v4-flash", "calc": "deepseek-v4-flash",
                          "extra": {"thinking": {"type": "disabled"}, "reasoning_effort": "none"}},
    "qwen3.8-flash": {"lci": "qwen/qwen3.8-flash", "mapping": "gateway:qwen3.8-flash", "calc": "qwen3.8-flash",
                      "extra": {"enable_thinking": False, "reasoning_effort": "none"}},
    "glm-5.3-flash": {"lci": "z-ai/glm-5.3-flash", "mapping": "gateway:glm-5.3-flash", "calc": "glm-5.3-flash",
                      "extra": {"reasoning_effort": "none", "thinking": {"type": "disabled"}}},
    "gemini-3.1-flash-lite": {"lci": "google/gemini-3.1-flash-lite", "mapping": "gateway:gemini-3.1-flash-lite",
                              "calc": "gemini-3.1-flash-lite", "extra": {"reasoning_effort": "none"}},
}
STAGES = ("lci", "requests", "mapping", "calculation")
FOUR = ("activity_name", "reference_product", "geography", "unit")
QUESTION_SECONDS = mapping_attempt.QUESTION_TIMEOUT_SECONDS  # the same time limit per question as the mapping benchmark
CALCULATION_BATCH = 40  # rows per calculation call, so that one tool call stays well below the output limit
# Recheck threshold after the factors are retrieved: a mass-based record above per_kg kg CO2e per kg whose question is
# more than share of the provisional total is verified once more
FACTOR_CHECK = {"per_kg": 50.0, "share": 0.03}
# Records above EXTREME_PER_KG kg CO2e per kg (e.g. semiconductors, precious metals) matched to a part row of at least
# EXTREME_MIN_KG are neutrally verified to confirm the database record matches the item's scope and specification.
EXTREME_PER_KG, EXTREME_MIN_KG = 500.0, 0.05


def load_keys():
    """Read keys from the repository's .env file; variables already in the environment win."""
    path = REPO / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.strip().partition("=")
            if sep and name and not name.startswith("#") and value.strip():
                os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


def save(out, case):
    cp.save(out / "case.json", case)
    (out / "result.md").write_text(report.render(case), encoding="utf-8")


def stage(case, name, status, note=None, **more):
    case["stages"][name] = {"status": status, "note": note, **more}


# ---- Steps 1 and 2: inventory and review ------------------------------------------------------------------------

def run_lci(args, out, case):
    folder = out / "lci"
    answer = folder / "answer"
    started = time.monotonic()
    if args.from_lci:
        source = Path(args.from_lci)
        source = source if source.is_dir() else source.parent
        if not (source / "final_document.json").is_file():
            raise SystemExit(f"no final_document.json in {source}")
        answer.mkdir(parents=True, exist_ok=True)
        for name in ("final_document.json", "public_input.json", "manifest.json"):
            if (source / name).is_file():
                shutil.copyfile(source / name, answer / name)
        note = f"reused an existing LCI result: {source}"
    else:
        spec = {"workspace": str(LCI_AGENT), "model": MODELS[args.model]["lci"], "variant": args.variant, "case": args.case,
                "request": args.request, "mass_kg": args.mass, "boundary": args.boundary, "type": args.type, "name": out.name}
        for attempt in (1, 2):  # a failed attempt's folder is kept for inspection
            if answer.exists() and not (answer / "final_document.json").is_file():
                answer.rename(folder / f"failed_{len(list(folder.glob('failed_*'))) + 1}")
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / f"log_{attempt}.txt").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-X", "utf8", "-B", str(HERE / "lci_stage.py"),
                                json.dumps({**spec, "out": str(answer)})],
                               cwd=LCI_AGENT, stdout=log, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            if (answer / "final_document.json").is_file():
                break
        else:
            stage(case, "lci", "failed", f"no LCI result after two attempts; logs in {folder}")
            return False
        note = "LCI agent (structure, processes and flows) with the review agent, configuration " + args.variant
    manifest = cp.read(answer / "manifest.json", {})
    review = next((e for e in manifest.get("events") or [] if e.get("event") == "review_agent"), None)
    stage(case, "lci", "done", note, answer=str(answer / "final_document.json"), review=review, usage=manifest.get("usage"),
          seconds=round(time.monotonic() - started, 1))
    return True


# ---- Inventory rows -> mapping questions -------------------------------------------------------------------------

def run_requests(args, out, case):
    answer = out / "lci/answer"
    document = cp.read(answer / "final_document.json")
    given = cp.read(answer / "public_input.json")
    kind = args.type or rowlib.product_type(document, given)
    nodes = document["bom"]["nodes"]
    root = next((n for n in nodes if not n.get("parent_id")), nodes[0])
    if not case["request"].get("text"):
        case["request"]["text"] = ((given or {}).get("public_task") or {}).get("prompt")
    case["request"].update(product=root.get("name"), product_type=kind)
    case["rows"] = rowlib.rows_from_document(document, kind)

    def call(text):
        return reconcile.ask(BASE_URL, os.environ.get("LLM_API_KEY"), MODELS[args.model]["calc"], text,
                             extra=MODELS[args.model].get("extra") or {"reasoning_effort": "none"})[0]
    # Inventory reconciliation (one model call): materials in the product are counted once; the production and use
    # locations become database geography codes.
    production = use = args.geography
    note = ""
    if args.dry_run or args.no_reconcile:
        case["reconciliation"] = {"status": "skipped", "production_geography": production, "use_geography": use}
        note = "; no inventory reconciliation (duplicate materials decided by name, default geography everywhere)"
    else:
        card = (cp.read(answer / "stages/product_card.json", {}) or {}).get("card")
        index = DATA_DIR / "mapping_index.sqlite"
        record = reconcile.reconcile(case["rows"], kind, card, reconcile.library_geographies(index), args.geography,
                                     base_url=BASE_URL, api_key=os.environ.get("LLM_API_KEY"),
                                     model=MODELS[args.model]["calc"], material_categories=rowlib.MATERIAL_FLOWS,
                                     extra=MODELS[args.model].get("extra") or {"reasoning_effort": "none"})
        (out / "requests").mkdir(exist_ok=True)
        cp.save(out / "requests/reconcile.json", record)
        case["reconciliation"] = {k: v for k, v in record.items() if k != "decisions"}
        production, use = record["production_geography"], record["use_geography"]
        if args.production_geography:
            production = args.production_geography
        if args.use_geography:
            use = args.use_geography
        case["reconciliation"].update(production_geography=production, use_geography=use)
        if record["status"] == "done":
            note = (f"; reconciliation decided {record['decided']} raw-material input flows"
                    + (f" ({record['fell_back']} more decided by name)" if record["fell_back"] else "")
                    + f", production geography {production}, use geography {use}")
        else:
            note = f"; inventory reconciliation failed ({record.get('error')}); duplicate materials decided by name, default geography everywhere"
    # Three checks (checks.py): request conditions, row classification, quantity plausibility. All run before the
    # questions are written and only change the inventory rows in the case file.
    (out / "requests").mkdir(exist_ok=True)
    if args.dry_run or args.no_checks:
        case["checks"] = {"status": "skipped"}
    else:
        conditions = checklib.extract_conditions(case["request"].get("text"), call)
        excluded = checklib.apply_excluded_stages(case["rows"], conditions)
        guards = checklib.structural_guards(case["rows"]) if kind == "assembled" else {"status": "skipped", "rows": []}
        sorting = checklib.classify(case["rows"], conditions, root.get("name"), call)
        quantities = (checklib.check_quantities(case["rows"], root.get("name"), call) if kind == "assembled"
                      else {"status": "skipped", "flagged_before": [], "flagged_after": [], "changed": []})
        end_of_life = (checklib.check_end_of_life(case["rows"], root.get("name"), call)
                       if kind == "assembled" and "end_of_life" not in conditions["excluded_stages"] else {"status": "skipped"})
        case["checks"] = {"status": "done", "conditions": conditions, "excluded_stage_rows": excluded, "guards": guards, "sorting": sorting,
                          "quantities": quantities, "end_of_life": end_of_life}
        cp.save(out / "requests/checks.json", case["checks"])
        note += (f"; checks: {excluded} rows in excluded stages, row classification changed {sum(sorting['kinds'].values())} rows "
                 f"and split {len(sorting['splits'])} whole items; the quantity check found {len(quantities['flagged_before'])} "
                 f"processes out of the usual range, {len(quantities['flagged_after'])} left after re-estimation")
    questions = rowlib.build_questions(case["rows"], root.get("name"), args.geography, production, use)
    (out / "mapping").mkdir(exist_ok=True)
    if (out / "mapping/questions.jsonl").is_file():  # new questions: the previous round's questions and answers move to
        # previous_N; answers to unchanged questions are reused later
        set_aside_answers(out / "mapping", with_questions=True)
    (out / "mapping/questions.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions), encoding="utf-8")
    counted = sum(r["counted"] for r in case["rows"])
    stage(case, "requests", "done", f"{'process-type' if kind == 'process' else 'assembled'} product; {counted} of "
          f"{len(case['rows'])} rows counted, merged into {len(questions)} mapping questions" + note, questions=len(questions))
    return True


# ---- Step 3: mapping -------------------------------------------------------------------------------------------

def set_aside_answers(folder, with_questions=False):
    """Questions changed or a redo was asked for: move the previous answers and look-up results to previous_N
    instead of overwriting them."""
    names = ("predictions.jsonl", "mapping_rows.json", "run_plan.json") + (("questions.jsonl",) if with_questions else ())
    old = [p for p in folder.iterdir() if (p.is_dir() and p.name != "bench" and not p.name.startswith("previous_"))
           or p.name in names]
    if any(p.is_dir() for p in old) or with_questions:
        keep = folder / f"previous_{len(list(folder.glob('previous_*'))) + 1}"
        keep.mkdir()
        for item in old:
            item.rename(keep / item.name)


def reuse_previous_answers(folder, asked):
    """Reuse earlier answers for questions whose text is identical (same model, same database: an answer does not
    depend on the other questions). Returns how many were reused."""
    earlier = {}
    for previous in sorted(folder.glob("previous_*")):
        listing = previous / "questions.jsonl"
        if not listing.is_file():
            continue
        for line in listing.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            question = json.loads(line)
            final = cp.read(previous / question["question_id"] / "final.json")
            if final and final.get("settled") and final.get("output") is not None:
                earlier[question["prompt"]] = (previous.name + "/" + question["question_id"], final)
    reused = 0
    for question in asked:
        target = folder / question["question_id"]
        if (target / "final.json").is_file() or question["prompt"] not in earlier:
            continue
        source, final = earlier[question["prompt"]]
        target.mkdir(parents=True, exist_ok=True)
        cp.save(target / "final.json", {**final, "question_id": question["question_id"], "reused_from": source})
        reused += 1
    return reused


class Answerer:
    """Hand one question to the mapping agent, which finds one record in the database."""

    def __init__(self, alias, folder):
        self.alias = alias
        from scripts.mapping_runner import Benchmark
        self.bench = Benchmark(folder)  # reads folder/questions.jsonl; every question uses the full database

    async def attempt(self, question, attempt_dir, seconds):
        # the same function the mapping benchmark runner uses to call the mapping agent
        return await asyncio.wait_for(
            mapping_attempt.run_attempt(self.bench, self.alias, question, attempt_dir, timeout_seconds=seconds),
            timeout=seconds)


def question_cost(attempt_dir, qid):
    budget = (cp.read(attempt_dir / qid / "run_manifest.json", {}) or {}).get("budget") or {}
    return budget.get("settled_usd")


async def answer_question(answerer, question, folder):
    """Each question is answered once (as in the mapping benchmark). A question that hit a channel failure is not
    finished and is asked again when the same command is rerun. Returns (result, whether the channel is down)."""
    qid = question["question_id"]
    qdir = folder / qid
    final = cp.read(qdir / "final.json")
    if final is not None and final.get("settled"):
        if final.get("reused_from"):
            print(f"  mapping {qid}: reused from the previous round ({final['reused_from']})", flush=True)
        return final, False
    number = len(list(qdir.glob("attempt_*"))) + 1
    attempt_dir = qdir / f"attempt_{number:02d}"
    attempt_dir.mkdir(parents=True)
    started = time.monotonic()
    try:
        result = await answerer.attempt(question, attempt_dir, QUESTION_SECONDS)
    except asyncio.TimeoutError:
        result = timeout_result(QUESTION_SECONDS)
    except Exception as exc:  # noqa: BLE001 - one failed question must not lose the others
        result = {"output": None, "error": {"type": type(exc).__name__, "message": str(exc)[:500],
                                            "transport_error": isinstance(exc, (ConnectionError, TimeoutError))}}
    result = cp.discard_failed_transport_content(result)
    result["elapsed_seconds"] = time.monotonic() - started
    cp.save(attempt_dir / "result.json", result)
    fatal = cp.fatal_channel(result) is not None or cp.billing_refusal(result)
    settled = result.get("output") is not None or not (fatal or cp.channel_failure(result))
    final = {"question_id": qid, "output": result.get("output"), "attempts": number, "settled": settled,
             "error": result.get("error"), "seconds": round(result["elapsed_seconds"], 1),
             "cost_usd": question_cost(attempt_dir, qid)}
    cp.save(qdir / "final.json", final)
    return final, fatal


async def answer_all(answerer, asked, folder, parallel):
    gate, stop = asyncio.Semaphore(max(1, parallel)), asyncio.Event()

    async def one(question):
        async with gate:
            if stop.is_set():
                return None
            final, fatal = await answer_question(answerer, question, folder)
            if not final.get("reused_from"):
                print(f"  mapping {question['question_id']}: {'answered' if final.get('output') is not None else 'no answer'}, "
                      f"{final.get('seconds')} s", flush=True)
            if fatal:
                stop.set()
            return final
    finals = await asyncio.gather(*(one(q) for q in asked))
    return finals, stop.is_set()


def make_answerer(alias, folder):  # a separate function so offline tests can swap in a stand-in
    return Answerer(alias, folder)


def recheck_mapping(args, path, case, prompts, alias):
    """At most two recheck rounds: a record changed in the first round (for example to fix the unit) that is very carbon
    intensive is asked about again in a second round. Returns the answers of both rounds."""
    finals = recheck_round(args, path, case, prompts, alias, 1)
    if any((r.get("rechecked") or {}).get("result") == "changed record" for r in case["rows"]):
        finals += recheck_round(args, path, case, prompts, alias, 2)
    return finals


def extreme_check(args, path, case, prompts, alias):
    """Neutrally verify part rows of >= EXTREME_MIN_KG matched to very carbon-intensive records (> EXTREME_PER_KG
    kg CO2e/kg). The mapping agent checks whether the record matches the item's material/component specification
    and decides freely whether to keep or change it. Never silently overwrites records in code."""
    def per_kg(row):
        if row.get("factor") is None or unitlib.canonical((row.get("record") or {}).get("unit")) != "kg":
            return None
        return row["factor"] / float(row["reference_amount"])

    def kg(row):
        mass = unitlib.convert(row["amount"], row["unit"], "kg")
        return float(mass[0]) if mass else 0.0

    def copy(row, source_fields):
        for name in ("record_key", "record", "factor", "factor_text", "reference_amount"):
            row[name] = source_fields[name]

    parts = [r for r in case["rows"] if r["counted"] and r["row_type"] == "part"]
    for row in parts:
        row.pop("extreme", None)
    asked, first = [], {}
    for row in parts:
        value = per_kg(row)
        if value is None or value <= EXTREME_PER_KG or kg(row) < EXTREME_MIN_KG:
            continue
        before = {"activity_name": row["record"]["activity_name"], "factor": row["factor"]}
        q = row.get("question_id")
        if q in prompts and q not in first:
            first[q] = (row, before)
            hint = (f"复核：上一次选的记录是“{before['activity_name']}”（约 {value:.0f} kg CO2e/kg），"
                    f"该清单项质量为 {kg(row):.3g} kg。请客观核对该记录是否与清单项的实际材料、元器件规格及边界一致："
                    "若原记录最准确（例如确实是集成电路、电路板、贵金属或对应高碳元器件），请维持原记录；"
                    "若存在粒度或物质不匹配，请改选更贴切的记录。")
            asked.append({"question_id": q + "X", "prompt": prompts[q] + "\n" + hint})
    if not asked:
        return []
    folder = path / "recheck_extreme"
    folder.mkdir(exist_ok=True)
    (folder / "questions.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in asked), encoding="utf-8")
    finals, _ = asyncio.run(answer_all(make_answerer(alias, folder), asked, folder, args.parallel))
    finals = [f for f in finals if f]
    entries = [{"question_id": f["question_id"], "item_id": f["question_id"], "output": f["output"]} for f in finals]
    handoff = resolve_mapping(entries, DATA_DIR) if entries else {"items": []}
    facts = {str(item["item_id"]): item for item in handoff["items"]}
    for row in parts:
        q = row.get("question_id")
        if q not in first or (per_kg(row) or 0) <= EXTREME_PER_KG:
            continue
        fact, before = facts.get(q + "X"), first[q][1]
        if fact is None:
            row["extreme"] = {"before": before, "result": "the recheck found no record with a factor; original record kept"}
            continue
        copy(row, {"record_key": fact["record_key"], "record": {k: fact["library_row"][k] for k in FOUR}, "factor": float(fact["factor"]),
                   "factor_text": str(fact["factor"]), "reference_amount": str(fact["reference_amount"])})
        row["extreme"] = {"before": before, "after": {"activity_name": row["record"]["activity_name"], "factor": row["factor"]},
                          "result": "kept original record" if row["factor"] == before["factor"] else "changed record"}
    return finals


def recheck_round(args, path, case, prompts, alias, number):
    """Recheck after the factors are retrieved: the mapping agent (unchanged) is asked once more, with a hint, when
    - no record with a factor was chosen;
    - the chosen record's unit is a different kind of quantity from the inventory amount and cannot be converted;
    - a mass-based record is very carbon intensive and its question is a sizeable share of the provisional total;
    - (end of life) a secondary waste was given the same treatment record as a first-level route.
    Whether to change the record is up to the mapping agent; both answers are recorded under the row's "rechecked".
    Returns the answers to the recheck questions."""
    counted = [r for r in case["rows"] if r["counted"] and r.get("question_id") in prompts]
    estimate, reasons = {}, {}
    done_before = {r["question_id"]: r["rechecked"] for r in counted if r.get("rechecked")}
    for row in counted:
        q = row["question_id"]
        if (row.get("mapping_note") or "").startswith("not asked this time"):
            continue
        if number > 1 and (row.get("rechecked") or {}).get("result") != "changed record":
            if row.get("factor") is not None and unitlib.convert(row["amount"], row["unit"], row["record"]["unit"]) is not None:
                estimate[q] = estimate.get(q, 0.0) + (float(unitlib.convert(row["amount"], row["unit"], row["record"]["unit"])[0])
                                                      / float(row["reference_amount"]) * row["factor"])
            continue  # the second round only looks at questions whose record changed in the first
        if row.get("factor") is None:
            reasons.setdefault(q, "unresolved")
            continue
        changed = unitlib.convert(row["amount"], row["unit"], row["record"]["unit"])
        if changed is None:
            reasons.setdefault(q, "unit")
            continue
        estimate[q] = estimate.get(q, 0.0) + float(changed[0]) / float(row["reference_amount"]) * row["factor"]
    total = sum(abs(v) for v in estimate.values()) or 1.0
    for row in counted:
        q = row["question_id"]
        if (q in estimate and q not in reasons and unitlib.canonical(row["record"]["unit"]) == "kg"
                and row["factor"] / float(row["reference_amount"]) > FACTOR_CHECK["per_kg"]
                and abs(estimate[q]) / total > FACTOR_CHECK["share"]
                and (number == 1 or (row.get("rechecked") or {}).get("result") == "changed record")):
            reasons[q] = "outlier"
    # End of life: a secondary waste of a treatment (wastewater, slag) given the same treatment record as a first-level
    # route would treat the whole item a second time
    primary = {r.get("record_key"): r for r in counted if r.get("stage") == "end_of_life" and r.get("eol_route") and r.get("record_key")}
    same_as = {}
    for row in counted:
        q = row["question_id"]
        if (number == 1 and q not in reasons and row.get("stage") == "end_of_life" and row.get("direction") == "output"
                and not row.get("eol_route") and row.get("record_key") in primary and primary[row["record_key"]]["question_id"] != q):
            reasons[q] = "duplicate"
            same_as[q] = primary[row["record_key"]]["name"]
    if number > 1:
        reasons = {q: why for q, why in reasons.items() if why == "outlier"}
    if not reasons:
        return []
    first = {}
    for row in counted:
        first.setdefault(row["question_id"], row)
    asked = []
    for q, why in reasons.items():
        row = first[q]
        chosen = (row.get("record") or {}).get("activity_name")
        # The hints are appended to the mapping question and stay in Chinese.
        if why == "unresolved":
            hint = ("复核：上一次" + (f"提交的记录“{chosen}”" if chosen else "没有提交记录，或提交的记录")
                    + "在库里对不上（" + (row.get("mapping_note_zh") or "未作答") + "）。请重新检索，四个字段严格照抄检索结果里的同一行。")
        elif why == "unit":
            hint = (f"复核：上一次选的记录“{chosen}”的参考单位是 {row['record']['unit']}，与清单数量的单位 {row['unit']} 不是同一种量，"
                    f"无法换算。请改选参考单位能与 {row['unit']} 换算的记录。")
        elif why == "duplicate":
            hint = (f"复核：上一次选的记录是“{chosen}”。这条记录代表整件废弃物的处理，已经配给了清单里的“{same_as[q]}”；"
                    "这一项是处理过程中产生的二次废弃物（如废水、炉渣、残渣），再用同一条记录等于把整件又处理了一遍。"
                    "请按这一项废弃物本身是什么（名称和单位）改选对应的废弃物处理记录。")
        else:
            hint = (f"复核：上一次选的记录是“{chosen}”。这一项对总碳足迹占比较高，请对照清单项的实际材料构成、元器件规格与边界再核对一次："
                    "若原记录最准确，请维持原记录；若存在物质、工艺或粒度不匹配，请改选更贴切的记录。")
        asked.append({"question_id": q + "R", "prompt": prompts[q] + "\n" + hint})
        if why == "outlier":  # asked twice; with the first answer that makes three, and the one with the middle intensity
            # is used, which damps flip-flopping between runs
            asked.append({"question_id": q + "S", "prompt": prompts[q] + "\n" + hint})
    folder = path / ("recheck" if number == 1 else f"recheck_{number}")
    folder.mkdir(exist_ok=True)
    (folder / "questions.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in asked), encoding="utf-8")
    finals, _ = asyncio.run(answer_all(make_answerer(alias, folder), asked, folder, args.parallel))
    finals = [f for f in finals if f]
    entries = [{"question_id": f["question_id"], "item_id": f["question_id"], "output": f["output"]} for f in finals]
    handoff = resolve_mapping(entries, DATA_DIR) if entries else {"items": []}
    (folder / "mapping_rows.json").write_text(json.dumps(handoff, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    facts = {str(item["item_id"]): item for item in handoff["items"]}
    labels = {"unresolved": "the first answer had no record with a factor", "unit": "the first record's unit cannot be converted",
              "outlier": "high-share carbon-intensive record verified",
              "duplicate": "same treatment record as a first-level end-of-life route"}
    chosen_fact, keep_original, candidates = {}, set(), {}
    for q, why in reasons.items():
        chosen_fact[q] = facts.get(q + "R")
        if why != "outlier":
            continue
        row = first[q]
        options = [(row["factor"] / float(row["reference_amount"]), None)]
        options += [(float(f["factor"]) / float(f["reference_amount"]), f)
                    for f in (facts.get(q + "R"), facts.get(q + "S"))
                    if f is not None and unitlib.canonical((f.get("library_row") or {}).get("unit")) == "kg"]
        candidates[q] = sorted(round(v, 4) for v, _ in options)
        if len(options) == 3:
            middle = sorted(options, key=lambda o: o[0])[1][1]
            chosen_fact[q] = middle
            if middle is None:
                keep_original.add(q)
    for row in counted:
        q = row["question_id"]
        if q not in reasons:
            continue
        fact = chosen_fact[q]
        note = {"why": labels[reasons[q]], "candidates_per_unit": candidates.get(q), "before": {"activity_name": (row.get("record") or {}).get("activity_name"),
                                                     "unit": (row.get("record") or {}).get("unit"), "factor": row.get("factor")}}
        if q in keep_original:
            note["result"] = "kept original record"
        elif fact is None:
            note["result"] = "the recheck found no record with a factor; first result kept"
        elif reasons[q] == "unit" and unitlib.convert(row["amount"], row["unit"], fact["library_row"]["unit"]) is None:
            note["result"] = "the recheck record's unit still cannot be converted; first result kept"
        else:
            same = fact["record_key"] == row.get("record_key")
            row["record_key"] = fact["record_key"]
            row["record"] = {k: fact["library_row"][k] for k in FOUR}
            row["factor"] = float(fact["factor"])
            row["factor_text"], row["reference_amount"] = str(fact["factor"]), str(fact["reference_amount"])
            row.pop("mapping_note", None)
            row.pop("mapping_note_zh", None)
            note["after"] = {"activity_name": row["record"]["activity_name"], "unit": row["record"]["unit"], "factor": row["factor"]}
            note["result"] = "kept original record" if same else "changed record"
        if q in done_before:
            note["earlier"] = {k: done_before[q].get(k) for k in ("why", "before", "result")}
        row["rechecked"] = note
    return finals


def run_mapping(args, out, case):
    path = out / "mapping"
    started = time.monotonic()
    questions = [json.loads(s) for s in (path / "questions.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    asked = questions[:args.max_questions] if args.max_questions else questions
    alias = MODELS[args.model]["mapping"]
    cp.save(path / "run_plan.json", {"model": args.model, "mapping_alias": alias, "library": "original",
                                     "question_timeout_seconds": QUESTION_SECONDS, "parallel": args.parallel,
                                     "ids": [q["question_id"] for q in asked]})
    reused = reuse_previous_answers(path, asked)
    finals, channel_down = asyncio.run(answer_all(make_answerer(alias, path), asked, path, args.parallel))
    finals = {f["question_id"]: f for f in finals if f}
    # Answers are written as predictions.jsonl in the mapping benchmark's format, then the record and factor are looked up
    # by the four fields.
    with (path / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for q in asked:
            if q["question_id"] in finals:
                stream.write(json.dumps({"question_id": q["question_id"], "item_id": q["question_id"],
                                         "output": finals[q["question_id"]]["output"]}, ensure_ascii=False) + "\n")
    entries = [json.loads(s) for s in (path / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    handoff = resolve_mapping(entries, DATA_DIR) if entries else {"items": [], "unresolved": []}
    (path / "mapping_rows.json").write_text(json.dumps(handoff, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    facts = {str(item["item_id"]): item for item in handoff["items"]}
    unresolved = {str(item["item_id"]): item for item in handoff["unresolved"]}
    reasons = {"incomplete_submission": "the submitted record lacks some of the four fields",
               "not_found": "the four submitted fields match no database row",
               "ambiguous_overview_row": "the four submitted fields match more than one database row",
               "index_row_not_found": "the row is missing from the database index",
               "ambiguous_index_row": "the row matches more than one index entry", "missing_factor_or_basis": "the record has no factor"}
    # Chinese versions of the same notes: a note can be quoted in a recheck question, which stays in Chinese.
    reasons_zh = {"incomplete_submission": "交的记录四个字段不全", "not_found": "交的四个字段在库里找不到这一行",
                  "ambiguous_overview_row": "交的四个字段在库里对应不止一行", "index_row_not_found": "库的索引里找不到这一行",
                  "ambiguous_index_row": "库的索引里对应不止一行", "missing_factor_or_basis": "这条记录没有因子"}
    for row in case["rows"]:
        q = row.get("question_id")
        for name in ("record_key", "record", "factor", "factor_text", "reference_amount", "mapping_note", "mapping_note_zh", "rechecked"):
            row.pop(name, None)
        if not q:
            continue
        fact, final = facts.get(q), finals.get(q)
        if final is None:
            skipped = q not in {x["question_id"] for x in asked}
            row["mapping_note"] = "not asked this time" + (" (--max-questions)" if skipped else " (stopped after a channel failure)")
            row["mapping_note_zh"] = "这道题这次没有问" + ("（--max-questions）" if skipped else "（通道故障后停止）")
            continue
        chosen = _submitted_record(final.get("output"))
        if chosen:
            row["record"] = {k: chosen.get(k) for k in FOUR}
        if fact is None:
            code = (unresolved.get(q) or {}).get("reason")
            reason, reason_zh = reasons.get(code, code) or "no answer", reasons_zh.get(code, code) or "没有交卷"
            error = final.get("error")
            if final.get("output") is None:
                kind = error.get("type") if isinstance(error, dict) else None
                reason = "no answer" + (f" ({kind})" if kind else "")
                reason_zh = "没有交卷" + (f"（{kind}）" if kind else "")
            row["mapping_note"], row["mapping_note_zh"] = reason, reason_zh
        else:
            row["record_key"] = fact["record_key"]
            row["record"] = {k: fact["library_row"][k] for k in FOUR}
            row["factor"] = float(fact["factor"])
            row["factor_text"], row["reference_amount"] = str(fact["factor"]), str(fact["reference_amount"])
    found = sum(1 for q in asked if q["question_id"] in facts)
    pending = [q["question_id"] for q in asked if not (finals.get(q["question_id"]) or {}).get("settled")]
    fresh = [f for f in finals.values() if not f.get("reused_from")]
    second = []
    if not (args.no_checks or channel_down):
        second = recheck_mapping(args, path, case, {q["question_id"]: q["prompt"] for q in asked}, alias)
        second += extreme_check(args, path, case, {q["question_id"]: q["prompt"] for q in asked}, alias)
        fresh += [f for f in second if not f.get("reused_from")]
    costs = [f.get("cost_usd") for f in fresh if f.get("cost_usd") is not None]
    times = [f["seconds"] for f in fresh if f.get("seconds") is not None]
    note = f"mapping agent; asked {len(asked)} of {len(questions)} questions, {found} found a record with a factor"
    if reused:
        note += f"; {reused} questions were identical to the previous round and reused its answers, {len(fresh)} answered anew"
    if pending:
        note += f"; {len(pending)} not finished because of channel problems"
    if second:
        changed_rows = {r["question_id"] for r in case["rows"] if (r.get("rechecked") or {}).get("result") == "changed record"}
        note += (f"; {len(second)} recheck questions after the factors were retrieved (no record, unit not convertible or very "
                 f"carbon intensive), {len(changed_rows)} questions changed their record")
    stage(case, "mapping", "interrupted" if pending else ("partial" if len(asked) < len(questions) else "done"), note,
          cost_usd=round(sum(costs), 4) if costs else None, questions_with_cost=len(costs),
          mean_question_seconds=round(sum(times) / len(times), 1) if times else None,
          max_question_seconds=max(times) if times else None, seconds=round(time.monotonic() - started, 1))
    return not channel_down  # billing or authentication failures stop here; rerun the same command after fixing them


# ---- Step 4: calculation ---------------------------------------------------------------------------------------

def row_emission(item):
    """Calculate one row with the calculation agent's calculator; when that is not possible, give the reason (the same
    conditions under which the calculator skips a row)."""
    amount, unit = _activity(item)
    factor, reference, target = _number(item.get("factor")), _number(item.get("reference_amount")), _unit(item.get("reference_unit"))
    if amount is None or not unit:
        return None, None, "no amount or unit"
    if factor is None or not reference or not target:
        return None, None, "no factor or reference amount"
    if unit != target:
        if unit not in MASS_IN_KG or target not in MASS_IN_KG:
            return None, None, unitlib.why_not(unit, target)
        amount = amount * MASS_IN_KG[unit] / MASS_IN_KG[target]
    return calculate_pcf([item]), amount / reference, None


def same_number(a, b):
    try:
        return _number(a) == _number(b)
    except Exception:  # noqa: BLE001
        return False


def run_calculation(args, out, case):
    folder = out / "calculation"
    folder.mkdir(exist_ok=True)
    started = time.monotonic()
    case["rows"] = [r for r in case["rows"] if r["row_type"] != "rule"]  # rows added by rules are regenerated
    counted = [r for r in case["rows"] if r["counted"]]
    for row in case["rows"]:
        for name in ("emission_kg_co2e", "amount_in_reference_unit", "copied_exactly", "calculation_note", "unit_conversion",
                     "handed_amount", "handed_unit", "calculated_by"):
            row.pop(name, None)
    ready = []
    for row in counted:
        if row.get("direct_gwp") is None and rowlib.direct_gwp(row) is not None:
            row["direct_gwp"] = rowlib.direct_gwp(row)
        if row.get("direct_gwp") is not None:  # direct greenhouse-gas emissions: converted with the characterisation factor
            # in code, without mapping or the calculation agent
            in_kg = unitlib.convert(row["amount"], row["unit"], "kg")
            row["record"] = {"activity_name": "direct emission, IPCC 2013 GWP100 characterisation factor", "reference_product": None,
                             "geography": None, "unit": "kg"}
            row["factor"] = row["direct_gwp"]
            row.update(emission_kg_co2e=float(in_kg[0]) * row["direct_gwp"], amount_in_reference_unit=float(in_kg[0]),
                       unit_conversion=in_kg[1])
            continue
        if row.get("factor_text") is None:
            row["calculation_note"] = "no usable record: " + (row.get("mapping_note") or "no answer")
            continue
        # The calculator only converts between g, kg and t. The conversion table (units.py) first turns the inventory
        # amount into the record's reference unit; amounts that cannot be converted (a different kind of quantity) are
        # passed as they are, the calculator skips the row and the reason goes into the case file.
        # Amounts are rounded to 12 significant digits to drop float tails like 0.037500000000000006, which the model
        # tends to tidy up when copying, which would then count as a copying error.
        changed = unitlib.convert(row["amount"], row["unit"], row["record"]["unit"])
        if changed is None:
            row["handed_amount"], row["handed_unit"] = f"{float(row['amount']):.12g}", row["unit"]
        else:
            row["handed_amount"], row["handed_unit"] = f"{float(changed[0]):.12g}", row["record"]["unit"]
            row["unit_conversion"] = changed[1]
        ready.append(row)
    by_id = {r["row_id"]: r for r in ready}
    reported, expected, errors, miscopied = Decimal(0), Decimal(0), [], []
    settings = {} if args.offline_calc else {"model": MODELS[args.model]["calc"], "base_url": BASE_URL,
                                             "api_key": os.environ.get("LLM_API_KEY"), "temperature": 0,
                                             "extra": MODELS[args.model].get("extra") or {"reasoning_effort": "none"}}
    def batch_inputs(batch):
        return ({"items": [{"item_id": r["row_id"], "name": r["name"], "amount": r["handed_amount"], "unit": r["handed_unit"]}
                           for r in batch]},
                {"items": [{"item_id": r["row_id"], "factor": r["factor_text"], "reference_amount": r["reference_amount"],
                            "reference_unit": r["record"]["unit"]} for r in batch]})

    def call_batch(numbered):
        # The calculation agent's request has no timeout of its own, so a hung endpoint would wait forever: a process-wide
        # socket timeout is set below, and a failed batch is tried once more.
        number, batch = numbered
        lci, chosen = batch_inputs(batch)
        for attempt in range(2):
            try:
                return run_from_results(lci, chosen, trace_path=folder / f"trace_{number:02d}.json", offline=args.offline_calc, **settings)
            except Exception as exc:  # noqa: BLE001
                if attempt == 1:
                    return exc
                time.sleep(3)

    socket.setdefaulttimeout(150)
    batches = [(start // CALCULATION_BATCH + 1, ready[start:start + CALCULATION_BATCH]) for start in range(0, len(ready), CALCULATION_BATCH)]
    with ThreadPoolExecutor(max_workers=max(1, min(6, args.parallel))) as pool:  # batches are sent concurrently
        outcomes = dict(zip((n for n, _ in batches), pool.map(call_batch, batches)))
    for start in range(0, len(ready), CALCULATION_BATCH):
        batch = ready[start:start + CALCULATION_BATCH]
        number = start // CALCULATION_BATCH + 1
        trace = folder / f"trace_{number:02d}.json"
        lci = {"items": [{"item_id": r["row_id"], "name": r["name"], "amount": r["handed_amount"], "unit": r["handed_unit"]}
                         for r in batch]}
        chosen = {"items": [{"item_id": r["row_id"], "factor": r["factor_text"], "reference_amount": r["reference_amount"],
                             "reference_unit": r["record"]["unit"]} for r in batch]}
        handed = {r["row_id"]: {**c, **p} for r, p, c in zip(batch, lci["items"], chosen["items"])}
        for item in handed.values():  # direct pairing in code, to check the arguments the model passes to the calculator
            value, _, _ = row_emission(item)
            expected += value or 0
        exc = outcomes[number]
        if isinstance(exc, Exception):  # a failed batch is recorded and the others go on; its rows get the fallback below
            errors.append(f"batch {number}: {str(exc)[:200]}")
            for row in batch:
                row["calculation_note"] = "the calculation call for this batch failed: " + str(exc)[:200]
            continue
        reported += exc
        submitted = (cp.read(trace, {}).get("arguments") or {}).get("items") or []
        seen = set()
        for item in submitted:
            ident = str(item.get("item_id"))
            row = by_id.get(ident)
            if row is None or ident in seen or ident not in handed:
                continue
            seen.add(ident)
            value, in_reference, why = row_emission(item)
            source = handed[ident]
            exact = (same_number(item.get("amount"), source["amount"]) and _unit(item.get("unit")) == _unit(source["unit"])
                     and same_number(item.get("factor"), source["factor"])
                     and same_number(item.get("reference_amount"), source["reference_amount"])
                     and _unit(item.get("reference_unit")) == _unit(source["reference_unit"]))
            row["copied_exactly"] = exact
            if not exact:
                miscopied.append(ident)
            if value is None:
                row["calculation_note"] = why
            else:
                row.update(emission_kg_co2e=float(value), amount_in_reference_unit=float(in_reference))
        for row in batch:
            if row["row_id"] not in seen:
                row["calculation_note"] = "the model did not pass this row to the calculator"
    # Fallback: rows the model did not pass on, copied wrongly, or whose batch failed use direct pairing unless --no-calc-fallback is set.
    fallback = []
    if not args.offline_calc and not args.no_calc_fallback:
        for row in ready:
            if row.get("emission_kg_co2e") is not None and row.get("copied_exactly") is not False:
                continue
            value, in_reference, _ = row_emission({"amount": row["handed_amount"], "unit": row["handed_unit"], "factor": row["factor_text"],
                                                   "reference_amount": row["reference_amount"], "reference_unit": row["record"]["unit"]})
            if value is None:
                continue
            row.update(emission_kg_co2e=float(value), amount_in_reference_unit=float(in_reference),
                       calculated_by="fallback in code (" + (row.pop("calculation_note", None) or "the model's arguments differ from the upstream values") + ")")
            fallback.append(row["row_id"])
    # The request counts maintenance as a share of materials and manufacturing: code adds one row for it; the inventory's
    # own maintenance rows were already marked as not counted by the checks.
    share = (((case.get("checks") or {}).get("conditions")) or {}).get("maintenance_share")
    if share:
        base = sum(r["emission_kg_co2e"] for r in counted if r.get("stage") in ("materials", "manufacturing")
                   and r.get("emission_kg_co2e") is not None)
        rule = {"row_id": "rule_maintenance", "row_type": "rule", "name": f"maintenance: {share:.0%} of materials and manufacturing emissions, as requested",
                "belongs_to": None, "stage": "use", "category": "use", "direction": "input", "amount": share, "unit": "fraction", "counted": True,
                "not_counted_reason": None, "question_id": None, "emission_kg_co2e": base * share,
                "record": {"activity_name": "share given in the request, no database record", "reference_product": None, "geography": None, "unit": ""}}
        case["rows"].append(rule)
        counted.append(rule)
    done = sum(1 for r in counted if r.get("emission_kg_co2e") is not None)
    copied_ok = sum(1 for r in ready if r.get("copied_exactly") is True)
    by_stage = {}
    for r in counted:
        if r.get("emission_kg_co2e") is not None:
            by_stage[r.get("stage") or "unspecified"] = by_stage.get(r.get("stage") or "unspecified", 0.0) + r["emission_kg_co2e"]
    # The total is summed from the rows, so table and total always agree; the calculator's batch sums and the direct
    # pairing sum are kept for cross-checking.
    case["result"] = {"total_kg_co2e": sum(r["emission_kg_co2e"] for r in counted if r.get("emission_kg_co2e") is not None),
                      "by_stage_kg_co2e": by_stage, "rows_calculated": done, "rows_not_calculated": len(counted) - done,
                      "rows_listed": len(case["rows"]), "sum_reported_by_calculator": float(reported),
                      "sum_by_direct_pairing": float(expected), "rows_copied_exactly": copied_ok,
                      "rows_not_copied_exactly": miscopied, "rows_fallback": fallback}
    how = ("direct pairing in code (no model call)" if args.offline_calc
           else "the model turns inventory and factors into a tool call; the calculator converts, multiplies and sums")
    stage(case, "calculation", "partial" if errors else "done", how + ("; " + "; ".join(errors) if errors else ""),
          seconds=round(time.monotonic() - started, 1))
    return True


RUNNERS = {"lci": run_lci, "requests": run_requests, "mapping": run_mapping, "calculation": run_calculation}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="folder for this product")
    parser.add_argument("--model", choices=list(MODELS), help="the model used by all four steps")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--request", help="the request in one sentence")
    source.add_argument("--case", help="a question id of the LCI benchmark, e.g. A-APP01")
    parser.add_argument("--from-lci", help="an existing LCI result (folder or final_document.json); skips steps 1 and 2. "
                        "--request may be given as well, as the request text")
    parser.add_argument("--mass", type=float, help="mass of the product or functional unit in kg (with --request)")
    parser.add_argument("--boundary", choices=("cradle-to-grave", "cradle-to-gate"), default="cradle-to-grave")
    parser.add_argument("--type", choices=("assembled", "process"), help="assembled or process-type; decided from the functional unit if omitted")
    parser.add_argument("--variant", default="system", help="LCI agent configuration (only 'system' is provided)")
    parser.add_argument("--geography", default="GLO", help="default mapping geography (materials, transport, and when reconciliation finds none)")
    parser.add_argument("--production-geography", help="geography code of production; read from the product card by the reconciliation if omitted")
    parser.add_argument("--use-geography", help="geography code of use; read from the product card by the reconciliation if omitted")
    parser.add_argument("--no-reconcile", action="store_true", help="skip the inventory reconciliation: duplicate materials by name, default geography")
    parser.add_argument("--no-checks", action="store_true", help="skip the request-condition check, row classification, quantity check and mapping recheck")
    parser.add_argument("--parallel", type=int, default=1, help="mapping questions answered at the same time")
    parser.add_argument("--max-questions", type=int, help="ask only the first N mapping questions (for trial runs)")
    parser.add_argument("--offline-calc", action="store_true", help="calculate by direct pairing in code, without a model call")
    parser.add_argument("--no-calc-fallback", action="store_true", help="disable deterministic fallback for rows omitted or miscopied by the calculation agent")
    parser.add_argument("--stages", nargs="+", choices=STAGES, help="run only these steps (default: continue with unfinished ones)")
    parser.add_argument("--redo", action="store_true", help="redo the selected steps even if done")
    parser.add_argument("--dry-run", action="store_true", help="stop after the mapping questions are written, without calling a model "
                        "(needs --from-lci or an existing LCI result)")
    args = parser.parse_args(argv)
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    case = cp.read(out / "case.json") or {"name": out.name, "request": {}, "settings": {}, "stages": {}, "rows": [], "result": {}}
    model = args.model or case["settings"].get("model")
    if not model:
        parser.error("choose a model with --model: " + ", ".join(MODELS))
    args.model = model
    if not (out / "lci/answer/final_document.json").is_file() and not (args.request or args.case or args.from_lci):
        parser.error("give one of --request, --case or --from-lci")
    if args.request:
        case["request"]["text"] = args.request
    case["settings"].update(model=model, model_ids=MODELS[model], geography=args.geography, lci_variant=args.variant,
                            question_timeout_seconds=QUESTION_SECONDS)
    load_keys()
    wanted = args.stages or STAGES
    if args.dry_run:
        wanted = [s for s in wanted if s in ("lci", "requests")]
        if "lci" in wanted and not args.from_lci and not (out / "lci/answer/final_document.json").is_file():
            parser.error("--dry-run calls no model and needs --from-lci or an existing LCI result")
    changed = False  # once a step is redone, the steps after it rest on old results and are redone too
    for name in STAGES:
        if name not in wanted:
            if changed:
                case["stages"].pop(name, None)
            continue
        if not (changed or args.redo or args.stages) and (case["stages"].get(name) or {}).get("status") == "done":
            print(f"{report.STAGE_NAMES[name]}: already done, skipped", flush=True)
            continue
        earlier = STAGES[:STAGES.index(name)]
        if any((case["stages"].get(s) or {}).get("status") in (None, "failed") for s in earlier):
            parser.error(f"the steps before '{report.STAGE_NAMES[name]}' are not finished")
        if name == "mapping" and (changed or args.redo) and (out / "mapping").is_dir():
            set_aside_answers(out / "mapping")
        print(f"{report.STAGE_NAMES[name]}: started", flush=True)
        ok = RUNNERS[name](args, out, case)
        changed = True
        save(out, case)
        print(f"{report.STAGE_NAMES[name]}: {report.STATUS.get(case['stages'][name]['status'])}. {case['stages'][name].get('note') or ''}", flush=True)
        if not ok:
            return 2
    save(out, case)
    if case.get("result", {}).get("total_kg_co2e") is not None and "calculation" in wanted:
        print(f"Total {case['result']['total_kg_co2e']:.6g} kg CO2e; see {out / 'result.md'}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
