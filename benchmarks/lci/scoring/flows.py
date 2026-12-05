"""Process-and-flow item: a structured check of the answer's processes and the flows under them.

Both sides keep their structure: every flow stays under its process, and the judge matches processes with processes
and flows with flows. From its matches the code derives, per answer:
  recall_name    share of reference processes and flows that the answer names at all; one answer item can stand for
                 only one reference item
  recall_strict  the same, but a flow counts only when it sits under a process matched to the reference flow's own
                 process and, where the reference states a direction, has the same direction
  precision      share of the answer's processes and flows that match anything in the reference
  f1             harmonic mean of recall_strict and precision: this is the item score
plus attribution, direction and stage agreement rates. Three judge passes, averaged. Process-to-process links are not
checked: the references do not record them.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from .judge import CacheMiss, CaseJudge, permanent_error, retry_delay

PASSES = 3
MAX_TOKENS = 32000
SYSTEM = "You compare a life cycle inventory answer with a reference inventory. Return JSON only."
RULES = """Both inventories describe the life cycle of the same product. Each lists processes (RP.. in the reference, AP.. in the answer) and, indented under each process, the flows that belong to it (r.. and a..).

1. For every reference process, list the answer processes that describe the same activity: the same kind of operation on the same part, material or life cycle step. A broader answer process that clearly includes the reference activity counts. Do not match activities that merely share a stage or a part.
2. For every reference flow, list the answer flows that are the same flow: the same energy carrier, material, service or waste, used for the same purpose. Look at all answer flows, whichever process they sit under. Be strict: electricity is not heat, transport is not packaging, a waste is not the material it came from, and the fuel, transport or equipment used to obtain or handle a material is not that material.

Leave out reference items that have no match. Reply as
{"processes": {"RP1": ["AP3"], ...}, "flows": {"r4": ["a12", "a40"], ...}}"""

STAGES = (("eol", ("end", "eol", "dispos", "recycl", "waste treat")), ("use", ("use", "operation", "service life")),
          ("packaging", ("packag",)), ("transport", ("transport", "distribution", "logistic", "freight", "shipping")),
          ("manufacturing", ("manufactur", "production", "assembly", "processing", "fabricat")),
          ("materials", ("material", "raw", "extraction", "upstream")))


def stage_of(text):
    t = (text or "").lower()
    for key, words in STAGES:
        if any(w in t for w in words):
            return key
    return None


def reference_side(ref):
    procs, flows = [], []
    for p in ref.get("lifecycle") or []:
        procs.append({"name": p.get("name", ""), "stage": p.get("stage")})
        for f in p.get("flows") or []:
            flows.append({"name": f.get("name", ""), "proc": len(procs) - 1, "dir": f.get("direction")})
    return procs, flows


def loads_reply(content):
    """The JSON object in a reply: as sent, or else the outermost {...} in it."""
    if not isinstance(content, str):
        return json.loads(content)
    text = content.strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start:end + 1])


OUTPUT_CATEGORIES = frozenset({
    "waste", "emission", "emissions", "direct_emission", "air_emission", "water_emission", "soil_emission",
    "co_product", "co-product", "coproduct", "byproduct", "by_product", "by-product",
    "output", "loss", "manufacturing_loss", "waste_treatment", "scrap",
})


def _raw_direction(exchange):
    raw_dir = str(exchange.get("direction") or exchange.get("dir") or "").strip().casefold()
    if raw_dir in ("out", "output", "output_of"):
        return "out"
    if raw_dir in ("in", "input", "input_to"):
        return "in"
    cat = str(exchange.get("category") or "").strip().casefold()
    return "out" if cat in OUTPUT_CATEGORIES else "in"


def answer_side(folder: Path, doc: dict):
    """Processes and flows of an answer with each flow's own process and direction.

    Ownership comes from `lci.relations` (input_to / output_of). Without relations, a raw single-call reply stored
    next to the answer (raw_single_call_*.json) is used; without either, flows have no process.
    """
    lci = doc.get("lci") or {}
    if lci.get("relations"):
        ids = {p["node_id"]: i for i, p in enumerate(lci.get("foreground_processes", []))}
        procs = [{"name": p.get("name", ""), "stage": p.get("stage")} for p in lci.get("foreground_processes", [])]
        owner = {r["subject_id"]: (ids.get(r["object_id"]), "in" if r["relation_type"] == "input_to" else "out")
                 for r in lci["relations"] if r.get("relation_type") in ("input_to", "output_of")}
        flows = [{"name": e.get("name", ""), "proc": owner.get(e.get("exchange_id"), (None, None))[0],
                  "dir": owner.get(e.get("exchange_id"), (None, None))[1]} for e in lci.get("exchanges", [])]
        return procs, flows, "relations"
    for raw_file in sorted(folder.glob("raw_single_call_*.json"), reverse=True):
        try:
            raw = json.loads(raw_file.read_text(encoding="utf-8"))
            reply = loads_reply(raw["choices"][0]["message"]["content"])
            named = [p for p in reply.get("processes") or [] if isinstance(p, dict)]
            ids = {str(p.get("id")): i for i, p in enumerate(named)}
            procs = [{"name": str(p.get("name") or ""), "stage": p.get("stage")} for p in named]
            flows = [{"name": str(e.get("name") or ""), "proc": ids.get(str(e.get("process"))),
                      "dir": _raw_direction(e)}
                     for e in reply.get("exchanges") or [] if isinstance(e, dict)]
            if procs or flows:
                return procs, flows, "raw_reply"
        except Exception:  # noqa: BLE001 - try the next raw file
            continue
    procs = [{"name": p.get("name", ""), "stage": p.get("stage")} for p in lci.get("foreground_processes", [])]
    flows = [{"name": e.get("name", ""), "proc": None, "dir": None} for e in lci.get("exchanges", [])]
    return procs, flows, "no_ownership"


def listing(procs, flows, p_tag, f_tag):
    lines = []
    for i, p in enumerate(procs):
        lines.append(f"{p_tag}{i + 1} [{p.get('stage') or 'stage not given'}] {p['name']}")
        lines += [f"  {f_tag}{k + 1} {f['name']}" for k, f in enumerate(flows) if f["proc"] == i]
    loose = [f"  {f_tag}{k + 1} {f['name']}" for k, f in enumerate(flows) if f["proc"] is None]
    if loose:
        lines += [f"{p_tag}0 [flows given without a process]"] + loose
    return "\n".join(lines)


def ids_of(values, tag, n):
    out = set()
    for v in values if isinstance(values, list) else []:
        s = str(v).strip()
        if s.startswith(tag) and s[len(tag):].isdigit() and 1 <= int(s[len(tag):]) <= n:
            out.add(int(s[len(tag):]) - 1)
    return out


async def one_pass(judge: CaseJudge, text, sizes):
    n_rp, n_rf, n_ap, n_af = sizes
    for attempt in range(1, 4):
        try:
            resp = await judge.chat(SYSTEM, text, MAX_TOKENS)
            content = resp["choices"][0]["message"]["content"]
            raw, _ = json.JSONDecoder().raw_decode(content, content.index("{"))
            pm = {int(k[2:]) - 1: ids_of(v, "AP", n_ap) for k, v in (raw.get("processes") or {}).items()
                  if str(k).startswith("RP") and str(k)[2:].isdigit() and 1 <= int(str(k)[2:]) <= n_rp}
            fm = {int(k[1:]) - 1: ids_of(v, "a", n_af) for k, v in (raw.get("flows") or {}).items()
                  if str(k).startswith("r") and str(k)[1:].isdigit() and 1 <= int(str(k)[1:]) <= n_rf}
            return {k: v for k, v in pm.items() if v}, {k: v for k, v in fm.items() if v}
        except CacheMiss:
            raise
        except Exception as exc:  # noqa: BLE001 - retried, then reported as failed
            print(f"{judge.case_id}: flow judge attempt {attempt}: {type(exc).__name__}", flush=True)
            if permanent_error(exc):
                break
            if attempt < 3:
                await judge.pause(retry_delay(exc, 3 * attempt))
    return None


def matched(edges):
    """Largest one-to-one pairing: an answer item can stand for only one reference item."""
    taken = {}

    def place(r, seen):
        for a in edges.get(r, ()):
            if a in seen:
                continue
            seen.add(a)
            if a not in taken or place(taken[a], seen):
                taken[a] = r
                return True
        return False

    return sum(place(r, set()) for r in edges)


def measure(rp, rf, ap, af, pm, fm):
    n_ref, n_ans = len(rp) + len(rf), len(ap) + len(af)
    named = attributed = dir_known = dir_ok = 0
    strict_edges = {}
    for k, f in enumerate(rf):
        hits = fm.get(k, set())
        if not hits:
            continue
        named += 1
        owners = pm.get(f["proc"], set())
        placed = {a for a in hits if af[a]["proc"] is not None and af[a]["proc"] in owners}
        if not placed:
            continue
        attributed += 1
        if f["dir"] in ("in", "out"):
            dir_known += 1
            placed = {a for a in placed if af[a]["dir"] == f["dir"]}
            dir_ok += bool(placed)
        if placed:
            strict_edges[k] = placed
    p_one, f_one, strict = matched(pm), matched(fm), matched(strict_edges)
    stage_known = stage_ok = 0
    for i, matches in pm.items():
        want = stage_of(rp[i].get("stage"))
        got = {stage_of(ap[a].get("stage")) for a in matches} - {None}
        if want and got:
            stage_known += 1
            stage_ok += want in got
    matched_answer = len(set().union(*pm.values()) if pm else set()) + len(set().union(*strict_edges.values()) if strict_edges else set())
    recall_name = (p_one + f_one) / n_ref if n_ref else None
    recall_strict = (p_one + strict) / n_ref if n_ref else None
    precision = matched_answer / n_ans if n_ans else 0.0
    f1 = 2 * recall_strict * precision / (recall_strict + precision) if recall_strict and precision else 0.0
    return {"recall_name": recall_name, "recall_strict": recall_strict, "precision": precision, "f1": f1,
            "process_recall": p_one / len(rp) if rp else None,
            "flow_named": f_one / len(rf) if rf else None,
            "attribution": attributed / named if named else None,
            "direction": dir_ok / dir_known if dir_known else None,
            "stage": stage_ok / stage_known if stage_known else None}


async def score_flows(judge: CaseJudge, folder: Path, doc: dict, ref: dict):
    """Mean of the pass measures (rounded to 4 places) and the first pass's named pairs."""
    rp, rf = reference_side(ref)
    ap, af, source = answer_side(folder, doc)
    text = RULES + "\n\nREFERENCE\n" + listing(rp, rf, "RP", "r") + "\n\nANSWER\n" + listing(ap, af, "AP", "a")
    sizes = (len(rp), len(rf), len(ap), len(af))
    if not (rp or rf) or not (ap or af):
        passes = [({}, {})] * PASSES
    else:
        passes = await asyncio.gather(*(one_pass(judge, text, sizes) for _ in range(PASSES)))
    good = [p for p in passes if p is not None]
    if len(good) < PASSES:
        judge.failed = True
    rows = [measure(rp, rf, ap, af, pm, fm) for pm, fm in good]
    mean = {k: (round(sum(v) / len(v), 4) if (v := [r[k] for r in rows if r[k] is not None]) else None) for k in (rows[0] if rows else {})}
    pairs = [{"processes": {rp[i]["name"]: [ap[a]["name"] for a in sorted(m)] for i, m in pm.items()},
              "flows": {f"{rp[rf[k]['proc']]['name']} :: {rf[k]['name']}":
                        [f"{ap[af[a]['proc']]['name'] if af[a]['proc'] is not None else '(no process)'} :: {af[a]['name']}" for a in sorted(m)]
                        for k, m in fm.items()}} for pm, fm in good[:1]]
    return {"passes_ok": len(good), "ownership_source": source,
            "counts": {"reference_processes": len(rp), "reference_flows": len(rf), "answer_processes": len(ap),
                       "answer_flows": len(af), "answer_flows_without_process": sum(f["proc"] is None for f in af)},
            **mean}, pairs
