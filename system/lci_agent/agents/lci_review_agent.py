"""The review agent of the LCI system.

It stands between the LCI agent (structure agent + process-and-flow agent) and the mapping agent. A review that only
re-reads the answer adds little, because the reviewer knows nothing the writers do not. This one brings what they lack: fixed lists and checks that code runs over the finished answer.
It writes a sheet of findings and hands each finding back to the agent that owns the row, once; code decides what is
accepted.

Four checks:
1. missing items   - parts against the list of part groups (lci_draft_refine, at the draft) and flows against the
                     list of commonly forgotten flows (scenario_checklist.STAGE_ITEMS). Both existed before as
                     separate "completeness" steps and now belong to this agent.
2. parts vs. flows - what the parts tree implies must show in the processes: a forming step for each material group
                     present, the making of each large first-layer module, energy in use for a powered product, an
                     end-of-life route for each material group, treatment of the packaging. New.
3. computable rows - every end row must name one thing an emission factor exists for: no catch-all, no material class
                     on its own, no "A or B". Such rows go back to the structure agent for a specific name; only the
                     name changes, so masses stay as they were. Flows without an amount are listed on the sheet. New.
4. mass            - the code rules (lci_invariants) run again on the reviewed answer, as on every other stage.

Checks 2 and 3 are pure functions of the answer; nothing here reads a reference answer.
"""
from __future__ import annotations

import re

from agents.scenario_checklist import _norm, _words

# Material groups, recognised from the names of the end rows.
GROUPS = {
    "metal": r"steel|iron|alumin|copper|brass|bronze|zinc|magnesium|titanium|nickel|\btin\b|\blead\b|stainless|\balloy\b|钢|铁|铝|铜|锌|镁|钛",
    "plastic": (r"plastic|polymer|\babs\b|\bpp\b|\bpe\b|\bpc\b|\bpvc\b|\bpet\b|\bps\b|\bpa\d*\b|\bpom\b|\bpmma\b|\bpbt\b|\bhdpe\b|\bldpe\b|"
                r"polypropylene|polyethylene|polycarbonate|polystyrene|polyamide|nylon|polyurethane|\bpu\b|resin|塑料|聚"),
    "board": r"printed (circuit|wiring) board|\bpcba?\b|\bpwb\b|circuit board|电路板|印制板",
    "battery": r"batter|\bcells?\b|电池|电芯",
}
POWERED = (r"motor|compressor|batter|circuit board|\bpcba?\b|display|\blcd\b|\boled\b|heater|heating element|\blamp\b|\bleds?\b|"
           r"power supply|transformer|\bfan\b|\bpump\b|\bchips?\b|processor|engine|电机|压缩机|电池|电路板|显示|加热|电源|发动机")
PACKAGING = r"packag|carton|cardboard|corrugated|pallet|包装|纸箱"
# How each group shows up in a process of the stage, as alternative word sets (all words of one set in one process).
FORMING = {
    # whole words of the step, not fragments: "roll" would be found in "controller", "press" in "compressor"
    "metal": [["stamping"], ["casting"], ["diecast"], ["machining"], ["forging"], ["extrusion"], ["rolling"], ["drawing"],
              ["welding"], ["sheetmetal"], ["bending"], ["sintering"], ["milling"], ["turning"]],
    "plastic": [["injection"], ["moulding"], ["molding"], ["extrusion"], ["thermoform"], ["blowmould"], ["blowmold"]],
    "board": [["solder"], ["smt"], ["surfacemount"], ["reflow"], ["boardassembl"], ["pcba"]],
    "battery": [["batter"]],
}
END_OF_LIFE = {
    "metal": [["metal"], ["steel"], ["alumin"], ["copper"], ["scrap"], ["shredd"]],
    "plastic": [["plastic"], ["polymer"], ["incinerat"], ["energyrecover"]],
    "board": [["board"], ["pcb"], ["smelt"], ["electronic"], ["weee"]],
    "battery": [["batter"], ["lithium"]],
}
USE_ENERGY = [["electric"], ["power"], ["charg"], ["fuel"], ["diesel"], ["petrol"], ["gasoline"], ["naturalgas"]]
PACKAGING_WASTE = [["packag"], ["cardboard"], ["carton"], ["paper"], ["pallet"]]
MODULE_WORDS_OUT = {"assembly", "module", "unit", "system", "main", "part", "parts", "component", "components", "group", "sub",
                    "inner", "outer", "upper", "lower", "front", "rear", "with", "other"}
MAX_MODULES, MODULE_SHARE = 8, 0.05

# A name no emission factor can be found for.
CATCH_ALL = r"\b(misc|miscellaneous|others?|various|remaining|rest of|assorted|sundry)\b|其他|其它|杂项|其余"
CLASS_ONLY = (r"^(all |the |mixed |other )?(plastics?|polymers?|metals?|ferrous metals?|non-?ferrous metals?|electronics?|"
              r"electronic|electrical|mechanical|rubber|glass|ceramics?|composites?|chemicals?|materials?)"
              r"( (parts?|components?|items?|materials?|pieces?|hardware|elements?))?$|^(塑料|金属|电子|橡胶|玻璃|材料)(类)?(件|零件|部件|元件|材料)?$")
ALTERNATIVE = r"\bor\b|或"  # a slash is not read as "or": PC/ABS and AC/DC are one thing each

RENAME = (
    "You are the structure agent and a reviewer has returned rows of your parts list. The list is for a product carbon "
    "footprint, so every end row must name ONE thing an emission factor exists for: one material with its grade or "
    "form (e.g. 'ABS injection-moulded cover', 'cold-rolled steel sheet bracket', 'EPDM rubber seal') or one purchased "
    "component with its type (e.g. 'aluminium electrolytic capacitor'). rows gives each returned row with the module "
    "it sits in, its mass and what is wrong with its name. Give each row a specific name for what a real product of "
    "this kind uses at that place: choose one where the row said 'A or B', name the main material where it named only "
    "a class, name the actual part where it was a catch-all. Do not change masses, do not add or remove rows. "
    'Write every name in English. Reply {"names":[{"id":"...","name":"specific name"}]}. Return JSON only.')


def _name(node):
    return str(getattr(node, "name", "") or "")


def end_rows(document):
    """Rows of the parts tree that nothing is listed under, without the product itself."""
    nodes = list(document.bom.nodes)
    parents = {getattr(n, "parent_id", None) for n in nodes}
    return [n for n in nodes if getattr(n, "node_id", None) not in parents and getattr(n, "parent_id", None)]


def groups_present(document):
    names = [_name(n).casefold() for n in end_rows(document)]
    return [g for g, pattern in GROUPS.items() if any(re.search(pattern, n) for n in names)]


def stage_units(document):
    """(stage, text) for each process: its name with the names of its flows."""
    if not getattr(document, "lci", None):
        return []
    flows = {}
    for r in getattr(document.lci, "relations", None) or []:
        kind = getattr(r.relation_type, "value", r.relation_type)
        if kind in {"input_to", "output_of"}:
            flows.setdefault(r.object_id, []).append(r.subject_id)
    names = {e.exchange_id: e.name for e in document.lci.exchanges}
    return [(str(p.stage), _norm(p.name + " " + " ".join(names.get(f, "") for f in flows.get(p.node_id, []))))
            for p in document.lci.foreground_processes]


def _item(stage, label, value, alternatives):
    return {"id": f"{stage}: {label}", "label": label, "value": value, "stage": stage,
            "words": list(alternatives[0]), "any": [list(a) for a in alternatives]}


def _mass(node):
    value = getattr(node, "quantity_value", None)
    span = getattr(node, "quantity_range", None)
    if span is not None and getattr(span, "lower", None) is not None and getattr(span, "upper", None) is not None:
        value = (span.lower + span.upper) / 2
    return value if isinstance(value, (int, float)) and value > 0 else None


def large_modules(document):
    """First-layer modules that are themselves split and carry a visible share of the product."""
    nodes = list(document.bom.nodes)
    root = next((n.node_id for n in nodes if not getattr(n, "parent_id", None)), None)
    parents = {getattr(n, "parent_id", None) for n in nodes}
    first = [n for n in nodes if getattr(n, "parent_id", None) == root and n.node_id in parents]
    total = sum(_mass(n) or 0 for n in nodes if getattr(n, "parent_id", None) == root)
    picked = [n for n in first if total and (_mass(n) or 0) / total >= MODULE_SHARE]
    return sorted(picked, key=lambda n: -(_mass(n) or 0))[:MAX_MODULES]


def consistency_items(document, stages):
    """What the parts tree implies for the processes of the stages inside the boundary."""
    stages, present, items = set(stages), groups_present(document), []
    if "manufacturing" in stages:
        for g in present:
            items.append(_item("manufacturing", f"forming or assembly step for the {g} parts",
                               f"the product contains {g} parts; list the step that forms or assembles them, with its energy", FORMING[g]))
        for n in large_modules(document):
            words = [w for w in _words(_name(n)) if w not in MODULE_WORDS_OUT]
            if words:
                items.append(_item("manufacturing", f"making of the module '{_name(n)}'",
                                   "unit operations of this first-layer module, with their energy and auxiliaries", [[w] for w in words]))
    names = [_name(n).casefold() for n in end_rows(document)]
    if "use" in stages and any(re.search(POWERED, n) for n in names):
        items.append(_item("use", "energy consumed in use",
                           "the product has powered parts; list the electricity or fuel it consumes over its service life", USE_ENERGY))
    if "end_of_life" in stages:
        for g in present:
            items.append(_item("end_of_life", f"end-of-life route of the {g} parts",
                               f"how the {g} parts are treated at the end of life (recycling, incineration, landfill, smelter)", END_OF_LIFE[g]))
        everything = names + [text for _, text in stage_units(document)]
        if any(re.search(PACKAGING, t) for t in everything):
            items.append(_item("end_of_life", "treatment of the packaging", "the packaging is listed; list how it is treated after use",
                               PACKAGING_WASTE))
    return items


def uncovered(items, document):
    """Items that no process of their stage covers."""
    units = stage_units(document)
    return [i for i in items if not any(stage == i["stage"] and all(w in text for w in words)
                                        for words in i["any"] for stage, text in units)]


def vague_reason(name):
    """Why a name cannot be matched to an emission factor, or None."""
    text = re.sub(r"\s+", " ", re.sub(r"[\(（\[].*?[\)）\]]", " ", str(name).casefold())).strip()
    if not text:
        return "no name"
    if re.search(CATCH_ALL, text):
        return "catch-all row: name the actual part and its material"
    if re.search(CLASS_ONLY, text):
        return "names only a material class: name the material and its form"
    if re.search(ALTERNATIVE, text):
        return "names alternatives: choose the one a real product of this kind uses"
    return None


def vague_rows(document):
    """End rows whose name is not one specific thing, with the module each sits in."""
    by_id = {n.node_id: n for n in document.bom.nodes}
    out = []
    for n in end_rows(document):
        why = vague_reason(_name(n))
        if why:
            parent = by_id.get(getattr(n, "parent_id", None))
            out.append({"id": n.node_id, "name": _name(n), "in": _name(parent) if parent is not None else None,
                        "kg": _mass(n), "problem": why})
    return out


def accepted_names(vague, reply):
    """{row id: new name} for the names code accepts: a returned row, a different name, and specific this time."""
    asked = {v["id"]: v["name"] for v in vague}
    out, refused = {}, []
    for row in (reply or {}).get("names") or []:
        if not isinstance(row, dict):
            continue
        rid, name = str(row.get("id")), str(row.get("name") or "").strip()[:200]
        if rid not in asked or not name or name.casefold() == asked[rid].casefold() or vague_reason(name):
            refused.append({"id": rid, "name": name})
        else:
            out[rid] = name
    return out, refused


def _is_amount(value):
    """True for a number, also one written as text: the answer's decimals come out of model_dump as "0.8"."""
    if isinstance(value, bool) or value is None:
        return False
    try:
        return float(value) == float(value)  # NaN is no amount
    except (TypeError, ValueError):
        return False


def unquantified_flows(document):
    """Flows without an amount: listed on the sheet, since a row without an amount cannot be multiplied by a factor."""
    out = []
    for e in (document.lci.exchanges if getattr(document, "lci", None) else []):
        q = getattr(e, "quantity", None)
        dumped = q.model_dump(mode="json") if hasattr(q, "model_dump") else (q if isinstance(q, dict) else {})
        if not any(_is_amount(dumped.get(k)) for k in ("value", "minimum", "maximum", "lower", "upper")) \
                and not isinstance(dumped.get("range"), dict):
            out.append({"id": e.exchange_id, "name": e.name})
    return out


def rename_prompts(system):
    """Prompt builder for the gateway: the instruction and the returned rows, nothing else."""
    import json

    def build(operation, actor, body):
        return system, RENAME + "\n" + json.dumps({"task": body.get("task"), "rows": body.get("rows")}, ensure_ascii=False, default=str)
    return build


# ---------------------------------------------------------------------------------------------------------------------
# Amount checks. The checks above ask whether a row is THERE; these ask whether its AMOUNT can be true, from relations
# every inventory has to satisfy. Typical errors they catch: transport rows written in kg x km instead of t x km (a
# thousand times too much), material inputs equal to the finished part while some of it leaves as scrap, and a top-up
# call listing processes that are already there. They work on the rows of the process-and-flow agent
# (LifecycleResult.processes and .exchanges, plain dicts), the masses of the parts and the product card. Code computes
# each finding with its figures, the process-and-flow agent restates the amounts once, and code accepts a new amount
# only when the finding is gone with it. Nothing here reads a reference answer.
#
# 1. transport   - tkm = tonnes x km: the distance a row implies for the mass it moves must be possible (the legs of
#                  the product card for distribution, the planet for supply, the region for collection at end of life).
# 2. balance     - a step cannot turn m kg of input into a part of m kg plus scrap; a product made by a process route
#                  cannot weigh more than everything that goes into it.
# 3. use         - energy in use = what the product card says the product consumes x its service life.
# 4. end of life - no waste row is heavier than the product with its packaging; the routes together take the product.
# 5. twice       - a process listed twice in a stage is one process: code merges them, no call.
LIMIT_KM = {"upstream_transport": 25000.0, "distribution_transport": 25000.0, "end_of_life": 5000.0}
CARD_FACTOR = 3.0        # distribution may differ from mass x the card's legs by this factor either way
SAME_AS_PART = 0.01      # an input within 1% of the part's mass is the part's mass copied
SCRAP_SHARE = 0.05       # scrap below 5% of the parts is inside the rounding of the estimates (assembly rejects)
USE_BAND = (0.75, 1.34)  # energy in use against the card
ROUTES_SHARE = 0.5       # the end-of-life rows together carry at least half the product
MAX_ROWS = 60
WATER = r"water|effluent|steam|\bair\b|水"
MATERIAL_IN = {"auxiliary_material", "packaging"}
WASTE_OUT = {"waste", "manufacturing_loss"}

REVISE = (
    "You are the process-and-flow agent and a reviewer has returned rows of your inventory whose amounts cannot be "
    "true. findings lists each problem with the figures code computed; rows gives the returned rows: id, process, "
    "name, the amount now and its unit. Restate the amount of every row that is wrong so that the problem is gone, "
    "for the whole functional unit and in the SAME unit as now. A transport row in tkm is the mass moved in TONNES "
    "times the distance in km (kg x km / 1000). A material input of a forming step is the finished part plus the scrap "
    "that leaves the step. Leave out a row that is right as it stands. Do not add rows and do not change names. "
    'Reply {"amounts":[{"id":"...","amount":number}]}. Return JSON only.')


def _float(value):
    return float(value) if _is_amount(value) else None


def amount_of(quantity):
    """The amount of a flow (the middle of a range), or None."""
    if not isinstance(quantity, dict):
        return None
    value = _float(quantity.get("value"))
    if value is None:
        span = quantity.get("range") if isinstance(quantity.get("range"), dict) else quantity
        low, high = (_float(span.get(k)) for k in (("lower", "upper") if "lower" in span else ("minimum", "maximum")))
        value = (low + high) / 2 if low is not None and high is not None else None
    return value if value is not None and value > 0 else None


def _in(row, standard):
    """The row's amount in the standard unit (kg, tkm, kWh), or None when it is in another unit or has no amount."""
    from agents.lci_invariants import standard_unit
    quantity = row.get("quantity") if isinstance(row.get("quantity"), dict) else {}
    unit, value = standard_unit(quantity.get("unit") or row.get("unit")), amount_of(quantity)
    if unit is None or value is None:
        return None
    if standard == "kWh" and unit[0] == "MJ":
        return value * unit[1] / 3.6
    return value * unit[1] if unit[0] == standard else None


def _leaves(value, path=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _leaves(v, f"{path} {k}".strip().casefold())
    elif isinstance(value, list):
        for v in value:
            yield from _leaves(v, path)
    elif value is not None and not isinstance(value, bool):
        yield path, value


NUMBER = r"(\d[\d ,]*(?:\.\d+)?)"


def _number(text):
    try:
        return float(re.sub(r"[ ,]", "", text))
    except (TypeError, ValueError):
        return None


def _before(unit, text):
    """The number written before a unit in a text, or None."""
    match = re.search(NUMBER + r"\s*" + unit, text)
    return _number(match[1]) if match else None


def card_distance_km(card):
    """Sum of the distribution legs the product card states, or None."""
    total = 0.0
    for key, value in _leaves((card or {}).get("distribution")):
        if isinstance(value, (int, float)):
            total += float(value) if re.search(r"distance|\bkm\b|_km", key) else 0.0
        else:
            total += sum(_number(m) or 0.0 for m in re.findall(NUMBER + r"\s*km\b", str(value).casefold()))
    return total or None


def card_use_kwh(card):
    """(kWh over the service life, how it was computed) from the product card, or None when the card does not say."""
    years = distance = per_year = per_km = None
    for key, value in _leaves((card or {}).get("use")):
        text = str(value).casefold()
        both = key + " " + text
        number = float(value) if isinstance(value, (int, float)) else None
        if "kwh" in both:
            found = number if number is not None else _before("kwh", text)
            if not found:
                continue
            if re.search(r"100 ?km", both):
                per_km = found / 100
            elif re.search(r"(/|per|_) ?km", both):
                per_km = found
            elif re.search(r"year|annual|yr|/ ?a\b", both):
                per_year = found
            continue
        life = re.search(r"life|service", key)
        if number is not None:
            if "year" in key:
                years = number
            elif re.search(r"\bkm\b|_km", key) and life:
                distance = number
        elif life:
            years = _before(r"(?:years?|yrs?)\b", text) or years
            distance = _before(r"km\b", text) or distance
    if per_km and distance:
        return per_km * distance, f"{per_km:g} kWh per km x {distance:g} km"
    if per_year and years:
        return per_year * years, f"{per_year:g} kWh per year x {years:g} years"
    return None


def merge_repeated(processes, exchanges):
    """(processes, exchanges, merged): a process named twice in a stage is kept once.

    The first keeps its rows; of the later one only flows it does not have yet (by name and unit) move over."""
    first, moved, merged = {}, {}, []
    for p in processes:
        key = (p["stage"], _norm(p["name"]))
        if key in first:
            moved[p["process_id"]] = first[key]
            merged.append({"dropped": p["process_id"], "kept": first[key], "name": p["name"]})
        else:
            first[key] = p["process_id"]
    if not moved:
        return processes, exchanges, merged
    have = {(e["process_id"], _norm(e["name"]), str(e.get("unit")).casefold()) for e in exchanges if e["process_id"] not in moved}
    out = []
    for e in exchanges:
        target = moved.get(e["process_id"])
        if target is None:
            out.append(e)
            continue
        key = (target, _norm(e["name"]), str(e.get("unit")).casefold())
        if key not in have:
            have.add(key)
            out.append({**e, "process_id": target})
    return [p for p in processes if p["process_id"] not in moved], out, merged


def amount_findings(processes, exchanges, masses, product_kg=None, card=None):
    """Findings on amounts: [{"check", "fix", "rows": [exchange ids], "problem"}]. masses is {part id: kg}.

    fix is "amounts" when restating the rows can settle it and "rows" when rows are missing: those are not sent back
    for new amounts (routes_item hands the end-of-life one to the top-up call; the other stays on the sheet)."""
    stage = {p["process_id"]: p["stage"] for p in processes}
    name = {p["process_id"]: p["name"] for p in processes}
    route = (card or {}).get("product_kind") == "process_route"
    out = []
    # 1. transport
    legs = card_distance_km(card)
    for e in exchanges:
        tkm, where = _in(e, "tkm"), stage.get(e["process_id"])
        kg = masses.get(e.get("node_id")) or product_kg
        if tkm is None or not kg:
            continue
        limit = CARD_FACTOR * legs if where == "distribution_transport" and legs else LIMIT_KM.get(where, 25000.0)
        km = tkm / (kg / 1000)
        if km > limit:
            out.append({"check": "transport", "fix": "amounts", "rows": [e["exchange_id"]], "problem": (
                f"'{name.get(e['process_id'])}': {tkm:g} tkm for {kg:g} kg moved means a distance of {km:,.0f} km, more than "
                f"the {limit:,.0f} km possible for this leg; tkm = tonnes x km, so {kg:g} kg over 1000 km is {kg / 1000:g} tkm")})
    if legs and product_kg:
        rows = [e for e in exchanges if stage.get(e["process_id"]) == "distribution_transport" and _in(e, "tkm") is not None]
        total, expected = sum(_in(e, "tkm") for e in rows), product_kg / 1000 * legs
        if rows and total < expected / CARD_FACTOR:
            out.append({"check": "transport", "fix": "amounts", "rows": [e["exchange_id"] for e in rows], "problem": (
                f"distribution rows add up to {total:g} tkm; the product card's legs ({legs:g} km) for {product_kg:g} kg "
                f"give about {expected:g} tkm")})
    # 2. balance
    by_process = {}
    for e in exchanges:
        by_process.setdefault(e["process_id"], []).append(e)
    for pid, rows in by_process.items():
        if stage.get(pid) != "manufacturing":
            continue
        scrap_rows = [e for e in rows if e.get("category") in WASTE_OUT and _in(e, "kg") is not None
                      and not re.search(WATER, e["name"].casefold())]
        scrap = sum(_in(e, "kg") for e in scrap_rows)
        # The step as a whole: the inputs tied to parts against those parts. One scrap row serves all inputs of a step.
        tied = [e for e in rows if e.get("category") in MATERIAL_IN and masses.get(e.get("node_id")) and _in(e, "kg") is not None]
        parts = sum(masses[n] for n in {e["node_id"] for e in tied})
        inputs = sum(_in(e, "kg") for e in tied)
        if tied and scrap > SCRAP_SHARE * parts and parts * (1 - SAME_AS_PART) <= inputs < parts + 0.9 * scrap:
            out.append({"check": "balance", "fix": "amounts", "rows": [e["exchange_id"] for e in [*tied, *scrap_rows]], "problem": (
                f"'{name.get(pid)}': the material inputs are {inputs:g} kg, the mass of the finished parts ({parts:g} kg), "
                f"while {scrap:g} kg leaves the step as scrap; inputs = parts + scrap = {parts + scrap:g} kg, or the scrap is smaller")})
    if route and product_kg:
        rows = [e for e in exchanges if stage.get(e["process_id"]) == "manufacturing" and e.get("category") in MATERIAL_IN
                and _in(e, "kg") is not None]
        total = sum(_in(e, "kg") for e in rows)
        if total < 0.95 * product_kg:
            out.append({"check": "balance", "fix": "rows", "rows": [e["exchange_id"] for e in rows], "problem": (
                f"the material inputs of all production steps add up to {total:g} kg for {product_kg:g} kg of product; "
                "a product cannot weigh more than what goes into it: the main raw materials are missing or too small")})
    # 3. use
    expected = card_use_kwh(card)
    rows = [e for e in exchanges if stage.get(e["process_id"]) == "use" and _in(e, "kWh") is not None]
    if expected and rows:
        total = sum(_in(e, "kWh") for e in rows)
        if not USE_BAND[0] <= total / expected[0] <= USE_BAND[1]:
            out.append({"check": "use", "fix": "amounts", "rows": [e["exchange_id"] for e in rows], "problem": (
                f"energy in use adds up to {total:g} kWh; the product card says {expected[1]} = {expected[0]:g} kWh")})
    # 4. end of life
    if product_kg:
        rows = [e for e in exchanges if stage.get(e["process_id"]) == "end_of_life" and e.get("category") in WASTE_OUT
                and _in(e, "kg") is not None]
        packaging = sum(_in(e, "kg") or 0 for e in exchanges if e.get("category") == "packaging")
        most = 1.2 * product_kg + packaging
        for e in rows:
            if _in(e, "kg") > most:
                out.append({"check": "end_of_life", "fix": "amounts", "rows": [e["exchange_id"]], "problem": (
                    f"'{e['name']}' is {_in(e, 'kg'):g} kg at the end of life of a product of {product_kg:g} kg"
                    + (f" with {packaging:g} kg of packaging" if packaging else ""))})
        total = sum(_in(e, "kg") for e in rows)
        if rows and not route and total < ROUTES_SHARE * product_kg:
            out.append({"check": "end_of_life", "fix": "rows", "rows": [e["exchange_id"] for e in rows], "problem": (
                f"the end-of-life rows add up to {total:g} kg for a product of {product_kg:g} kg: every material of the "
                "product goes to a route (recycling, incineration, landfill)")})
    return out


ROUTES = [["recycl"], ["landfill"], ["incinerat"], ["smelt"], ["shredd"], ["energyrecover"], ["reuse"]]


def routes_item(findings):
    """The top-up item for end-of-life rows that carry less than half the product, or None."""
    for f in findings:
        if f["check"] == "end_of_life" and f["fix"] == "rows":
            return _item("end_of_life", "routes for all materials of the product",
                         f["problem"] + "; list the waste flow of each material group to its route, with amounts", ROUTES)
    return None


def returned_rows(findings, processes, exchanges):
    """What the process-and-flow agent reads of the returned rows, at most MAX_ROWS."""
    name = {p["process_id"]: p["name"] for p in processes}
    wanted = list(dict.fromkeys(i for f in findings if f["fix"] == "amounts" for i in f["rows"]))[:MAX_ROWS]
    by_id = {e["exchange_id"]: e for e in exchanges}
    return [{"id": i, "process": name.get(by_id[i]["process_id"]), "name": by_id[i]["name"],
             "amount": amount_of(by_id[i].get("quantity")), "unit": (by_id[i].get("quantity") or {}).get("unit") or by_id[i].get("unit")}
            for i in wanted if i in by_id]


def proposed_amounts(rows, reply):
    """{row id: new amount} for a returned row, a positive number, different from the amount now."""
    now = {r["id"]: r["amount"] for r in rows}
    out = {}
    for row in (reply or {}).get("amounts") or []:
        if isinstance(row, dict) and str(row.get("id")) in now:
            new, old = _float(row.get("amount")), now[str(row.get("id"))]
            if new is not None and new > 0 and old and abs(new / old - 1) > 1e-9:
                out[str(row["id"])] = new
    return out


def with_amounts(exchanges, amounts):
    """The rows with the new amounts; a range keeps its relative width around the new middle."""
    out = []
    for e in exchanges:
        new, old = amounts.get(e["exchange_id"]), amount_of(e.get("quantity"))
        if new is None or not old:
            out.append(e)
            continue
        ratio, quantity = new / old, dict(e["quantity"])
        if _float(quantity.get("value")) is not None:
            quantity["value"] = float(quantity["value"]) * ratio
        if isinstance(quantity.get("range"), dict):
            quantity["range"] = {**quantity["range"], **{k: float(quantity["range"][k]) * ratio for k in ("lower", "upper")
                                                         if _float(quantity["range"].get(k)) is not None}}
        out.append({**e, "quantity": quantity})
    return out


def accepted_amounts(proposed, processes, exchanges, masses, product_kg=None, card=None):
    """(amounts code accepts, findings left). An amount is accepted when no finding names its row any more."""
    left = amount_findings(processes, with_amounts(exchanges, proposed), masses, product_kg, card)
    still = {i for f in left if f["fix"] == "amounts" for i in f["rows"]}
    kept = {i: v for i, v in proposed.items() if i not in still}
    if kept != proposed:
        left = amount_findings(processes, with_amounts(exchanges, kept), masses, product_kg, card)
    return kept, left


def revise_prompts(system):
    """Prompt builder for the gateway: the instruction, the findings and the returned rows."""
    import json

    def build(operation, actor, body):
        return system, REVISE + "\n" + json.dumps({k: body.get(k) for k in ("task", "product_card", "findings", "rows")},
                                                  ensure_ascii=False, default=str)
    return build
