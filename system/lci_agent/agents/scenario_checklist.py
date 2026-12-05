"""Fixed scenario parameters from the public task as a checklist that code can verify.

Every benchmark question states fixed parameters in its public scenario (for example a maintenance schedule,
transport distances, factory electricity, charging energy), and answers easily ignore them.
Here each numeric parameter becomes one item; an item counts as covered when one part name, or one process name
together with its flow names, contains all of the item's key words. Only the public task text is read.
"""
from __future__ import annotations

import json
import re

GENERIC = {"kg", "km", "kgkm", "tkm", "per", "count", "number", "item", "items", "set", "sets", "phone", "vehicle",
           "product", "unit", "units", "kwh", "mj", "litre", "liter", "total", "annual", "initial", "replacement",
           "refill", "refills", "aggregate", "delivered", "year", "years", "the", "and", "of", "for", "schedule",
           "fixed", "parameter", "parameters", "share", "rate", "value", "default", "net", "mass", "shipped", "lifetime",
           "service", "direct", "useful", "policy"}
SYNONYMS = {"eol": "endoflife", "tyre": "tire", "tyres": "tire", "aluminium": "aluminum", "colour": "color"}


def _norm(text):
    text = str(text).casefold()
    for a, b in SYNONYMS.items():
        text = re.sub(rf"\b{a}\b", b, text)
    return re.sub(r"[^0-9a-z一-鿿]+", "", text)


def _words(key):
    out = []
    for raw in re.split(r"[_.\s/-]+|(?<=[a-z])(?=[A-Z])", key):
        w = raw.casefold()
        if not w or w in GENERIC or (len(w) < 3 and not any(ch.isdigit() for ch in w)):
            continue
        w = SYNONYMS.get(w, w)
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def scenario(public_task):
    """The scenario block of the public task prompt, or {}."""
    prompt = public_task.prompt if hasattr(public_task, "prompt") else (public_task or {}).get("prompt", "")
    start = prompt.find("{")
    if start < 0:
        return {}
    try:
        data = json.JSONDecoder().raw_decode(prompt, start)[0]
    except ValueError:
        return {}
    block = data.get("scenario_contract") if isinstance(data, dict) else None
    return block if isinstance(block, dict) else {}


def checklist(public_task):
    """One item per numeric fixed parameter, nested groups flattened."""
    fixed = scenario(public_task).get("fixed_parameters")
    items = []

    def walk(value, path):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, [*path, str(k)])
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            words = _words(path[-1])
            if words:
                items.append({"id": ".".join(path), "label": path[-1].replace("_", " "), "value": value, "words": words})

    if isinstance(fixed, dict):
        walk(fixed, [])
    return items


def units_of(document):
    """Text units an item can be found in: each part name, and each process name with its flows' names."""
    units = [_norm(n.name) for n in document.bom.nodes]
    if document.lci:
        flows = {}
        for r in document.lci.relations:
            if r.relation_type.value in {"input_to", "output_of"}:
                flows.setdefault(r.object_id, []).append(r.subject_id)
        names = {e.exchange_id: e.name for e in document.lci.exchanges}
        for p in document.lci.foreground_processes:
            units.append(_norm(p.name + " " + " ".join(names.get(f, "") for f in flows.get(p.node_id, []))))
    return units


def uncovered(items, document):
    """Items no part or process covers; an item with "any" is covered by any one of its word lists."""
    units = units_of(document)
    return [i for i in items if not any(all(w in u for w in words) for words in (i.get("any") or [i["words"]]) for u in units)]


def _stage(item, value, *alternatives):
    return {"id": item, "label": item, "value": value, "words": list(alternatives[0]), "any": [list(a) for a in alternatives]}


# Flows that inventories of manufactured products commonly leave out. After the life-cycle
# listing, code looks for each by its words; what is missing goes into one top-up call, where the model lists it with
# its own estimate or leaves it out when it does not apply to the product. Process heat, production
# scrap, wastewater, the smaller packaging items, the freight legs and the end-of-life routes are the rows most often
# absent; electricity and the main materials are rarely missed.
STAGE_ITEMS = [
    _stage("manufacturing: fuel for process heat", "natural gas, steam or other heat used in production, if any step needs heat",
           ["naturalgas"], ["steam"], ["processheat"], ["fuel"], ["boiler"]),
    _stage("manufacturing: production scrap and rejects", "scrap, offcuts and rejected parts leaving production",
           ["scrap"], ["reject"], ["offcut"], ["sprue"], ["trim"]),
    _stage("manufacturing: wastewater", "wastewater sent to treatment, if production uses water", ["wastewater"], ["effluent"]),
    _stage("manufacturing: sub-assembly and final assembly", "assembly of the modules and of the product, with its electricity",
           ["assembly"], ["assembl"]),
    _stage("packaging: box", "cardboard box or carton", ["carton"], ["cardboard"], ["corrugated"]),
    _stage("packaging: cushioning, film and bags", "cushioning, plastic film or bags", ["cushion"], ["film"], ["foam"], ["pulp"], ["bag"]),
    _stage("packaging: pallet", "pallets used for shipping", ["pallet"]),
    _stage("packaging: printed matter", "manual, leaflets and labels shipped with the product", ["manual"], ["label"], ["leaflet"]),
    _stage("transport: long-distance leg", "sea, air or rail freight between regions, if the product is shipped between regions",
           ["sea"], ["ocean"], ["ship"], ["airfreight"], ["rail"]),
    _stage("transport: road legs", "road freight of materials to the factory and of the product to the customer", ["road"], ["truck"], ["lorry"]),
    _stage("end of life: recycling routes", "materials sent to recycling (metals, packaging, batteries)", ["recycl"]),
    _stage("end of life: disposal routes", "residues incinerated or sent to landfill", ["landfill"], ["incinerat"]),
    _stage("end of life: circuit boards", "treatment of circuit boards in a metal smelter, if the product has any", ["smelt"], ["circuitboard"]),
    _stage("end of life: dismantling", "collection, dismantling and shredding with its electricity", ["dismantl"], ["shredd"], ["collection"]),
]
