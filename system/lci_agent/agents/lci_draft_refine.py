"""Two steps on the main agent's first draft of the parts tree, before any part is split further.

Why: the agent only splits the parts its first draft names, so a part the draft forgot never comes back (for a
dishwasher, for example, insulation mats, base tray, water softener, drain pump and mains cable), and the masses of the
first-layer modules come from that one reply, so everything below is shared out of those amounts.

1. Completion: one call reads the draft against a list of the kinds of parts real products have and returns only what is
   missing (and parts whose material is wrong). Code puts the rows in and makes room for them inside the module's mass.
2. Mass votes: the masses of the first-layer modules are asked for again, independently, and each module takes the
   median of the estimates; the parts under a module keep their shares.

Both work on the reply table (lci_compact rows), so everything downstream sees one consistent draft.
"""
from __future__ import annotations

import re
from statistics import median

from agents.lci_invariants import OUTSIDE_PRODUCT_MASS, _plain_name, standard_unit

ROW = ('{"id":"short-id","parent":"id of the module it belongs to","name":"part name with its material","kind":"component|material",'
       '"low":number,"high":number,"unit":"kg","tier":"T5","why":"one short sentence"}')
COMPLETE = (
    "You check the draft parts list of a product for completeness before it is used for a product carbon footprint. "
    "draft is the tree so far: id, parent, name, kg. Think of a real product of this kind taken apart on a bench and go "
    "through it module by module. Name every physical part that the draft does NOT contain yet. Check each of these "
    "groups: housing, frame and base; covers, panels and doors; insulation, damping and sound-proofing; seals, gaskets "
    "and hoses; fasteners, hinges, springs and brackets; motors, pumps, fans, compressors with their windings and "
    "laminations; valves, pipes, filters and tanks; heating and cooling elements; control boards, display and operating "
    "panel, sensors and switches; wiring harness, mains cable and connectors; batteries; glass, lenses and optical "
    "parts; baskets, shelves, wheels and other parts the user handles; fluids filled at the factory. "
    "Return ONLY missing parts, each one row: parent is the id of the first-layer module the part sits in or is "
    "fastened to (only a part that belongs to none of the modules gets the product's id); the name carries the material (e.g. 'PP base tray', 'bitumen sound "
    "insulation mat'); low and high are its mass for the whole functional unit. Do not repeat or reword a part the "
    "draft already has. Under wrong, list parts of the draft whose stated material is not what a real product of this "
    "kind uses, with the corrected name; leave it empty when unsure. A product made by a process route (food, chemical, "
    "building material, packaging, textile) has no modules: return empty lists for it. Write every name in English. "
    'Reply {"nodes":[' + ROW + '],"wrong":[{"id":"...","name":"corrected name"}]}. Return JSON only.')
VOTE = (
    "Estimate the mass of each first-layer module of the product, independently of any earlier figure. modules lists "
    "them in the order to work through; product_mass_kg is the mass of the whole product without packaging. For each "
    "module think of comparable real products and of what the module is made of, and judge its mass; the masses add up "
    'to product_mass_kg. Reply {"masses":[{"id":"...","kg":number}]} with one row per module. Return JSON only.')
MAX_ADDED_SHARE = 0.6  # of a module's mass that newly found parts may take
MAX_ADDED_ROWS = 40


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mass(row):
    """Mass of a table row in kg (the middle of a range), or None."""
    unit = standard_unit(row.get("unit") or "kg")
    if unit is None or unit[0] != "kg":
        return None
    amount, low, high = (_number(row.get(k)) for k in ("amount", "low", "high"))
    if amount is None and low is not None and high is not None:
        amount = (low + high) / 2
    return amount * unit[1] if amount is not None and amount > 0 else None


def scale(row, factor):
    for key in ("amount", "low", "high"):
        if _number(row.get(key)) is not None:
            row[key] = _number(row[key]) * factor


def _root(rows):
    roots = [r for r in rows if r.get("parent") in (None, "", "null")]
    return next((r for r in roots if r.get("kind") == "product"), roots[0] if roots else None)


def _below(rows, rid):
    """Rows under rid, all levels."""
    found, frontier = [], {rid}
    while frontier:
        level = [r for r in rows if r.get("parent") in frontier and r not in found]
        found += level
        frontier = {r["id"] for r in level}
    return found


def first_layer(rows):
    """(root row, the first-layer rows inside the product mass)."""
    root = _root(rows)
    if root is None:
        return None, []
    return root, [r for r in rows if r.get("parent") == root["id"] and r is not root
                  and not OUTSIDE_PRODUCT_MASS.search(str(r.get("name")).casefold())]


def draft_view(rows):
    """What the completion call reads: id, parent, name, kg."""
    return [{"id": r["id"], "parent": r.get("parent"), "name": r.get("name"), "kg": None if mass(r) is None else round(mass(r), 5)}
            for r in rows]


def add_missing(rows, reply, total_mass_kg=None):
    """Rows with the missing parts put in and corrected names applied; returns (rows, report).

    Mass: a part added inside a module takes its mass from the module's other parts in proportion, so the module keeps
    its mass; a new module takes its mass from the other first-layer modules in the same way. Added parts take at most
    MAX_ADDED_SHARE of the mass they are added to."""
    rows = [dict(r) for r in rows]
    root, first = first_layer(rows)
    report = {"added": [], "renamed": [], "refused": 0}
    if root is None or not isinstance(reply, dict):
        return rows, report
    by_id = {r["id"]: r for r in rows}
    for fix in reply.get("wrong") if isinstance(reply.get("wrong"), list) else []:
        row = by_id.get(str(fix.get("id"))) if isinstance(fix, dict) else None
        name = str(fix.get("name") or "").strip() if isinstance(fix, dict) else ""
        if row is not None and row is not root and name and _plain_name(name) != _plain_name(row.get("name")):
            report["renamed"].append({"id": row["id"], "from": row.get("name"), "to": name[:200]})
            row["name"] = name[:200]
    first_ids = {r["id"] for r in first}
    names = {_plain_name(r.get("name")) for r in rows}
    groups = {}
    for extra in (reply.get("nodes") if isinstance(reply.get("nodes"), list) else [])[:MAX_ADDED_ROWS]:
        if not isinstance(extra, dict) or mass(extra) is None or not str(extra.get("name") or "").strip():
            report["refused"] += 1
            continue
        parent = str(extra.get("parent"))
        if parent not in first_ids and parent != root["id"]:
            owner = by_id.get(parent)  # named a deeper part: the part joins that part's first-layer module
            seen = set()
            while owner is not None and owner["id"] not in first_ids and owner["id"] not in seen:
                seen.add(owner["id"])
                owner = by_id.get(str(owner.get("parent")))
            parent = owner["id"] if owner is not None and owner["id"] in first_ids else None
        if parent is None or _plain_name(extra["name"]) in names:
            report["refused"] += 1
            continue
        names.add(_plain_name(extra["name"]))
        groups.setdefault(parent, []).append(extra)
    serial = 0
    for parent, extras in groups.items():
        siblings = [r for r in rows if r.get("parent") == parent and mass(r) is not None
                    and not OUTSIDE_PRODUCT_MASS.search(str(r.get("name")).casefold())]
        whole = (total_mass_kg or sum(mass(r) for r in siblings)) if parent == root["id"] else mass(by_id[parent])
        new = sum(mass(e) for e in extras)
        if whole and new > MAX_ADDED_SHARE * whole:
            for e in extras:
                scale(e, MAX_ADDED_SHARE * whole / new)
            new = MAX_ADDED_SHARE * whole
        old = sum(mass(r) for r in siblings)
        if whole and old > 0 and old + new > whole:  # make room: the existing parts keep their shares
            factor = max(whole - new, 0.0) / old
            for sibling in siblings:
                for r in [sibling, *_below(rows, sibling["id"])]:
                    scale(r, factor)
        for e in extras:
            serial += 1
            rid = f"add-{serial}"
            while rid in by_id:
                serial += 1
                rid = f"add-{serial}"
            row = {"id": rid, "parent": parent, "name": str(e["name"]).strip()[:200],
                   "kind": e.get("kind") if e.get("kind") in {"assembly", "component", "material"} else "component",
                   "amount": _number(e.get("amount")), "low": _number(e.get("low")), "high": _number(e.get("high")),
                   "unit": e.get("unit") or "kg", "tier": "T5", "why": "found missing by the completeness check: " + str(e.get("why") or "")[:200],
                   "sources": []}
            rows.append(row)
            by_id[rid] = row
            report["added"].append({"id": rid, "parent": parent, "name": row["name"], "kg": round(mass(row), 5)})
    return rows, report


def vote_masses(rows, votes, total_mass_kg=None):
    """Each first-layer module takes the median of its drafted mass and the votes; the parts below keep their shares.

    votes: list of {module id: kg}. The medians are brought back to the product mass (or to what the draft added up to)."""
    rows = [dict(r) for r in rows]
    root, first = first_layer(rows)
    first = [r for r in first if mass(r) is not None]
    votes = [v for v in votes if isinstance(v, dict) and sum(1 for r in first if _number(v.get(r["id"])) and _number(v[r["id"]]) > 0) == len(first)]
    report = {"votes": len(votes), "modules": []}
    if root is None or len(first) < 2 or not votes:
        return rows, report
    drafted = {r["id"]: mass(r) for r in first}
    whole = total_mass_kg or sum(drafted.values())
    middle = {rid: median([drafted[rid], *(_number(v[rid]) * whole / sum(_number(v[x]) for x in drafted) for v in votes)]) for rid in drafted}
    norm = whole / sum(middle.values())
    for r in first:
        new = middle[r["id"]] * norm
        factor = new / drafted[r["id"]]
        for row in [r, *_below(rows, r["id"])]:
            scale(row, factor)
        report["modules"].append({"id": r["id"], "name": r.get("name"), "drafted_kg": round(drafted[r["id"]], 5), "kg": round(new, 5)})
    return rows, report


def masses_from(reply):
    """{module id: kg} from a vote reply."""
    rows = reply.get("masses") if isinstance(reply, dict) else None
    return {str(r.get("id")): _number(r.get("kg")) for r in rows if isinstance(r, dict)} if isinstance(rows, list) else {}
