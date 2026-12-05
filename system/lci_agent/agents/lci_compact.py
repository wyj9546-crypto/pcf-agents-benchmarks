"""Simple reply format for BOM roles: the model writes a flat table, code builds the full contract.

The model supplies what only it can judge (parts, amounts, one line of basis). Screening fields, identifiers,
estimate records and tree structure are derived here. Nothing quantitative is invented: a missing amount stays
missing, and a point written as a model prior is widened and labelled (T5 is range-only).
"""
from __future__ import annotations

import json
import re

from agents.lci_invariants import _plain_name, safe_id, standard_unit
from datamodel.schemas.task.common import TaskType

KINDS = {"product", "assembly", "component", "material", "process", "energy", "transport", "waste"}
NOT_A_PART = re.compile(r"^(electricity|electrical energy|power consumption|heat|steam|energy|fuel|natural gas|diesel|water|process water)\b"
                        r"|\b(waste|scrap|offcuts?)\b|废料|废弃物|边角料|^电力|^热能|^蒸汽|^用水")
ROW = ('{"id":"short-id","parent":"parent id","name":"part name","kind":"assembly|component|material",'
       '"amount":number or null,"low":number or null,"high":number or null,"unit":"kg",'
       '"tier":"T1|T3|T4|T5","why":"one short sentence","sub_parts":number or null,"mixed":true or false}')
RULES = ("Give amount for an exact figure, or low and high for an estimate; T5 (model experience) must use low and high. "
         "All amounts are for the whole functional unit. Figures stated in the task are fixed: copy them exactly with tier T1. "
         "sub_parts is how many distinct parts it splits into; mixed is true if it combines several materials or processes. "
         "List physical parts only: energy, transport, use and waste are handled by another agent. "
         "Children are what the parent physically contains in the finished product, so their masses add up to the parent. "
         "An amount is the mass in the finished product, not the input before losses. "
         "Never list an input together with what it becomes (fibre and yarn), and never list production scrap. "
         "Never add a child that repeats its parent, do not split a node into a single child, and only one row is the product. "
         "Right, for a 5 kg chair: seat 2 kg contains plywood 1.8 kg and glue 0.2 kg; legs 3 kg contain steel tube 2.9 kg and feet 0.1 kg. "
         "Wrong: chair contains wood 5 kg contains planks 5 kg contains logs 5 kg, because that is one material at three process steps. "
         "Return JSON only, with no other keys.")
INSTRUCTIONS = {
    "bom_initial": ("You are the main agent. Write the whole product tree as deep as you can: the product (parent null, kind product, "
                    "amount 1, unit item), its complete first layer of parts, including every accessory and packaging the task names, "
                    "then the parts and materials inside each one, using parent to link them. "
                    "First-layer masses must add up to the stated product mass; packaging and accessories are separate. "
                    "If the task states no total mass, first judge the whole product's mass from comparable real products, "
                    "and make the first layer add up to that judgment. "
                    'Reply {"nodes":[' + ROW + ']}. ' + RULES),
    "bom_expand": ("Split ONLY the parents listed in parents, one or more levels down, into their real physical parts and "
                   "materials. Each parent has mass_budget_kg: its children together must not exceed it. Use parent = that "
                   "parent's id for its direct children. draft_parts, when present, is the first draft of these parents: keep what "
                   'is right, correct the amounts, and add what is missing. Reply {"nodes":[' + ROW + ']}. ' + RULES),
    "database_pick": ('For each item decide whether the database already covers it. The database holds generic industry records, '
                      "never a brand or model-specific part, so a generic record of the same material or part type IS a match; a "
                      "different region is acceptable. Choose its number. Choose 0 only if every candidate is a different substance "
                      "or part type, or a service such as treatment, transport or factory construction, or if the item is an "
                      "assembly of several different materials that should be split further. "
                      'Reply {"picks":[{"node_id":"...","choice":0,"reason":"one short sentence"}]} with one row per item. '
                      "Return JSON only."),
}
from agents.lci_draft_refine import COMPLETE as _COMPLETE, VOTE as _VOTE  # noqa: E402 - the two draft steps

INSTRUCTIONS["bom_complete"], INSTRUCTIONS["first_layer_mass"] = _COMPLETE, _VOTE
OBS_DEFAULTS = {"method": "model_estimate", "confidence": 0.5}


def _number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return None
    return float(value) if isinstance(value, (int, float)) else None


def _row(row, parent_id, evidence):
    """One table row -> (node dict, observation dict)."""
    nid = row["id"]
    tier = row.get("tier") if row.get("tier") in {"T1", "T2", "T3", "T4", "T5"} else "T5"
    amount, low, high = _number(row.get("amount")), _number(row.get("low")), _number(row.get("high"))
    unit = row.get("unit") or "kg"
    standard = standard_unit(unit)
    if standard is None or standard[0] not in {"kg", "item"}:  # a part is weighed or counted; other amounts say nothing about it
        amount, low, high, unit = None, None, None, "kg"
    else:
        unit = standard[0]
        amount, low, high = (x * standard[1] if x is not None else None for x in (amount, low, high))
    why = str(row.get("why") or "model estimate")[:300]
    sources = [s for s in row.get("sources") or [] if isinstance(s, str) and s in evidence]
    if amount is None and low is not None and high is not None and low == high:
        amount, low, high = low, None, None
    if tier == "T5" and amount is not None and amount > 0 and unit not in {"item", "unit", "piece", "items"}:
        low, high, amount = amount * 0.5, amount * 1.5, None  # labelled in the note below
        why = "(point widened to +/-50% by code) " + why
    if tier == "T5" and sources:
        tier = "T3"
    kind = row.get("kind") if row.get("kind") in KINDS else "component"
    node = {"node_id": nid, "parent_id": parent_id, "name": str(row.get("name") or nid)[:200], "kind": kind,
            "status": "estimated", "evidence_ids": sources}
    if low is not None and high is not None and 0 <= low < high:
        node["quantity_range"] = {"lower": low, "upper": high, "unit": unit}
    elif amount is not None and amount > 0:
        node["quantity_value"], node["quantity_unit"] = amount, unit
    else:
        tier = None
    node["uncertainty_note"] = json.dumps({"object_id": nid, "basis_tier": tier, "derivation_or_source": why},
                                          ensure_ascii=False)
    obs = {"derivation": why, "assumption_id": f"assumption-{nid}", "source_ids": sources, **OBS_DEFAULTS}
    if tier:
        obs["basis_tier"] = tier
    if isinstance(_number(row.get("sub_parts")), float):
        obs["estimated_children"] = max(0, int(_number(row["sub_parts"])))
    if row.get("mixed") is True:
        obs["multi_material"] = True
    return node, obs


def _is_flow(row):
    """Energy, utilities and scrap are lifecycle flows, whatever kind the model gave them."""
    standard = standard_unit(row.get("unit"))
    return bool(standard and standard[0] in {"kWh", "MJ", "tkm"}) or bool(NOT_A_PART.search(str(row.get("name")).casefold()))


def _rows(reply):
    rows = reply.get("nodes") if isinstance(reply, dict) else None
    clean, seen = [], set()
    for r in rows if isinstance(rows, list) else []:
        if isinstance(r, dict) and r.get("id") not in (None, "") and str(r["id"]) not in seen:
            r = dict(r, id=str(r["id"]))
            for key in ("parent", "kind", "tier", "name", "unit"):  # text columns only; anything else counts as blank
                if not isinstance(r.get(key), str):
                    r[key] = str(r[key]) if key == "parent" and isinstance(r.get(key), int) else None
            if not isinstance(r.get("sources"), list):
                r["sources"] = []
            seen.add(r["id"])
            clean.append(r)
    flows = {r["id"]: r.get("parent") for r in clean if r.get("kind") != "product" and _is_flow(r)}
    for r in clean:  # a part listed under a flow moves up to the flow's parent
        while r.get("parent") in flows:
            r["parent"] = flows[r["parent"]]
    return [r for r in clean if r["id"] not in flows]


def _foreign(rows, assigned, others):
    """Rows that re-list parts owned by other branches, with everything hanging under them."""
    drop = {r["id"] for r in rows if r["id"] not in assigned and (r["id"].casefold() in others
            or str(r.get("name")).strip().casefold() in others or str(r.get("parent")).casefold() in others)}
    grew = True
    while grew:
        grew = False
        for r in rows:
            if r["id"] not in drop and r.get("parent") in drop:
                drop.add(r["id"])
                grew = True
    return drop


def _unwrap(reply):
    if isinstance(reply, dict) and "nodes" not in reply and isinstance(reply.get("result"), dict):
        inner = reply["result"].get("nodes")
        if isinstance(inner, list) and inner and isinstance(inner[0], dict) and "id" in inner[0]:
            return {"nodes": inner}  # the table wrapped in a result object
    return reply


def _root(rows):
    roots = [r for r in rows if r.get("parent") in (None, "", "null")]
    return next((r for r in roots if r.get("kind") == "product"), roots[0] if roots else None)


def table_rows(reply):
    """Every part row of a table reply, cleaned as the contract builder cleans them."""
    return _rows(_unwrap(reply))


def draft_rows(reply):
    """Rows of the first answer below the first layer. Workers start from them, so the agent never knows less than the model did."""
    rows = _rows(_unwrap(reply))
    root = _root(rows)
    known = {r["id"] for r in rows}
    return [r for r in rows if root is not None and r["id"] != root["id"] and r.get("parent") in known - {root["id"]}]


def draft_for(draft, parents):
    """The draft rows under these parents, matched by id or name, with direct children re-pointed at the parent's node id."""
    picked = []
    for parent in parents:
        names = {str(parent.get("name")).strip().casefold(), str(parent.get("node_id")).casefold()}
        tops = {r["parent"] for r in draft if str(r["parent"]).casefold() in names}
        tops |= {r["id"] for r in draft if str(r.get("name")).strip().casefold() in names}
        frontier, seen = set(tops), set()
        while frontier:
            level = [r for r in draft if r.get("parent") in frontier and r["id"] not in seen]
            seen |= {r["id"] for r in level}
            picked += [dict(r, parent=parent["node_id"]) if r["parent"] in tops else r for r in level]
            frontier = {r["id"] for r in level}
    return [{k: r.get(k) for k in ("id", "parent", "name", "kind", "amount", "low", "high", "unit", "tier")} for r in picked]


def from_compact(operation, reply, body, evidence, others=frozenset()):
    """Build the full contract from a table reply; any other shape passes through unchanged."""
    reply = _unwrap(reply)
    if not isinstance(reply, dict) or "nodes" not in reply:
        return reply
    rows = _rows(reply)
    if operation == "bom_initial":
        root = _root(rows)
        if root is None:
            return reply
        below = {r["id"] for r in draft_rows(reply)}  # the coordinator takes one layer; workers get the rest
        # A second "product" row restates the root; its mass would be counted twice.
        rows = [r for r in rows if r["id"] not in below and (r is root or r.get("kind") != "product")]
        used = set()
        ids = {r["id"]: safe_id(r["id"], used) for r in rows}
        root_id = ids[root["id"]]
        root = dict(root, kind="product", amount=1, low=None, high=None, unit="item")  # the functional unit, never a mass
        nodes, observations = [], {}
        for r in rows:
            if r is root or r["id"] == root["id"]:
                node, obs = _row(dict(root, id=root_id), None, evidence)
            else:
                node, obs = _row(dict(r, id=ids[r["id"]]), root_id, evidence)
            nodes.append(node)
            observations[node["node_id"]] = obs
        task = body["task"]
        return {"result": {"schema_version": "2.0", "task_type": TaskType.DECOMPOSITION.value, "case_id": task["case_id"],
                           "answer_id": task["answer_id"], "root_node_id": root_id, "nodes": nodes},
                "observations": observations}
    if operation == "bom_expand":
        assigned = [p["node_id"] for p in body["assignment"]["parents"]]
        foreign = _foreign(rows, set(assigned), others - {a.casefold() for a in assigned}
                           - {p["name"].strip().casefold() for p in body["assignment"]["parents"]})
        rows = [r for r in rows if r["id"] not in foreign]
        # Whatever the first draft knew stays: a worker may correct parts but cannot silently lose them.
        # A worker that rewords a draft part ("Glass Substrate" -> 'Glass Substrate (13.5" LCD)', with a new id) has
        # kept it: names are compared without bracketed detail, as restore_draft does (otherwise the same part
        # can be listed twice in one module).
        names = {_plain_name(r.get("name")) for r in rows} | {r["id"] for r in rows}
        rows += [dict(d, why="kept from the first draft") for d in body.get("draft_parts") or []
                 if _plain_name(d.get("name")) not in names and d["id"] not in names]
        ids = {r["id"]: r for r in rows}

        def owner(r):
            seen = set()
            while r.get("parent") not in assigned:
                if r.get("parent") not in ids or r["id"] in seen:
                    return assigned[0] if len(assigned) == 1 else None
                seen.add(r["id"])
                r = ids[r["parent"]]
            return r["parent"]

        patches = {p: {"parent_id": p, "nodes": [], "unresolved_questions": []} for p in assigned}
        observations = {}
        for r in rows:
            top = owner(r)
            if top is None or r["id"] in assigned:
                continue
            # Parallel workers cannot collide: every new id is scoped by its assigned parent.
            scoped = safe_id(f"{top}.{re.sub(r'[^A-Za-z0-9_-]+', '-', r['id'])}")
            parent = r.get("parent")
            parent_id = parent if parent in assigned else safe_id(f"{top}.{re.sub(r'[^A-Za-z0-9_-]+', '-', str(parent))}") if parent in ids else top
            node, obs = _row(dict(r, id=scoped), parent_id, evidence)
            patches[top]["nodes"].append(node)
            observations[scoped] = obs
        return {"patches": list(patches.values()), "observations": observations}
    return reply


def expansion_view(request, task):
    """What a worker needs: its own parents and their mass budget, not the whole answer so far."""
    from agents.lci_contract_repair import _mass_kg, focus_sources
    parents = []
    for p in task.parents:
        d = p.model_dump(mode="json", exclude={"notes", "uncertainty_note"})
        mass = _mass_kg(d)
        parents.append({k: d.get(k) for k in ("node_id", "name", "kind", "quantity_value", "quantity_unit", "quantity_range")}
                       | {"mass_budget_kg": mass[1] if mass else None, "path": task.paths.get(p.node_id)})
    query = " ".join(p["name"] for p in parents)
    docs = [{"text": a.content, "evidence_id": a.evidence_id, "title": a.title} for a in task.evidence.artifacts]
    task_view = {k: v for k, v in request.model_dump(mode="json").items()
                 if k in {"case_id", "product_name", "product_model", "functional_unit", "system_boundary",
                          "geography", "target_granularity", "total_mass_kg"}}
    return {"task": task_view, "assignment": {"parent_ids": list(task.parent_ids), "parents": parents},
            "evidence": focus_sources(docs, query, 4000)}
