"""Deterministic contract normalization and repair feedback for LCI v2 model replies.

Moves estimate fields that a model placed on BOM nodes into the per-node
observation (where the contract keeps them), repairs encodings the schema
rejects, and reports semantic problems the schema cannot express. Every
change is logged; no quantity or evidence is invented.
"""
from __future__ import annotations

import json
import re
from copy import deepcopy

from agents.lci_invariants import OUTSIDE_PRODUCT_MASS

# Fields of NodeObservation that models tend to write directly on DecompositionNode.
OBS_KEYS = ("basis_tier", "method", "derivation", "confidence", "assumption_id", "source_ids",
            "screening_share", "estimated_children", "multi_material", "multi_process",
            "evidence_conflict", "category", "irreducible", "irreducible_reason")
ALIASES = {"source": "source_ids", "sources": "source_ids", "evidence": "source_ids"}
NESTED_OBS = ("observed_node", "observation", "observations", "obs", "node_observation")
CONFIDENCE_WORDS = {"very high": 0.9, "high": 0.8, "medium": 0.6, "moderate": 0.6, "low": 0.4, "very low": 0.2}
BOM_OPERATIONS = {"bom_initial", "bom_expand"}
NOTE_STATUSES = {"estimated", "proxy", "unknown", "missing"}
MASS_TO_KG = {"kg": 1.0, "g": 1e-3, "mg": 1e-6, "t": 1e3, "tonne": 1e3}
LIFECYCLE_KINDS = {"process", "energy", "transport", "waste"}
EXCHANGE_CATEGORIES = {"energy", "auxiliary_material", "manufacturing_loss", "transport", "packaging", "use", "waste"}
EXCHANGE_ALIASES = {"electricity": "energy", "fuel": "energy", "heat": "energy", "steam": "energy",
                    "material": "auxiliary_material", "raw_material": "auxiliary_material", "input": "auxiliary_material",
                    "auxiliary": "auxiliary_material", "water": "auxiliary_material", "chemical": "auxiliary_material",
                    "loss": "manufacturing_loss", "scrap": "manufacturing_loss", "logistics": "transport",
                    "waste_treatment": "waste", "emission": "waste", "output": "waste"}
COUNT_UNITS = {"item", "items", "unit", "units", "piece", "pieces", "pcs", "p", "count", "1"}


def _confidence(value):
    if isinstance(value, (int, float)):
        return float(value) / 100 if value > 1 else float(value)
    if isinstance(value, str):
        return CONFIDENCE_WORDS.get(value.strip().lower())
    return None


def _node_lists(operation, payload):
    if operation == "bom_initial":
        result = payload.get("result")
        if isinstance(result, dict) and isinstance(result.get("nodes"), list):
            yield result["nodes"]
    elif operation == "bom_expand":
        for patch in payload.get("patches") or []:
            if isinstance(patch, dict) and isinstance(patch.get("nodes"), list):
                yield patch["nodes"]


def _depths(nodes, root_id):
    parent = {n.get("node_id"): n.get("parent_id") for n in nodes if isinstance(n, dict)}
    depth = {}
    for nid in parent:
        d, cur, seen = 0, nid, set()
        while cur != root_id and cur in parent and cur not in seen:
            seen.add(cur)
            cur, d = parent[cur], d + 1
        depth[nid] = d if cur == root_id else None
    return depth


def evidence_ids(body):
    """All evidence IDs delivered in a request body (any nesting)."""
    found = set()

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("evidence_id"), str):
                found.add(x["evidence_id"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(body)
    return found


def _note(obj, extra):
    note = obj.get("uncertainty_note")
    try:
        record = json.loads(note) if note else {}
    except ValueError:
        record = {"note": note}
    if not isinstance(record, dict):
        record = {"note": record}
    for k, v in extra.items():
        record.setdefault(k, v)
    obj["uncertainty_note"] = json.dumps(record, ensure_ascii=False)


def _fix_quantity(obj, oid, moves):
    """Schema encodings shared by nodes and accounting attributes."""
    rng = obj.get("quantity_range") if isinstance(obj.get("quantity_range"), dict) else None
    if rng and obj.get("quantity_value") is not None:
        # Contract: estimated objects carry the range; a point value stays in the estimate note.
        _note(obj, {"value": obj["quantity_value"]})
        moves.append({"object_id": oid, "moved_point_value_to_note": obj["quantity_value"]})
        obj["quantity_value"] = None
    if obj.get("quantity_value") is None and obj.get("quantity_unit") is not None:
        unit = obj.pop("quantity_unit")
        if rng is not None:
            rng.setdefault("unit", unit)
    elif obj.get("quantity_value") is not None and not obj.get("quantity_unit") and rng is None:
        moves.append({"object_id": oid, "dropped_unitless_value": obj.pop("quantity_value")})
    if obj.get("status") in NOTE_STATUSES and not obj.get("uncertainty_note"):
        _note(obj, {"object_id": oid, "note": "estimate details not supplied by the model"})


def _mass_kg(node):
    rng = node.get("quantity_range") if isinstance(node.get("quantity_range"), dict) else None
    if rng:
        f = MASS_TO_KG.get(str(rng.get("unit") or node.get("quantity_unit") or "").strip().lower())
        lo, hi = rng.get("lower"), rng.get("upper")
        if f and isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
            return lo * f, hi * f
    value, unit = node.get("quantity_value"), str(node.get("quantity_unit") or "").strip().lower()
    if isinstance(value, (int, float)) and unit in MASS_TO_KG:
        return value * MASS_TO_KG[unit], value * MASS_TO_KG[unit]
    try:  # point value moved into the estimate note
        record = json.loads(node.get("uncertainty_note") or "{}")
        f = MASS_TO_KG.get(str((rng or {}).get("unit") or "").strip().lower())
        if isinstance(record, dict) and isinstance(record.get("value"), (int, float)) and f:
            return record["value"] * f, record["value"] * f
    except ValueError:
        pass
    return None


def _fill_share(node, obs, total_kg, moves):
    """Code-derived whole-product screening share when the model gave none."""
    mass = _mass_kg(node) if total_kg else None
    if mass:
        lo, hi = max(0.0, min(1.0, mass[0] / total_kg)), max(0.0, min(1.0, mass[1] / total_kg))
        share = {"lower": min(lo, hi), "upper": max(lo, hi), "basis_tier": obs.get("basis_tier") or "T3",
                 "derivation": f"code: node mass {mass[0]:.6g}-{mass[1]:.6g} kg / product mass {total_kg:.6g} kg",
                 "assumption_id": "code-share-from-node-mass"}
    else:
        share = {"lower": 0.0, "upper": 1.0, "basis_tier": "T5",
                 "derivation": "code: share not observable from the reply; conservative full range",
                 "assumption_id": "code-share-unknown-full-range"}
    obs["screening_share"] = share
    moves.append({"node_id": node["node_id"], "filled_screening_share": share["assumption_id"]})


RECORD_ONLY_KEYS = {"path", "depth", "reason_code", "quantity", "evidence_or_assumption", "candidate_dataset",
                    "subagent_id", "screening_share_upper", "incomplete", "proxy_disclosure",
                    "estimate_pending", "proxy_assumption_id"}


def known_nodes(body):
    """node_id -> {name, kind} for decomposition nodes already present in a request body."""
    found = {}

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("node_id"), str) and isinstance(x.get("name"), str) and x.get("kind"):
                found.setdefault(x["node_id"], {k: x.get(k) for k in ("node_id", "name", "kind", "quantity_value", "quantity_unit", "quantity_range")})
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(body)
    return found


def _record_to_node(item, known):
    """QA repair replies often copy the BOMNodeRecord shape into bom_nodes; rebuild the node."""
    nid = item["node_id"]
    q = item.get("quantity") if isinstance(item.get("quantity"), dict) else {}
    node = {k: item[k] for k in DECOMPOSITION_NODE_FIELDS if k in item}
    base = known.get(nid, {})
    node.setdefault("name", base.get("name") or nid.replace("-", " ").replace("_", " "))
    node.setdefault("kind", base.get("kind") or "component")
    rng = q.get("range") if isinstance(q.get("range"), dict) else None
    if rng and "quantity_range" not in node:
        node["quantity_range"] = rng
    elif q.get("value") is not None and q.get("unit") and "quantity_value" not in node:
        node["quantity_value"], node["quantity_unit"] = q["value"], q["unit"]
    status = node.get("status")
    if status not in {"evidence_supported", "estimated", "proxy", "unknown", "missing", "not_applicable"}:
        node["status"] = "proxy" if item.get("proxy_disclosure") else "estimated"
    if q and not node.get("uncertainty_note"):
        note = {k: q.get(k) for k in ("basis_tier", "method", "derivation", "confidence", "assumption_id", "value")
                if q.get(k) is not None}
        if item.get("proxy_disclosure"):
            note["proxy_disclosure"] = item["proxy_disclosure"]
        node["uncertainty_note"] = json.dumps(note, ensure_ascii=False)
    return node


def _clean_patch_parts(payload, moves):
    """Keep the valid parts of a QA repair patch; log and drop entries that cannot validate."""
    from agents.decomposition.bom_contracts import NodeObservation
    from agents.estimation_protocol import QuantityEstimate
    from agents.qa.contracts import BOMNodeRecord
    obs = payload.get("observations")
    if isinstance(obs, dict):
        for nid, o in list(obs.items()):
            if not isinstance(o, dict):
                obs.pop(nid)
                continue
            for k in [k for k in o if k not in OBS_KEYS]:
                o.pop(k)
            if isinstance(o.get("confidence"), str):
                o["confidence"] = _confidence(o["confidence"])
            share = o.get("screening_share")
            if isinstance(share, dict) and not share.get("source_ids") and not share.get("assumption_id"):
                o.pop("screening_share")
                moves.append({"node_id": nid, "dropped": "screening_share without source or assumption"})
            try:
                NodeObservation.model_validate(o)
            except Exception:  # noqa: BLE001 - invalid observation is dropped, not invented
                obs.pop(nid)
                moves.append({"node_id": nid, "dropped": "invalid observation"})
    for key, model in (("bom_records", BOMNodeRecord), ("estimates", QuantityEstimate)):
        part = payload.get(key)
        items = part.items() if isinstance(part, dict) else enumerate(part) if isinstance(part, list) else []
        bad = []
        for k, v in list(items):
            if key == "bom_records" and isinstance(v, dict) and v.get("status") in {"estimated", "evidence_supported"}:
                v["status"] = "proxy"
            try:
                model.model_validate(v)
            except Exception:  # noqa: BLE001
                bad.append(k)
        for k in reversed(bad):
            part.pop(k)
        if bad:
            moves.append({"dropped_invalid_" + key: [str(k) for k in bad]})


def read_record_ids(body):
    """Catalogue record IDs actually read and delivered in a database-judgment request."""
    ids = set()

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("records"), list):
                ids.update(r["record_id"] for r in x["records"] if isinstance(r, dict) and isinstance(r.get("record_id"), str))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(body)
    return ids


def _fix_database_decision(decision, read_ids, moves, label):
    if not isinstance(decision, dict):
        return
    cited = decision.get("candidate_ids") or []
    if not isinstance(cited, list):
        cited = []
    valid = list(dict.fromkeys(c for c in cited if c in read_ids))
    if len(valid) != len(cited):
        moves.append({"decision": label, "dropped_unread_candidates": [c for c in cited if c not in valid]})
    decision["candidate_ids"] = valid
    if decision.get("action") in {"stop", "proxy"} and not valid:
        # No actually-read record supports stopping here: keep decomposing instead.
        decision["action"] = "continue"
        moves.append({"decision": label, "stop_or_proxy_without_read_record": "-> continue"})


def fix_patches(payload, assigned, moves, known=None):
    """One patch per assigned parent: drop patches for other existing nodes, merge the rest, add empty patches."""
    patches = [p for p in payload.get("patches") or [] if isinstance(p, dict)]
    if not assigned or not patches:
        return
    merged = {pid: {"parent_id": pid, "nodes": [], "unresolved_questions": []} for pid in assigned}
    for patch in patches:
        pid = patch.get("parent_id")
        nodes = [n for n in patch.get("nodes") or [] if isinstance(n, dict) and n.get("node_id") not in merged]
        if pid not in merged and pid in (known or {}):
            # Another existing part belongs to another task; its expansion is not this worker's.
            moves.append({"dropped_unassigned_patch": pid})
            continue
        if pid not in merged:
            # A new parent is usually a child of an assigned parent: place it by its nodes' links.
            links = {n.get("parent_id") for n in nodes} & set(merged)
            target = next(iter(links), None) or (assigned[0] if len(assigned) == 1 else None)
            if target is None:
                moves.append({"dropped_stray_patch": pid})
                continue
            if pid not in {n.get("node_id") for n in nodes}:
                for n in nodes:
                    if n.get("parent_id") == pid:
                        n["parent_id"] = target
            moves.append({"merged_stray_patch": pid, "into": target})
            pid = target
        merged[pid]["nodes"] += nodes
        merged[pid]["unresolved_questions"] += [q for q in patch.get("unresolved_questions") or [] if isinstance(q, str)]
    for pid, patch in merged.items():
        ids = {n.get("node_id") for n in patch["nodes"]}
        seen, unique = set(), []
        for n in patch["nodes"]:
            if n.get("node_id") in seen:
                continue
            seen.add(n.get("node_id"))
            if n.get("parent_id") not in ids and n.get("parent_id") != pid:
                n["parent_id"] = pid
            unique.append(n)
        patch["nodes"] = unique
    payload["patches"] = list(merged.values())


def _clean_prior(payload, context, moves):
    """Reduce a model-prior reply to one T5 QuantityEstimate; a point becomes a flagged wide range."""
    from agents.estimation_protocol import QuantityEstimate
    fields = set(QuantityEstimate.model_fields)
    if not (fields & set(payload)):  # wrapped reply, e.g. {"estimate": {...}} or {"<object_id>": {...}}
        inner = [v for v in payload.values() if isinstance(v, dict) and fields & set(v)]
        if inner:
            payload = inner[0]
            moves.append({"prior": "unwrapped reply"})
    out = {k: deepcopy(v) for k, v in payload.items() if k in fields}
    unit = out.get("unit") or context.get("unit")
    value, rng = out.get("value"), out.get("range") if isinstance(out.get("range"), dict) else None
    if rng:
        rng.setdefault("unit", unit)
    lo, hi = (rng or {}).get("lower"), (rng or {}).get("upper")
    point = value if isinstance(value, (int, float)) and value > 0 else lo if isinstance(lo, (int, float)) and lo > 0 else None
    if (not rng or not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)) or lo >= hi) and point:
        rng = {"lower": point * 0.5, "upper": point * 1.5, "unit": unit}
        moves.append({"prior": "point widened to +/-50% range by code"})
        out["derivation_or_source"] = "(code widened a model point by +/-50%) " + str(out.get("derivation_or_source") or "")
    out.update(value=None, range=rng, unit=unit, basis_tier="T5", source_ids=[])
    out.setdefault("method", "model_prior")
    out["derivation_or_source"] = out.get("derivation_or_source") or "model experience-based prior"
    out["assumption_id"] = out.get("assumption_id") or "model-prior"
    if not isinstance(out.get("confidence"), str):
        c = _confidence(out.get("confidence"))
        out["confidence"] = "high" if c and c >= .75 else "medium" if c and c >= .5 else "low"
    if "object_id" in fields and not out.get("object_id"):
        out["object_id"] = context.get("object_id")
    return out


def _clean_batch(payload, context):
    """Keep every usable batched estimate; anything else falls back to single-item estimation."""
    from agents.estimation_protocol import QuantityEstimate
    fields, moves, kept = set(QuantityEstimate.model_fields), [], {}
    rows = payload.get("proposals") if isinstance(payload.get("proposals"), dict) else payload
    units = context.get("units") or {}
    for oid, raw in rows.items():
        if not isinstance(raw, dict):
            continue
        row = {k: deepcopy(v) for k, v in raw.items() if k in fields}
        row.setdefault("unit", units.get(oid) or (row.get("range") or {}).get("unit"))
        row.setdefault("method", "model_estimate")
        row["derivation_or_source"] = row.get("derivation_or_source") or raw.get("derivation") or "model estimate"
        row["assumption_id"] = row.get("assumption_id") or f"assumption-{oid}"
        row.setdefault("basis_tier", "T5")
        if not isinstance(row.get("confidence"), str):
            c = _confidence(row.get("confidence"))
            row["confidence"] = "high" if c and c >= .75 else "medium" if c and c >= .5 else "low"
        if row["basis_tier"] == "T5" or not row.get("source_ids"):
            if row["basis_tier"] in {"T1", "T2", "T4"}:
                row["basis_tier"] = "T5"  # no delivered source behind the claimed tier
        rng = row.get("range") if isinstance(row.get("range"), dict) else {}
        amounts = [x for x in (row.get("value"), rng.get("lower"), rng.get("upper")) if isinstance(x, (int, float))]
        if row["basis_tier"] == "T5" and amounts and max(amounts) == 0:
            # The model judged this flow absent. That is a stated amount, not an unknown coded as zero.
            row.update(basis_tier="T3", value=0.0, range=None, source_ids=[],
                       derivation_or_source="(model states this flow is zero here) " + row["derivation_or_source"])
        if row["basis_tier"] == "T5":
            cleaned = _clean_prior(row, {"unit": row.get("unit")}, moves)
            row = cleaned
        elif row.get("value") is not None and row.get("range"):
            row["range"] = None  # the exchange carries the point; a second interval only creates a mismatch
        try:
            QuantityEstimate.model_validate(row)
            kept[oid] = row
        except Exception:  # noqa: BLE001
            moves.append({"dropped_batch_estimate": oid})
    return {"proposals": kept}, moves, []


def _closure_parts(nodes, parent_id):
    rows = []
    for n in nodes:
        if isinstance(n, dict) and n.get("parent_id") == parent_id:
            mass = _mass_kg(n)
            if mass:
                rows.append((n, mass))
    return rows


def _scale(node, factor):
    rng = node.get("quantity_range")
    if isinstance(rng, dict) and isinstance(rng.get("lower"), (int, float)) and isinstance(rng.get("upper"), (int, float)):
        rng["lower"], rng["upper"] = rng["lower"] * factor, rng["upper"] * factor
    elif isinstance(node.get("quantity_value"), (int, float)):
        node["quantity_value"] *= factor
    _note(node, {"mass_closure": f"scaled by code x{factor:.3f} to fit the parent mass"})


def _levels(nodes, top):
    """Patch nodes grouped top-down by depth under the assigned parent."""
    levels, seen, frontier = [], set(), {top}
    while frontier:
        level = [n for n in nodes if isinstance(n, dict) and n.get("parent_id") in frontier and n.get("node_id") not in seen]
        if not level:
            break
        levels.append(level)
        seen |= {n["node_id"] for n in level}
        frontier = {n["node_id"] for n in level}
    return levels


def _check_closure(nodes, parent_id, limit_kg, moves, issues, final, label):
    """Children may not outweigh a known parent: ask the model once, then rescale and disclose.

    Both sides are read at the middle of their ranges: comparing the children's low ends with the parent's high end
    would let parts at +/-50% weigh three times their parent.
    """
    parts = [(n, m) for n, m in _closure_parts(nodes, parent_id)
             if not OUTSIDE_PRODUCT_MASS.search(str(n.get("name")).casefold())]
    low, high = sum(m[0] for _, m in parts), sum(m[1] for _, m in parts)
    middle = (low + high) / 2
    if not parts or middle <= limit_kg * 1.02:  # the same tolerance as the QA closure check
        return
    if not final:
        names = ", ".join(f"{n['node_id']}={m[0]:.4g}-{m[1]:.4g}" for n, m in parts)
        issues.append(f"mass closure: parts of {label} sum to {low:.4g}-{high:.4g} kg but {label} is {limit_kg:.4g} kg ({names}). "
                      "Lower the estimates so they fit; packaging and accessories are separate.")
        return
    factor = limit_kg / middle
    for n, _ in parts:
        _scale(n, factor)
    moves.append({"closure_rescaled": label, "factor": round(factor, 3)})


def normalize(operation, payload, *, allowed_evidence=None, total_mass_kg=None, known=None, read_ids=None,
              context=None, final=False):
    """Return (payload, moves, issues). issues are semantic problems for repair feedback."""
    if operation == "estimate_prior" and isinstance(payload, dict):
        moves = []
        return _clean_prior(payload, context or {}, moves), moves, []
    if operation == "database_pick" and isinstance(payload, dict):
        picks = payload.get("picks", payload)
        if isinstance(picks, dict):
            picks = [{"node_id": k, "choice": v.get("choice", 0) if isinstance(v, dict) else v} for k, v in picks.items()]
        rows = []
        for row in picks if isinstance(picks, list) else []:
            if isinstance(row, dict) and row.get("node_id"):
                choice = row.get("choice")
                rows.append({"node_id": str(row["node_id"]), "reason": str(row.get("reason") or "model choice"),
                             "choice": choice if isinstance(choice, int) and not isinstance(choice, bool) else 0})
        return {"picks": rows}, [], []
    if operation in {"estimate_batch", "estimate_tiers"} and isinstance(payload, dict):
        return _clean_batch(payload, context or {})
    if operation == "lifecycle" and isinstance(payload, dict):
        payload, moves = deepcopy(payload), []
        for process in payload.get("processes") or []:
            if not isinstance(process, dict) or not isinstance(process.get("exchanges"), list):
                continue
            kept = []
            for ex in process["exchanges"]:
                category = ex.get("category") if isinstance(ex, dict) else None
                mapped = EXCHANGE_ALIASES.get(str(category).strip().lower(), category)
                if mapped in EXCHANGE_CATEGORIES:
                    ex["category"] = mapped
                    kept.append(ex)
                else:  # e.g. the reference product is not a lifecycle exchange
                    moves.append({"process": process.get("process_id"), "dropped_exchange": str(category)})
            process["exchanges"] = kept
        if isinstance(payload.get("estimates"), dict):
            cleaned, more, _ = _clean_batch({"proposals": payload["estimates"]}, {})
            payload["estimates"] = cleaned["proposals"]
            moves += more
        return payload, moves, []
    if operation == "database" and isinstance(payload, dict):
        payload, moves = deepcopy(payload), []
        if isinstance(payload.get("decisions"), dict):
            for nid, dec in payload["decisions"].items():
                _fix_database_decision(dec, read_ids or set(), moves, nid)
        else:
            _fix_database_decision(payload, read_ids or set(), moves, "single")
        return payload, moves, []
    if operation == "repair" and isinstance(payload, dict) and isinstance(payload.get("bom_nodes"), list):
        payload, moves = deepcopy(payload), []
        dropped = [n for n in payload["bom_nodes"] if isinstance(n, dict) and n.get("kind") in LIFECYCLE_KINDS]
        if dropped:  # lifecycle flows are not BOM parts; the lifecycle agent owns them
            payload["bom_nodes"] = [n for n in payload["bom_nodes"] if n not in dropped]
            moves.append({"dropped_lifecycle_nodes": [n.get("node_id") for n in dropped]})
        for i, item in enumerate(payload["bom_nodes"]):
            if isinstance(item, dict) and item.get("node_id") and (RECORD_ONLY_KEYS & set(item) or "name" not in item):
                payload["bom_nodes"][i] = _record_to_node(item, known or {})
                moves.append({"node_id": item["node_id"], "record_shape_to_node": True})
            if isinstance(payload["bom_nodes"][i], dict):
                _fix_quantity(payload["bom_nodes"][i], item.get("node_id"), moves)
        _clean_patch_parts(payload, moves)
        return payload, moves, []
    if operation not in BOM_OPERATIONS or not isinstance(payload, dict):
        return payload, [], []
    payload = deepcopy(payload)
    observations = payload.setdefault("observations", {})
    if not isinstance(observations, dict):
        return payload, [], []
    moves, issues = [], []
    if operation == "bom_expand":
        fix_patches(payload, (context or {}).get("parent_ids") or [], moves, known)
    result = payload.get("result")
    if isinstance(result, dict) and isinstance(result.get("observations"), dict):
        for nid, obs in result.pop("observations").items():
            observations.setdefault(nid, obs)
        moves.append({"moved": "result.observations to top level"})
    if isinstance(result, dict):  # stray top-level notes and similar extras are dropped, not fatal
        allowed = {"schema_version", "task_type", "case_id", "answer_id", "root_node_id", "nodes",
                   "accounting_attributes", "answer_notes"}
        for k in [k for k in result if k not in allowed]:
            result.pop(k)
            moves.append({"dropped_result_field": k})
    for nodes in _node_lists(operation, payload):
        for node in nodes:
            if not isinstance(node, dict) or not node.get("node_id"):
                continue
            nid = node["node_id"]
            obs = observations.setdefault(nid, {}) if isinstance(observations.get(nid, {}), dict) else None
            if obs is None:
                continue
            moved = {}
            for key in NESTED_OBS:
                nested = node.pop(key, None) if key not in ("observations",) or isinstance(node.get(key), dict) else None
                if isinstance(nested, dict):
                    for k, v in nested.items():
                        if k in OBS_KEYS and v not in (None, "", []):
                            obs.setdefault(k, v)
                            moved[k] = v
            for key in list(node):
                target = ALIASES.get(key, key)
                if target not in OBS_KEYS or key in DECOMPOSITION_NODE_FIELDS:
                    continue
                value = node.pop(key)
                if target == "confidence":
                    value = _confidence(value)
                if target == "source_ids":
                    value = [value] if isinstance(value, str) else [v for v in (value or []) if isinstance(v, str) and v]
                if value in (None, "", []):
                    continue
                obs.setdefault(target, value)
                moved[target] = value
            if moved:
                moves.append({"node_id": nid, "moved_to_observation": sorted(moved)})
                if node.get("status") in NOTE_STATUSES and not node.get("uncertainty_note"):
                    node["uncertainty_note"] = json.dumps(
                        {"object_id": nid, **{k: v for k, v in moved.items() if k != "screening_share"}},
                        ensure_ascii=False, default=str)
            for k in [k for k in obs if k not in OBS_KEYS]:
                obs.pop(k)  # unknown observation fields (e.g. counts) are not part of the contract
            if isinstance(obs.get("confidence"), str):
                obs["confidence"] = _confidence(obs["confidence"])
            if allowed_evidence is not None:
                for field in ("evidence_ids",):
                    bad = [e for e in node.get(field) or [] if e not in allowed_evidence]
                    if bad:
                        node[field] = [e for e in node[field] if e in allowed_evidence]
                        moves.append({"node_id": nid, "dropped_undelivered_evidence": bad})
                bad = [e for e in obs.get("source_ids") or [] if e not in allowed_evidence]
                if bad:
                    obs["source_ids"] = [e for e in obs["source_ids"] if e in allowed_evidence]
                    moves.append({"node_id": nid, "dropped_undelivered_sources": bad})
                share = obs.get("screening_share")
                if isinstance(share, dict) and share.get("source_ids"):
                    kept = [e for e in share["source_ids"] if e in allowed_evidence]
                    if len(kept) != len(share["source_ids"]):
                        share["source_ids"] = kept
                        share.setdefault("assumption_id", "code-share-source-removed")
                        moves.append({"node_id": nid, "dropped_undelivered_share_sources": True})
            if node.get("status") == "evidence_supported" and not node.get("evidence_ids"):
                node["status"] = "estimated"
                moves.append({"node_id": nid, "status": "evidence_supported without evidence -> estimated"})
            tier = obs.get("basis_tier")
            rng = node.get("quantity_range") if isinstance(node.get("quantity_range"), dict) else None
            if tier == "T5" and node.get("evidence_ids"):
                obs.setdefault("source_ids", list(node["evidence_ids"]))
            if tier == "T5" and obs.get("source_ids"):
                # A delivered source makes this an evidence-derived estimate, not a model prior.
                obs["basis_tier"], tier = "T3", "T3"
                moves.append({"node_id": nid, "relabeled": "T5 with delivered source -> T3"})
            value = node.get("quantity_value")
            if tier == "T5" and isinstance(value, (int, float)) and value > 0 and not rng:
                # T5 is range-only: keep the model's point as a flagged wide range.
                rng = {"lower": value * 0.5, "upper": value * 1.5, "unit": node.get("quantity_unit")}
                node["quantity_range"] = rng
                moves.append({"node_id": nid, "T5_point_to_range": "+/-50% by code"})
            if tier == "T5" and node.get("quantity_value") is not None and rng:
                node["quantity_value"] = None
                moves.append({"node_id": nid, "dropped": "T5 point value (T5 is range-only)"})
            lo, hi = (rng or {}).get("lower"), (rng or {}).get("upper")
            if rng and isinstance(lo, (int, float)) and lo == hi and lo > 0:
                # A degenerate range is a point claim: an exact count (e.g. 1 item) is fixed by the
                # product definition; any other point needs a real range or a non-prior basis.
                unit = str(rng.get("unit") or node.get("quantity_unit") or "")
                if unit.strip().lower() in COUNT_UNITS:
                    node["quantity_range"], rng = None, None
                    node["quantity_value"], node["quantity_unit"] = lo, unit
                    if tier in (None, "T5"):
                        obs["basis_tier"], tier = "T3", "T3"
                        obs.setdefault("derivation", "count fixed by the product/functional-unit definition")
                    moves.append({"node_id": nid, "degenerate_count_range_to_point": lo})
                else:
                    # An exact mass is a calculated claim (e.g. 70% of 155 g), not a model prior.
                    node["quantity_range"], rng = None, None
                    node["quantity_value"], node["quantity_unit"] = lo, unit
                    if tier in (None, "T5"):
                        obs["basis_tier"], tier = "T3", "T3"
                        obs.setdefault("derivation", "exact amount stated by the model; see uncertainty_note")
                    moves.append({"node_id": nid, "degenerate_range_to_point": lo})
            if (rng and rng.get("lower") == 0 and rng.get("upper") == 0) or (node.get("quantity_value") == 0 and not rng):
                # A zero amount means the model judged the part absent; an unknown is never zero.
                node["_drop_zero"] = True
            if tier == "T4" and not obs.get("source_ids") and not node.get("evidence_ids"):
                obs["basis_tier"] = "T5"
                moves.append({"node_id": nid, "downgraded": "T4 analogy without a delivered source -> T5"})
                if rng:
                    node["quantity_value"] = None
            # Final T5 contract, after every relabelling above.
            if obs.get("basis_tier") == "T5":
                value, rng = node.get("quantity_value"), node.get("quantity_range")
                if isinstance(value, (int, float)) and value > 0 and not rng:
                    node["quantity_range"] = {"lower": value * 0.5, "upper": value * 1.5, "unit": node.get("quantity_unit")}
                    node["quantity_value"] = None
                    moves.append({"node_id": nid, "T5_point_to_range": "+/-50% by code"})
                elif value is None and not rng:
                    obs.pop("basis_tier")  # no quantity on this node, so nothing is being estimated
            _fix_quantity(node, nid, moves)
            if node.get("status") == "estimated" and (node.get("quantity_range") or node.get("quantity_value") is not None):
                # QA requires these on every estimate; absence is a labelling gap, not a modelling error.
                filled = {"basis_tier": "T5" if node.get("quantity_range") else "T3", "method": "model_estimate",
                          "derivation": "model estimate; see uncertainty_note", "assumption_id": f"assumption-{nid}",
                          "confidence": 0.5}
                missing = [k for k, v in filled.items() if obs.get(k) in (None, "")]
                for k in missing:
                    obs[k] = filled[k]
                if missing:
                    moves.append({"node_id": nid, "filled_estimate_fields": missing})
    for nodes in _node_lists(operation, payload):
        parents = {n.get("parent_id") for n in nodes if isinstance(n, dict)}
        # Lifecycle flows belong to the lifecycle agent, not to the physical BOM.
        lifecycle = [n for n in nodes if isinstance(n, dict) and n.get("kind") in LIFECYCLE_KINDS
                     and n.get("node_id") not in parents and n.get("parent_id")]
        # With children attached the branch stays, as a physical part (projection rejects process kinds).
        for node in nodes:
            if isinstance(node, dict) and node.get("kind") in LIFECYCLE_KINDS and node.get("node_id") in parents:
                node["kind"] = "component"
                moves.append({"node_id": node.get("node_id"), "kind": "process with children -> component"})
        for node in lifecycle:
            nodes.remove(node)
            observations.pop(node.get("node_id"), None)
            moves.append({"node_id": node.get("node_id"), "removed": f"{node.get('kind')} node left to the lifecycle agent"})
        for node in [n for n in nodes if isinstance(n, dict) and n.pop("_drop_zero", False)]:
            if node.get("node_id") not in parents:  # only childless zero-amount nodes are removed
                nodes.remove(node)
                observations.pop(node.get("node_id"), None)
                moves.append({"node_id": node.get("node_id"), "removed": "zero amount (part judged absent)"})
    if operation == "bom_initial":
        result = payload.get("result") or {}
        for attr in result.get("accounting_attributes") or []:
            if isinstance(attr, dict):
                _fix_quantity(attr, attr.get("attribute_id"), moves)
        nodes = result.get("nodes") or []
        root = result.get("root_node_id")
        depth = _depths(nodes, root)
        deeper = [n for n in nodes if isinstance(n, dict) and (depth.get(n.get("node_id")) or 0) > 1]
        if deeper:
            result["nodes"] = [n for n in nodes if n not in deeper]
            for n in deeper:
                observations.pop(n.get("node_id"), None)
            hint = "Deeper nodes removed from the first-layer call (left to expansion): " + ", ".join(
                str(n.get("name") or n.get("node_id")) for n in deeper)
            result.setdefault("answer_notes", []).append(hint)
            moves.append({"removed_deeper_nodes": [n.get("node_id") for n in deeper]})
    for nodes in _node_lists(operation, payload):
        for node in nodes:
            if isinstance(node, dict) and node.get("node_id") and node.get("parent_id"):
                obs = observations.setdefault(node["node_id"], {})
                if isinstance(obs, dict) and not obs.get("screening_share"):
                    _fill_share(node, obs, total_mass_kg, moves)
    if operation == "bom_initial" and total_mass_kg:
        result = payload.get("result") or {}
        _check_closure(result.get("nodes") or [], result.get("root_node_id"), total_mass_kg, moves, issues, final, "the product")
    if operation == "bom_expand":
        for patch in payload.get("patches") or []:
            parent = (known or {}).get(patch.get("parent_id")) if isinstance(patch, dict) else None
            mass = _mass_kg(parent) if parent else None
            nodes = patch.get("nodes") or [] if isinstance(patch, dict) else []
            if mass:  # no model retry here: a sub-tree rewrite is expensive and the parent bound is known
                _check_closure(nodes, patch.get("parent_id"), (mass[0] + mass[1]) / 2, moves, issues, True, patch.get("parent_id"))
            # Then level by level inside the patch: each node's children must fit in it after any rescale.
            for level in _levels(nodes, patch.get("parent_id") if isinstance(patch, dict) else None):
                for n in level:
                    inner = _mass_kg(n)
                    if inner:
                        _check_closure(nodes, n["node_id"], (inner[0] + inner[1]) / 2, moves, issues, True, n["node_id"])
    from agents.decomposition.bom_contracts import NodeObservation, ScreeningShare
    for nid in list(observations):
        obs = observations[nid]
        if not obs:
            observations.pop(nid)
            continue
        share = obs.get("screening_share") if isinstance(obs, dict) else None
        if isinstance(share, dict) and not share.get("source_ids") and not share.get("assumption_id"):
            share["assumption_id"] = "model-share-no-source"
        if isinstance(share, dict):
            share.setdefault("derivation", "model screening judgment")
            share.setdefault("basis_tier", obs.get("basis_tier") or "T5")
            try:
                ScreeningShare.model_validate(share)
            except Exception:  # noqa: BLE001 - an unusable share is removed, never guessed
                obs.pop("screening_share")
                moves.append({"node_id": nid, "dropped": "invalid screening_share"})
        try:
            NodeObservation.model_validate(obs)
        except Exception:  # noqa: BLE001
            observations.pop(nid)
            moves.append({"node_id": nid, "dropped": "invalid observation"})
    return payload, moves, issues


DECOMPOSITION_NODE_FIELDS = {"node_id", "parent_id", "name", "kind", "status", "quantity_value",
                             "quantity_unit", "quantity_range", "evidence_ids", "uncertainty_note",
                             "lifecycle_stage", "notes"}


def focus_sources(sources, query, limit=5000):
    """Keep each source's opening and the lines mentioning the queried item (bounded prompt size)."""
    terms = {w for w in re.findall(r"[^\W_]{3,}", str(query).casefold())} - {"the", "and", "for", "with"}
    out = []
    for s in sources:
        text = str(s.get("text") or "")
        if len(text) <= limit:
            out.append(s)
            continue
        kept, size = [text[:800]], 800
        for line in text[800:].splitlines():
            if size >= limit:
                break
            if any(t in line.casefold() for t in terms):
                kept.append(line)
                size += len(line)
        out.append({**s, "text": "\n".join(kept), "text_focused": True})
    return out


STABLE_FIRST = ["task", "request", "functional_unit", "system_boundary", "policy", "mode", "reviewer_condition",
                "public_evidence", "evidence", "obligations"]


def cache_friendly(body):
    """The same JSON content, with the parts shared across calls in front so providers can reuse a cached prefix."""
    def ordered(value):
        if isinstance(value, dict):
            return {k: ordered(value[k]) for k in sorted(value)}
        return [ordered(v) for v in value] if isinstance(value, list) else value
    keys = sorted(body, key=lambda k: (STABLE_FIRST.index(k) if k in STABLE_FIRST else len(STABLE_FIRST), k))
    return json.dumps({k: ordered(body[k]) for k in keys}, ensure_ascii=False, default=str)


def fit_sources(sources, query, total=40000, per_source=6000, key="text"):
    """The task's own sources whole, then the retrieved ones most about the query within a shared total."""
    terms = {w for w in re.findall(r"[^\W_]{4,}", str(query).casefold())}
    kept = [s for s in sources if s.get("kind") == "evidence"]
    named = [{**s, "text": s.get(key) or ""} for s in sources if s.get("kind") != "evidence"]
    named.sort(key=lambda s: -sum(t in s["text"].casefold() for t in terms))
    used = 0
    for source in focus_sources(named, query, per_source):
        text = source.pop("text")[:per_source]
        if used + len(text) > total:
            break
        used += len(text)
        kept.append({**source, key: text})
    return kept


def validate_dropping_extras(schema, payload):
    """Validate; fields the contract does not have are removed rather than costing the reply. Returns (parsed, payload, dropped)."""
    dropped = []
    while True:
        try:
            return schema.model_validate(payload), payload, dropped
        except Exception as exc:  # noqa: BLE001 - anything but unknown fields goes back to the caller
            extras = [e["loc"] for e in exc.errors() if e.get("type") == "extra_forbidden"] if hasattr(exc, "errors") else []
            if not extras:
                raise
            payload = json.loads(json.dumps(payload, default=str))
            for loc in extras:
                target = payload
                for key in loc[:-1]:
                    target = target[key]
                target.pop(loc[-1], None)
                dropped.append("/".join(str(p) for p in loc))


def repair_instruction(errors, previous, compact=False):
    shown = errors[:25]
    text = (("Your previous reply needs correcting. Fix ONLY these problems and return the corrected table in the same format.\nProblems:\n- "
             if compact else
             "Your previous JSON was rejected. Fix ONLY these problems and return the COMPLETE corrected JSON "
             "in the same response schema. Estimate fields (basis_tier, method, derivation, confidence, "
             "assumption_id, source_ids, screening_share) belong in observations[node_id], not on nodes.\nProblems:\n- ")
            + "\n- ".join(shown))
    if len(errors) > len(shown):
        text += f"\n- ... and {len(errors) - len(shown)} more of the same kinds"
    return text + "\nPrevious JSON:\n" + json.dumps(previous, ensure_ascii=False, default=str)[:20000]


def validation_messages(exc):
    if hasattr(exc, "errors"):
        try:
            return [f"{'/'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg')}" for e in exc.errors()]
        except Exception:  # noqa: BLE001 - fall back to the plain message
            pass
    return [str(exc)[:500]]
