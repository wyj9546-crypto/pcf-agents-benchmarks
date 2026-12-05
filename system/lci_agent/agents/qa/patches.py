"""Transactional local edits. Ownership and the unchanged complement are enforced."""
from __future__ import annotations

from collections import defaultdict

from agents.decomposition.bom_contracts import DispatchRule, NodeObservation
from agents.decomposition.bom_rules import dispatch_reasons, screening_upper
from agents.decomposition.merge import validate_graph
from agents.estimation_protocol import fingerprint

from .checks import LCI_TABLES, object_ids, row_id
from .contracts import DiffResult, RepairPatch, ReviewDocument


def version(document):
    return fingerprint(document.model_dump(mode="json"))


def _objects(document):
    objects = defaultdict(dict)
    for node in document.bom.nodes:
        objects[node.node_id]["bom_node"] = node.model_dump(mode="json")
    for record in document.bom.node_records:
        objects[record.node_id]["bom_record"] = record.model_dump(mode="json")
    for key, estimate in document.estimates.items():
        objects[key]["estimate"] = estimate.model_dump(mode="json")
    for key, coverage in document.dataset_coverage.items():
        objects[key]["dataset_coverage"] = coverage
    for key in document.explanatory_node_ids:
        objects[key]["explanatory"] = True
    if document.lci:
        for table in LCI_TABLES:
            for row in getattr(document.lci, table):
                objects[row_id(row)][table] = row.model_dump(mode="json")
    return dict(objects)


def _interval(node):
    if node.quantity_range is not None:
        return node.quantity_range.lower, node.quantity_range.upper
    return (node.quantity_value, node.quantity_value) if node.quantity_value is not None else None


def _vaguer(old, new):
    """A repair may correct an amount, not dissolve it into an uninformative range."""
    before, after = _interval(old), _interval(new)
    if before is None or after is None or str(old.quantity_unit or "") != str(new.quantity_unit or old.quantity_unit or ""):
        return False
    if before[0] > 0 and after[0] <= 0:
        return True
    middle = (before[0] + before[1]) / 2
    return after[1] - after[0] > 3 * max(before[1] - before[0], .2 * middle)


def scope_patch(document, patch: RepairPatch, route, issue):
    """Keep what the route authorizes. Models echo the whole document; that echo must not sink a valid fix."""
    allowed = set(route.allowed_node_ids) | set(route.new_node_ids)
    records = {r.node_id: r for r in document.bom.node_records}
    original_nodes = {n.node_id: n for n in document.bom.nodes}
    judge = route.role == "database_judge"

    def record(r):
        old = records.get(r.node_id)
        if old is None:
            return r
        keep = {"subagent_id": old.subagent_id}
        if not judge:
            keep.update({k: getattr(old, k) for k in ("status", "reason_code", "candidate_dataset", "screening_share_upper")})
        return r.model_copy(update=keep)

    def synced(r, node):
        """A changed node amount carries into its provenance record, which the model rarely resends."""
        data = r.model_dump(mode="python")
        data["quantity"].update(value=node.quantity_value, unit=node.quantity_unit or data["quantity"]["unit"],
                                range=node.quantity_range.model_dump() if node.quantity_range else None)
        return type(r).model_validate(data)

    def added_record(node):
        """A part QA adds starts as work for the main coordinator; the model need not write its bookkeeping."""
        root = records[document.bom.root_node_id]
        data = root.model_dump(mode="python")
        data.update(node_id=node.node_id, parent_id=document.bom.root_node_id, path=[*root.path, node.node_id], depth=root.depth + 1,
                    status="needs_expansion", reason_code="qa_first_layer_addition", candidate_dataset=[],
                    subagent_id=document.producer_id, incomplete=False)
        return synced(type(root).model_validate(data), node)

    observations = patch.observations
    new_ids = list(route.new_node_ids)
    fresh = [n for n in patch.bom_nodes if n.node_id not in original_nodes]
    if new_ids and fresh:  # the model rarely keeps the preallocated id; only one part is authorized
        old_id = fresh[0].node_id
        added = fresh[0].model_copy(update={"node_id": new_ids[0], "parent_id": document.bom.root_node_id})
        patch = patch.model_copy(update={"bom_nodes": [added, *[n for n in patch.bom_nodes if n.node_id in original_nodes]],
                                         "bom_records": [r for r in patch.bom_records if r.node_id in original_nodes]})
        observations = {new_ids[0] if k == old_id else k: v for k, v in observations.items()}

    # Status is bookkeeping: a repair changes amounts, it does not claim evidence it has not cited.
    nodes = [n if n.node_id not in original_nodes or n.evidence_ids else n.model_copy(update={"status": original_nodes[n.node_id].status})
             for n in patch.bom_nodes if n.node_id in allowed and not (judge and n.node_id in original_nodes)]
    kept = {r.node_id: record(r) for r in patch.bom_records if r.node_id in allowed}
    for node in nodes:
        base = kept.get(node.node_id) or records.get(node.node_id)
        kept[node.node_id] = synced(base, node) if base is not None else added_record(node)

    return patch.model_copy(update={
        "base_version": version(document),
        "issue_ids": [route.issue_id],
        "bom_nodes": nodes,
        "bom_records": list(kept.values()),
        "lci_rows": [p for p in patch.lci_rows if p.object_id in allowed],
        "estimates": {k: v for k, v in patch.estimates.items() if k in allowed},
        "observations": {k: v for k, v in observations.items() if k in allowed and k not in original_nodes},
        "database_decisions": {k: v for k, v in patch.database_decisions.items() if k in allowed},
        "dataset_coverage": {k: v for k, v in patch.dataset_coverage.items() if k in allowed},
        "functional_unit": patch.functional_unit if issue.issue_type == "functional_unit" else None,
        "explanatory_node_ids": patch.explanatory_node_ids if issue.issue_type == "double_counting" else None,
    })


def apply_local_patch(document, patch: RepairPatch, route, issue, *, request, delivered_catalog_ids=()):
    errors = []
    before = _objects(document)
    allowed = set(route.allowed_node_ids)
    additions = set(route.new_node_ids)
    if patch.base_version != version(document):
        errors.append("stale_base_version")
    if patch.issue_ids != [route.issue_id]:
        errors.append("issue_scope_mismatch")
    entries = [*(n.node_id for n in patch.bom_nodes), *(r.node_id for r in patch.bom_records),
               *(p.object_id for p in patch.lci_rows), *patch.estimates, *patch.observations,
               *patch.database_decisions, *patch.dataset_coverage]
    unauthorized = set(entries) - allowed - additions
    if unauthorized:
        errors.append("unauthorized_object_update")
    for collection in (patch.bom_nodes, patch.bom_records):
        if len({r.node_id for r in collection}) != len(collection):
            errors.append("duplicate_patch_id")
    if len({(p.table, p.object_id) for p in patch.lci_rows}) != len(patch.lci_rows):
        errors.append("duplicate_lci_patch_id")
    original_nodes = {n.node_id: n for n in document.bom.nodes}
    original_records = {r.node_id: r for r in document.bom.node_records}
    new_nodes = {n.node_id: n for n in patch.bom_nodes if n.node_id not in original_nodes}
    new_records = {r.node_id: r for r in patch.bom_records if r.node_id not in original_records}
    if set(new_nodes) != set(new_records) or set(new_nodes) - additions:
        errors.append("new_nodes_need_scoped_provenance")
    if patch.observations.keys() - new_nodes.keys():
        errors.append("observations_only_for_new_nodes")
    for node in new_nodes.values():
        if node.parent_id != document.bom.root_node_id or route.role != "main_agent":
            errors.append("only_main_can_add_first_layer_nodes")
    if route.role == "database_judge" and any(n.node_id not in original_nodes or n != original_nodes[n.node_id] for n in patch.bom_nodes):
        errors.append("database_judge_cannot_rewrite_physical_quantities")
    for record in patch.bom_records:
        original = original_records.get(record.node_id)
        if original and record.subagent_id != original.subagent_id:
            errors.append("creator_is_immutable")
        if original and route.role == "database_judge" and record.quantity != original.quantity:
            errors.append("database_judge_cannot_rewrite_physical_quantities")
        if original and any(getattr(original, k) != getattr(record, k) for k in
                            ("status", "reason_code", "candidate_dataset", "screening_share_upper")):
            if route.role != "database_judge":
                errors.append("stop_and_cutoff_changes_need_database_judge")
        if record.node_id in new_nodes:
            if record.subagent_id != document.producer_id or record.status != "needs_expansion" or record.candidate_dataset:
                errors.append("new_node_must_return_to_main_dispatch")
        elif original and route.role == "database_judge" and record.status in {"stopped", "proxy"}:
            if not record.candidate_dataset or set(record.candidate_dataset) - set(delivered_catalog_ids):
                errors.append("candidate_record_not_read")
            decision = patch.database_decisions.get(record.node_id)
            if (decision is None or decision.action != ("stop" if record.status == "stopped" else "proxy")
                    or set(decision.candidate_ids) != set(record.candidate_dataset)
                    or not all(decision.compatibility.get(k) is True for k in
                               ("identity", "unit", "geography", "technology", "boundary"))):
                errors.append("database_applicability_not_justified")
            elif record.status == "stopped" and not decision.granularity_met:
                errors.append("database_granularity_not_met")
            elif record.status == "proxy" and (not decision.proxy_disclosure or record.proxy_disclosure != decision.proxy_disclosure):
                errors.append("proxy_disclosure_missing")
    for node in patch.bom_nodes:
        if node.node_id in original_nodes and _vaguer(original_nodes[node.node_id], node):
            errors.append("repair_made_quantity_vaguer")
    if patch.functional_unit is not None:
        if issue.issue_type != "functional_unit" or patch.functional_unit != request.functional_unit:
            errors.append("functional_unit_outside_scope")
    if patch.explanatory_node_ids is not None:
        changed_explanation = set(patch.explanatory_node_ids) ^ set(document.explanatory_node_ids)
        unauthorized |= changed_explanation - allowed
        if changed_explanation and issue.issue_type != "double_counting":
            errors.append("explanatory_scope_not_authorized")
    if errors or unauthorized:
        return document, DiffResult(accepted=False, unauthorized_node_ids=sorted(unauthorized), errors=errors)

    data = document.model_dump(mode="python")
    for name, updates in (("nodes", patch.bom_nodes), ("node_records", patch.bom_records)):
        replacements = {r.node_id: r.model_dump(mode="python") for r in updates}
        data["bom"][name] = [replacements.pop(r["node_id"], r) for r in data["bom"][name]] + list(replacements.values())
    for row in patch.lci_rows:
        if data["lci"] is None or row.object_id not in {row_id(r) for r in data["lci"][row.table]}:
            errors.append("lifecycle_addition_requires_A6_interface")
            continue
        if row_id(row.replacement) != row.object_id:
            errors.append("replacement_id_changed")
        data["lci"][row.table] = [row.replacement if row_id(r) == row.object_id else r for r in data["lci"][row.table]]
    data["estimates"].update({k: v.model_dump() for k, v in patch.estimates.items()})
    data["dataset_coverage"].update(patch.dataset_coverage)
    if patch.functional_unit is not None:
        data["functional_unit"] = patch.functional_unit
    if patch.explanatory_node_ids is not None:
        data["explanatory_node_ids"] = patch.explanatory_node_ids
    try:
        candidate = ReviewDocument.model_validate(data)
    except (ValueError, TypeError) as exc:
        errors.append("invalid_result_contract:" + type(exc).__name__)
        return document, DiffResult(accepted=False, errors=errors)
    errors.extend(i.code for i in validate_graph(candidate.bom) if i.severity == "error")
    if any(r.depth > candidate.bom.policy.max_depth for r in candidate.bom.node_records):
        errors.append("max_depth_exceeded")
    after = _objects(candidate)
    changed = sorted(k for k in before if before[k] != after.get(k))
    added = sorted(set(after) - set(before))
    unauthorized |= (set(changed) - allowed) | (set(added) - additions)
    if unauthorized:
        errors.append("unchanged_complement_diff_failed")
    # All other document fields are absent from the patch schema and copied byte-for-byte.
    diff = DiffResult(accepted=not errors and not unauthorized, changed_node_ids=changed,
        added_node_ids=added, unauthorized_node_ids=sorted(unauthorized), errors=errors)
    return (candidate if diff.accepted else document), diff


def dispatch_new_nodes(request, evidence, document, observations, new_ids):
    """Return coordinator handoffs, using A3's runtime-only conditions and K cap.

    QA never starts a worker. Unselected nodes remain with the main coordinator.
    """
    policy = document.bom.policy
    nodes = {n.node_id: n for n in document.bom.nodes}
    candidates, decisions = [], []
    for node_id in new_ids:
        node = nodes[node_id]
        observation = observations.get(node_id, NodeObservation())
        upper = screening_upper(node, observation, request)
        reasons = dispatch_reasons(node, observation, upper, evidence, policy)
        eligible = (policy.dispatch_rule == DispatchRule.ALL or len(reasons) >= policy.minimum_score)
        eligible = eligible and policy.dispatch_rule != DispatchRule.NONE and policy.K > 0
        decision = {"node_ids": [node_id], "reason_codes": reasons, "share_upper": upper,
                    "eligible": eligible, "selected": False, "owner": document.producer_id,
                    "can_dispatch_subagents": False}
        decisions.append(decision)
        if eligible:
            candidates.append((decision, observation))
    groups = {}
    for item, obs in candidates:
        small = item["share_upper"] is not None and item["share_upper"] < policy.x
        key = obs.category if policy.group_small_nodes and small and obs.category else item["node_ids"][0]
        if key in groups:
            groups[key]["node_ids"].extend(item["node_ids"])
            groups[key]["share_upper"] += item["share_upper"]
        else:
            groups[key] = {**item, "node_ids": list(item["node_ids"])}
    ranked = sorted(groups.values(), key=lambda g: (-(g["share_upper"] if g["share_upper"] is not None else 1), g["node_ids"][0]))
    remaining = max(0, policy.K - document.bom.run_audit.subagent_tasks)
    selected = {n for group in ranked[:remaining] for n in group["node_ids"]}
    for decision in decisions:
        decision["selected"] = bool(set(decision["node_ids"]) & selected)
        decision["task_group_ids"] = [group["node_ids"] for group in ranked[:remaining]
                                      if set(group["node_ids"]) & set(decision["node_ids"])]
        decision["next_actor"] = "bom_subagent" if decision["selected"] else document.producer_id
        decision["status"] = "pending_main_dispatch"
    return decisions
