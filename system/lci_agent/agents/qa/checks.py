"""Zero-model-cost checks and provenance-based issue routing."""
from __future__ import annotations

from collections import defaultdict
from math import isclose
import re

from agents.decomposition.bom_contracts import NodeObservation
from agents.decomposition.bom_rules import high_impact, screening_upper
from agents.decomposition.merge import ancestor_path, child_index, validate_result_constraints
from agents.estimation_protocol import QuantityEstimate, check_mass_closure, convert_estimate, fingerprint

from .contracts import QAIssue, QAReviewPolicy, RepairRoute, ReviewDocument

LCI_TABLES = ("product_structure", "foreground_processes", "exchanges", "relations", "activity_descriptors")
LCI_ISSUES = {"lifecycle", "material_process", "purchased_transport", "packaging_waste"}
MASS_KINDS = {"product", "assembly", "component", "material", "waste"}
MASS_UNITS = {"kg", "g", "mg", "t"}
from agents.lci_invariants import OUTSIDE_PRODUCT_MASS  # one definition for the rules, the reply check and the review


def row_id(row):
    for key in ("node_id", "exchange_id", "relation_id", "descriptor_id"):
        value = row.get(key) if isinstance(row, dict) else getattr(row, key, None)
        if value is not None:
            return value
    raise ValueError("LCI object has no stable ID")


def object_ids(document):
    ids = {n.node_id for n in document.bom.nodes}
    if document.lci:
        ids.update(row_id(r) for table in LCI_TABLES for r in getattr(document.lci, table))
    return ids


def owner_of(document, node_id):
    record = next((r for r in document.bom.node_records if r.node_id == node_id), None)
    if record and record.subagent_id:
        return record.subagent_id
    return document.object_owners.get(node_id, document.producer_id)


def make_issue(document, node_ids, issue_type, summary, *, origin="program", severity="error",
               check_key="", certainty="confirmed", obligation_id=None, details=None):
    node_ids = sorted(set(node_ids))
    owners = {owner_of(document, n) for n in node_ids}
    owner = next(iter(owners)) if len(owners) == 1 else document.producer_id
    key = [issue_type, node_ids, check_key, obligation_id]
    return QAIssue(issue_id="qa:" + fingerprint(key)[:20], node_ids=node_ids,
        issue_type=issue_type, severity=severity, summary=summary, owner=owner,
        origin=origin, check_key=check_key, certainty=certainty,
        obligation_id=obligation_id, details=details or {})


def numeric_quantity(value, unit, interval=None):
    """Arithmetic projection only. This does not promote an estimate's evidence tier."""
    if not unit or (value is None and interval is None):
        return None
    try:
        return QuantityEstimate(value=value, unit=unit, range=interval,
            basis_tier="T3", method="qa_arithmetic_input",
            derivation_or_source="Current structured quantity; provenance is checked separately.",
            confidence="low", assumption_id="qa:arithmetic-only")
    except ValueError:
        return None


def node_quantity(node):
    interval = node.quantity_range
    return numeric_quantity(node.quantity_value,
        node.quantity_unit or (interval.unit if interval else None),
        interval.model_dump() if interval else None)


def quantities_agree(left, right):
    try:
        a, b = left.interval(), convert_estimate(right, left.unit).interval()
    except ValueError:
        return False
    return isclose(a.lower, b.lower, rel_tol=1e-9, abs_tol=1e-12) and isclose(a.upper, b.upper, rel_tol=1e-9, abs_tol=1e-12)


def deterministic_checks(request, evidence, document: ReviewDocument, mode, policy: QAReviewPolicy):
    bom = document.bom
    allowed = {a.evidence_id for a in evidence.artifacts}
    nodes = {n.node_id: n for n in bom.nodes}
    records = {r.node_id: r for r in bom.node_records}
    children = child_index(bom)
    issues, observations = [], {"mass_closure": {}}
    cutoff_bounds = {}
    if bom.root_node_id in nodes:
        from agents.decomposition.estimation import BOMEstimationBridge
        from agents.estimation_protocol import EstimationProtocol
        bridge = BOMEstimationBridge(EstimationProtocol())
        try:
            allowed.update(s.source_id for s in bridge.context(
                request, bom, nodes[bom.root_node_id], evidence, None).evidence)
        except ValueError:
            pass  # Missing root dimension is checked below, not silently filled.

    def add(ids, kind, summary, **kw):
        issues.append(make_issue(document, ids, kind, summary, **kw))

    if bom.case_id != request.case_id or (document.lci and document.lci.case_id != request.case_id):
        add([bom.root_node_id], "infrastructure", "Result belongs to a different public task.")
    if document.functional_unit.strip() != request.functional_unit.strip():
        add([bom.root_node_id], "functional_unit", "Reported functional unit differs from the task.")
    for item in validate_result_constraints(bom, allowed_evidence_ids=allowed):
        kind = ("missing_basis" if "evidence" in item.code else
                "unit" if "unit" in item.code else "hierarchy")
        # Equal names alone do not prove double accounting (e.g. two real screws).
        conditional = item.code == "duplicate_accounting_node"
        add([item.node_id or bom.root_node_id], kind, item.message, check_key=item.code,
            severity="warning" if conditional else "error",
            certainty="conditional" if conditional else "confirmed")
    if len(records) != len(bom.node_records) or set(records) != set(nodes):
        add([bom.root_node_id], "hierarchy", "Every BOM node needs exactly one provenance record.",
            check_key="node_records")
    for node_id, node in nodes.items():
        record = records.get(node_id)
        if record is None:
            continue
        path = [n.node_id for n in ancestor_path(bom, node_id)]
        if record.parent_id != node.parent_id or record.depth != len(path) - 1 or record.path != path:
            add([node_id], "hierarchy", "Provenance parent/path/depth disagrees with the tree.", check_key="provenance_path")
        if record.depth > bom.policy.max_depth:
            add([node_id], "stop", "Depth exceeds the declared policy limit.", check_key="max_depth")
        source_ids = set(node.evidence_ids) | set(record.quantity.source)
        if source_ids - allowed:
            add([node_id], "missing_basis", "Quantity cites a source outside delivered public evidence.", check_key="source_binding")
        disclosed = allowed | {record.quantity.assumption_id, record.proxy_assumption_id}
        if set(record.evidence_or_assumption) - disclosed:
            add([node_id], "missing_basis", "Evidence/assumption references have no matching public source or declaration.", check_key="disclosure_binding")
        if not source_ids and not record.quantity.assumption_id:
            add([node_id], "missing_basis", "Use the estimation protocol and disclose the assumption; unknown is not zero.")
        quantity = node_quantity(node)
        if quantity is None:
            add([node_id], "quantity", "Quantity is missing or not a finite bounded estimate; invoke T1–T5.", check_key="missing_quantity")
        if record.quantity.basis_tier == "T5":
            q = record.quantity
            if q.range is None or q.range.upper is None or q.range.lower is None or q.range.lower >= q.range.upper or q.value is not None or q.source:
                add([node_id], "missing_basis", "T5 requires only a bounded non-degenerate interval, without factual source IDs.", check_key="t5_contract")
            upper = screening_upper(node, NodeObservation(), request)
            upper = max(upper or 0, record.screening_share_upper or 0) if upper is not None or record.screening_share_upper is not None else None
            if upper is None or upper >= policy.estimation.high_share_threshold:
                add([node_id], "high_share_t5", "High or unbounded share has only T5 support; needs recheck.", severity="warning")
        if node.status.value == "estimated":
            q = record.quantity
            if not all([q.basis_tier, q.method, q.derivation, q.assumption_id]) or q.confidence is None:
                add([node_id], "missing_basis", "Estimated quantity lacks A4 tier/method/derivation/confidence/assumption fields.", check_key="estimation_fields")
        q = record.quantity
        recorded = numeric_quantity(q.value, q.unit, q.range.model_dump() if q.range else None)
        if quantity and recorded and not quantities_agree(quantity, recorded):
            add([node_id], "quantity", "Node quantity and provenance quantity differ.", check_key="stale_quantity_record")
        if quantity and recorded is None:
            add([node_id], "missing_basis", "Numeric node lacks a usable provenance quantity.", check_key="missing_quantity_record")
        if record.status == "stopped" and record.candidate_dataset:
            charged_children = [c.node_id for c in children.get(node_id, []) if c.node_id not in document.explanatory_node_ids]
            if charged_children:
                add([node_id, *charged_children], "double_counting",
                    "Dataset-stopped parent still has additive child nodes; mark explanatory scope or revise the stop.", check_key="dataset_children")
        if record.reason_code in {"database_applicable", "database_proxy"} and not record.candidate_dataset:
            add([node_id], "stop", "Database stop/proxy lacks a candidate record reference.", check_key="missing_candidate")
        if record.status == "truncated":
            upper = screening_upper(node, NodeObservation(), request)
            upper = max(upper or 0, record.screening_share_upper or 0) if upper is not None or record.screening_share_upper is not None else None
            cutoff_bounds[node_id] = upper
            if upper is None or upper >= bom.policy.c or high_impact(node, NodeObservation(), bom.policy):
                add([node_id], "cutoff", "Cutoff is unsupported by the upper share bound or is exempt.")
    cutoff = sum(u for u in cutoff_bounds.values() if u is not None)
    observations["cutoff"] = {"upper_total": cutoff if all(u is not None for u in cutoff_bounds.values()) else None,
                              "known_upper_sum": cutoff, "unknown_node_ids": [n for n, u in cutoff_bounds.items() if u is None]}
    if cutoff > bom.policy.max_truncated_upper + 1e-12:
        add([r.node_id for r in records.values() if r.status == "truncated"], "cutoff", "Cumulative cutoff upper bound exceeds policy.", check_key="cumulative")
    for parent, group in children.items():
        if parent not in nodes or nodes[parent].kind.value not in MASS_KINDS:
            continue
        # A code-made remainder is derived from its siblings and rebuilt after any change to them.
        mass_nodes = [c for c in group if c.kind.value in MASS_KINDS and not c.node_id.endswith(".remainder")]
        if not mass_nodes:
            continue
        parent_q = node_quantity(nodes[parent])
        if parent == bom.root_node_id and request.total_mass_kg is not None:
            parent_q = numeric_quantity(request.total_mass_kg, "kg")
            # The stated product mass does not include what ships around the product.
            mass_nodes = [c for c in mass_nodes if not OUTSIDE_PRODUCT_MASS.search(c.name.casefold())]
            if not mass_nodes:
                continue
        check = check_mass_closure(parent_q, {c.node_id: node_quantity(c) for c in mass_nodes}, policy=policy.estimation)
        observations["mass_closure"][parent] = check.model_dump(mode="json")
        if check.status == "not_evaluated":
            add([c.node_id for c in mass_nodes], "mass_closure", "Mass closure is not evaluated; obtain the missing mass basis through estimation.",
                check_key=parent + ":unassessed", severity="warning", certainty="conditional",
                details={"parent_id": parent, "closure": check.model_dump(mode="json")})
        if check.status == "violation":
            by_owner = defaultdict(list)
            for child in mass_nodes:
                by_owner[owner_of(document, child.node_id)].append(child.node_id)
            # Children over the parent cannot be right; children under it only mean the split is partial.
            total = check.child_sum_range_kg or check.known_child_sum_range_kg
            over = total is not None and total.lower > check.parent_range_kg.upper + check.tolerance_kg
            for ids in by_owner.values():
                add(ids, "mass_closure", "Child quantities violate the parent mass interval." if over
                    else "Children cover only part of the parent mass.", check_key=parent,
                    severity="error" if over else "warning",
                    details={"parent_id": parent, "closure": check.model_dump(mode="json")})
    root_q = node_quantity(nodes[bom.root_node_id]) if bom.root_node_id in nodes else None
    # A root of "1 item" is the functional unit, not a mass to compare with the stated total.
    if request.total_mass_kg is not None and root_q is not None and str(root_q.unit).lower() in MASS_UNITS:
        check = check_mass_closure(numeric_quantity(request.total_mass_kg, "kg"),
            {bom.root_node_id: root_q}, policy=policy.estimation)
        observations["public_root_mass"] = check.model_dump(mode="json")
        if check.status == "violation":
            add([bom.root_node_id], "quantity", "Root mass conflicts with the public task total.", check_key="public_root_mass")
    all_ids = object_ids(document)
    if set(document.explanatory_node_ids) - all_ids:
        add([bom.root_node_id], "hierarchy", "Explanatory scope references absent objects.", check_key="explanation_binding")
    for node_id, estimate in document.estimates.items():
        if node_id not in all_ids or set(estimate.source_ids) - allowed:
            add([node_id if node_id in all_ids else bom.root_node_id], "missing_basis", "LCI estimate/source binding is outside the current public result.", check_key="estimate_binding")
    for node_id, coverage in document.dataset_coverage.items():
        if node_id not in all_ids or set(coverage) - all_ids:
            add([bom.root_node_id], "hierarchy", "Dataset coverage must refer to existing accounting objects.", check_key="coverage_binding")
        overlap = set(coverage) - set(document.explanatory_node_ids)
        if overlap:
            add([node_id, *sorted(overlap)], "double_counting", "Dataset coverage overlaps separately additive inventory objects.", check_key="lci_dataset_overlap")
    if mode == "lci_review":
        _lci_checks(document, allowed, add, observations, policy)
    return list({i.issue_id: i for i in issues}.values()), observations


def _lci_checks(document, allowed, add, observations, policy):
    lci = document.lci
    if lci is None:
        add([document.bom.root_node_id], "lifecycle", "No structured LCI was delivered to checkpoint 2.", check_key="missing_lci")
        return
    records = {r.node_id: r for r in document.bom.node_records}
    for table in LCI_TABLES:
        for row in getattr(lci, table):
            rid = row_id(row)
            if set(row.evidence_ids) - allowed:
                add([rid], "missing_basis", "LCI object cites evidence outside the delivered bundle.", check_key="lci_source")
            record = records.get(rid)
            if (not row.evidence_ids and not row.uncertainty_ids and rid not in document.estimates
                    and not (record and record.quantity.assumption_id)):
                add([rid], "missing_basis", "LCI object needs evidence or a disclosed assumption.", check_key="lci_basis")
    for exchange in lci.exchanges:
        q, rid = exchange.quantity, exchange.exchange_id
        if q.state.value == "unknown":
            add([rid], "quantity", "LCI quantity requires the estimation protocol.", check_key="lci_quantity")
        unit = (q.unit or "").casefold()
        units = {"energy": {"j", "kj", "mj", "gj", "wh", "kwh"},
                 "transport": {"tkm", "t*km", "kg*km", "kgkm", "tonne kilometer"}}
        if exchange.exchange_type in units and unit and unit not in units[exchange.exchange_type]:
            add([rid], "unit", "Flow unit is not a supported unit of its declared dimension.", check_key="lci_unit")
        estimate = document.estimates.get(rid)
        if estimate is not None:
            quantity = numeric_quantity(float(q.value) if q.value is not None else None, q.unit,
                {"lower": float(q.minimum), "upper": float(q.maximum), "unit": q.unit}
                if q.minimum is not None and q.maximum is not None else None)
            if quantity is None or not quantities_agree(quantity, estimate):
                add([rid], "quantity", "LCI estimate disagrees with the actual exchange quantity.", check_key="stale_lci_estimate")
    # Only declared relations are used; no invented packaging/waste yield or loss.
    quantities = {e.exchange_id: numeric_quantity(
        float(e.quantity.value) if e.quantity.value is not None else None, e.quantity.unit,
        {"lower": float(e.quantity.minimum), "upper": float(e.quantity.maximum), "unit": e.quantity.unit}
        if e.quantity.minimum is not None and e.quantity.maximum is not None else None) for e in lci.exchanges}
    for relation in lci.relations:
        if relation.relation_type.value == "equivalent_to" and relation.subject_id in quantities and relation.object_id in quantities:
            check = check_mass_closure(quantities[relation.subject_id], {relation.object_id: quantities[relation.object_id]}, policy=policy.estimation)
            observations.setdefault("declared_equivalent_mass", {})[relation.relation_id] = check.model_dump(mode="json")
            if check.status == "violation":
                add([relation.subject_id, relation.object_id], "packaging_waste", "Declared equivalent flows have inconsistent mass.", check_key=relation.relation_id)


def route_issue(issue, document, *, lifecycle_available=False):
    if issue.issue_type == "first_layer_omission":
        role, target = "main_agent", document.producer_id
    elif issue.issue_type in {"stop", "cutoff"} or issue.check_key == "dataset_children":
        role, target = "database_judge", "database_judge"
    elif issue.issue_type in LCI_ISSUES or any(n not in {b.node_id for b in document.bom.nodes} for n in issue.node_ids):
        role, target = "lifecycle_agent", "lifecycle_agent"
    else:
        role = "main_agent" if issue.owner == document.producer_id else "bom_subagent"
        target = issue.owner
    return RepairRoute(issue_id=issue.issue_id, owner=issue.owner, target=target, role=role,
        allowed_node_ids=list(issue.node_ids),
        new_node_ids=["qa-add-" + fingerprint(issue.issue_id)[:16]] if issue.issue_type == "first_layer_omission" else [],
        dependency="A6 lifecycle repair interface is not supplied" if role == "lifecycle_agent" and not lifecycle_available else None)
