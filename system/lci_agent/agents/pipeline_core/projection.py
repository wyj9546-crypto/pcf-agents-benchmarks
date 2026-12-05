"""Deterministic, reference-free LCI projections with quantity provenance sidecars."""
from __future__ import annotations

from agents.estimation_protocol import QuantityEstimate
from agents.lci_invariants import fit_category, safe_id, standard_unit
from agents.pipeline_core.config import digest
from agents.qa.contracts import ReviewDocument
from datamodel.schemas.lci_scoring import AnswerV2
from datamodel.schemas.inventory.common import make_relation_id
from datamodel.schemas.inventory.graph import ForegroundLCIAnswer


def quantity(value=None, unit=None, interval=None):
    if value is not None and unit:
        return {"state": "point", "value": value, "unit": unit}
    if interval is not None:
        d = interval.model_dump() if hasattr(interval, "model_dump") else interval
        if d.get("lower") is not None and d.get("upper") is not None:
            return {"state": "range", "minimum": d["lower"], "maximum": d["upper"], "unit": d["unit"]}
    return {"state": "unknown", "note": "quantity unavailable in current structured result", "unit": unit}


def quantity_of(e):
    return quantity(e.value, e.unit, e.range)


def estimates_from_bom(bom):
    estimates = {}
    for r in bom.node_records:
        q = r.quantity
        if not (q.basis_tier and q.unit and q.method and q.assumption_id and (q.derivation or q.source)):
            continue
        try:
            estimates[r.node_id] = QuantityEstimate(value=q.value, unit=q.unit, range=q.range,
                basis_tier=q.basis_tier, method=q.method, derivation_or_source=q.derivation or ";".join(q.source),
                confidence="high" if (q.confidence or 0) >= .8 else "medium" if (q.confidence or 0) >= .5 else "low",
                assumption_id=q.assumption_id, source_ids=q.source)
        except ValueError:
            # Leave the defect visible for QA; no invented provenance upgrade.
            continue
    return estimates


def make_document(bom, functional_unit, lifecycle=None, previous=None):
    estimates = estimates_from_bom(bom)
    owners = {r.node_id: r.subagent_id or "main_agent" for r in bom.node_records}
    doc = ReviewDocument(bom=bom, functional_unit=functional_unit, estimates=estimates, object_owners=owners)
    if previous is not None:
        bom_ids = {n.node_id for n in bom.nodes}
        # QA changes to additive/explanatory scope survive a lifecycle rebuild.
        doc.explanatory_node_ids = [nid for nid in previous.explanatory_node_ids if nid in bom_ids]
        doc.dataset_coverage = {nid: [x for x in group if x in bom_ids]
            for nid, group in previous.dataset_coverage.items() if nid in bom_ids}
    if lifecycle is None:
        return doc
    structures, processes, exchanges, relations = [], [], [], []
    records = {r.node_id: r for r in bom.node_records}
    # A material that was decomposed further is a composite part, not a terminal material.
    has_children = {n.parent_id for n in bom.nodes if n.parent_id}
    def relation(kind, subject, obj):
        relations.append({"relation_id": make_relation_id(kind, subject, obj),
                          "relation_type": kind, "subject_id": subject, "object_id": obj})
    for n in bom.nodes:
        if n.kind.value not in {"product", "assembly", "component", "material"}:
            raise ValueError("BOM contains a lifecycle/process object; cannot silently project it as a component")
        q = records[n.node_id].quantity
        is_material = n.kind.value == "material" and n.node_id not in has_children
        structures.append({"node_id": n.node_id, "name": n.name,
            # Only the root is the product; a nested "product" is a purchased part.
            "node_type": "material" if is_material else "product" if n.kind.value == "product" and not n.parent_id
                else {"assembly": "subsystem"}.get(n.kind.value, "component"),
            "retained_quantity": quantity(q.value, q.unit, q.range)})
        if n.parent_id:
            relation("material_of" if is_material else "component_of", n.node_id, n.parent_id)
    roles = {"manufacturing": "manufacturing", "upstream_transport": "transport",
        "distribution_transport": "transport", "packaging": "packaging", "use": "use", "end_of_life": "treatment"}
    # Stage calls name their objects independently; the answer needs one namespace with the BOM.
    used, renamed, gaps = {n.node_id for n in bom.nodes}, {}, []
    for p in lifecycle.processes:
        pid = safe_id(p["process_id"], used)
        renamed.setdefault(p["process_id"], pid)
        processes.append({"node_id": pid, "name": p["name"], "stage": p["stage"],
                          "role": roles[p["stage"]], "granularity": "lifecycle_supplement"})
        doc.object_owners[pid] = p["owner"]
    categories = {"energy": ("energy", "energy", "input"),
        "auxiliary_material": ("material", "auxiliary_material", "input"),
        "manufacturing_loss": ("waste", "waste", "output"),
        "transport": ("transport", "transport_service", "input"),
        "packaging": ("material", "packaging", "input"),
        "use": ("other", "other", "input"), "waste": ("waste", "waste", "output")}
    for e in lifecycle.exchanges:
        eid = safe_id(e["exchange_id"], used)
        # A flow nobody could quantify stays in the answer as unknown; it is never filled in or dropped.
        estimate = QuantityEstimate.model_validate(e["quantity"]) if e.get("quantity") else None
        if estimate is not None and standard_unit(estimate.unit) is None:
            estimate = None
        row = {"exchange_id": eid, "name": e["name"], "flow_category": None, "quantity": quantity_of(estimate) if estimate else quantity(None, e.get("unit"))}
        if estimate is not None:
            doc.estimates[eid] = estimate
        else:
            row["uncertainty_ids"] = ["unknown:" + eid]
            gaps.append({"record_id": "unknown:" + eid, "record_type": "unknown", "statement": "No usable amount was produced for this flow.",
                         "unresolved_fields": ["quantity"], "affected_object_ids": [eid]})
        typ, flow, role = categories[fit_category(e["category"], estimate.unit if estimate else e.get("unit"))]
        exchanges.append({**row, "exchange_type": typ, "flow_category": flow, "system_boundary_role": role})
        relation("output_of" if role == "output" else "input_to", eid, renamed.get(e["process_id"], e["process_id"]))
        doc.object_owners[eid] = e["owner"]
    doc.lci = ForegroundLCIAnswer(case_id=bom.case_id, answer_id=bom.answer_id,
        product_structure=structures,
        foreground_processes=[dict(p, uncertainty_ids=["assumption:a7:structure"]) for p in processes],
        exchanges=exchanges,
        relations=[dict(r, uncertainty_ids=["assumption:a7:structure"]) for r in relations],
        evidence_and_uncertainty={"assumptions_or_unknowns": [{
            "record_id": "assumption:a7:structure", "record_type": "assumption",
            "statement": "Agent-proposed process boundaries and connections; deterministic projection of the BOM parent IDs and lifecycle process/exchange IDs. This is a modelling assumption, not an external factual citation.",
            "affected_object_ids": [p["node_id"] for p in processes] + [r["relation_id"] for r in relations]}, *gaps]})
    return doc


def to_scoring(document, public, config, delivered_sources):
    """No names/IDs from a reference, no automatic Mapping selection, no midpoint."""
    bom = document.bom
    records = {r.node_id: r for r in bom.node_records}
    parents = {n.parent_id for n in bom.nodes if n.parent_id}
    nodes = []
    def provenance(nid, ids=()):
        e = document.estimates.get(nid)
        source_ids = e.source_ids if e else list(ids)
        if set(source_ids) - set(delivered_sources):
            raise ValueError("projection found an undelivered source ID")
        return {"citations": [{"source_id": sid, "locator": delivered_sources[sid].locator} for sid in source_ids],
                "basis_tier": e.basis_tier if e else None, "method": e.method if e else None,
                "assumption": (e.assumption_id + ": " + e.derivation_or_source) if e else None,
                "confidence": {"low": .25, "medium": .6, "high": .9}[e.confidence] if e else None}
    for n in bom.nodes:
        r = records[n.node_id]
        stopped_on_dataset = bool(r.candidate_dataset) and r.status in {"stopped", "proxy"}
        container = n.node_id == bom.root_node_id or (n.node_id in parents and not stopped_on_dataset)
        e = document.estimates.get(n.node_id)
        q = quantity_of(e) if e else quantity(r.quantity.value, r.quantity.unit, r.quantity.range)
        nodes.append({"node_id": n.node_id, "name": n.name, "parent_id": n.parent_id,
            "kind": "group" if container else "component", "role": "context" if container else "component",
            "stage": "materials", "accounted": not container and r.status != "truncated"
                and n.node_id not in document.explanatory_node_ids,
            "quantity": q, "interval": quantity(interval=e.range) if e and e.value is not None and e.range else None,
            "status": "truncated" if r.status == "truncated" else "proxy" if r.status == "proxy" else "delivered",
            # L1's dataset_id is a UNIQUE reviewed stopping witness. Multiple
            # candidates remain undecided; this is not a Mapping/CF selection.
            "dataset_id": r.candidate_dataset[0] if stopped_on_dataset and len(r.candidate_dataset) == 1 else None,
            "stop_level": "material" if n.kind.value == "material" else "module",
            **provenance(n.node_id, n.evidence_ids)})
    if document.lci:
        for p in document.lci.foreground_processes:
            nodes.append({"node_id": p.node_id, "name": p.name, "parent_id": bom.root_node_id,
                "kind": "process", "role": "context", "stage": p.stage, "accounted": False})
        links = {r.subject_id: r.object_id for r in document.lci.relations
                 if r.relation_type.value in {"input_to", "output_of"}}
        processes = {p.node_id: p for p in document.lci.foreground_processes}
        for e in document.lci.exchanges:
            pid = links.get(e.exchange_id)
            if pid not in processes:
                raise ValueError("LCI exchange lacks a process connection")
            estimate = document.estimates.get(e.exchange_id)
            nodes.append({"node_id": e.exchange_id, "name": e.name, "parent_id": pid,
                "kind": "flow", "role": e.system_boundary_role.value, "stage": processes[pid].stage,
                "quantity": e.quantity.model_dump(mode="json"),
                "interval": quantity(interval=estimate.range) if estimate and estimate.value is not None and estimate.range else None,
                **provenance(e.exchange_id)})
    return AnswerV2(case_id=public.case_id, answer_id=bom.answer_id, model_id=config.model_id,
        condition_id=config.condition_id, replicate_id=config.replicate_id, public_input_sha256=digest(public),
        functional_unit=public.functional_unit, boundary_stages=public.boundary_stages, nodes=nodes)
