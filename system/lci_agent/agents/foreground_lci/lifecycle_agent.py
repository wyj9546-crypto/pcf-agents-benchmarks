"""Opt-in lifecycle supplement. All generation and estimation use injected ports."""
from __future__ import annotations

from copy import deepcopy
from typing import Literal, Protocol

from pydantic import Field, model_validator
from agents.estimation_protocol import (Contract, EstimationContext, EstimationProtocol,
    QuantityEstimate, SourceDocument, check_mass_closure, fingerprint)
from agents.decomposition.merge import validate_graph
from agents.decomposition.bom_contracts import BOMResultV2

Stage = Literal["manufacturing", "upstream_transport", "distribution_transport", "packaging", "use", "end_of_life"]
BOUNDARIES = {
    "cradle-to-gate": {"manufacturing", "upstream_transport", "packaging"},
    "gate-to-gate": {"manufacturing", "packaging"},
    "cradle-to-grave": {"manufacturing", "upstream_transport", "distribution_transport", "packaging", "use", "end_of_life"},
}


class LifecyclePolicy(Contract):
    enabled: bool = False
    split_manufacturing: bool = False
    one_call: bool = False  # all stages in one request instead of one request per stage


class LifecycleRequest(Contract):
    case_id: str = Field(min_length=1)
    bom: BOMResultV2
    functional_unit: str = Field(min_length=1)
    system_boundary: Literal["cradle-to-gate", "gate-to-gate", "cradle-to-grave"]
    included_lifecycle_stages: list[Stage]
    purchased_node_ids: list[str] = Field(default_factory=list)
    evidence: list[SourceDocument] = Field(default_factory=list)
    product_mass: QuantityEstimate | None = None

    @model_validator(mode="after")
    def valid_scope(self):
        if len(set(self.included_lifecycle_stages)) != len(self.included_lifecycle_stages):
            raise ValueError("duplicate lifecycle stage")
        if len(set(self.purchased_node_ids)) != len(self.purchased_node_ids):
            raise ValueError("duplicate purchased node")
        if set(self.purchased_node_ids) - {n.node_id for n in self.bom.nodes}:
            raise ValueError("purchased nodes must be in the BOM")
        return self


class ExchangeProposal(Contract):
    exchange_id: str = Field(min_length=1)
    process_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    category: Literal["energy", "auxiliary_material", "manufacturing_loss", "transport", "packaging", "use", "waste"]
    unit: str = Field(min_length=1)
    node_id: str | None = None
    # An explicit accounting basis avoids treating packaging as product mass.
    mass_scope: Literal["product", "packaging", "other"] = "other"


class ProcessProposal(Contract):
    process_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    stage: Stage
    exchanges: list[ExchangeProposal] = Field(min_length=1)


class LifecycleExecutor(Protocol):
    def plan(self, *, request: LifecycleRequest, stages: list[Stage], owner: str) -> list[ProcessProposal]: ...


class LifecycleResult(Contract):
    enabled: bool
    processes: list[dict] = Field(default_factory=list)
    exchanges: list[dict] = Field(default_factory=list)
    issues: list[dict] = Field(default_factory=list)
    audit: dict = Field(default_factory=dict)


ESTIMATE_BATCH = 20  # flows per estimate call: about 300 output tokens each keeps a reply near 6k tokens


class LifecycleListing(Contract):
    """The outside-product inventory without quantities; those are estimated in batches afterwards."""
    processes: list[ProcessProposal]


class RuntimeLifecycleExecutor:
    """Generate through the same authorized/metered JSON gateway as BOM and QA."""
    def __init__(self, gateway, estimation):
        self.gateway, self.estimation = gateway, estimation

    def plan(self, *, request, stages, owner):
        from agents.pipeline_core.ports import LifecyclePayload
        if getattr(self.gateway, "repair_rounds", 0):
            # The lifecycle agent needs what the parts are, not their provenance records.
            bom = [{"node_id": n.node_id, "parent_id": n.parent_id, "name": n.name, "kind": n.kind.value,
                    "quantity_value": n.quantity_value, "quantity_unit": n.quantity_unit,
                    "quantity_range": n.quantity_range.model_dump(mode="json") if n.quantity_range else None}
                   for n in request.bom.nodes]
        else:
            bom = [{"node": n.model_dump(mode="json", exclude={"notes", "uncertainty_note"}),
                    "record": next(r for r in request.bom.node_records if r.node_id == n.node_id).model_dump(mode="json")}
                   for n in request.bom.nodes]
        dumped = request.model_dump(mode="json", exclude={"bom"})
        if getattr(self.gateway, "repair_rounds", 0):
            from agents.lci_contract_repair import fit_sources
            dumped["evidence"] = fit_sources(dumped["evidence"], " ".join([*stages, *(n.name for n in request.bom.nodes)]))
        list_only = getattr(self.gateway, "lifecycle_list_only", False)
        body = {"request": dumped, "bom": bom, "stages": stages}
        focus = getattr(self.gateway, "checklist_focus", None)
        if focus:  # a top-up call for scenario parameters the answer does not cover yet
            body.update(only_checklist_items=focus["items"], existing_processes=focus["existing"])
        payload, _ = self.gateway.call("lifecycle", owner, body, LifecycleListing if list_only else LifecyclePayload)
        if list_only:
            payload = LifecyclePayload(processes=payload.processes)
        if focus and focus.get("words"):
            # A top-up keeps only processes that cover a missing item: a top-up that relists the whole inventory
            # would count it twice. Checked by code, before any quantity is estimated.
            from agents.scenario_checklist import _norm
            def covers(p):
                text = _norm(p.name + " " + " ".join(e.name for e in p.exchanges))
                return any(all(w in text for w in words) for words in focus["words"])
            payload = LifecyclePayload(processes=[p for p in payload.processes if covers(p)], estimates=payload.estimates)
        self.estimation.planned.update(payload.estimates)
        items = [{"exchange_id": e.exchange_id, "name": e.name, "unit": e.unit, "category": e.category,
                  "process": p.name} for p in payload.processes for e in p.exchanges
                 if e.exchange_id not in payload.estimates]
        if getattr(self.gateway, "repair_rounds", 0):
            payload.processes[:] = self._tidy(payload.processes, stages, request, items)
        if items and getattr(self.gateway, "repair_rounds", 0):
            from agents.lci_contract_repair import fit_sources
            from agents.pipeline_core.ports import EstimatePayload
            size = ESTIMATE_BATCH if list_only else len(items)

            def estimate(chunk, split):
                text = " ".join(i["name"] for i in chunk)
                try:
                    reply, _ = self.gateway.call("estimate_batch", owner, {
                        "functional_unit": request.functional_unit, "system_boundary": request.system_boundary,
                        "items": chunk, "evidence": fit_sources([s.model_dump(mode="json") for s in request.evidence], text),
                    }, EstimatePayload)
                except Exception as exc:
                    if type(exc).__name__ == "BudgetRefused":
                        raise
                    if split and len(chunk) > 1:
                        # A failed batch is retried once as two halves before any flow falls back to one call each
                        # (retrying whole failed batches flow by flow can cost hundreds of extra calls).
                        half = len(chunk) // 2
                        estimate(chunk[:half], False)
                        estimate(chunk[half:], False)
                        return
                    # A failed quantity batch must not drop the listed processes: these flows are left unmarked,
                    # so the per-flow estimator still gets its turn, and the failure is reported as an issue.
                    self.__dict__.setdefault("batch_failures", []).append({
                        "issue_type": "estimate_batch_failed", "owner": owner, "error": type(exc).__name__,
                        "exchange_ids": [i["exchange_id"] for i in chunk]})
                    return
                self.estimation.planned.update(reply.proposals)
                self.estimation.batch_attempted.update(i["exchange_id"] for i in chunk)

            for start in range(0, len(items), size):
                estimate(items[start:start + size], True)
        return payload.processes

    def _tidy(self, processes, stages, request, items):
        """Fix identifiers and links a model slipped on; only an out-of-scope stage drops a process."""
        seen = self.__dict__.setdefault("_seen_ids", set())
        bom_ids = {n.node_id for n in request.bom.nodes}
        renamed, tidy = {}, []
        for p in processes:
            data = p.model_dump()
            if data["stage"] not in stages:
                continue  # that stage has its own call; keeping it here would duplicate the inventory
            pid = data["process_id"]
            while pid in seen:
                pid += "_2"
            seen.add(pid)
            data["process_id"] = pid
            for ex in data["exchanges"]:
                ex["process_id"] = pid
                eid = ex["exchange_id"]
                while eid in seen:
                    eid += "_2"
                seen.add(eid)
                renamed[ex["exchange_id"]] = eid
                ex["exchange_id"] = eid
                if ex.get("node_id") not in bom_ids:
                    ex["node_id"] = None
            tidy.append(ProcessProposal.model_validate(data))
        kept = {ex.exchange_id for p in tidy for ex in p.exchanges}
        items[:] = [dict(i, exchange_id=renamed[i["exchange_id"]]) for i in items
                    if i["exchange_id"] in renamed and renamed[i["exchange_id"]] in kept]
        for old, new in renamed.items():
            if old != new and old in self.estimation.planned:
                self.estimation.planned[new] = self.estimation.planned[old]
        return tidy

    def estimate_prior(self, context):
        prior, _ = self.gateway.call("estimate_prior", "lifecycle_agent",
            {"context": context.model_dump(mode="json")}, QuantityEstimate)
        if prior.basis_tier != "T5":
            raise ValueError("model experience must be disclosed as T5")
        return prior


def supplement(request: LifecycleRequest, *, policy: LifecyclePolicy | None = None,
               executor: LifecycleExecutor | None = None,
               estimation: EstimationProtocol | None = None) -> LifecycleResult:
    """Execute only when explicitly enabled; never mutate the supplied BOM.

    Executors use an externally authorized meter. Missing data reaches a T5
    generator; missing generator dependencies remain explicit placeholders.
    """
    request = LifecycleRequest.model_validate(request.model_dump())
    policy = LifecyclePolicy.model_validate((policy or LifecyclePolicy()).model_dump())
    if not policy.enabled:
        return LifecycleResult(enabled=False)
    if executor is None:
        return LifecycleResult(enabled=True, issues=[{"issue_type": "dependency_unavailable",
            "owner": "lifecycle_agent", "dependency": "lifecycle generator"}])
    estimation = estimation or EstimationProtocol()
    if estimation.policy.online_retrieval:
        raise ValueError("online retrieval is not connected to this lifecycle port")
    before = fingerprint(request.bom.model_dump(mode="json"))
    included = set(request.included_lifecycle_stages)
    allowed = BOUNDARIES[request.system_boundary]
    stages = [s for s in request.included_lifecycle_stages if s in allowed]
    issues = [{"issue_type": "boundary_conflict", "stage": s, "owner": "main_agent"}
              for s in sorted(included - allowed)]
    issues.extend({"issue_type": "bom_" + i.code, "node_id": i.node_id, "owner": "qa_agent"}
                  for i in validate_graph(request.bom))
    groups = [("lifecycle_agent", stages)]
    if policy.split_manufacturing and "manufacturing" in stages:
        groups = [("manufacturing_agent", ["manufacturing"]),
                  ("lifecycle_agent", [s for s in stages if s != "manufacturing"])]
    processes, exchanges, attempts = [], [], {}
    process_ids, exchange_ids = set(), set()
    gateway = getattr(executor, "gateway", None)
    isolate = bool(getattr(gateway, "repair_rounds", 0))
    if isolate and not policy.one_call:
        groups = [(owner, [stage]) for owner, group in groups for stage in group]
    def plan(item):
        owner, group = item
        try:
            return executor.plan(request=request.model_copy(deep=True), stages=list(group), owner=owner)
        except Exception as exc:
            if not isolate or type(exc).__name__ == "BudgetRefused":
                raise
            issues.append({"issue_type": "stage_failed", "owner": owner, "stage": group[0], "error": type(exc).__name__})
            return []
    if isolate:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, len(groups))) as pool:
            planned = list(pool.map(plan, groups))
    else:
        planned = [plan(item) if item[1] else [] for item in groups]
    failures = getattr(executor, "batch_failures", None)
    if failures:
        issues.extend(failures)
        failures.clear()  # reported once even if this executor is used again
    for (owner, group), proposed in zip(groups, planned):
        if not group:
            continue
        for raw in proposed:
            process = ProcessProposal.model_validate(raw.model_dump() if isinstance(raw, ProcessProposal) else raw)
            if process.stage not in group or process.process_id in process_ids:
                raise ValueError("executor returned an unauthorized stage or duplicate process ID")
            process_ids.add(process.process_id)
            processes.append({"process_id": process.process_id, "name": process.name, "stage": process.stage, "owner": owner})
            for ex in process.exchanges:
                if ex.process_id != process.process_id or ex.exchange_id in exchange_ids:
                    raise ValueError("exchange parent or identifier invalid")
                if ex.node_id is not None and ex.node_id not in {n.node_id for n in request.bom.nodes}:
                    raise ValueError("exchange references an absent BOM node")
                exchange_ids.add(ex.exchange_id)
                context = EstimationContext(question_id=request.case_id, object_id=ex.exchange_id,
                    quantity_name=ex.category, unit=ex.unit, query=ex.name,
                    functional_unit=request.functional_unit, evidence=request.evidence)
                try:
                    outcome = estimation.estimate(context)
                except Exception as exc:
                    if not isolate or type(exc).__name__ == "BudgetRefused":
                        raise
                    issues.append({"issue_type": "estimate_failed", "owner": owner, "exchange_id": ex.exchange_id,
                                   "error": type(exc).__name__})
                    exchanges.append({**ex.model_dump(), "owner": owner, "quantity": None,
                                      "needs_recheck": True, "status": "dependency_placeholder"})
                    continue
                attempts[ex.exchange_id] = [a.model_dump() for a in outcome.attempts]
                if outcome.estimate is None:
                    if not hasattr(executor, "estimate_prior"):
                        issues.append({"issue_type": "dependency_unavailable", "owner": owner,
                            "exchange_id": ex.exchange_id, "dependency": "metered T5 generator"})
                        exchanges.append({**ex.model_dump(), "owner": owner, "quantity": None,
                            "needs_recheck": True, "status": "dependency_placeholder"})
                        continue
                    from agents.estimation_protocol import convert_estimate
                    outcome.estimate = convert_estimate(executor.estimate_prior(context), context.unit)
                    if outcome.estimate.basis_tier != "T5":
                        raise ValueError("model experience must be disclosed as T5")
                    outcome.needs_recheck = True
                    attempts[ex.exchange_id].append({"tier": "T5", "status": "accepted",
                        "reason": "metered model-experience interval; not factual evidence"})
                exchanges.append({**ex.model_dump(), "owner": owner, "quantity": outcome.estimate.model_dump(mode="json"),
                                  "needs_recheck": outcome.needs_recheck})
    for stage in stages:
        if not any(p["stage"] == stage for p in processes):
            issues.append({"issue_type": "missing_stage", "stage": stage, "owner": "lifecycle_agent"})
    required = {"manufacturing": {"energy", "auxiliary_material", "manufacturing_loss"},
                "upstream_transport": {"transport"}, "distribution_transport": {"transport"},
                "packaging": {"packaging"}, "use": {"use"}, "end_of_life": {"waste"}}
    for stage in stages:
        ids = {p["process_id"] for p in processes if p["stage"] == stage}
        present = {e["category"] for e in exchanges if e["process_id"] in ids}
        for missing in sorted(required[stage] - present):
            issues.append({"issue_type": "missing_exchange_category", "stage": stage, "category": missing,
                           "owner": "manufacturing_agent" if stage == "manufacturing" and policy.split_manufacturing else "lifecycle_agent"})
    if "upstream_transport" in stages:
        transported = {e["node_id"] for e in exchanges if e["category"] == "transport" and
                       next(p for p in processes if p["process_id"] == e["process_id"])["stage"] == "upstream_transport"}
        for node_id in sorted(set(request.purchased_node_ids) - transported):
            issues.append({"issue_type": "missing_purchased_transport", "node_id": node_id, "owner": "lifecycle_agent"})
    waste = {e["exchange_id"]: QuantityEstimate.model_validate(e["quantity"]) for e in exchanges
             if e["category"] == "waste" and e["mass_scope"] == "product" and e["quantity"] is not None}
    closure = check_mass_closure(request.product_mass, waste, policy=estimation.policy) if waste else None
    if closure and closure.status in {"violation", "not_evaluated"}:
        issues.append({"issue_type": "product_waste_mass_" + closure.status, "owner": "qa_agent",
                       "details": closure.model_dump(mode="json")})
    packaging = {e["exchange_id"]: QuantityEstimate.model_validate(e["quantity"]) for e in exchanges
                 if e["category"] == "packaging" and e["mass_scope"] == "packaging" and e["quantity"] is not None}
    packaging_waste = {e["exchange_id"]: QuantityEstimate.model_validate(e["quantity"]) for e in exchanges
                       if e["category"] == "waste" and e["mass_scope"] == "packaging" and e["quantity"] is not None}
    if len(packaging) == 1 and packaging_waste:
        check = check_mass_closure(next(iter(packaging.values())), packaging_waste, policy=estimation.policy)
        if check.status in {"violation", "not_evaluated"}:
            issues.append({"issue_type": "packaging_waste_mass_" + check.status, "owner": "qa_agent",
                           "details": check.model_dump(mode="json")})
    elif "packaging" in stages and "end_of_life" in stages:
        issues.append({"issue_type": "packaging_waste_mass_not_evaluated", "owner": "qa_agent",
                       "reason": "requires one declared packaging total and corresponding waste flows"})
    after = fingerprint(request.bom.model_dump(mode="json"))
    if before != after:
        raise RuntimeError("BOM was modified")
    return LifecycleResult(enabled=True, processes=processes, exchanges=exchanges, issues=issues,
        audit={"bom_hash": before, "estimation_attempts": attempts, "policy": policy.model_dump(),
               "enabled_stages": stages, "product_waste_closure": closure.model_dump(mode="json") if closure else None,
               "estimation_identity": estimation.identity()})
