"""A7 pipeline: isolated inputs, shared budget, two QA checkpoints, L1 handoff."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import uuid4

from agents.decomposition.bom_contracts import BOMResultV2, NodeQuantity
import traceback

from agents.decomposition.contracts import DecompositionRequest, EvidenceArtifact, EvidenceBundle
from agents.decomposition.estimation import BOMEstimationBridge
from agents.decomposition.merge import validate_result_constraints
from agents.estimation_protocol import EstimationContext, SourceDocument, EstimationProtocol
from agents.estimation_retrieval import LocalQuantityRetriever, GuardedOnlineSearch
from agents.foreground_lci.lifecycle_agent import (BOUNDARIES, LifecycleRequest, LifecyclePolicy,
    LifecycleResult, supplement)
from agents.lci_invariants import enforce_document
from agents.pipeline_core.budget import BudgetGate, BudgetRefused, Journal, authorize, quote
from agents.pipeline_core.config import PipelineConfig, PipelineInput, digest, source_identity
from agents.pipeline_core.execution import Gateway
from agents.pipeline_core.ports import (BOMPort, QAPort, Coordinator, Estimator, CountedRetriever,
    LifecyclePayload, BarePayload)
from agents.pipeline_core.projection import estimates_from_bom, make_document, to_scoring
from agents.pipeline_core.tools import AuditedCatalog, ToolLimits
from agents.qa.contracts import QAReviewPolicy, QABudget, ReviewDocument
from agents.qa.service import review


def _pair(config, inputs):
    if config.condition_id != "C2":
        return config
    if not config.paired_c4_manifest:
        raise ValueError("C2 requires a completed C4 actual-usage manifest, not an equal arbitrary cap")
    paired = json.loads(Path(config.paired_c4_manifest).read_text(encoding="utf-8"))
    pc = paired["config"]
    if (pc["condition_id"] != "C4" or paired["status"] not in {"completed", "unresolved"}
            or paired["input_hash"] != digest(inputs) or pc["model_id"] != config.model_id
            or pc["replicate_id"] != config.replicate_id
            or pc["execution"] != config.execution
            or pc["tool_snapshot_id"] != config.tool_snapshot_id
            or pc["estimation"] != config.estimation or pc["prompt_version"] != config.prompt_version
            or pc["model_parameters"] != config.model_parameters
            or any(pc[k] != getattr(config, k) for k in (
                "provider", "base_url", "catalog_ids", "source_files", "local_operation_limit",
                "web_search_limit", "web_document_limit"))
            or paired["source_hashes"] != source_identity()
            or any(pc["budget"][k] != getattr(config.budget, k) for k in
                   ("input_usd_per_million", "output_usd_per_million"))
            or not paired["usage"]["usage_complete"]):
        raise ValueError("C2/C4 pairing differs in task, model, tools, repeat, prompts or complete usage")
    c = config.model_copy(deep=True)
    c.budget.max_total_tokens = paired["usage"]["total_tokens"]
    return PipelineConfig.model_validate(c.model_dump())


def preflight(config, inputs, catalog_identity=None, online_identity=None):
    config = _pair(PipelineConfig.model_validate(config.model_dump()), inputs)
    code = source_identity()
    files = {}
    for name in config.source_files:
        path = Path(name).resolve()
        if any(part.casefold() in {"hidden", "gold", "review"} for part in path.parts):
            raise ValueError("reference directories cannot be pipeline source snapshots")
        files[str(path)] = __import__("hashlib").sha256(path.read_bytes()).hexdigest()
    from rag.product_templates import _CATALOG_PATH
    if _CATALOG_PATH.is_file():
        files["product_templates"] = __import__("hashlib").sha256(_CATALOG_PATH.read_bytes()).hexdigest()
    tool_identity = {"online": online_identity, "source_files": files}
    if config.condition_id == "C2":
        paired = json.loads(Path(config.paired_c4_manifest).read_text(encoding="utf-8"))
        if paired["catalogs"] != (catalog_identity or []) or paired["tool_identity"] != tool_identity:
            raise ValueError("C2/C4 actual catalogue or source snapshot identity differs")
    identity = digest({"config": config.model_dump(mode="json"), "input_hash": digest(inputs),
                       "code": code, "catalogs": catalog_identity or [], "tools": tool_identity})
    return {"run_identity": identity, "config": config.model_dump(mode="json"),
        "input_hash": digest(inputs), "public_input_sha256": digest(inputs.public_task),
        "source_hashes": code, "catalogs": catalog_identity or [], "estimate": quote(config),
        "tool_identity": tool_identity,
        "model_calls": 0, "paid_calls": 0, "scientific_effect": "not_evaluated"}


class EmptyCatalog:
    def list_catalogs(self): return []
    def search(self, query, geography=None, unit=None, limit=10): return []
    def get_record(self, record_id): return None


class Pipeline:
    def __init__(self, inputs, config, *, output_dir, transport, catalog=None,
                 online=None, template_search=None, approval=None, campaign_ledger=None):
        self.inputs = PipelineInput.model_validate(inputs.model_dump())
        self.config = _pair(PipelineConfig.model_validate(config.model_dump()), self.inputs)
        self.catalog = catalog or EmptyCatalog()
        if online is not None and not isinstance(online, GuardedOnlineSearch):
            raise ValueError("online must pass the A4 GuardedOnlineSearch denylist/leakage boundary")
        if self.config.execution == "paid":
            if online is not None and getattr(online.client, "cost_usd_per_search", None) != 0:
                raise ValueError("paid online tools require a shared metering port; only explicitly free search clients are supported here")
            for entry in self.catalog.list_catalogs():
                if self.config.allow_ecoinvent_catalog and "ecoinvent" in json.dumps(entry).casefold():
                    continue
                if ("ecoinvent" in json.dumps(entry).casefold() or "ei37" in entry.get("catalog_id", "").casefold()
                        or entry.get("license_type", "").casefold() not in {"cc0-1.0", "cc-by-4.0", "cc-by-3.0", "public-domain"}):
                    raise ValueError("this external runtime accepts only explicitly open licensed catalogues")
        manifest = preflight(self.config, self.inputs, self.catalog.list_catalogs(), online.identity() if online else None)
        authorize(self.config, manifest["run_identity"], approval)
        if self.config.execution == "fake" and getattr(transport, "is_fake", False) is not True:
            raise ValueError("fake mode requires an explicitly labelled FakeExecutor")
        if self.config.estimation == "web" and online is None:
            raise ValueError("web condition requires an explicit guarded online port")
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=False)
        self.manifest = manifest
        self.archive("manifest_start.json", manifest)
        self.archive("public_input.json", self.inputs.model_dump(mode="json"))
        self.journal = Journal(self.out / "budget.jsonl")
        self.gate = BudgetGate(self.config, self.journal, campaign_ledger)
        self.gateway = Gateway(self.config, self.gate, transport, self.archive, inputs.public_task)
        self.tool_limits = ToolLimits(self.config.local_operation_limit, self.archive)
        self.catalog = AuditedCatalog(self.catalog, self.tool_limits)
        self.sources = {sid: SourceDocument(source_id=sid, title=sid, text=content,
            locator="public.source_excerpts." + sid) for sid, content in inputs.public_task.source_excerpts.items()}
        if not self.sources:
            self.sources["task:public"] = SourceDocument(source_id="task:public", title="Public task",
                text=inputs.public_task.prompt, locator="public.prompt")
        fu = inputs.public_task.functional_unit
        self.fu = f"{fu.amount:g} {fu.unit} {fu.product}"
        self.request = DecompositionRequest(case_id=inputs.public_task.case_id,
            answer_id="answer-" + self.config.condition_id + "-" + self.config.replicate_id,
            product_name=fu.product, product_context=inputs.public_task.prompt, functional_unit=self.fu,
            system_boundary=inputs.system_boundary, target_granularity=inputs.target_granularity,
            geography=inputs.geography, total_mass_kg=inputs.total_mass_kg, complexity="complex")
        self.evidence = self.evidence_bundle()
        kwargs = {"catalog": self.catalog, "online": online}
        if template_search is None:
            from rag.product_templates import search_product_templates
            template_search = search_product_templates
        def counted_templates(query, **kw):
            return self.tool_limits.invoke("product_templates.search", {"query": query, **kw},
                                            lambda: template_search(query, **kw))
        kwargs["template_search"] = counted_templates
        self.retriever = CountedRetriever(LocalQuantityRetriever(**kwargs), self.config, self.archive)
        self.estimator = Estimator(self.gateway, self.retriever)
        self.bom_port, self.qa_port = BOMPort(self.gateway), QAPort(self.gateway)
        self.qa_results, self.events, self.lifecycle_results = [], [], []
        self.bom = None

    def archive(self, path, payload):
        p = self.out / path
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)

    def evidence_bundle(self):
        return EvidenceBundle(bundle_id="a7-public", artifacts=[EvidenceArtifact(
            evidence_id=s.source_id, title=s.title, source_locator=s.locator, content=s.text,
            relevance_tags=["a4:source_kind:" + s.kind]) for s in self.sources.values()])

    def sync_sources(self, coordinator=None):
        for outcome in self.estimator.trace.values():
            for source in outcome.sources:
                if source.source_id in self.sources and self.sources[source.source_id] != source:
                    raise ValueError("source ID changed content within run")
                self.sources[source.source_id] = source
        if coordinator:
            for e in coordinator.evidence.artifacts:
                if e.evidence_id not in self.sources:
                    kind = next((t.split(":")[-1] for t in e.relevance_tags if t.startswith("a4:source_kind:")), "evidence")
                    self.sources[e.evidence_id] = SourceDocument(source_id=e.evidence_id, title=e.title,
                        text=e.content, locator=e.source_locator, kind=kind)
        self.evidence = self.evidence_bundle()

    def bom_policy(self):
        p = self.config.bom.model_copy(deep=True)
        if not self.config.cutoff_enabled or self.config.shadow_diagnostics:
            p.c = 0
        if self.config.orchestration == "single":
            p.K, p.dispatch_rule = 0, type(p.dispatch_rule)("none")
        # C3 really dispatches every first-layer node, including cheap leaves.
        if p.dispatch_rule.value == "all":
            p.group_small_nodes = False
        b = self.config.budget
        p.model_slug = self.config.model_id
        # The frozen BOM contract caps this field at 200; the global gate stays the real limit.
        p.budget.max_model_calls = min(b.max_calls, 200)
        p.budget.max_worker_calls = min(100, p.K * p.R)
        p.budget.max_total_tokens = b.max_total_tokens
        # Legacy local meters permit fake zero-price calls only with a positive
        # internal ceiling. The global gate remains the monetary authority.
        p.budget.max_cost_usd = max(b.max_cost_usd, 1.)
        p.budget.root_max_output_tokens = p.budget.worker_max_output_tokens = b.max_output_tokens_per_call
        p.budget.reserved_input_tokens_per_call = 1
        if self.config.allow_ecoinvent_catalog or getattr(self.config, "no_time_limits", False):
            p.budget.max_elapsed_seconds, p.budget.per_worker_timeout_seconds = 7200.0, 600.0
        p.budget.input_cost_per_1k_tokens = p.budget.output_cost_per_1k_tokens = 0
        return p

    def coordinator(self):
        return Coordinator(self.request, self.evidence, self.bom_policy(), self.bom_port,
            self.catalog, None, BOMEstimationBridge(self.estimator, question_id=self.inputs.question_id), config=self.config)

    def qa_policy(self, *, repair=True):
        b = self.config.budget
        return QAReviewPolicy(enabled=self.config.qa != "off", model_review=True,
            repair_enabled=repair, reviewer="self_check" if self.config.qa == "self_check" else "independent",
            max_repair_rounds=self.config.qa_rounds, model_slug=self.config.model_id,
            repair_errors_only=bool(getattr(getattr(self, "gateway", None), "repair_rounds", 0)),
            max_repairs_per_round=5 if getattr(getattr(self, "gateway", None), "repair_rounds", 0) else None,
            budget=QABudget(max_model_calls=b.max_calls, max_total_tokens=b.max_total_tokens,
                max_cost_usd=max(1., b.max_cost_usd), max_output_tokens=b.max_output_tokens_per_call,
                timeout_seconds=600,
                max_prompt_characters_per_call=b.max_input_tokens_per_call))

    async def checkpoint(self, doc, mode, *, repair=True):
        local = self.config.qa_routing == "local"
        if local and repair and mode == "lci_review" and self.config.qa != "off" and self.config.lifecycle:
            present = {p.stage for p in doc.lci.foreground_processes} if doc.lci else set()
            missing = [s for s in self.inputs.public_task.boundary_stages
                       if s in BOUNDARIES[self.inputs.system_boundary] and s not in present]
            if missing:
                return await self.repair_missing_stages(doc, missing)
        result = await review(self.request, self.evidence, doc, mode=mode,
            policy=self.qa_policy(repair=repair and local), executor=self.qa_port,
            producer_model_slug=self.config.model_id, catalog=self.catalog,
            lifecycle_executor=self.qa_port, archive_dir=self.out / "qa")
        self.qa_results.append(result)
        if not local and repair and self.config.qa != "off":
            # Generic rewrite has actual whole-document scope. Accept only after
            # the same deterministic + semantic review and no new issue keys.
            for _ in range(self.config.qa_rounds):
                open_before = {i.issue_id for i in result.issues if i.status == "unresolved"}
                if not open_before or not result.audit.get("semantic_review_complete"):
                    break
                rewrite_document = result.document.model_dump(mode="json")
                rewrite_document["bom"]["run_audit"] = {"policy_hash": result.document.bom.run_audit.policy_hash}
                rewrite_document["bom"]["answer_notes"] = []
                for node in rewrite_document["bom"]["nodes"]:
                    node["notes"] = None
                candidate, _ = self.gateway.call("global_rewrite", "main_agent", {
                    "task": self.request.model_dump(mode="json", exclude={"complexity"}),
                    "public_evidence": self.evidence.model_dump(mode="json"),
                    "document": rewrite_document,
                    "issues": [i.model_dump(mode="json") for i in result.issues]}, ReviewDocument)
                if (candidate.bom.case_id, candidate.bom.answer_id, candidate.bom.policy) != (
                        result.document.bom.case_id, result.document.bom.answer_id, result.document.bom.policy):
                    self.events.append({"event": "global_rewrite", "accepted": False,
                                        "reason_code": "immutable_identity_or_policy_changed"})
                    continue
                candidate.bom.run_audit = result.document.bom.run_audit.model_copy(deep=True)
                assessed = await self.checkpoint(candidate, mode, repair=False)
                open_after = {i.issue_id for i in assessed.issues if i.status == "unresolved"}
                accepted = bool(assessed.audit.get("semantic_review_complete")) and open_after < open_before
                self.events.append({"event": "global_rewrite", "accepted": accepted,
                    "before": digest(result.document), "after": digest(candidate),
                    "corrected": sorted(open_before - open_after), "new_errors": sorted(open_after - open_before)})
                if accepted:
                    if digest(result.document.bom) != digest(candidate.bom):
                        assessed.requires_rebuild = ["bom_expansion", "lifecycle", "mapping", "calculation"]
                    result = assessed
        self.gateway.memory.shared.set_fact("version", mode, digest(result.document), by="controller")
        for issue in result.issues:
            self.gateway.memory.shared.set_fact("open_issues", issue.issue_id, issue.model_dump(mode="json"), by="controller")
        return result

    async def repair_missing_stages(self, doc, missing):
        """A6 additive repair port: existing objects are byte-for-byte protected.

        A5's legacy patch API replaces rows but cannot add lifecycle rows. This
        wrapper supplies the missing A6 port without changing the original API.
        Its rounds share the checkpoint's two-round ceiling.
        """
        from agents.qa.checks import make_issue
        from agents.qa.service import _regressions
        from agents.qa.patches import _objects
        from datamodel.schemas.inventory.graph import ForegroundLCIAnswer
        result = await self.checkpoint(doc, "lci_review", repair=False)
        attempts = []
        for round_index in range(1, self.config.qa_rounds + 1):
            if not missing or not result.audit.get("semantic_review_complete"):
                break
            before = result.document
            supplement_result = self.lifecycle(before.bom, stages_override=missing)
            addition = make_document(before.bom, self.fu, supplement_result)
            data = before.model_dump(mode="json")
            original = _objects(before)
            added_ids, rejected = [], []
            for table, key in (("foreground_processes", "node_id"), ("exchanges", "exchange_id"), ("relations", "relation_id")):
                old = {r[key]: r for r in data["lci"][table]}
                for row in addition.lci.model_dump(mode="json")[table]:
                    rid = row[key]
                    if rid in old:
                        if row != old[rid]: rejected.append(rid)
                    elif rid in original:
                        rejected.append(rid)
                    else:
                        data["lci"][table].append(row)
                        added_ids.append(rid)
            # One disclosed structural-assumption record covers the newly added
            # process/relation IDs; never alter its statement or an existing row.
            for assumption in data["lci"]["evidence_and_uncertainty"]["assumptions_or_unknowns"]:
                if assumption["record_id"] == "assumption:a7:structure":
                    assumption["affected_object_ids"] = sorted(set(assumption["affected_object_ids"]) | {
                        x for x in added_ids if x in {p.node_id for p in addition.lci.foreground_processes}
                        or x in {r.relation_id for r in addition.lci.relations}})
            data["estimates"].update({k: v.model_dump(mode="json") for k, v in addition.estimates.items() if k in added_ids})
            data["object_owners"].update({k: v for k, v in addition.object_owners.items() if k in added_ids})
            attempt = {"round": round_index, "route": "lifecycle_agent", "allowed_stages": list(missing),
                "added_node_ids": added_ids, "unauthorized_changes": rejected, "accepted": False}
            attempts.append(attempt)
            delivered_stages = {p["stage"] for p in supplement_result.processes}
            new_program_errors = [i for i in supplement_result.issues if
                (i["issue_type"] == "missing_exchange_category" and i.get("stage") in delivered_stages)
                or i["issue_type"] == "missing_purchased_transport" or i["issue_type"].endswith("mass_violation")]
            if new_program_errors:
                attempt["new_errors"] = new_program_errors
                continue
            if rejected:
                continue
            candidate = ReviewDocument.model_validate(data)
            if any(_objects(candidate).get(k) != v for k, v in original.items()):
                attempt["unauthorized_changes"] = ["existing_object_changed"]
                continue
            checked = await self.checkpoint(candidate, "lci_review", repair=False)
            remaining = [s for s in missing if s not in {p.stage for p in candidate.lci.foreground_processes}]
            new = _regressions([i for i in result.issues if i.status == "unresolved"],
                               [i for i in checked.issues if i.status == "unresolved"])
            attempt["new_errors"] = [i.model_dump(mode="json") for i in new]
            if len(remaining) < len(missing) and not new and checked.audit.get("semantic_review_complete"):
                attempt["accepted"] = True
                result, missing = checked, remaining
                result.requires_rebuild = sorted(set(result.requires_rebuild) | {"mapping", "calculation"})
        for stage in missing:
            issue = make_issue(result.document, [result.document.bom.root_node_id], "lifecycle",
                "Required stage remains missing: " + stage, origin="program", check_key="missing_stage:"+stage)
            issue.status = "unresolved"
            result.issues.append(issue)
        result.audit["lifecycle_addition_repairs"] = attempts
        result.audit["h4"]["accepted_patches"] += sum(a["accepted"] for a in attempts)
        result.audit["h4"]["misrepair_candidates"] += sum(bool(a["unauthorized_changes"] or a.get("new_errors")) for a in attempts)
        result.audit["h4"]["unresolved_issue_ids"] = [i.issue_id for i in result.issues if i.status == "unresolved"]
        result.rounds_completed = len(attempts)
        result.status = "unresolved" if any(i.status == "unresolved" for i in result.issues) else "completed"
        self.events.append({"event": "lifecycle_addition_repairs", "attempts": attempts})
        self.archive("qa/additions-" + uuid4().hex + ".json", result.model_dump(mode="json"))
        self.qa_results.append(result)
        return result

    async def continue_after_qa(self, result):
        doc = result.document
        node_ids = sorted({nid for dispatch in result.dispatch_requests
                           for nid in dispatch.get("node_ids", [])})
        node_ids = sorted(set(node_ids) | {r.node_id for r in doc.bom.node_records if r.status == "needs_expansion"})
        if node_ids:
            coord = self.coordinator()
            observations = {}
            for row in result.audit.get("rounds", []):
                for attempt in row.get("attempts", []):
                    if attempt.get("accepted"):
                        from agents.decomposition.bom_contracts import NodeObservation
                        observations.update({k: NodeObservation.model_validate(v)
                            for k, v in (attempt.get("patch") or {}).get("observations", {}).items()})
            doc.bom = await coord.resume(doc.bom, node_ids, observations)
            self.sync_sources(coord)
            self.events.append({"event": "qa_bom_continuation", "node_ids": node_ids,
                                "rounds_total": doc.bom.run_audit.rounds_completed})
        return doc

    def lifecycle(self, bom, prepared=None, stages_override=None):
        if not self.config.lifecycle:
            return LifecycleResult(enabled=False)
        # Rebuilt lifecycle is a new generation, not a replay of a previous model
        # answer. Only source snapshots are cacheable across these stages.
        self.estimator.planned.clear()
        self.estimator.proposals.clear()
        stages = [s for s in self.inputs.public_task.boundary_stages if s in BOUNDARIES[self.inputs.system_boundary]]
        if stages_override is not None:
            if set(stages_override) - set(stages):
                raise ValueError("repair requested a stage outside the declared boundary")
            stages = list(stages_override)
        children = {n.parent_id for n in bom.nodes}
        purchased = [r.node_id for r in bom.node_records if r.node_id not in children and r.status != "truncated"]
        doc = make_document(bom, self.fu)
        req = LifecycleRequest(case_id=bom.case_id, bom=bom, functional_unit=self.fu,
            system_boundary=self.inputs.system_boundary, included_lifecycle_stages=stages,
            purchased_node_ids=purchased, evidence=list(self.sources.values()),
            product_mass=doc.estimates.get(bom.root_node_id))
        groups = [("lifecycle_agent", stages)]
        if self.config.split_manufacturing and "manufacturing" in stages:
            groups = [("manufacturing_agent", ["manufacturing"]),
                      ("lifecycle_agent", [s for s in stages if s != "manufacturing"])]
        plans, outcomes = {}, {}
        for owner, group in groups:
            if not group:
                continue
            if prepared is None:
                payload, _ = self.gateway.call("lifecycle", owner, {
                    "request": req.model_dump(mode="json", exclude={"bom"}),
                    "bom": [{"node": n.model_dump(mode="json"),
                             "record": next(r for r in bom.node_records if r.node_id == n.node_id).model_dump(mode="json")}
                            for n in bom.nodes],
                    "stages": group}, LifecyclePayload)
            else:
                payload = LifecyclePayload(processes=[p for p in prepared.processes if p.stage in group],
                                           estimates=prepared.estimates)
            self.estimator.planned.update(payload.estimates)
            plans[owner] = payload.processes
            for p in payload.processes:
                if p.stage not in group:
                    raise ValueError("lifecycle proposal exceeded its assigned boundary")
                for e in p.exchanges:
                    ctx = EstimationContext(question_id=req.case_id, object_id=e.exchange_id,
                        quantity_name=e.category, unit=e.unit, query=e.name, functional_unit=self.fu, evidence=req.evidence)
                    # Preserve the authoritative denylist ID independently of case naming.
                    online_ctx = ctx.model_copy(update={"question_id": self.inputs.question_id})
                    outcomes[digest(ctx)] = self.estimator.estimate(online_ctx)
        # A6's existing offline validator consumes prevalidated A4 results. Web
        # retrieval above went through the guarded A4 path; no new web bypass.
        class ReplayEstimation(EstimationProtocol):
            def estimate(self, context): return outcomes[digest(context)].model_copy(deep=True)
        class ReplayPlan:
            def plan(self, *, request, stages, owner): return plans[owner]
        replay = ReplayEstimation(policy=self.estimator.policy.model_copy(update={"online_retrieval": False}))
        result = supplement(req, policy=LifecyclePolicy(enabled=True, split_manufacturing=self.config.split_manufacturing),
                            executor=ReplayPlan(), estimation=replay)
        result.audit["actual_estimation_identity"] = self.estimator.identity()
        if self.config.orchestration == "single":
            for row in result.processes + result.exchanges:
                row["owner"] = "main_agent"
        self.sync_sources()
        self.lifecycle_results.append(result)
        for row in result.processes + result.exchanges:
            oid = row.get("exchange_id") or row["process_id"]
            self.gateway.memory.shared.claim(oid, row["owner"])
            if "exchange_id" in row:
                self.gateway.memory.tags.relate(row["exchange_id"], row["process_id"])
        self.gateway.memory.shared.set_fact("version", "lifecycle", digest(result), by="controller")
        self.archive("stages/lifecycle-" + str(len(self.lifecycle_results)) + ".json", result.model_dump(mode="json"))
        return result

    def enforce(self, doc, stage):
        """Format, unit and mass rules: code guarantees them for every agent run. The bare baseline stays unaided."""
        if self.config.orchestration == "bare":
            return doc
        try:
            draft = getattr(self.gateway, "draft", None) if stage == "bom" else None
            doc, moves, left = enforce_document(doc, self.inputs.total_mass_kg, draft)
            if stage == "bom":
                doc.estimates.update(estimates_from_bom(doc.bom))
        except Exception as exc:  # noqa: BLE001 - a fault here is reported by the health check, it must not cost the answer
            moves, left = [], [{"rule": "rule_check_failed", "error": f"{type(exc).__name__}: {exc}"[:300]}]
        self.events.append({"event": "invariants", "stage": stage, "moves": moves, "left": left})
        self.archive(f"invariants_{stage}.json", {"moves": moves, "left": left})
        return doc

    async def agent_flow(self, prepared):
        """From the split parts tree to the reviewed answer: two checkpoints, lifecycle rebuilt after a BOM repair."""
        doc = self.enforce(make_document(self.bom, self.fu), "bom")
        result = await self.checkpoint(doc, "bom_review")
        doc = self.enforce(await self.continue_after_qa(result), "bom_qa")
        self.bom = doc.bom
        lifecycle = self.lifecycle(doc.bom, prepared)
        doc = make_document(doc.bom, self.fu, lifecycle, previous=doc)
        result = await self.checkpoint(doc, "lci_review")
        doc = await self.continue_after_qa(result)
        if "lifecycle" in result.requires_rebuild or digest(doc.bom) != digest(self.bom):
            self.events.append({"event": "lifecycle_invalidated_by_bom_repair"})
            lifecycle = self.lifecycle(doc.bom)
            doc = make_document(doc.bom, self.fu, lifecycle, previous=doc)
            # The repair allowance has been consumed; recheck, never open
            # an unbounded outer repair loop.
            checked = await self.checkpoint(doc, "lci_review", repair=False)
            doc = checked.document
        return doc, lifecycle

    async def run(self):
        status, failure, final = "failed", None, None
        try:
            if self.config.mode == "quantity_pack":
                if not self.inputs.quantity_targets:
                    raise ValueError("quantity_pack requires 1--12 preselected public quantity targets")
                results = {}
                for t in self.inputs.quantity_targets:
                    results[t.object_id] = self.estimator.estimate(EstimationContext(
                        question_id=self.inputs.question_id, object_id=t.object_id, quantity_name=t.quantity_name,
                        unit=t.unit, query=t.name, functional_unit=self.fu, evidence=list(self.sources.values()))).model_dump(mode="json")
                final = {"quantity_pack": results}
                self.archive("quantity_pack.json", final)
                status = "completed" if all(v["estimate"] for v in results.values()) else "unresolved"
            else:
                prepared = None
                coord = self.coordinator()
                if self.config.orchestration == "bare":
                    reply, _ = self.gateway.call("bare", "main_agent", {
                        "task": self.request.model_dump(mode="json", exclude={"complexity"}),
                        "public_evidence": self.evidence.model_dump(mode="json"),
                        "stages": self.inputs.public_task.boundary_stages}, BarePayload)
                    if reply.result.case_id != self.request.case_id or reply.result.answer_id != self.request.answer_id:
                        raise ValueError("bare response identity mismatch")
                    if validate_result_constraints(reply.result, allowed_evidence_ids=set(self.sources), conflicting_evidence_pairs=set()):
                        raise ValueError("bare response invalid tree")
                    coord.tree, coord.observations = reply.result, reply.observations
                    coord.validate_observations(reply.observations, {n.node_id: n for n in reply.result.nodes})
                    for n in coord.tree.nodes:
                        coord.add_record(n.node_id, None)
                        coord.records[n.node_id].status = "stopped"
                        coord.records[n.node_id].reason_code = "bare_model_submission"
                    self.bom = BOMResultV2(**reply.result.model_dump(), policy=coord.policy,
                        node_records=list(coord.records.values()), estimation_requests=[], run_audit=coord.audit)
                    prepared = reply.lifecycle
                    self.estimator.allow_calls = False
                else:
                    self.bom = await coord.run()
                self.sync_sources(coord)
                self.archive("stages/bom_initial.json", self.bom.model_dump(mode="json"))
                doc, lifecycle = await self.agent_flow(prepared)
                doc = self.enforce(doc, "final")
                self.bom = doc.bom
                if getattr(self.gateway, "channel_failure", None):
                    raise RuntimeError(self.gateway.channel_failure)
                if self.config.execution == "paid" and getattr(self.gateway, "accepted_replies", None) == 0:
                    raise ValueError("no usable model reply for this question")
                self.archive("final_document.json", doc.model_dump(mode="json"))  # saved first: the answer outlives any later step
                final = to_scoring(doc, self.inputs.public_task, self.config, self.sources)
                self.archive("final_lci.json", final.model_dump(mode="json"))
                unresolved = any(i.status == "unresolved" for i in self.qa_results[-1].issues) if self.qa_results else False
                present = {p.stage for p in doc.lci.foreground_processes} if doc.lci else set()
                repaired_stages = {s for e in self.events if e["event"] == "lifecycle_addition_repairs"
                                   for a in e["attempts"] if a["accepted"] for s in a["allowed_stages"]}
                life_issues = [i for i in lifecycle.issues if not (
                    i["issue_type"] == "missing_stage" and i.get("stage") in present)
                    and not (i["issue_type"] == "missing_exchange_category" and i.get("stage") in present
                             and i.get("stage") in repaired_stages)]
                status = "unresolved" if unresolved or life_issues or any(r.incomplete or r.estimate_pending for r in self.bom.node_records) else "completed"
                if getattr(self.gateway, "repair_rounds", 0):
                    # Reminders and parts split as far as the depth limit allows are disclosed; only open errors hold an answer back.
                    last = self.qa_results[-1].issues if self.qa_results else []
                    open_errors = [i for i in last if i.status == "unresolved" and i.severity == "error"]
                    self.manifest["open_items"] = {"errors": len(open_errors), "reminders": sum(i.status == "unresolved" for i in last) - len(open_errors),
                                                   "lifecycle_notes": len(life_issues), "incomplete_parts": sum(r.incomplete for r in self.bom.node_records)}
                    status = "unresolved" if open_errors else "completed"
        except Exception as exc:
            status = "budget_refused" if isinstance(exc, BudgetRefused) or self.gate.blocked else "failed"
            failure = {"error_type": type(exc).__name__, "detail": str(exc)[:1200], "where": traceback.format_exc(limit=-3)[-900:]}
        finally:
            if getattr(self.gateway, "channel_failure", None):
                status, final = "channel_failed", None
                failure = {"error_type": "permanent_channel_error", "detail": self.gateway.channel_failure}
            outcome = status
            if status in {"failed", "unresolved"} and self.gate.calls and hasattr(self.gateway, "received_replies"):
                outcome = "invalid_answer" if self.gateway.received_replies else "no_answer"
                if self.config.execution == "paid":
                    status = outcome
            self.manifest.update(outcome=outcome, format_repair_calls=getattr(self.gateway, "format_repair_calls", 0),
                status=status, failure=failure, usage=self.gate.summary(),
                model_calls=self.gate.calls, paid_calls=self.gate.calls if self.config.execution == "paid" else 0,
                tool_usage={"local_operations": self.tool_limits.operations, "web_searches": self.retriever.web,
                            "web_documents": self.retriever.documents, "tool_cost_usd": 0.0},
                events=self.events, delivered=self.gateway.delivered,
                qa_summary=[{"mode": r.mode, "status": r.status, "h4": r.audit.get("h4"),
                             "requires_rebuild": r.requires_rebuild} for r in self.qa_results],
                synthetic=self.config.execution == "fake", scientific_acceptability="not_evaluated")
            meter = getattr(getattr(self.gateway, "transport", None), "meter", None)
            if meter and meter.http_attempts:
                usage = self.manifest["usage"]
                usage["http_attempts"] = meter.http_attempts
                usage["cost_usd"] = meter.known_usd
                usage["usage_complete"] = usage["usage_complete"] and meter.usage_complete
            if not self.manifest["usage"]["usage_complete"]:
                self.manifest["usage"]["known_cost_usd"] = self.manifest["usage"]["cost_usd"]
                self.manifest["usage"]["cost_usd"] = None
            self.manifest["observed_models"] = sorted({row["receipt"]["provider_response_model"]
                for row in self.journal.rows if row["event"] == "settled" and row["receipt"].get("provider_response_model")})
            self.manifest["cost_basis"] = "frozen token prices, no assumed cache discount"
            self.archive("manifest.json", self.manifest)
            self.archive("memory.json", self.gateway.memory.to_dict())
            if self.bom:
                self.archive("dispatch_decisions.json", self.bom.run_audit.events)
            self.journal.close()
        return {"manifest": self.manifest, "answer": final}


def run_pipeline(inputs, config, **ports):
    """Synchronous CLI/notebook entry; async applications can await Pipeline.run()."""
    return asyncio.run(Pipeline(inputs, config, **ports).run())
