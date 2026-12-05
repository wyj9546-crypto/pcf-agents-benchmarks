"""Agent-only LCI pipeline: BOM -> QA/repair -> lifecycle -> QA/repair -> AnswerV2.

Reuses the v1 continuation/projection helpers, not its runner.
All external generation passes through ModelGateway; fake is the default.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

from pydantic import Field
from agents.decomposition.bom_contracts import BOMPolicyV2, StopRule
from agents.estimation_protocol import (Contract, EstimationProtocol, QuantityEstimate,
    TierAttempt, convert_estimate)
from agents.lci_contract_repair import focus_sources
from agents.lci_memory import MemoryLayers
from agents.llm_endpoints import endpoint_for
from agents.lci_model import ModelGateway, ChatExecutor
from agents.lci_spend_ledger import open_ledger
from agents.pipeline_core.budget import BudgetRefused
from agents.pipeline_core.config import (Allocation, PipelineConfig as LegacyConfig,
    PipelineInput, digest)
from agents.pipeline_core.ports import BOMPort, QAPort, Estimator
from agents.pipeline_core.service import Pipeline as ExistingPipeline, preflight, EmptyCatalog
from agents.pipeline_core.synthetic import FakeExecutor, FakeCatalog, synthetic_input


class PipelineConfig(Contract):
    model_id: str = "fake-offline"
    execution: Literal["fake", "paid"] = "fake"
    paid_approved: bool = False
    approval_id: str | None = None
    budget: Allocation = Field(default_factory=lambda: Allocation(
        max_input_tokens_per_call=160000, max_total_tokens=5000000))
    bom: BOMPolicyV2 = Field(default_factory=BOMPolicyV2)
    # Task memory is off by default: sub-agents work on separate subtrees and each call already carries the task.
    # MemoryLayers() switches it back on.
    memory: MemoryLayers = Field(default_factory=lambda: MemoryLayers(task_card=False, parts=False, related=False))
    qa_rounds: int = Field(default=2, ge=0, le=2)
    # Contract normalization plus validation-feedback repair calls; 0 = single attempt.
    format_repair_rounds: int = Field(default=0, ge=0, le=3)
    # Provider routing passed through to the endpoint, e.g. {"order": ["<provider>"], "allow_fallbacks": true};
    # None keeps the strict default.
    provider_routing: dict | None = None
    disable_reasoning: bool = False
    transport_retries: int = Field(default=0, ge=0, le=5)
    allow_ecoinvent_catalog: bool = False
    parallel_subagents: bool = False
    split_manufacturing: bool = False
    model_parameters: dict = Field(default_factory=lambda: {"temperature": 0})
    # Explicit identities; material leaves are not automatically purchased assemblies.
    purchased_node_ids: list[str] = Field(default_factory=list)
    # Design switches. scripts/run_lci_agent.py sets the configuration the system uses (orchestration "single",
    # qa "off", completeness steps, review agent and product card on); the defaults below are kept for compatibility.
    orchestration: Literal["multi", "single"] = "multi"  # single: one agent plays every role and checks its own work
    qa: Literal["independent", "off"] = "independent"  # off: no review and no repair
    enforce_rules: bool = True  # False: code no longer enforces format, unit and mass rules
    # False switches off every LCI-specific design at once: code rules, review and repair, tiered evidence-based
    # estimation (model estimates only), database-driven stopping (fixed depth instead), small-part grouping, cut-off.
    lci_designs: bool = True
    # Outside-product stages: one reply lists every stage's processes and flows, then quantities are estimated
    # in batches of 20 flows; neither call carries task memory, since its input already lists the parts.
    # per_stage is the alternative: one request per stage with quantities inline.
    lifecycle_mode: Literal["list_then_estimate", "per_stage"] = "list_then_estimate"
    # Review design: "once" = parts -> outside-product stages -> one review with local, batched repairs of hard
    # errors -> only the flows of changed parts adjusted by code. "two_checkpoints" reviews after the parts tree and
    # after the stages, and rebuilds the outside-product stages after a repair.
    review_mode: Literal["once", "two_checkpoints"] = "once"
    # The single review only discloses: its findings go into the answer, nothing is patched. True restores the repairs.
    review_repairs: bool = False
    # Task rules, taken from every question's public rules: assemblies and components are split down to materials
    # instead of stopping at a whole-part database record; a module-wise first layer without catch-all groups;
    # manufacturing as unit operations per first-layer part; the scenario's fixed parameters as a checklist that code
    # verifies, with one top-up call for what is missing.
    task_rules: bool = True
    # Granularity: "purchased_components" splits down to materials and purchased components (chips, bare boards,
    # cells, passives, connectors, cables), which stay one row with type, specification and mass. "materials" splits
    # every assembly and component until only materials are left.
    granularity: Literal["purchased_components", "materials"] = "purchased_components"
    # Material make-up first: the main agent states what the whole product is made of before the tree, code sends a
    # clear contradiction between the two back once, and expansions are told the make-up
    # (agents/lci_material_budget.py). Off by default: the stated make-up tends to be less reliable than the tree.
    material_budget: bool = False
    # Two steps on the first draft (agents/lci_draft_refine.py), part of the task rules: one call names the parts
    # the draft forgot and code puts them in (on); the masses of the first-layer modules are estimated
    # first_layer_votes times in all and the median is used (one estimate by default).
    complete_draft: bool = True
    first_layer_votes: int = Field(default=1, ge=1, le=5)
    # Completeness of processes and flows: after the life-cycle listing, code looks for a fixed list of commonly
    # forgotten flows (agents/scenario_checklist.STAGE_ITEMS) and one top-up call lists what is missing and
    # applies. Off here; scripts/run_lci_agent.py switches it on.
    complete_flows: bool = False
    # The review agent (agents/lci_review_agent.py), after the LCI agent and before the mapping agent. Code
    # checks the finished answer (parts against flows, end rows that no emission factor can be found for), writes a
    # sheet of findings and hands each back once: vague names to the structure agent, missing flows to the
    # process-and-flow agent. The two completeness steps above and the code rules are its other checks. Off here;
    # scripts/run_lci_agent.py switches it on.
    review_agent: bool = False
    # The product card (agents/lci_config_card.py): one call before the first draft fixes what a one-sentence
    # task leaves open (configuration, where made and sold, transport, packaging, service life and consumption in use,
    # end of life), and every later call of the LCI agent receives it. Off here; on in scripts/run_lci_agent.py.
    config_card: bool = False


def _mass_kg(node):
    """Midpoint mass of a part in kg, or None when it has no mass."""
    from agents.lci_invariants import MASS_TO_KG
    unit = (node.quantity_unit or (node.quantity_range.unit if node.quantity_range else None) or "").strip().lower()
    factor = MASS_TO_KG.get(unit)
    if factor is None:
        return None
    if node.quantity_range is not None and node.quantity_range.lower is not None and node.quantity_range.upper is not None:
        middle = (node.quantity_range.lower + node.quantity_range.upper) / 2
    else:
        middle = node.quantity_value
    return middle * factor if isinstance(middle, (int, float)) and middle > 0 else None


def _scale_quantity(quantity, ratio):
    if not isinstance(quantity, dict):
        return quantity
    out = dict(quantity)
    if isinstance(out.get("value"), (int, float)):
        out["value"] = out["value"] * ratio
    if isinstance(out.get("range"), dict):
        out["range"] = {**out["range"], **{k: out["range"][k] * ratio for k in ("lower", "upper")
                                            if isinstance(out["range"].get(k), (int, float))}}
    return out


def adjust_lifecycle(lifecycle, old_bom, new_bom, explanatory_ids):
    """After a review repair, code updates only the flows tied to the parts that changed; no new model call.

    A flow tied to a part whose mass changed is scaled by new/old mass; a flow tied to a part now marked as
    explanation (or gone) is dropped, since that part is no longer counted.
    """
    old = {n.node_id: _mass_kg(n) for n in old_bom.nodes}
    new = {n.node_id: _mass_kg(n) for n in new_bom.nodes}
    dropped, scaled, kept = [], [], []
    out = lifecycle.model_copy(deep=True)
    for e in out.exchanges:
        nid = e.get("node_id")
        if nid and (nid in explanatory_ids or nid not in new):
            dropped.append(e["exchange_id"])
            continue
        if nid and old.get(nid) and new.get(nid) and abs(new[nid] / old[nid] - 1) > 1e-9:
            e["quantity"] = _scale_quantity(e.get("quantity"), new[nid] / old[nid])
            scaled.append(e["exchange_id"])
        kept.append(e)
    out.exchanges = kept
    out.audit = {**out.audit, "after_review": {"dropped_flows": dropped, "scaled_flows": scaled}}
    return out


def merge_lifecycle(base, extra):
    """Add a stage-fill result to the main one; ids that collide get a suffix."""
    out = base.model_copy(deep=True)
    used = {p["process_id"] for p in out.processes} | {e["exchange_id"] for e in out.exchanges}

    def fresh(raw):
        name, serial = raw, 2
        while name in used:
            name, serial = f"{raw}-{serial}", serial + 1
        used.add(name)
        return name

    renamed = {}
    for p in extra.processes:
        renamed[p["process_id"]] = fresh(p["process_id"])
        out.processes.append({**p, "process_id": renamed[p["process_id"]]})
    for e in extra.exchanges:
        out.exchanges.append({**e, "exchange_id": fresh(e["exchange_id"]),
                              "process_id": renamed.get(e["process_id"], e["process_id"])})
    filled = {p["stage"] for p in extra.processes}
    out.issues = [i for i in out.issues if not (i.get("issue_type") == "missing_stage" and i.get("stage") in filled)] + list(extra.issues)
    out.audit = {**out.audit, "missing_stage_fill": extra.audit}
    return out


def reapply_lci_repairs(doc, result):
    """Accepted flow and process repairs survive the code rebuild of the outside-product rows."""
    from agents.qa.checks import row_id
    from agents.qa.contracts import ReviewDocument
    if doc.lci is None:
        return doc
    rows, estimates = [], {}
    bom_ids = {n.node_id for n in doc.bom.nodes}
    for r in result.audit.get("rounds", []):
        for a in r.get("attempts", []):
            if a.get("accepted") and a.get("patch"):
                rows += a["patch"].get("lci_rows") or []
                estimates.update({k: v for k, v in (a["patch"].get("estimates") or {}).items() if k not in bom_ids})
    if not rows and not estimates:
        return doc
    data = doc.model_dump(mode="json")
    present = {row_id(x) for table in ("foreground_processes", "exchanges") for x in data["lci"][table]}
    for row in rows:
        if row["object_id"] in present:
            data["lci"][row["table"]] = [row["replacement"] if row_id(x) == row["object_id"] else x for x in data["lci"][row["table"]]]
    data["estimates"].update({k: v for k, v in estimates.items() if k in present})
    try:
        return ReviewDocument.model_validate(data)
    except ValueError:
        return doc


class PipelineEstimator(Estimator):
    """A4 validation first; a separate metered T5 proposal only for unresolved data."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.memo = {}

    def estimate(self, context):
        memo_key = (context.object_id, context.quantity_name, context.unit, context.query)
        if self.gateway.repair_rounds and memo_key in self.memo:
            return self.memo[memo_key]
        result = super().estimate(context)
        if result.estimate is None:
            dumped = context.model_dump(mode="json")
            if self.gateway.repair_rounds:
                dumped["evidence"] = focus_sources(dumped["evidence"], context.query + " " + context.object_id, 2000)
            prior, _ = self.gateway.call("estimate_prior", "lifecycle_agent" if context.quantity_name != "mass" else "main_agent",
                {"context": dumped,
                 "previous_attempts": [a.model_dump() for a in result.attempts]}, QuantityEstimate)
            if prior.basis_tier != "T5" and self.gateway.repair_rounds and prior.range is not None \
                    and prior.range.lower < prior.range.upper:
                # This call only asks for a model prior; relabel instead of discarding the range.
                prior = prior.model_copy(update={"basis_tier": "T5", "value": None, "source_ids": [],
                    "derivation_or_source": f"(relabelled from {prior.basis_tier}) {prior.derivation_or_source}"})
            prior = convert_estimate(prior, context.unit)
            if prior.basis_tier != "T5":
                raise ValueError("fallback must disclose model experience as T5")
            result.estimate = prior
            result.attempts.append(TierAttempt(tier="T5", status="accepted", reason="metered model-experience interval"))
            result.needs_recheck = context.share_upper is None or context.share_upper >= self.policy.high_share_threshold
            result.recheck_reason = "Uncalibrated model-prior range requires QA" if result.needs_recheck else None
            self.trace[context.object_id] = result
            self.gateway.archive("estimates/fallback-" + __import__("uuid").uuid4().hex + ".json",
                {"context": context.model_dump(mode="json"), "outcome": result.model_dump(mode="json")})
        self.memo[memo_key] = result
        return result


class Pipeline(ExistingPipeline):
    def __init__(self, inputs: PipelineInput, config: PipelineConfig, *, output_dir,
                 executor=None, catalog=None, ledger=None, ledger_path=None, template_search=None):
        self.settings = PipelineConfig.model_validate(config.model_dump())
        c = self.settings
        if c.execution == "paid" and (not c.paid_approved or not c.approval_id):
            raise BudgetRefused("explicit paid approval marker and approval_id required")
        if c.execution == "fake" and (executor is None or getattr(executor, "is_fake", False) is not True):
            raise ValueError("fake execution requires an explicit FakeExecutor")
        if c.execution == "fake" and (c.budget.input_usd_per_million or c.budget.output_usd_per_million):
            raise ValueError("FakeExecutor uses zero prices; simulated charges belong in ledger tests")
        if c.execution == "paid" and executor is not None:
            raise ValueError("paid execution uses the configured ChatExecutor only")
        bom, qa, estimation, cutoff = c.bom.model_copy(deep=True), c.qa, "local", True
        self.rules_on = c.enforce_rules and c.lci_designs
        if not c.lci_designs:
            qa, estimation, cutoff = "off", "prior", False
            bom.stop_rule, bom.group_small_nodes = StopRule.FIXED_DEPTH, False
        if c.orchestration == "single":
            bom.K = 0
            qa = "self_check" if qa != "off" else "off"
        legacy = LegacyConfig(model_id=c.model_id, execution=c.execution, condition_id="lci_pipeline",
            budget=c.budget, bom=bom, qa_rounds=c.qa_rounds, split_manufacturing=c.split_manufacturing,
            model_parameters=c.model_parameters, base_url=endpoint_for(c.model_id).base_url,
            api_key_env=endpoint_for(c.model_id).key_env, tool_snapshot_id="caller-supplied-or-unavailable",
            allow_ecoinvent_catalog=c.allow_ecoinvent_catalog, orchestration=c.orchestration, qa=qa,
            estimation=estimation, cutoff_enabled=cutoff)
        catalog = catalog or EmptyCatalog()
        identity = preflight(legacy, inputs, catalog.list_catalogs())["run_identity"]
        approval = None
        if c.execution == "paid":
            if c.budget.max_cost_usd <= 0:
                raise BudgetRefused("positive paid allocation required")
            if ledger is None:
                if ledger_path is None:
                    raise BudgetRefused("shared ledger_path required for paid execution")
                ledger = open_ledger(ledger_path, cap_usd=c.budget.max_cost_usd, approval_id=c.approval_id)
            approval = {"approved": True, "approval_id": c.approval_id,
                        "run_identity": identity, "cap_usd": c.budget.max_cost_usd}
            executor = ChatExecutor(approved=c.paid_approved, model_id=c.model_id,
                budget=c.budget, model_parameters=c.model_parameters,
                provider_routing=c.provider_routing, disable_reasoning=c.disable_reasoning,
                transport_retries=c.transport_retries)
        super().__init__(inputs, legacy, output_dir=output_dir, transport=executor,
            catalog=catalog, template_search=template_search, approval=approval, campaign_ledger=ledger)
        self.gateway = ModelGateway(self.config, self.gate, executor, self.archive, inputs.public_task, c.memory)
        self.gateway.repair_rounds = c.format_repair_rounds
        self.gateway.single = c.orchestration == "single"
        self.gateway.enforce_rules = self.rules_on
        if c.task_rules:
            from agents.scenario_checklist import checklist
            self.gateway.task_rules = True
            self.gateway.checklist = checklist(inputs.public_task)
            self.gateway.purchased_components = c.granularity == "purchased_components"
            self.gateway.material_budget_on = c.material_budget
            self.gateway.complete_draft, self.gateway.first_layer_votes = c.complete_draft, c.first_layer_votes
            self.gateway.config_card = c.config_card
        if c.lifecycle_mode == "list_then_estimate":
            self.gateway.lifecycle_list_only = True
            self.gateway.no_memory_ops = frozenset({"lifecycle", "estimate_batch"})
        self.estimator = PipelineEstimator(self.gateway, self.retriever)
        self.bom_port, self.qa_port = BOMPort(self.gateway), QAPort(self.gateway)
        if c.parallel_subagents:
            self.bom_port.parallel_expand = True
            self.gate.concurrent = True
            self.gate.tolerate_unknown = True
        self.used = False

    def archive(self, path, payload):
        if path in {"manifest_start.json", "manifest.json"}:
            payload["pipeline_version"] = "lci-pipeline/2"
            payload["agent_settings"] = self.settings.model_dump(mode="json")
            payload["agent_settings_sha256"] = digest(self.settings)
            import hashlib
            root = Path(__file__).absolute().parents[1]
            payload["v2_source_hashes"] = {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [Path(__file__).absolute(), *(root / "agents").glob("lci_*.py")]}
            if self.settings.execution == "paid":
                route = endpoint_for(self.settings.model_id)
                payload["cost_basis"] = "provider usage.cost" if route.openrouter else "reported tokens at channel list prices"
            else:
                payload["cost_basis"] = "FakeExecutor, zero paid calls"
            payload["dependencies"] = {"catalog": "caller supplied; empty catalogue discloses unresolved database stopping",
                "web_library": "out of scope; online retrieval disabled",
                "shared_memory_changes": "none"}
        return super().archive(path, payload)

    def lifecycle(self, bom, prepared=None, stages_override=None):
        from agents.foreground_lci.lifecycle_agent import (
            BOUNDARIES, LifecyclePolicy, LifecycleRequest, supplement, RuntimeLifecycleExecutor)
        from agents.pipeline_core.projection import make_document
        self.estimator.planned.clear()
        self.estimator.proposals.clear()
        stages = [s for s in self.inputs.public_task.boundary_stages if s in BOUNDARIES[self.inputs.system_boundary]]
        if stages_override is not None:
            if set(stages_override) - set(stages):
                raise ValueError("repair stage outside boundary")
            stages = list(stages_override)
        request = LifecycleRequest(case_id=bom.case_id, bom=bom, functional_unit=self.fu,
            system_boundary=self.inputs.system_boundary, included_lifecycle_stages=stages,
            purchased_node_ids=[n for n in self.settings.purchased_node_ids if n in {x.node_id for x in bom.nodes}],
            evidence=list(self.sources.values()),
            product_mass=make_document(bom, self.fu).estimates.get(bom.root_node_id))
        result = supplement(request, policy=LifecyclePolicy(enabled=True,
            split_manufacturing=self.settings.split_manufacturing, one_call=self.settings.lifecycle_mode == "list_then_estimate"),
            executor=RuntimeLifecycleExecutor(self.gateway, self.estimator), estimation=self.estimator)
        if self.settings.orchestration == "single":
            for row in result.processes + result.exchanges:
                row["owner"] = "main_agent"
        self.sync_sources()
        self.lifecycle_results.append(result)
        for row in result.processes + result.exchanges:
            oid = row.get("exchange_id") or row["process_id"]
            self.gateway.memory.shared.claim(oid, row["owner"])
            if "exchange_id" in row:
                self.gateway.memory.tags.relate(oid, row["process_id"])
        self.gateway.memory.shared.set_fact("version", "lifecycle", digest(result), by="controller")
        self.archive("stages/lifecycle-" + str(len(self.lifecycle_results)) + ".json", result.model_dump(mode="json"))
        return result

    def qa_policy(self, *, repair=True):
        return super().qa_policy(repair=repair).model_copy(update={"enforce_rules": self.rules_on})

    def coordinator(self):
        coord = super().coordinator()
        coord.decompose_composites = self.settings.task_rules
        coord.stop_at_purchased = self.settings.task_rules and self.settings.granularity == "purchased_components"
        return coord

    def cover_checklist(self, doc, lifecycle):
        """Fixed scenario parameters no part, process or flow covers get one top-up listing call; code verifies."""
        from agents.scenario_checklist import STAGE_ITEMS, uncovered
        from agents.pipeline_core.projection import make_document
        from agents.foreground_lci.lifecycle_agent import BOUNDARIES
        # The scenario's fixed parameters, and the flows inventories commonly leave out.
        in_boundary = set(self.inputs.public_task.boundary_stages)
        stage_of = {"manufacturing": "manufacturing", "packaging": "packaging", "end of life": "end_of_life"}
        common = [i for i in STAGE_ITEMS if stage_of.get(i["id"].split(":")[0], "upstream_transport") in in_boundary] \
            if self.settings.complete_flows else []
        items = [*self.gateway.checklist, *common]
        missing = uncovered(items, doc) if items else []
        event = {"event": "scenario_checklist", "items": len(self.gateway.checklist), "common_flow_items": len(common),
                 "missing_before": [i["id"] for i in missing]}
        if missing:
            stages = [s for s in self.inputs.public_task.boundary_stages if s in BOUNDARIES[self.inputs.system_boundary]]
            self.gateway.checklist_focus = {"items": [{"item": i["id"], "value": i["value"]} for i in missing],
                                            "words": [i["words"] for i in missing],
                                            "existing": [p.name for p in doc.lci.foreground_processes] if doc.lci else []}
            try:
                extra = self.lifecycle(doc.bom, stages_override=stages)
            finally:
                self.gateway.checklist_focus = None
            lifecycle = merge_lifecycle(lifecycle, extra)
            doc = make_document(doc.bom, self.fu, lifecycle, previous=doc)
            event["added_processes"] = len(extra.processes)
        event["missing_after"] = [i["id"] for i in uncovered(items, doc)] if items else []
        self.events.append(event)
        return lifecycle, doc

    async def agent_flow(self, prepared):
        if self.settings.review_mode != "once":
            return await super().agent_flow(prepared)
        from agents.pipeline_core.projection import make_document
        from agents.pipeline_core.config import digest
        from agents.qa.contracts import ReviewResult
        doc = self.enforce(make_document(self.bom, self.fu), "bom")
        # Parts handed back during the split are expanded now; this used to run after the first review.
        doc = self.enforce(await self.continue_after_qa(ReviewResult(document=doc, mode="bom_review", status="disabled")), "bom_qa")
        self.bom = doc.bom
        lifecycle = self.lifecycle(doc.bom, prepared)
        doc = make_document(doc.bom, self.fu, lifecycle, previous=doc)
        try:  # a completeness step, not part of the review: every variant gets it
            lifecycle, doc = self.fill_missing_stages(doc, lifecycle)
        except BudgetRefused:
            raise
        except Exception as exc:  # noqa: BLE001 - the answer so far is kept
            self.events.append({"event": "missing_stage_fill_failed", "error_type": type(exc).__name__, "detail": str(exc)[:300]})
        if self.settings.task_rules:
            try:
                lifecycle, doc = self.cover_checklist(doc, lifecycle)
            except BudgetRefused:
                raise
            except Exception as exc:  # noqa: BLE001 - the answer so far is kept
                self.events.append({"event": "scenario_checklist_failed", "error_type": type(exc).__name__, "detail": str(exc)[:300]})
        if self.settings.review_agent:
            try:
                lifecycle, doc = self.review(doc, lifecycle)
            except BudgetRefused:
                raise
            except Exception as exc:  # noqa: BLE001 - the answer so far is kept
                self.events.append({"event": "review_agent_failed", "error_type": type(exc).__name__, "detail": str(exc)[:300]})
        if self.config.qa == "off":
            return doc, lifecycle
        from agents.qa.single_review import review_once
        before, before_lifecycle = doc, lifecycle
        try:
            result = await review_once(self.request, self.evidence, doc, policy=self.qa_policy(repair=self.settings.review_repairs),
                                       executor=self.qa_port, producer_model_slug=self.config.model_id, archive_dir=self.out / "qa")
            self.qa_results.append(result)
            doc = result.document
            if digest(doc.bom) != digest(before.bom) or doc.explanatory_node_ids != before.explanatory_node_ids:
                lifecycle = adjust_lifecycle(lifecycle, before.bom, doc.bom, doc.explanatory_node_ids)
                self.events.append({"event": "lifecycle_adjusted_after_review", **lifecycle.audit.get("after_review", {})})
                doc = reapply_lci_repairs(make_document(doc.bom, self.fu, lifecycle, previous=doc), result)
        except BudgetRefused:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed review or repair must not cost the answer
            self.events.append({"event": "review_failed_answer_kept", "error_type": type(exc).__name__, "detail": str(exc)[:300]})
            return before, before_lifecycle
        return doc, lifecycle

    def review(self, doc, lifecycle):
        """The review agent: code finds, the owning agent repairs once, code accepts (agents/lci_review_agent.py)."""
        from agents import lci_review_agent as reviewer
        from agents.lci_model import SYSTEM, RowAmounts, RowNames
        from agents.foreground_lci.lifecycle_agent import BOUNDARIES
        from agents.pipeline_core.projection import make_document
        stages = [s for s in self.inputs.public_task.boundary_stages if s in BOUNDARIES[self.inputs.system_boundary]]
        sheet = {"event": "review_agent"}
        # Rows no emission factor can be found for go back to the structure agent; only names change.
        vague = reviewer.vague_rows(doc)
        sheet["vague_rows"] = [v["id"] for v in vague]
        if vague:
            reply, _ = self.gateway.call("review_rename", "main_agent", {
                "task": self.request.model_dump(mode="json", exclude={"complexity"}), "rows": vague[:60]}, RowNames,
                prompts=reviewer.rename_prompts(SYSTEM))
            names, refused = reviewer.accepted_names(vague, reply.model_dump())
            if names:
                bom = doc.bom.model_copy(update={"nodes": [n.model_copy(update={"name": names[n.node_id]}) if n.node_id in names else n
                                                           for n in doc.bom.nodes]})
                doc = make_document(bom, self.fu, lifecycle, previous=doc.model_copy(update={"bom": bom}))
            sheet["renamed"], sheet["names_refused"] = [{"id": k, "to": v} for k, v in names.items()], len(refused)
        # What the parts imply for the processes and no process of that stage shows goes back to the flow agent.
        items = reviewer.consistency_items(doc, stages)
        missing = reviewer.uncovered(items, doc)
        sheet["consistency_items"], sheet["missing_before"] = len(items), [i["id"] for i in missing]
        # Amounts (second part of the review agent): what code needs to compute them.
        masses = {n.node_id: m for n in doc.bom.nodes if (m := _mass_kg(n))}
        product_kg = self.inputs.total_mass_kg or sum(masses.get(n.node_id, 0) for n in doc.bom.nodes
                                                      if n.parent_id == doc.bom.root_node_id) or None
        card = getattr(self.gateway, "card", None) or {}

        def findings(result):
            return reviewer.amount_findings(result.processes, result.exchanges, masses, product_kg, card)
        routes = reviewer.routes_item(findings(lifecycle)) if "end_of_life" in stages else None
        if routes:  # end-of-life rows that carry less than half the product: the routes are missing, not mis-stated
            missing = [*missing, routes]
            sheet["missing_before"] = [i["id"] for i in missing]
        if missing:
            self.gateway.checklist_focus = {"items": [{"item": i["id"], "value": i["value"]} for i in missing],
                                            "words": [w for i in missing for w in (i["any"] if i is routes else [i["words"]])],
                                            "existing": [p.name for p in doc.lci.foreground_processes] if doc.lci else []}
            try:
                extra = self.lifecycle(doc.bom, stages_override=sorted({i["stage"] for i in missing}, key=stages.index))
            finally:
                self.gateway.checklist_focus = None
            lifecycle = merge_lifecycle(lifecycle, extra)
            doc = make_document(doc.bom, self.fu, lifecycle, previous=doc)
            sheet["added_processes"] = len(extra.processes)
            sheet["missing_after"] = [i["id"] for i in reviewer.uncovered(items, doc)]
        # A process listed twice in a stage (a top-up that relisted it) is merged by code.
        processes, exchanges, merged = reviewer.merge_repeated(lifecycle.processes, lifecycle.exchanges)
        if merged:
            lifecycle = lifecycle.model_copy(update={"processes": processes, "exchanges": exchanges})
        sheet["merged_processes"] = [m["name"] for m in merged]
        # Amounts that cannot be true go back to the process-and-flow agent with the figures; code accepts a new
        # amount only when the finding is gone with it.
        found = findings(lifecycle)
        sheet["amount_findings"] = [{"check": f["check"], "fix": f["fix"], "problem": f["problem"]} for f in found]
        rows = reviewer.returned_rows(found, lifecycle.processes, lifecycle.exchanges)
        if rows:
            try:
                reply, _ = self.gateway.call("review_amounts", "lifecycle_agent", {
                    "task": self.request.model_dump(mode="json", exclude={"complexity"}), "product_card": card or None,
                    "findings": [f["problem"] for f in found if f["fix"] == "amounts"][:reviewer.MAX_ROWS], "rows": rows},
                    RowAmounts, prompts=reviewer.revise_prompts(SYSTEM))
                proposed = reviewer.proposed_amounts(rows, reply.model_dump())
            except BudgetRefused:
                raise
            except Exception as exc:  # noqa: BLE001 - the findings stay on the sheet, the answer is kept
                proposed, sheet["amounts_call_failed"] = {}, type(exc).__name__ + ": " + str(exc)[:200]
            kept, left = reviewer.accepted_amounts(proposed, lifecycle.processes, lifecycle.exchanges, masses, product_kg, card)
            before = {r["id"]: r["amount"] for r in rows}
            sheet["amounts_changed"] = [{"id": i, "from": before[i], "to": v} for i, v in kept.items()]
            sheet["amounts_refused"] = len(proposed) - len(kept)
            sheet["amount_findings_after"] = [{"check": f["check"], "fix": f["fix"], "problem": f["problem"]} for f in left]
            if kept:
                lifecycle = lifecycle.model_copy(update={"exchanges": reviewer.with_amounts(lifecycle.exchanges, kept)})
        if merged or (rows and kept):
            doc = make_document(doc.bom, self.fu, lifecycle, previous=doc)
        sheet["flows_without_amount"] = len(reviewer.unquantified_flows(doc))
        doc = self.enforce(doc, "review")  # mass rules once more on the reviewed answer
        self.events.append(sheet)
        self.archive("stages/review_agent.json", sheet)
        return lifecycle, doc

    def fill_missing_stages(self, doc, lifecycle):
        """A boundary stage the listing left out gets one more listing call for that stage only, before the review."""
        from agents.foreground_lci.lifecycle_agent import BOUNDARIES
        from agents.pipeline_core.projection import make_document
        present = {p.stage for p in doc.lci.foreground_processes} if doc.lci else set()
        missing = [s for s in self.inputs.public_task.boundary_stages
                   if s in BOUNDARIES[self.inputs.system_boundary] and s not in present]
        if not missing:
            return lifecycle, doc
        extra = self.lifecycle(doc.bom, stages_override=missing)
        merged = merge_lifecycle(lifecycle, extra)
        filled = sorted({p["stage"] for p in extra.processes})
        self.events.append({"event": "missing_stages_filled", "missing": missing, "filled": filled})
        return merged, make_document(doc.bom, self.fu, merged, previous=doc)

    def enforce(self, doc, stage):
        if self.rules_on:
            return super().enforce(doc, stage)
        self.events.append({"event": "invariants", "stage": stage, "disabled": True})
        self.archive(f"invariants_{stage}.json", {"disabled": "code rules switched off", "moves": [], "left": []})
        return doc

    async def checkpoint(self, doc, mode, *, repair=True):
        try:
            return await super().checkpoint(doc, mode, repair=repair)
        except BudgetRefused:
            raise
        except Exception as exc:
            if not self.gateway.repair_rounds:
                raise
            # A failed model review or repair must not lose the answer: fall back to program checks.
            from agents.qa.service import review
            self.events.append({"event": "qa_failed_program_checks_only", "mode": mode, "error_type": type(exc).__name__})
            policy = self.qa_policy(repair=False).model_copy(update={"model_review": False})
            result = await review(self.request, self.evidence, doc, mode=mode, policy=policy, executor=self.qa_port,
                producer_model_slug=self.config.model_id, catalog=self.catalog,
                lifecycle_executor=self.qa_port, archive_dir=self.out / "qa")
            self.qa_results.append(result)
            return result

    async def run(self):
        if self.used:
            raise RuntimeError("one Pipeline instance per question; successful requests are never replayed")
        self.used = True
        try:
            return await super().run()
        finally:
            # super.run archives memory on success and failure, before this reset.
            self.gateway.memory = None
            self.gateway.observed_features.clear()
            self.estimator.trace.clear()
            self.estimator.planned.clear()
            self.estimator.proposals.clear()


def run_pipeline(inputs, config, **ports):
    return asyncio.run(Pipeline(inputs, config, **ports).run())


def main():
    """Small agent example, not the project-wide run_one/batch entry point."""
    import argparse
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ledger", type=Path)
    p.add_argument("--approve-paid", action="store_true")
    args = p.parse_args()
    inputs = PipelineInput.model_validate_json(args.input.read_text(encoding="utf-8"))
    settings = PipelineConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    settings.paid_approved = args.approve_paid
    result = run_pipeline(inputs, settings, output_dir=args.output, ledger_path=args.ledger,
        executor=FakeExecutor(inputs) if settings.execution == "fake" else None,
        catalog=FakeCatalog() if settings.execution == "fake" else None)
    print(json.dumps({"status": result["manifest"]["status"], "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
