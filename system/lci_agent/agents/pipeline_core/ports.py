"""Typed ports adapting the existing A2--A6 implementations to one gateway."""
from __future__ import annotations

import asyncio
import re
from copy import copy
from pydantic import Field

from agents.decomposition.bom import _Coordinator
from agents.decomposition.bom_contracts import (BOMInitial, BOMExpansion, BOMResultV2,
    DatabaseDecision, DatabaseReply, NodeObservation, NodeQuantity)
from agents.decomposition.contracts import SubtreePatch
from agents.decomposition.merge import graph_index, validate_result_constraints
from agents.estimation_protocol import (Contract, EstimationProtocol, EstimationPolicy,
    QuantityEstimate, TierProposal, read_structured_quantity, RetrievalResult)
from agents.foreground_lci.lifecycle_agent import ProcessProposal
from agents.pipeline_core.budget import BudgetRefused
from agents.qa.contracts import QAResponse
from agents.qa.runtime import RESPONSE_TYPES, prompts
from datamodel.schemas.task.decomposition_output import DecompositionNode, DecompositionResult


class ObservedNode(NodeObservation):
    material_count: int | None = Field(default=None, ge=0)
    process_count: int | None = Field(default=None, ge=0)


def base_observations(observations, gateway):
    result = {}
    for nid, obs in observations.items():
        gateway.observed_features[nid] = {"material_count": obs.material_count, "process_count": obs.process_count}
        result[nid] = NodeObservation.model_validate(obs.model_dump(exclude={"material_count", "process_count"}))
    return result


class InitialPayload(Contract):
    result: DecompositionResult
    observations: dict[str, ObservedNode] = Field(default_factory=dict)


class PatchPayload(Contract):
    parent_id: str
    nodes: list[DecompositionNode]
    unresolved_questions: list[str] = Field(default_factory=list)


class ExpansionPayload(Contract):
    patches: list[PatchPayload]
    observations: dict[str, ObservedNode] = Field(default_factory=dict)


class DatabaseBatch(Contract):
    decisions: dict[str, DatabaseDecision]


class DatabasePick(Contract):
    node_id: str
    choice: int = 0
    reason: str = "model choice"


class DatabasePicks(Contract):
    picks: list[DatabasePick] = Field(default_factory=list)


class EstimatePayload(Contract):
    proposals: dict[str, QuantityEstimate] = Field(default_factory=dict)


class LifecyclePayload(Contract):
    processes: list[ProcessProposal]
    estimates: dict[str, QuantityEstimate] = Field(default_factory=dict)


class BarePayload(InitialPayload):
    lifecycle: LifecyclePayload


class BOMPort:
    def __init__(self, gateway):
        self.gateway = gateway
        self.parallel_expand = False

    def publish(self, nodes, actor):
        # The coordinator calls this only after structural/evidence validation.
        memory = self.gateway.memory
        for node in nodes:
            memory.shared.claim(node.node_id, actor)
            if hasattr(memory, "note_part"):  # the v2 memory shows each part's path and siblings
                memory.note_part(node.node_id, node.name, node.parent_id)
            if node.parent_id:
                memory.tags.relate(node.node_id, node.parent_id)
            memory.record(actor, "controller", __import__("json").dumps({
                "event": "accepted_bom_node", "node": node.model_dump(mode="json", exclude={"notes", "uncertainty_note"})},
                ensure_ascii=False), tags=[node.node_id, *([node.parent_id] if node.parent_id else [])])

    async def initial_decomposition(self, request, evidence, policy, *, max_output_tokens):
        reply, receipt = self.gateway.call("bom_initial", "main_agent", {
            "task": request.model_dump(mode="json"), "evidence": evidence.model_dump(mode="json"),
            "policy": policy.model_dump(mode="json", exclude={"budget"})}, InitialPayload, max_output_tokens)
        return BOMInitial(result=reply.result, observations=base_observations(reply.observations, self.gateway), model_call=receipt)

    async def expand(self, request, task, policy):
        actor = task.subagent_id or "main_agent"
        if getattr(self.gateway, "repair_rounds", 0):
            from agents.lci_compact import expansion_view
            view = expansion_view(request, task)
        else:
            view = {"task": request.model_dump(mode="json"), "assignment": task.model_dump(mode="json"),
                    "policy": policy.model_dump(mode="json", exclude={"budget"})}
        others = [name for nid, name in getattr(self.gateway, "first_layer", {}).items() if nid not in task.first_level_root_ids]
        if others and getattr(self.gateway, "task_rules", False):
            view = {**view, "other_modules": others}
        if getattr(self.gateway, "material_budget", None):  # what the whole product is made of, as the main agent judged it
            view = {**view, "product_materials": {k: round(v, 4) for k, v in self.gateway.material_budget.items()}}
        args = ("bom_expand", actor, view, ExpansionPayload, task.max_output_tokens)
        if self.parallel_expand:
            reply, receipt = await asyncio.to_thread(self.gateway.call, *args)
        else:
            reply, receipt = self.gateway.call(*args)
        # A3's receipt role denotes a patch operation, not a distinct agent.
        receipt = receipt.model_copy(update={"role": "worker"})
        patches = [SubtreePatch(**p.model_dump(), evidence_refs=sorted({s for n in p.nodes for s in n.evidence_ids}),
                    worker_run_id=task.task_id, model_call=receipt) for p in reply.patches]
        return BOMExpansion(patches=patches, observations=base_observations(reply.observations, self.gateway), model_call=receipt)

    async def assess_database(self, request, context, policy):
        reply, receipt = self.gateway.call("database", "database_judge", {
            "task": request.model_dump(mode="json"), "context": context.model_dump(mode="json")},
            DatabaseDecision, context.max_output_tokens)
        return DatabaseReply(decision=reply, model_call=receipt.model_copy(update={"role": "worker"}))


class Coordinator(_Coordinator):
    """Add diagnostics/resume without changing the base class."""
    def __init__(self, *args, config, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        if config.allow_ecoinvent_catalog:
            # No total time limit in this stage (the contract caps the field at 7200 s).
            self.meter.started += 10 ** 9
        self.forced_first = set()
        self.in_apply = False
        self.batch_decisions = {}
        self.deferred_cutoffs = set()
        self.published_nodes = {}

    def refresh_cutoff(self):
        super().refresh_cutoff()
        from agents.pipeline_core.config import digest
        for node in self.tree.nodes:
            stamp = digest(node)
            if self.published_nodes.get(node.node_id) != stamp:
                actor = self.records[node.node_id].subagent_id or "main_agent"
                if actor not in self.executor.gateway.memory.tree:
                    self.executor.gateway.memory.register_agent(actor, parent_id="main_agent")
                self.executor.publish([node], actor)
                self.published_nodes[node.node_id] = stamp
        memory = self.executor.gateway.memory
        memory.shared.set_fact("version", "bom", digest(self.tree), by="controller")
        memory.shared.set_summary(f"BOM round {self.round}; {len(self.tree.nodes)} admitted nodes; "
            f"{sum(r.status == 'needs_expansion' for r in self.records.values())} pending expansions.", by="controller")
        if self.policy.dispatch_rule.value == "all" and not self.in_apply:
            # C3 still incurs one delegation for a pre-screened module. Restore
            # its unchanged cutoff before applying the response: dispatch-all
            # must not silently disable c or add its truncated inventory.
            for nid, r in self.records.items():
                if r.depth == 1 and r.status == "truncated" and nid not in self.forced_first:
                    self.deferred_cutoffs.add(nid)
                    r.status = "needs_expansion"

    decompose_composites = False  # set by the v2 pipeline (task rules)
    stop_at_purchased = False  # set by the v2 pipeline (granularity)

    def kept_open(self, node_id):
        """Task rule: a part is never left unexplained just because it can be bought whole. An assembly or component
        keeps being split until its materials are named; only a basic material may stop at a database record, and
        the depth limit still applies. No whole-part record is chosen for such a part here; mapping looks records up later."""
        record = self.records[node_id]
        if self.stop_at_purchased:
            from agents.lci_model import is_purchased_component
            if is_purchased_component(graph_index(self.tree)[node_id].name):
                # A purchased component (chip, bare board, cell, passive, connector, cable) is a leaf. The normal
                # database rule applies to it, so the record found for it is noted for mapping; it is not split.
                return False
        return (self.decompose_composites and record.status == "needs_expansion"
                and record.reason_code != "no_children_returned"  # the model found nothing inside: normal rule
                and self.policy.stop_rule.value == "database" and record.depth < self.policy.max_depth
                and graph_index(self.tree)[node_id].kind.value in {"assembly", "component"})

    async def database_decision(self, node_id, *, at_limit=False):
        if getattr(self.executor.gateway, "repair_rounds", 0):
            return await self.pick_database(node_id, at_limit)
        # K0 diagnostics have a five-call envelope. One main-owned decision can
        # assess a batch of actually read sibling records; one main expansion can
        # then cover all expandable siblings. There is still no secondary actor.
        if self.config.orchestration != "single":
            return await super().database_decision(node_id, at_limit=at_limit)
        from agents.pipeline_core.config import digest
        key = digest([graph_index(self.tree)[node_id].model_dump(mode="json"), at_limit])
        if key in self.batch_decisions:
            return self.batch_decisions[key]
        ids = [nid for nid, r in self.records.items() if r.status == "needs_expansion" and
               digest([graph_index(self.tree)[nid].model_dump(mode="json"), at_limit]) not in self.batch_decisions]
        if node_id not in ids:
            ids.append(node_id)
        await self.batch_judge({nid: graph_index(self.tree)[nid] for nid in ids}, at_limit)
        return self.batch_decisions[key]

    def material_match(self, node, rows, context):
        """A material leaf stops at the record whose product is that material; no model judgment needed."""
        if node.kind.value != "material" or graph_index(self.tree) is None:
            return None
        text = re.sub(r"\([^)]*\)", " ", node.name).casefold().replace("aluminum", "aluminium")
        lead = next(iter(re.findall(r"[a-z][a-z-]{2,}", text)), None)
        if lead is None:
            return None
        def fits(r):
            product = str(r.get("reference_product") or "").casefold()
            return (re.split(r"[ ,]", product)[0] == lead and str(r.get("unit")).lower() in {"kg", "kilogram"}
                    and not re.match(r"(waste|scrap|used|treatment)", product))
        found = [r for r in rows if fits(r)]
        if not found:
            try:
                found = [self.judge.provider.get_record(h["record_id"]) for h in self.judge.provider.search(lead, limit=10)]
                found = [r for r in found if r and r.get("record_kind") == "process_inventory" and fits(r)]
            except Exception:  # catalogue trouble only means the normal path decides
                return None
        return found[0] if found else None

    async def pick_database(self, node_id, at_limit):
        """Judge every waiting node in one call: numbered candidates, the code maps a number to a record."""
        from agents.pipeline_core.config import digest
        key = lambda nid: digest([graph_index(self.tree)[nid].model_dump(mode="json"), at_limit])
        if key(node_id) in self.batch_decisions:
            return self.batch_decisions[key(node_id)]
        waiting = [nid for nid, r in self.records.items() if r.status == "needs_expansion" and key(nid) not in self.batch_decisions
                   and (at_limit or not self.kept_open(nid))]  # parts kept open are not judged against records
        items, contexts = [], {}
        for nid in dict.fromkeys([node_id, *waiting]):
            node = graph_index(self.tree)[nid]
            if not at_limit and self.executor.gateway.draft_splits(node.name):
                # The model already knows this part's contents: a catalogue record must not cut them off.
                self.batch_decisions[key(nid)] = DatabaseDecision(action="continue", reason="The first draft splits this part further.")
                continue
            context = self.judge.prepare(node, self.request, self.policy, at_hard_limit=at_limit, max_output_tokens=1)
            self.audit.events.extend(self.judge.audit)
            self.judge.audit.clear()
            words = {w for w in re.findall(r"[a-z0-9]{4,}", node.name.casefold())}
            rows = [r for r in context.records if words & set(re.findall(r"[a-z0-9]{4,}",
                    (str(r.get("reference_product")) + " " + str(r.get("name"))).casefold()))]
            match = self.material_match(node, rows, context)
            if match is not None:
                context.records.append(match) if match not in context.records else None
                decision = DatabaseDecision(action="stop", reason="Same material as the record's reference product (code rule).",
                    candidate_ids=[match["record_id"]], granularity_met=True,
                    compatibility=dict.fromkeys(("identity", "unit", "geography", "technology", "boundary"), True))
                self.judge.validate(decision, context)
                self.batch_decisions[key(nid)] = decision
            elif rows:
                contexts[nid] = (context, rows)
                items.append({"node_id": nid, "name": node.name, "kind": node.kind.value, "candidates": [
                    {"n": i, "name": r.get("name"), "product": r.get("reference_product"), "unit": r.get("unit"),
                     "geography": r.get("geography")} for i, r in enumerate(rows[:6], 1)]})
            else:
                self.batch_decisions[key(nid)] = DatabaseDecision(action="continue", reason="No matching catalogue record.")
        if items:
            try:
                reply, _ = self.executor.gateway.call("database_pick", "database_judge", {
                    "items": items}, DatabasePicks)
                picks = {p.node_id: p for p in reply.picks}
            except BudgetRefused:
                raise
            except Exception as exc:  # a failed judgment only means this round keeps decomposing
                self.event("database_pick_failed", error_type=type(exc).__name__)
                picks = {}
            for nid, (context, rows) in contexts.items():
                pick = picks.get(nid)
                if pick and 1 <= pick.choice <= min(len(rows), 6):
                    decision = DatabaseDecision(action="stop", reason=pick.reason, candidate_ids=[rows[pick.choice - 1]["record_id"]],
                        granularity_met=True, compatibility=dict.fromkeys(("identity", "unit", "geography", "technology", "boundary"), True))
                else:
                    decision = DatabaseDecision(action="continue", reason=pick.reason if pick else "No choice returned.")
                self.judge.validate(decision, context)
                self.batch_decisions[key(nid)] = decision
        for nid in dict.fromkeys([node_id, *waiting]):
            decision = self.batch_decisions.get(key(nid))
            if decision:
                self.event("database_judgment", node_id=nid, **decision.model_dump())
        return self.batch_decisions[key(node_id)]

    async def batch_judge(self, nodes, at_limit=False):
        from agents.pipeline_core.config import digest
        cap = self.meter.cap("main")
        contexts = {nid: self.judge.prepare(node, self.request, self.policy,
                     at_hard_limit=at_limit, max_output_tokens=cap) for nid, node in nodes.items()}
        reply, receipt = self.executor.gateway.call("database", "main_agent", {
            "task": self.request.model_dump(mode="json"),
            "contexts": {nid: ctx.model_dump(mode="json") for nid, ctx in contexts.items()}}, DatabaseBatch, cap)
        reply.decisions = {nid: reply.decisions.get(nid) or DatabaseDecision(action="continue", reason="No judgment returned.")
                           for nid in contexts}  # a missing or extra row no longer rejects the round
        self.audit.calls.append({"actor": "main", "round": self.round, "operation": "database_batch",
                                 "model_call": receipt.model_dump(mode="json"), "status": "succeeded"})
        self.audit.total_input_tokens += receipt.input_tokens
        self.audit.total_output_tokens += receipt.output_tokens
        self.audit.total_cost_usd += receipt.cost_usd
        self.audit.events.extend(self.judge.audit)
        self.judge.audit.clear()
        for nid, decision in reply.decisions.items():
            try:
                self.judge.validate(decision, contexts[nid])
            except ValueError as exc:
                # One unusable judgment must not reject the whole round (a single agent could lose every expansion).
                # The part is simply not stopped at a record.
                self.event("database_judgment_rejected", node_id=nid, detail=str(exc)[:200])
                decision = DatabaseDecision(action="continue", reason="Judgment could not be verified; the part is split as usual.")
            k = digest([nodes[nid].model_dump(mode="json"), at_limit])
            self.batch_decisions[k] = decision
            self.event("database_judgment", node_id=nid, **decision.model_dump())

    def tasks(self, pending):
        # Each expansion is told which other first-layer modules exist, so a part is not listed under two modules.
        self.executor.gateway.first_layer = {nid: graph_index(self.tree)[nid].name for nid, r in self.records.items() if r.depth == 1}
        result = super().tasks(pending)
        if self.config.orchestration == "single":
            result = [("main", [nid for _, ids in result for nid in ids])] if result else []
        for actor, ids in result:
            for nid in ids:
                if actor == "subagent":
                    code = "dispatch_all" if self.policy.dispatch_rule.value == "all" else "dispatch_conditions_met"
                elif self.config.orchestration == "single" or self.policy.K == 0 or self.policy.dispatch_rule.value == "none":
                    code = "dispatch_disabled_main"
                else:
                    code = "dispatch_K_limit_main" if self.dispatches(nid) else "dispatch_below_threshold_main"
                self.event("dispatch_decision", node_id=nid, actor=actor, task_group_ids=ids,
                    reason_code=code, trigger_reasons=self.reasons(nid), importance_upper=self.upper(nid))
        return result

    async def evaluate(self, node_id):
        r = self.records[node_id]
        self.event("predecision", node_id=node_id, depth=r.depth,
            observation=self.observation(node_id).model_dump(mode="json"),
            material_count=self.executor.gateway.observed_features.get(node_id, {}).get("material_count"),
            process_count=self.executor.gateway.observed_features.get(node_id, {}).get("process_count"),
            screening_share_upper=self.upper(node_id), reason_codes=self.reasons(node_id),
            actual_cutoff_c=self.policy.c, shadow_cutoff_c=self.config.bom.c,
            shadow_would_dispatch=len(self.reasons(node_id)) >= self.policy.minimum_score)
        # C3 deliberately pays for a worker even for a first-layer module that
        # could have stopped immediately. Normal C4 still checks the DB first.
        if (self.policy.dispatch_rule.value == "all" and r.depth == 1
                and node_id not in self.forced_first and not self.in_apply
                and r.status == "needs_expansion"):
            self.forced_first.add(node_id)
            return False
        if self.kept_open(node_id):
            self.event("composite_kept_open", node_id=node_id)
            return False
        terminal = await super().evaluate(node_id)
        record = self.records[node_id]
        if not terminal and self.stop_at_purchased:
            from agents.lci_model import is_closed_component
            if is_closed_component(graph_index(self.tree)[node_id].name):
                # A chip, cell, passive, connector, cable or bare board is a leaf even when the catalogue has no record
                # for it or the first draft looked inside it (rather than being split into die, resin, glass fibre).
                record.status, record.reason_code = "stopped", "purchased_component"
                self.event("purchased_component_leaf", node_id=node_id)
                terminal = True
        self.executor.gateway.memory.shared.set_fact("decisions", node_id,
            {"status": record.status, "reason_code": record.reason_code,
             "candidate_dataset": record.candidate_dataset}, by="controller")
        return terminal

    def drop_echoes(self, reply):
        """Code rules on a proposed expansion:
        - an only child adds a layer and no information: inside the patch it takes its parent's place, directly
          under an existing part it is removed and its own children move up;
        - a row that repeats the name of a sibling (bracketed detail aside) is the same part written twice: it goes;
        - a purchased component (chip, bare board, cell, passive, connector, cable) is a leaf: rows under it go."""
        from agents.lci_model import is_purchased_component
        tree = graph_index(self.tree)
        dropped, pruned = [], []
        for patch in reply.patches:
            if getattr(self, "stop_at_purchased", False):
                names = {n.node_id: n.name for n in patch.nodes}
                gone = set()
                for n in patch.nodes:  # rows come parent first
                    if n.parent_id in gone or (n.parent_id in names and is_purchased_component(names[n.parent_id])):
                        gone.add(n.node_id)
                if gone:
                    patch.nodes = [n for n in patch.nodes if n.node_id not in gone]
                    pruned += sorted(gone)
            # Two rows with the same name under one parent are one part written twice: the first stays.
            from agents.lci_invariants import _plain_name
            seen = {}
            for node in tree.values():
                seen.setdefault(node.parent_id, set()).add(_plain_name(node.name))
            twins = set()
            for n in patch.nodes:
                if n.parent_id in twins or _plain_name(n.name) in seen.setdefault(n.parent_id, set()):
                    twins.add(n.node_id)
                else:
                    seen[n.parent_id].add(_plain_name(n.name))
            if twins:
                patch.nodes = [n for n in patch.nodes if n.node_id not in twins]
                pruned += sorted(twins)
            while True:
                inside = {n.node_id: n for n in patch.nodes}
                kids = {}
                for n in patch.nodes:
                    kids.setdefault(n.parent_id, []).append(n)
                only = next((rows[0] for parent, rows in kids.items() if len(rows) == 1 and (parent in inside or parent in tree)), None)
                if only is None:
                    break
                parent = only.parent_id
                if parent in inside:  # the more specific child replaces its parent
                    up = inside[parent].parent_id
                    patch.nodes = [only.model_copy(update={"parent_id": up}) if n.node_id == only.node_id else n
                                   for n in patch.nodes if n.node_id != parent]
                    reply.observations.pop(parent, None)
                    dropped.append(parent)
                else:
                    patch.nodes = [n.model_copy(update={"parent_id": parent}) if n.parent_id == only.node_id else n
                                   for n in patch.nodes if n.node_id != only.node_id]
                    reply.observations.pop(only.node_id, None)
                    dropped.append(only.node_id)
        for nid in pruned:
            reply.observations.pop(nid, None)
        if dropped or pruned:
            self.event("echo_children_dropped", node_ids=dropped, under_purchased=pruned)

    async def apply(self, reply, task):
        self.in_apply = True
        try:
            if getattr(self.executor.gateway, "enforce_rules", False):
                self.drop_echoes(reply)
            for nid in task.parent_ids:
                if nid in self.deferred_cutoffs:
                    self.records[nid].status = "truncated"
                    self.deferred_cutoffs.remove(nid)
            # The single agent uses the same database check as the multi-agent method (pick_database, inside
            # evaluate); this extra free-form judgment stays only for the old configuration without repair rounds.
            if (self.config.orchestration == "single" and self.policy.stop_rule.value == "database"
                    and not getattr(self.executor.gateway, "repair_rounds", 0)):
                candidates = {n.node_id: n for patch in reply.patches for n in patch.nodes}
                if candidates:
                    await self.batch_judge(candidates)
            return await super().apply(reply, task)
        finally:
            self.in_apply = False

    async def resume(self, previous, node_ids, observations=None):
        """Main-owned continuation consumes the original R/K, never a fresh grant."""
        self.tree = DecompositionResult.model_validate(previous.model_dump(exclude={
            "policy", "node_records", "estimation_requests", "run_audit"}))
        self.records = {r.node_id: r.model_copy(deep=True) for r in previous.node_records}
        prior_observations = {e["node_id"]: e["observation"] for e in previous.run_audit.events
                              if e.get("event") == "predecision" and "observation" in e}
        for r in previous.node_records:
            q = r.quantity
            raw = dict(prior_observations.get(r.node_id, {}))
            raw.update(basis_tier=q.basis_tier, confidence=q.confidence, method=q.method,
                derivation=q.derivation, source_ids=q.source, assumption_id=q.assumption_id,
                screening_share=None)  # Recompute from repaired amounts; no stale cutoff bound.
            self.observations[r.node_id] = NodeObservation.model_validate(raw)
        self.observations.update(observations or {})
        self.meter.subagent_calls = previous.run_audit.subagent_tasks
        for nid in node_ids:
            owner = self.records[nid].subagent_id
            self.add_record(nid, owner)
            self.records[nid].status = "needs_expansion"
        for round_index in range(previous.run_audit.rounds_completed + 1, self.policy.R + 1):
            self.round = round_index
            self.refresh_cutoff()
            pending = [nid for nid in self.records if self.records[nid].status == "needs_expansion"]
            expandable = [nid for nid in sorted(pending, key=lambda n: self.priority([n]))
                          if not await self.evaluate(nid)]
            if not expandable:
                break
            self.audit.rounds_completed = round_index
            for number, (actor, ids) in enumerate(self.tasks(expandable), 1):
                task = self.make_task(actor, ids, number, self.meter.cap(actor))
                self.event("qa_resume_task", task=task.model_dump(mode="json"))
                if actor == "subagent":
                    self.audit.subagent_tasks += 1
                reply = await self.meter.invoke(actor, self.round,
                    lambda cap: self.executor.expand(self.request, task.model_copy(update={"max_output_tokens": cap}), self.policy), BOMExpansion)
                await self.apply(reply, task)
        for nid, r in self.records.items():
            if r.status == "needs_expansion":
                await self.fallback(nid, "round_limit_after_qa")
        errors = validate_result_constraints(self.tree, allowed_evidence_ids=self.allowed,
                                             conflicting_evidence_pairs=self.conflicts)
        if any(i.severity == "error" for i in errors):
            raise ValueError("resumed tree violated structural constraints")
        audit = self.audit.model_copy(deep=True)
        audit.calls = previous.run_audit.calls + audit.calls
        audit.events = previous.run_audit.events + audit.events
        audit.subagent_tasks += previous.run_audit.subagent_tasks
        audit.rounds_completed = max(audit.rounds_completed, previous.run_audit.rounds_completed)
        audit.total_input_tokens += previous.run_audit.total_input_tokens
        audit.total_output_tokens += previous.run_audit.total_output_tokens
        audit.total_cost_usd += previous.run_audit.total_cost_usd
        audit.usage_incomplete |= previous.run_audit.usage_incomplete
        for nid, r in self.records.items():
            n, obs = graph_index(self.tree)[nid], self.observation(nid)
            estimated = self.completed_estimates.get(nid)
            r.quantity = NodeQuantity(value=estimated.estimate.value if estimated else n.quantity_value,
                unit=n.quantity_unit or (n.quantity_range.unit if n.quantity_range else None),
                range=n.quantity_range, basis_tier=obs.basis_tier, confidence=obs.confidence,
                method=obs.method, derivation=obs.derivation, source=obs.source_ids, assumption_id=obs.assumption_id)
        estimates = {e.node_id: e for e in previous.estimation_requests}
        estimates.update(self.estimates)
        audit.incomplete_node_count = sum(r.incomplete for r in self.records.values())
        audit.pending_estimation_count = sum(e.status == "requested" for e in estimates.values())
        return BOMResultV2(**self.tree.model_dump(), policy=self.policy,
            node_records=list(self.records.values()), estimation_requests=list(estimates.values()), run_audit=audit)


class QAPort:
    def __init__(self, gateway):
        self.gateway = gateway

    async def execute(self, *, operation, actor, payload, policy, max_output_tokens):
        reply, receipt = self.gateway.call(operation, actor, payload,
            RESPONSE_TYPES[operation], max_output_tokens, prompts=prompts)
        return QAResponse(payload=reply.model_dump(mode="json"), model_call=receipt)


class Estimator(EstimationProtocol):
    """A4 tier ordering plus metered model proposals and exact input-keyed traces."""
    def __init__(self, gateway, retriever=None):
        self.gateway = gateway
        self.trace, self.proposals, self.planned = {}, {}, {}
        self.batch_attempted = set()  # already offered in the batched call; no per-item tier call afterwards
        self.allow_calls = True
        config = gateway.config
        super().__init__(policy=EstimationPolicy(local_retrieval=config.estimation != "prior",
            online_retrieval=config.estimation == "web"), retriever=retriever,
            resolvers={tier: self.resolver(tier) for tier in ("T1", "T2", "T3", "T4", "T5")},
            resolver_version="a7-metered-tier-proposals/1")

    def resolver(self, tier):
        def resolve(context, sources):
            if tier in {"T1", "T2"}:
                rows = [s for s in sources if (s.kind == "evidence") == (tier == "T1")]
                direct = read_structured_quantity(context, rows, tier)
                if direct is not None:
                    return direct
            planned = self.planned.get(context.object_id)
            if planned is not None and planned.basis_tier == tier:
                return planned
            # At T3 a single proposal request can offer engineering, analogy and
            # prior alternatives; A4 still validates/accepts them tier by tier.
            from agents.pipeline_core.config import digest
            key = digest([context.model_dump(mode="json"), [s.model_dump(mode="json") for s in sources]])
            if getattr(self.gateway, "repair_rounds", 0):
                key = digest([context.object_id, context.quantity_name, context.unit, context.query])
            batched = getattr(self.gateway, "repair_rounds", 0) and context.object_id in self.batch_attempted
            if tier in {"T1", "T2", "T3"} and key not in self.proposals and planned is None and self.allow_calls and not batched:
                dumped_context = context.model_dump(mode="json")
                dumped_sources = [s.model_dump(mode="json") for s in sources]
                if getattr(self.gateway, "repair_rounds", 0):
                    # Same evidence travels once, focused on this item, and only the best tier is asked for.
                    from agents.lci_contract_repair import focus_sources
                    dumped_context.pop("evidence", None)
                    dumped_sources = focus_sources(dumped_sources, context.query + " " + context.object_id)
                    dumped_context["reply_rule"] = "Return one proposal only: the highest tier you can support."
                reply, _ = self.gateway.call("estimate_tiers", "main_agent", {
                    "context": dumped_context, "sources": dumped_sources}, EstimatePayload)
                if set(reply.proposals) - {"T1", "T2", "T3", "T4", "T5"}:
                    raise ValueError("invalid proposal tier")
                self.proposals[key] = reply.proposals
            return self.proposals.get(key, {}).get(tier)
        return resolve

    def estimate(self, context):
        result = super().estimate(context)
        self.trace[context.object_id] = result
        self.gateway.archive("estimates/" + __import__("hashlib").sha256(
            (context.object_id + str(len(self.trace))).encode()).hexdigest() + "_" +
            __import__("uuid").uuid4().hex + ".json", {
                "context": context.model_dump(mode="json"), "outcome": result.model_dump(mode="json")})
        return result


class CountedRetriever:
    def __init__(self, inner, config, archive):
        self.inner, self.config, self.archive = inner, config, archive
        self.local = self.web = self.documents = 0

    def identity(self):
        return {"port": self.inner.identity(), "limits": {
            "local": self.config.local_operation_limit, "web": self.config.web_search_limit,
            "documents": self.config.web_document_limit}}

    def retrieve(self, context, *, local, online):
        if local and self.local >= self.config.local_operation_limit:
            local = False
        if online and (self.web >= self.config.web_search_limit or self.documents >= self.config.web_document_limit):
            online = False
        retriever = self.inner
        if online and self.inner.online:
            retriever = copy(self.inner)
            retriever.online = copy(self.inner.online)
            retriever.online.limit = min(self.inner.online.limit, self.config.web_document_limit - self.documents)
        self.local += int(local)
        self.web += int(online)
        result = retriever.retrieve(context, local=local, online=online)
        fetched = sum(len(e.get("decisions", [])) for e in result.events if e.get("action") == "online_snapshot")
        if self.documents + fetched > self.config.web_document_limit:
            raise ValueError("online port exceeded the fetched-document allocation")
        self.documents += fetched  # Blocked documents consumed the fetch budget too.
        for event in result.events:
            if event.get("action", "").startswith("online"):
                event["cost_usd"] = 0.0
                event["cost_basis"] = "synthetic port" if self.config.execution == "fake" else "explicitly free search client"
        self.archive("retrieval/" + __import__("uuid").uuid4().hex + ".json", {
            "context": context.model_dump(mode="json"), "result": result.model_dump(mode="json"),
            "operation_counters": {"local": self.local, "web": self.web, "documents": self.documents}})
        return result
