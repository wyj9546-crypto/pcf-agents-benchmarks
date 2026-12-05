"""Main-owned, bounded BOM coordination. Opt in with BOMPolicyV2 explicitly."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import defaultdict, deque
from time import monotonic
from typing import Callable

from agents.decomposition.bom_contracts import (
    BOMExecutor, BOMExpansion, BOMInitial, BOMNodeRecord, BOMPolicyV2, BOMResultV2,
    BOMRunAudit, BOMTask, DatabaseDecision, DatabaseReply, DispatchRule,
    EstimationRequest, NodeObservation, NodeQuantity, PublicBOMRequest,
    ScreeningShare, ScreeningUpdater, StopRule,
)
from agents.decomposition.bom_rules import (
    CutoffLedger, dispatch_reasons, high_impact, screening_upper,
)
from agents.decomposition.catalog_judge import CatalogDatabaseJudge
from agents.decomposition.contracts import DecompositionRequest, EvidenceArtifact, EvidenceBundle, ModelCallAudit
from agents.decomposition.estimation import BOMEstimationBridge
from agents.decomposition.merge import (
    ancestor_path, child_index, graph_index, merge_subtree_patch,
    node_depth, validate_result_constraints,
)
from rag.catalog_provider import CatalogProvider


class BOMV2Error(ValueError):
    pass


class _LimitReached(RuntimeError):
    pass


def _hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class _Meter:
    """Charge every role once, including rejected/failed model responses."""

    def __init__(self, policy: BOMPolicyV2, audit: BOMRunAudit) -> None:
        self.policy, self.audit = policy, audit
        self.started = monotonic()
        self.subagent_calls = 0

    def cap(self, actor: str) -> int:
        budget, audit = self.policy.budget, self.audit
        if (
            audit.usage_incomplete or len(audit.calls) >= budget.max_model_calls
            or audit.total_cost_usd >= budget.max_cost_usd
            or monotonic() - self.started >= budget.max_elapsed_seconds
            or (actor == "subagent" and self.subagent_calls >= budget.max_worker_calls)
        ):
            raise _LimitReached("resource_limit")
        requested = (
            budget.root_max_output_tokens if actor == "initial" else budget.worker_max_output_tokens
        )
        cap = min(requested, budget.max_total_tokens - audit.total_input_tokens
                  - audit.total_output_tokens - budget.reserved_input_tokens_per_call)
        remaining_cost = budget.max_cost_usd - audit.total_cost_usd - (
            budget.reserved_input_tokens_per_call * budget.input_cost_per_1k_tokens / 1000
        )
        if remaining_cost < 0:
            raise _LimitReached("cost_reservation_limit")
        if budget.output_cost_per_1k_tokens:
            cap = min(cap, int(remaining_cost * 1000 / budget.output_cost_per_1k_tokens))
        if cap < budget.min_output_tokens_per_call:
            raise _LimitReached("token_reservation_limit")
        return cap

    async def invoke(self, actor: str, round_index: int, factory: Callable, response_type):
        cap = self.cap(actor)
        row = {"actor": actor, "round": round_index, "max_output_tokens": cap, "status": "started"}
        self.audit.calls.append(row)
        if actor == "subagent":
            self.subagent_calls += 1
        receipt = None
        call_attempted = True
        try:
            remaining = self.policy.budget.max_elapsed_seconds - (monotonic() - self.started)
            raw = await asyncio.wait_for(
                factory(cap), timeout=min(remaining, self.policy.budget.per_worker_timeout_seconds),
            )
            raw_receipt = raw.get("model_call") if isinstance(raw, dict) else raw.model_call
            receipt = ModelCallAudit.model_validate(raw_receipt)
            result = response_type.model_validate(raw)
            row["status"] = "succeeded"
            return result
        except Exception as exc:
            call_attempted = getattr(exc, "call_attempted", True)
            if receipt is None and getattr(exc, "model_call", None) is not None:
                receipt = ModelCallAudit.model_validate(exc.model_call)
            row.update(status="failed", error_type=type(exc).__name__)
            raise
        finally:
            if receipt is None:
                if call_attempted:
                    self.audit.usage_incomplete = True
                    row["usage"] = "unknown"
                else:
                    row["usage"] = "not_sent"
            else:
                row["model_call"] = receipt.model_dump(mode="json")
                self.audit.total_input_tokens += receipt.input_tokens
                self.audit.total_output_tokens += receipt.output_tokens
                self.audit.total_cost_usd = round(
                    self.audit.total_cost_usd + receipt.cost_usd, 10,
                )


class _Coordinator:
    def __init__(
        self, request: DecompositionRequest, evidence: EvidenceBundle, policy: BOMPolicyV2,
        executor: BOMExecutor, catalog: CatalogProvider, screening_updater: ScreeningUpdater | None,
        estimation_bridge: BOMEstimationBridge | None = None,
    ) -> None:
        self.request = PublicBOMRequest.from_request(request)
        self.evidence = evidence.model_copy(deep=True)
        self.policy = policy.model_copy(deep=True)
        self.executor, self.screening_updater = executor, screening_updater
        self.estimation_bridge = estimation_bridge
        self.completed_estimates = {}
        self.estimation_attempts = set()
        self.closure_fingerprints = {}
        self.rechecked_nodes = set()
        self.judge = CatalogDatabaseJudge(catalog)
        self.audit = BOMRunAudit(policy_hash=_hash(policy.model_dump(mode="json")))
        if estimation_bridge is not None:
            identity = estimation_bridge.identity()
            self.audit.policy_hash = _hash({"bom": policy.model_dump(mode="json"), "estimation": identity})
            self.audit.events.append({"event": "estimation_enabled", "identity": identity})
        self.meter = _Meter(self.policy, self.audit)
        self.observations: dict[str, NodeObservation] = {}
        self.records: dict[str, BOMNodeRecord] = {}
        self.estimates: dict[str, EstimationRequest] = {}
        self.decisions: dict[str, DatabaseDecision] = {}
        self.cuts = CutoffLedger()
        self.round = 0
        self.allowed = {item.evidence_id for item in evidence.artifacts}
        self.conflicts = {
            frozenset((item.evidence_id, other)) for item in evidence.artifacts
            for other in item.conflict_ids if other in self.allowed and other != item.evidence_id
        }

    def event(self, event: str, **fields) -> None:
        self.audit.events.append({"event": event, "round": self.round, **fields})

    def observation(self, node_id: str) -> NodeObservation:
        return self.observations.get(node_id, NodeObservation())

    def upper(self, node_id: str) -> float | None:
        return screening_upper(
            graph_index(self.tree)[node_id], self.observation(node_id), self.request,
        )

    def priority(self, node_ids: list[str]) -> tuple:
        return (-sum(1 if self.upper(item) is None else self.upper(item) for item in node_ids),
                tuple(sorted(node_ids)))

    def reasons(self, node_id: str) -> list[str]:
        return dispatch_reasons(
            graph_index(self.tree)[node_id], self.observation(node_id), self.upper(node_id),
            self.evidence, self.policy,
        )

    def dispatches(self, node_id: str) -> bool:
        if self.policy.K == 0 or self.policy.dispatch_rule == DispatchRule.NONE:
            return False
        return self.policy.dispatch_rule == DispatchRule.ALL or (
            len(self.reasons(node_id)) >= self.policy.minimum_score
        )

    def validate_observations(self, observations: dict[str, NodeObservation], nodes: dict) -> None:
        for node in nodes.values():
            if node.quantity_range is not None and any(
                bound is not None and bound < 0
                for bound in (node.quantity_range.lower, node.quantity_range.upper)
            ):
                raise BOMV2Error("BOM quantity ranges cannot contain negative amounts")
        if set(observations) - set(nodes):
            raise BOMV2Error("observations refer to nodes outside the task scope")
        for node_id, observation in observations.items():
            sources = set(observation.source_ids)
            if observation.screening_share:
                sources.update(observation.screening_share.source_ids)
            if sources - self.allowed:
                raise BOMV2Error("observation cites undelivered evidence")
            node = nodes[node_id]
            if observation.basis_tier == "T5" and (
                node.quantity_value is not None or node.quantity_range is None
            ):
                raise BOMV2Error("T5 quantities must be intervals, never point estimates")
            if self.estimation_bridge is not None and observation.basis_tier == "T5":
                interval = node.quantity_range
                if (interval.lower is None or interval.upper is None or interval.lower >= interval.upper
                        or observation.source_ids):
                    raise BOMV2Error("A4 T5 requires a bounded non-degenerate interval and no factual quantity source")

    def add_record(self, node_id: str, subagent_id: str | None) -> None:
        node = graph_index(self.tree)[node_id]
        path = [item.node_id for item in ancestor_path(self.tree, node_id)]
        obs = self.observation(node_id)
        self.records[node_id] = BOMNodeRecord(
            node_id=node_id, parent_id=node.parent_id, path=path, depth=len(path) - 1,
            status="needs_expansion", reason_code="awaiting_coordinator",
            quantity=NodeQuantity(
                value=node.quantity_value,
                unit=node.quantity_unit or (node.quantity_range.unit if node.quantity_range else None),
                range=node.quantity_range, basis_tier=obs.basis_tier,
                confidence=obs.confidence, method=obs.method, derivation=obs.derivation,
                source=sorted(set(node.evidence_ids) | set(obs.source_ids)),
                assumption_id=obs.assumption_id,
            ),
            evidence_or_assumption=sorted(set(node.evidence_ids) | set(obs.source_ids)
                                          | ({obs.assumption_id} if obs.assumption_id else set())),
            subagent_id=subagent_id, screening_share_upper=self.upper(node_id),
        )
        missing_quantity = node.quantity_value is None and node.quantity_range is None
        missing_evidence = node.status.value in {"unknown", "missing"} and not node.evidence_ids
        incomplete_basis = node.status.value in {"estimated", "proxy"} and not (
            obs.basis_tier and obs.method and (obs.derivation or obs.source_ids)
            and obs.confidence is not None and obs.assumption_id
        )
        if missing_quantity or missing_evidence or incomplete_basis:
            reason = (
                "estimate_missing_quantity" if missing_quantity else "estimate_missing_evidence"
                if missing_evidence else "estimate_incomplete_basis"
            )
            self.estimates[node_id] = EstimationRequest(node_id=node_id, reason_code=reason)
            self.records[node_id].estimate_pending = True
            self.event("estimation_requested", node_id=node_id, reason_code=reason)

    def refresh_estimation(self) -> None:
        bridge = self.estimation_bridge
        if bridge is None:
            return
        for node_id, estimation_request in list(self.estimates.items()):
            if estimation_request.status != "requested":
                continue
            node = graph_index(self.tree)[node_id]
            try:
                context = bridge.context(self.request, self.tree, node, self.evidence, self.upper(node_id))
                key = _hash(context.model_dump(mode="json"))
                if key in self.estimation_attempts:
                    continue
                self.estimation_attempts.add(key)
                outcome = bridge.estimate(context)
                if outcome.estimate is None:
                    self.event("estimation_unfulfilled", node_id=node_id,
                               attempts=[a.model_dump() for a in outcome.attempts],
                               retrieval_events=outcome.retrieval_events)
                    continue
                updated, observation = bridge.node_update(node, self.observation(node_id), outcome, self.request)
                # A2/template/web sources must have been actually read before they
                # enter the allowed evidence set; collisions cannot change history.
                existing = {e.evidence_id: e for e in self.evidence.artifacts}
                additions = []
                for source in outcome.sources:
                    if source.source_id in existing:
                        prior = existing[source.source_id]
                        if (prior.content, prior.source_locator) != (source.text, source.locator):
                            raise BOMV2Error("estimation changed an existing evidence identity")
                    else:
                        additions.append(EvidenceArtifact(evidence_id=source.source_id,
                            title=source.title, content=source.text, source_locator=source.locator,
                            relevance_tags=["a4:source_kind:" + source.kind]))
                self.evidence.artifacts.extend(additions)
                self.allowed.update(e.evidence_id for e in additions)
                self.tree.nodes = [updated if n.node_id == node_id else n for n in self.tree.nodes]
                self.observations[node_id] = observation
                self.completed_estimates[node_id] = outcome
                estimation_request.status = "fulfilled"
                self.records[node_id].estimate_pending = False
                self.event("estimation_fulfilled", node_id=node_id,
                    estimate=outcome.estimate.model_dump(mode="json"),
                    attempts=[a.model_dump() for a in outcome.attempts],
                    source_ids=[s.source_id for s in outcome.sources],
                    retrieval_events=outcome.retrieval_events,
                    needs_recheck=outcome.needs_recheck, recheck_reason=outcome.recheck_reason)
            except (ValueError, TypeError, OSError) as exc:
                self.event("estimation_rejected", node_id=node_id, error_type=type(exc).__name__, detail=str(exc))
        for parent, check in bridge.closure_checks(self.request, self.tree, self.observations,
                                                   self.completed_estimates).items():
            digest = _hash(check.model_dump(mode="json"))
            if self.closure_fingerprints.get(parent) != digest:
                self.closure_fingerprints[parent] = digest
                self.event("mass_closure", node_id=parent, check=check.model_dump(mode="json"))
        source_check = bridge.parent_source_check(self.request, self.tree)
        if source_check is not None and source_check.needs_recheck:
            digest = _hash(source_check.model_dump(mode="json"))
            if self.closure_fingerprints.get("public_parent_total") != digest:
                self.closure_fingerprints["public_parent_total"] = digest
                self.event("parent_mass_source_conflict", node_id=self.tree.root_node_id,
                           check=source_check.model_dump(mode="json"))
        # Already complete model estimates also need the T5 high-share check.
        for node_id in self.records:
            upper = self.upper(node_id)
            if (self.observation(node_id).basis_tier == "T5"
                    and (upper is None or upper >= bridge.protocol.policy.high_share_threshold)
                    and node_id not in self.rechecked_nodes):
                self.rechecked_nodes.add(node_id)
                self.event("estimate_needs_recheck", node_id=node_id, needs_recheck=True,
                           reason="high or unknown share has only T5; retrieve again or route to QA")

    def refresh_cutoff(self) -> None:
        self.refresh_estimation()
        if self.screening_updater is not None:
            updates = self.screening_updater(
                self.request.model_copy(deep=True), self.tree.model_copy(deep=True),
                {key: value.model_copy(deep=True) for key, value in self.observations.items()},
            )
            for node_id, raw in updates.items():
                if node_id not in self.records:
                    raise BOMV2Error("screening update targets an absent node")
                share = ScreeningShare.model_validate(raw)
                if set(share.source_ids) - self.allowed:
                    raise BOMV2Error("screening update cites undelivered evidence")
                obs = self.observation(node_id).model_copy(deep=True)
                obs.screening_share = share
                self.observations[node_id] = obs
        children = child_index(self.tree)
        frontier = {
            node_id: self.upper(node_id) for node_id, record in self.records.items()
            if not children.get(node_id) and record.status in {"needs_expansion", "truncated"}
            and node_id != self.tree.root_node_id
        }
        nodes = graph_index(self.tree)
        exempt = {node_id for node_id in frontier if any(
            high_impact(nodes[ancestor_id], self.observation(ancestor_id), self.policy)
            for ancestor_id in self.records[node_id].path
        )}
        added, restored = self.cuts.reconcile(frontier, exempt, self.policy)
        for node_id in sorted(restored):
            record = self.records[node_id]
            if record.status == "truncated":
                record.status, record.reason_code = "needs_expansion", "cutoff_withdrawn"
                self.event("cutoff_withdrawn", node_id=node_id, upper=self.upper(node_id))
        for node_id in sorted(added):
            record = self.records[node_id]
            record.status, record.reason_code = "truncated", "screening_upper_below_c"
            self.event("cutoff_applied", node_id=node_id, upper=self.upper(node_id))
        self.audit.truncated_upper_total = self.cuts.upper_total
        for node_id, record in self.records.items():
            record.screening_share_upper = self.upper(node_id)

    async def database_decision(self, node_id: str, *, at_limit: bool = False) -> DatabaseDecision:
        node = graph_index(self.tree)[node_id]
        key = _hash([node.model_dump(mode="json"), at_limit])
        if key in self.decisions:
            return self.decisions[key]
        cap = self.meter.cap("database")
        context = self.judge.prepare(
            node, self.request, self.policy, at_hard_limit=at_limit, max_output_tokens=cap,
        )
        self.audit.events.extend(self.judge.audit)
        self.judge.audit.clear()
        reply = await self.meter.invoke(
            "database", self.round,
            lambda output_cap: self.executor.assess_database(
                self.request.model_copy(deep=True), context.model_copy(
                    update={"max_output_tokens": output_cap}, deep=True,
                ), self.policy.model_copy(deep=True),
            ), DatabaseReply,
        )
        self.judge.validate(reply.decision, context)
        self.decisions[key] = reply.decision
        self.event("database_judgment", node_id=node_id, **reply.decision.model_dump())
        return reply.decision

    async def fallback(self, node_id: str, reason: str) -> None:
        record = self.records[node_id]
        candidates, disclosure = [], None
        try:
            decision = await self.database_decision(node_id, at_limit=True)
            if decision.action in {"stop", "proxy"}:
                candidates = decision.candidate_ids
                disclosure = decision.proxy_disclosure or decision.reason
        except Exception as exc:
            self.event("proxy_lookup_failed", node_id=node_id, error_type=type(exc).__name__)
        record.status, record.reason_code, record.incomplete = "proxy", reason, True
        record.candidate_dataset = candidates
        record.proxy_assumption_id = f"assumption:bom-v2:proxy:{node_id}"
        record.proxy_disclosure = disclosure or (
            "Current-layer modelling assumption after a hard/operational limit; "
            "no acceptable catalogue proxy has been established. No dataset is selected. "
            "Quantity estimation and independent review remain required."
        )
        self.event("proxy_disclosed", node_id=node_id, reason_code=reason,
                   candidate_ids=candidates, incomplete=True)

    async def evaluate(self, node_id: str) -> bool:
        """True means terminal for expansion, not a claim of complete quantity data."""
        record = self.records[node_id]
        if record.status != "needs_expansion":
            return True
        obs = self.observation(node_id)
        if self.policy.stop_rule == StopRule.FIXED_DEPTH and record.depth >= self.policy.fixed_depth:
            record.status, record.reason_code = "stopped", "fixed_depth_reached"
            return True
        if self.policy.stop_rule == StopRule.EXHAUSTIVE and obs.irreducible:
            record.status, record.reason_code = "stopped", "irreducible_part"
            return True
        if self.policy.stop_rule == StopRule.DATABASE:
            try:
                decision = await self.database_decision(node_id)
            except _LimitReached:
                await self.fallback(node_id, "resource_limit")
                return True
            except Exception as exc:
                self.event("database_judgment_rejected", node_id=node_id,
                           error_type=type(exc).__name__)
                await self.fallback(node_id, "invalid_database_judgment")
                return True
            if decision.action in {"stop", "proxy"}:
                record.status = "stopped" if decision.action == "stop" else "proxy"
                record.reason_code = "database_applicable" if decision.action == "stop" else "database_proxy"
                record.candidate_dataset = decision.candidate_ids
                record.proxy_disclosure = decision.proxy_disclosure
                record.incomplete = not decision.granularity_met
                if decision.action == "proxy":
                    record.proxy_assumption_id = f"assumption:bom-v2:proxy:{node_id}"
                return True
        if record.depth >= self.policy.max_depth:
            await self.fallback(node_id, "max_depth")
            return True
        return False

    def tasks(self, pending: list[str]) -> list[tuple[str, list[str]]]:
        groups: dict[str, list[str]] = defaultdict(list)
        main = []
        for node_id in pending:
            if self.dispatches(node_id):
                groups[self.records[node_id].path[1]].append(node_id)
            else:
                main.append([node_id])
        combined: dict[tuple, list[str]] = defaultdict(list)
        for scope, node_ids in groups.items():
            categories = {self.observation(node_id).category for node_id in node_ids}
            kinds = {graph_index(self.tree)[node_id].kind.value for node_id in node_ids}
            small = all(self.upper(item) is not None and self.upper(item) < self.policy.x
                        for item in node_ids)
            if (self.policy.group_small_nodes and small and len(categories) == 1
                    and all(categories) and len(kinds) == 1):
                key = ("small_category", next(iter(categories)).casefold(), next(iter(kinds)))
            else:
                key = ("subtree", scope)
            combined[key].extend(node_ids)
        ranked = sorted((sorted(ids) for ids in combined.values()), key=self.priority)
        cap = min(self.policy.K, max(0, self.policy.budget.max_worker_calls - self.meter.subagent_calls))
        selected, overflow = ranked[:cap], ranked[cap:]
        self.event("dispatch_batch", selected=selected, overflow=overflow,
                   priorities=[{"node_ids": ids, "importance_upper": -self.priority(ids)[0],
                                "reasons": {item: self.reasons(item) for item in ids}}
                               for ids in ranked])
        tasks = [("subagent", ids) for ids in selected]
        tasks += [("main", ids) for ids in [*main, *overflow]]
        return sorted(tasks, key=lambda item: self.priority(item[1]))

    def make_task(self, actor: str, node_ids: list[str], number: int, cap: int) -> BOMTask:
        nodes = graph_index(self.tree)
        task_id = f"bom-v2:r{self.round}:{actor}:{number}"
        return BOMTask(
            task_id=task_id, actor=actor, subagent_id=task_id if actor == "subagent" else None,
            round_index=self.round, parent_ids=node_ids,
            first_level_root_ids=sorted({self.records[item].path[1] for item in node_ids}),
            parents=[nodes[item].model_copy(deep=True) for item in node_ids],
            paths={item: self.records[item].path for item in node_ids},
            observations={item: self.observation(item).model_copy(deep=True) for item in node_ids},
            evidence=self.evidence.model_copy(deep=True),
            requires_estimation=[item for item in node_ids if item in self.estimates
                                 and self.estimates[item].status == "requested"],
            max_output_tokens=cap,
        )

    async def apply(self, reply: BOMExpansion, task: BOMTask) -> None:
        roots = set(task.parent_ids)
        if len(reply.patches) != len(roots) or {patch.parent_id for patch in reply.patches} != roots:
            raise BOMV2Error("one patch is required for each assigned parent; redirection is forbidden")
        staged = self.tree
        patch_nodes = {}
        children = defaultdict(list)
        for patch in reply.patches:
            if patch.worker_run_id != task.task_id or patch.model_call != reply.model_call:
                raise BOMV2Error("patch actor/model receipt does not match its task")
            outcome = merge_subtree_patch(
                staged, patch, allowed_evidence_ids=self.allowed,
                conflicting_evidence_pairs=self.conflicts,
            )
            if not outcome.accepted:
                raise BOMV2Error("invalid patch: " + ",".join(issue.code for issue in outcome.issues))
            staged = outcome.result
            for node in patch.nodes:
                patch_nodes[node.node_id] = node
                children[node.parent_id].append(node)
        scope_nodes = {item: graph_index(self.tree)[item] for item in roots} | patch_nodes
        self.validate_observations(reply.observations, scope_nodes)
        # Stage validation is non-mutating. Commit only admitted one-level pieces
        # through the same merger, so a rejected/pruned descendant never leaks in.
        self.observations.update(reply.observations)
        queue = deque((item, self.records[item].depth) for item in sorted(roots, key=lambda x: self.priority([x])))
        admitted_count = 0
        template = {patch.parent_id: patch for patch in reply.patches}
        while queue:
            parent_id, task_depth = queue.popleft()
            self.refresh_cutoff()
            record = self.records[parent_id]
            if await self.evaluate(parent_id):
                continue
            reason = None
            if task.actor == "subagent" and parent_id not in roots and self.dispatches(parent_id):
                reason = "child_dispatch_condition"
            elif record.depth - task_depth >= self.policy.round_max_depth:
                reason = "round_depth_limit"
            proposed = children[parent_id]
            if reason is None and admitted_count + len(proposed) > self.policy.round_max_nodes:
                reason = "round_node_limit"
            if reason is not None or not proposed:
                record.status = "needs_expansion"
                record.reason_code = reason or (
                    "estimation_required" if record.estimate_pending else "no_children_returned"
                )
                self.event("handback", node_id=parent_id, task_id=task.task_id,
                           reason_code=record.reason_code, actor=task.actor,
                           status="needs_expansion")
                continue
            # The original task root is identified by ancestry, never by a model label.
            original_root = next(item for item in roots if item in record.path)
            patch = template[original_root].model_copy(update={
                "parent_id": parent_id, "nodes": proposed,
                "evidence_refs": sorted({ref for node in proposed for ref in node.evidence_ids}),
            }, deep=True)
            outcome = merge_subtree_patch(
                self.tree, patch, allowed_evidence_ids=self.allowed,
                conflicting_evidence_pairs=self.conflicts,
            )
            if not outcome.accepted:
                raise BOMV2Error("admitted patch failed deterministic merge")
            self.tree = outcome.result
            record.status, record.reason_code = "stopped", "expanded"
            if template[original_root].unresolved_questions:
                record.incomplete = True
                record.reason_code = "expanded_with_open_questions"
            admitted_count += len(proposed)
            for node in proposed:
                if node_depth(self.tree, node.node_id) - 1 != record.depth + 1:
                    raise BOMV2Error("merged depth does not follow parent depth")
                self.add_record(node.node_id, task.subagent_id)
            queue.extend((node.node_id, task_depth) for node in sorted(
                proposed, key=lambda node: self.priority([node.node_id]),
            ))
        self.event("patch_merged", task_id=task.task_id, admitted_nodes=admitted_count,
                   proposed_nodes=len(patch_nodes))

    async def invoke_expand(self, actor: str, task: BOMTask) -> BOMExpansion:
        return await self.meter.invoke(
            actor, self.round,
            lambda cap: self.executor.expand(
                self.request.model_copy(deep=True), task.model_copy(
                    update={"max_output_tokens": cap}, deep=True,
                ), self.policy.model_copy(deep=True),
            ), BOMExpansion,
        )

    async def _prefetch(self, batch) -> dict:
        """Tasks in one round own disjoint subtrees, so their model calls can overlap."""
        tasks = {}
        for number, (actor, node_ids) in batch:
            try:
                task = self.make_task(actor, node_ids, number, self.meter.cap(actor))
            except _LimitReached:
                continue  # handled by the normal sequential path
            if actor == "subagent":
                self.audit.subagent_tasks += 1
            self.event("task_started", task=task.model_dump(exclude={"evidence", "parents", "observations"}))
            tasks[number] = (actor, task)
        replies = await asyncio.gather(*(self.invoke_expand(actor, task) for actor, task in tasks.values()),
                                       return_exceptions=True)
        return {number: (task, reply) for (number, (_, task)), reply in zip(tasks.items(), replies)}

    async def run(self) -> BOMResultV2:
        initial = await self.meter.invoke(
            "initial", 0,
            lambda cap: self.executor.initial_decomposition(
                self.request.model_copy(deep=True), self.evidence.model_copy(deep=True),
                self.policy.model_copy(deep=True), max_output_tokens=cap,
            ), BOMInitial,
        )
        self.tree = initial.result.model_copy(deep=True)
        if (self.tree.case_id, self.tree.answer_id) != (self.request.case_id, self.request.answer_id):
            raise BOMV2Error("initial result identity differs from request")
        issues = validate_result_constraints(
            self.tree, allowed_evidence_ids=self.allowed, conflicting_evidence_pairs=self.conflicts,
        )
        if any(issue.severity == "error" for issue in issues):
            raise BOMV2Error("invalid initial tree: " + ",".join(issue.code for issue in issues))
        if len(self.tree.nodes) < 2 or any(node_depth(self.tree, node.node_id) > 2 for node in self.tree.nodes):
            raise BOMV2Error("the main agent must first return exactly the root and first layer")
        self.validate_observations(initial.observations, graph_index(self.tree))
        self.observations = dict(initial.observations)
        for node in self.tree.nodes:
            self.add_record(node.node_id, None)
        root = self.records[self.tree.root_node_id]
        root.status, root.reason_code = "stopped", "main_first_layer"

        for round_index in range(1, self.policy.R + 1):
            self.round = round_index
            self.refresh_cutoff()
            pending = [node_id for node_id, record in self.records.items()
                       if record.status == "needs_expansion"]
            self.event("coordinator_received", node_ids=sorted(pending))
            expandable = []
            for node_id in sorted(pending, key=lambda item: self.priority([item])):
                if not await self.evaluate(node_id):
                    expandable.append(node_id)
            if not expandable:
                break
            self.audit.rounds_completed = round_index
            batch = list(enumerate(self.tasks(expandable), 1))
            prefetched = {}
            if getattr(self.executor, "parallel_expand", False) and len(batch) > 1:
                prefetched = await self._prefetch(batch)
            for number, (actor, node_ids) in batch:
                task = None
                try:
                    if number in prefetched:
                        task, reply = prefetched[number]
                        if isinstance(reply, BaseException):
                            raise reply
                    else:
                        task = self.make_task(actor, node_ids, number, self.meter.cap(actor))
                        if actor == "subagent":
                            self.audit.subagent_tasks += 1
                        self.event("task_started", task=task.model_dump(exclude={"evidence", "parents", "observations"}))
                        reply = await self.invoke_expand(actor, task)
                    await self.apply(reply, task)
                except _LimitReached:
                    for node_id in node_ids:
                        await self.fallback(node_id, "resource_limit")
                except Exception as exc:
                    self.event("task_rejected", node_ids=node_ids, actor=actor,
                               error_type=type(exc).__name__, detail=str(exc))
                    for node_id in node_ids:
                        if self.records[node_id].status == "needs_expansion":
                            self.records[node_id].reason_code = "invalid_patch"
            # Re-estimation can restore a previously truncated sibling for the
            # next main-owned batch, even when it was absent from this batch.
            self.refresh_cutoff()

        self.refresh_cutoff()
        for node_id, record in list(self.records.items()):
            if record.status == "needs_expansion":
                await self.fallback(node_id, "round_limit")
        self.audit.incomplete_node_count = sum(record.incomplete for record in self.records.values())
        self.audit.pending_estimation_count = sum(
            item.status == "requested" for item in self.estimates.values()
        )
        self.audit.elapsed_seconds = monotonic() - self.meter.started
        for node in self.tree.nodes:
            observation = self.observation(node.node_id)
            self.records[node.node_id].quantity = NodeQuantity(
                value=(self.completed_estimates[node.node_id].estimate.value
                       if node.node_id in self.completed_estimates else node.quantity_value),
                unit=node.quantity_unit or (node.quantity_range.unit if node.quantity_range else None),
                range=node.quantity_range, basis_tier=observation.basis_tier,
                confidence=observation.confidence, method=observation.method,
                derivation=observation.derivation,
                source=(list(self.completed_estimates[node.node_id].estimate.source_ids)
                        if node.node_id in self.completed_estimates
                        else sorted(set(node.evidence_ids) | set(observation.source_ids))),
                assumption_id=observation.assumption_id,
            )
            self.records[node.node_id].evidence_or_assumption = sorted(
                set(node.evidence_ids) | set(observation.source_ids)
                | ({observation.assumption_id} if observation.assumption_id else set())
                | ({self.records[node.node_id].proxy_assumption_id}
                   if self.records[node.node_id].proxy_assumption_id else set())
            )
        issues = validate_result_constraints(self.tree, allowed_evidence_ids=self.allowed,
                                             conflicting_evidence_pairs=self.conflicts)
        if any(issue.severity == "error" for issue in issues):
            raise BOMV2Error("final tree violated deterministic constraints")
        if any(record.depth > self.policy.max_depth for record in self.records.values()):
            raise BOMV2Error("final tree exceeded maximum depth")
        return BOMResultV2(
            **self.tree.model_dump(), policy=self.policy,
            node_records=[self.records[node.node_id] for node in self.tree.nodes],
            estimation_requests=list(self.estimates.values()), run_audit=self.audit,
        )


async def decompose_bom_v2(
    request: DecompositionRequest, evidence: EvidenceBundle, policy: BOMPolicyV2,
    *, executor: BOMExecutor, catalog: CatalogProvider,
    screening_updater: ScreeningUpdater | None = None,
    estimation_bridge: BOMEstimationBridge | None = None,
) -> BOMResultV2:
    """Explicit ports prevent an accidental model call or default catalogue switch."""
    if not isinstance(policy, BOMPolicyV2):
        raise TypeError("BOM v2 requires its explicit versioned policy")
    # Validate post-construction edits too, before any executor/model operation.
    policy = BOMPolicyV2.model_validate(policy.model_dump(mode="python"))
    coordinator = _Coordinator(request, evidence, policy, executor, catalog, screening_updater, estimation_bridge)
    try:
        return await coordinator.run()
    except Exception as exc:
        # Even an invalid first response must retain its charged/unknown usage.
        failure = BOMV2Error(str(exc))
        coordinator.audit.elapsed_seconds = monotonic() - coordinator.meter.started
        failure.run_audit = coordinator.audit
        raise failure from exc
