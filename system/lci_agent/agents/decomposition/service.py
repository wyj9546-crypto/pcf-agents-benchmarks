"""Stable product-decomposition service with deterministic coordination."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from time import monotonic

from datamodel.schemas.task.common import NumericRange
from datamodel.schemas.task.decomposition import ConceptKind
from datamodel.schemas.task.decomposition_output import (
    DecompositionNode,
    DecompositionNodeStatus,
    DecompositionResult as ScorerDecompositionResult,
)

from agents.decomposition.contracts import (
    DecompositionExecutor,
    DecompositionMode,
    DecompositionPolicy,
    DecompositionRequest,
    DecompositionResult,
    DecompositionRunAudit,
    EvidenceArtifact,
    EvidenceBundle,
    InitialDecomposition,
    MergeIssue,
    MergeOutcome,
    ModelCallAudit,
    NodeSummary,
    ParentConstraint,
    QARepairRequest,
    StopReason,
    SubtreePatch,
    ToolCallAudit,
    WorkerAudit,
    WorkerContext,
)
from agents.decomposition.merge import (
    ancestor_path,
    child_index,
    local_qa_requests,
    merge_subtree_patch,
    node_depth,
    validate_result_constraints,
)


_EXPANDABLE_KINDS = {
    ConceptKind.PRODUCT,
    ConceptKind.ASSEMBLY,
    ConceptKind.COMPONENT,
}
_MASS_TO_KG = {"kg": 1.0, "g": 0.001, "mg": 0.000001, "t": 1000.0, "tonne": 1000.0}
_STOP_RULES = [
    StopReason.MAPPABLE_LEAF,
    StopReason.TARGET_GRANULARITY,
    StopReason.EVIDENCE_EXHAUSTED,
    StopReason.FIXED_POINT,
    StopReason.BUDGET_EXHAUSTED,
    StopReason.MAX_DEPTH,
]


class DecompositionServiceError(RuntimeError):
    """Raised when an executor violates the service boundary contract."""


@dataclass
class _Usage:
    model_calls: list[ModelCallAudit]
    tool_calls: list[ToolCallAudit]
    workers: list[WorkerAudit]

    @property
    def input_tokens(self) -> int:
        return sum(call.input_tokens for call in self.model_calls)

    @property
    def output_tokens(self) -> int:
        return sum(call.output_tokens for call in self.model_calls)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        return sum(call.cost_usd for call in self.model_calls)

    @property
    def worker_calls(self) -> int:
        return len(self.workers)


@dataclass(frozen=True)
class _DispatchCandidate:
    node: DecompositionNode
    score: int
    reasons: tuple[str, ...]
    evidence: tuple[EvidenceArtifact, ...]


@dataclass(frozen=True)
class _WorkerResult:
    context: WorkerContext
    patch: SubtreePatch | None
    status: str
    error: str | None = None


async def decompose_product(
    request: DecompositionRequest,
    evidence: EvidenceBundle,
    policy: DecompositionPolicy,
    *,
    executor: DecompositionExecutor | None = None,
    initial_override: InitialDecomposition | None = None,
) -> DecompositionResult:
    """Decompose a product under one reproducible service contract.

    The optional executor is an infrastructure port used by tests and alternate
    model runtimes. Coordination, scoping, merge validation, QA requests, and
    budget decisions remain deterministic in this function.
    """

    if executor is None:
        from agents.decomposition.runtime import RuntimeDecompositionExecutor

        executor = RuntimeDecompositionExecutor()

    started = monotonic()
    usage = _Usage(model_calls=[], tool_calls=[], workers=[])
    stop_counts: Counter[str] = Counter()
    recorded_leaf_stops: set[tuple[str, StopReason]] = set()
    qa_requests: list[QARepairRequest] = []

    if initial_override is None:
        try:
            initial = await asyncio.wait_for(
                executor.initial_decomposition(request, evidence, policy),
                timeout=policy.budget.max_elapsed_seconds,
            )
        except TimeoutError as exc:
            raise DecompositionServiceError(
                "initial decomposition exceeded the case elapsed-time budget"
            ) from exc
    else:
        # A caller may supply a fixed first decomposition to reuse; its root
        # model-call record is still charged to this run.
        initial = initial_override
    usage.model_calls.append(initial.model_call)
    usage.tool_calls.extend(initial.tool_calls)
    current = initial.result
    if current.case_id != request.case_id or current.answer_id != request.answer_id:
        raise DecompositionServiceError(
            "initial decomposition case_id/answer_id does not match the request"
        )
    initial_issues = validate_result_constraints(
        current,
        allowed_evidence_ids={item.evidence_id for item in evidence.artifacts},
        conflicting_evidence_pairs=_conflicting_evidence_pairs(evidence),
    )
    if any(issue.severity == "error" for issue in initial_issues):
        codes = ", ".join(issue.code for issue in initial_issues)
        raise DecompositionServiceError(f"invalid initial decomposition: {codes}")

    budget_exhausted = _budget_exhausted(usage, policy, started)
    if policy.mode == DecompositionMode.SINGLE_AGENT:
        for node_id, reason in _leaf_stop_reasons(
            current, request, evidence, policy
        ).items():
            recorded_leaf_stops.add((node_id, reason))
            stop_counts[reason.value] += 1
        final_reason = (
            StopReason.BUDGET_EXHAUSTED if budget_exhausted else StopReason.MODE_COMPLETE
        )
        stop_counts[final_reason.value] += 1
        return _result(
            current,
            policy,
            evidence,
            usage,
            qa_requests,
            stop_counts,
            final_reason,
            started,
            budget_exhausted,
        )

    seen_fingerprints = {_graph_fingerprint(current)}
    attempted_parent_ids: set[str] = set()
    final_reason = StopReason.MODE_COMPLETE

    while True:
        leaf_stops = _leaf_stop_reasons(current, request, evidence, policy)
        for node_id, reason in leaf_stops.items():
            if (node_id, reason) not in recorded_leaf_stops:
                recorded_leaf_stops.add((node_id, reason))
                stop_counts[reason.value] += 1

        if _budget_exhausted(usage, policy, started):
            budget_exhausted = True
            final_reason = StopReason.BUDGET_EXHAUSTED
            break

        candidates = _dispatch_candidates(current, request, evidence, policy, leaf_stops)
        candidates = [
            candidate
            for candidate in candidates
            if candidate.node.node_id not in attempted_parent_ids
        ]
        if policy.mode == DecompositionMode.ADAPTIVE:
            candidates = [
                candidate
                for candidate in candidates
                if candidate.score >= policy.dispatch.minimum_score
            ]
        # Every mode truncates by importance, never by node_id order.
        candidates = sorted(
            candidates,
            key=lambda item: (-item.score, item.node.node_id),
        )

        remaining_worker_calls = policy.budget.max_worker_calls - usage.worker_calls
        remaining_model_calls = policy.budget.max_model_calls - len(usage.model_calls)
        dispatch_limit = max(0, min(remaining_worker_calls, remaining_model_calls))
        while dispatch_limit and not _can_reserve_calls(
            usage, policy, dispatch_limit
        ):
            dispatch_limit -= 1
        if candidates and dispatch_limit == 0:
            budget_exhausted = True
            final_reason = StopReason.BUDGET_EXHAUSTED
            break
        candidates = candidates[:dispatch_limit]
        if not candidates:
            final_reason = _terminal_reason(leaf_stops, current, request, evidence, policy)
            break

        worker_output_cap = _reserved_output_cap(
            usage,
            policy,
            call_count=len(candidates),
            requested_output_tokens=policy.budget.worker_max_output_tokens,
        )
        contexts = [
            _worker_context(
                current,
                candidate,
                request,
                evidence,
                policy,
                sequence=usage.worker_calls + index + 1,
                max_output_tokens=worker_output_cap,
            )
            for index, candidate in enumerate(candidates)
        ]
        attempted_parent_ids.update(context.parent_id for context in contexts)
        remaining_elapsed = max(
            0.000001,
            policy.budget.max_elapsed_seconds - (monotonic() - started),
        )
        worker_results = await _run_workers(
            request,
            contexts,
            policy,
            executor,
            remaining_elapsed_seconds=remaining_elapsed,
        )

        accepted_in_wave = 0
        wave_stop_reasons: list[StopReason] = []
        for worker_result in sorted(worker_results, key=lambda item: item.context.worker_id):
            context = worker_result.context
            if worker_result.patch is None:
                reason = (
                    StopReason.BUDGET_EXHAUSTED
                    if worker_result.status == "timeout"
                    else StopReason.INVALID_PATCH
                )
                usage.workers.append(
                    WorkerAudit(
                        worker_id=context.worker_id,
                        parent_id=context.parent_id,
                        dispatch_score=context.dispatch_score,
                        dispatch_reasons=context.dispatch_reasons,
                        status=worker_result.status,
                        stop_reason=reason,
                        issue_codes=[worker_result.error or worker_result.status],
                    )
                )
                stop_counts[reason.value] += 1
                wave_stop_reasons.append(reason)
                if policy.enable_local_qa and worker_result.error:
                    qa_requests.extend(
                        local_qa_requests(
                            context.parent_id,
                            [
                                MergeIssue(
                                    code="worker_execution_error",
                                    severity="error",
                                    node_id=context.parent_id,
                                    message=worker_result.error,
                                )
                            ],
                            current,
                        )
                    )
                continue

            patch = worker_result.patch
            usage.model_calls.append(patch.model_call)
            usage.tool_calls.extend(patch.tool_calls)
            scope_issues: list[MergeIssue] = []
            if patch.parent_id != context.parent_id:
                scope_issues.append(
                    MergeIssue(
                        code="worker_parent_scope_violation",
                        severity="error",
                        node_id=context.parent_id,
                        message=(
                            f"worker assigned to {context.parent_id!r} returned "
                            f"parent_id={patch.parent_id!r}"
                        ),
                    )
                )
            if patch.worker_run_id != context.worker_id:
                scope_issues.append(
                    MergeIssue(
                        code="worker_run_id_mismatch",
                        severity="error",
                        node_id=context.parent_id,
                        message=(
                            f"worker context ID {context.worker_id!r} does not match "
                            f"patch worker_run_id={patch.worker_run_id!r}"
                        ),
                    )
                )
            if scope_issues:
                merge = MergeOutcome(
                    accepted=False,
                    result=current,
                    issues=scope_issues,
                )
            else:
                merge = merge_subtree_patch(
                    current,
                    patch,
                    allowed_evidence_ids={item.evidence_id for item in evidence.artifacts},
                    conflicting_evidence_pairs=_conflicting_evidence_pairs(evidence),
                    allow_replace_existing_children=policy.allow_replace_existing_children,
                )
            if merge.accepted:
                current = merge.result
                accepted_in_wave += 1 if patch.nodes else 0
            reason = _patch_stop_reason(patch, merge.accepted)
            issue_codes = [issue.code for issue in merge.issues]
            usage.workers.append(
                WorkerAudit(
                    worker_id=context.worker_id,
                    parent_id=context.parent_id,
                    dispatch_score=context.dispatch_score,
                    dispatch_reasons=context.dispatch_reasons,
                    status="completed" if merge.accepted else "rejected",
                    patch_node_count=len(patch.nodes),
                    stop_reason=reason,
                    issue_codes=issue_codes,
                    normalization_notes=patch.normalization_notes,
                )
            )
            stop_counts[reason.value] += 1
            wave_stop_reasons.append(reason)

            qa_issues = list(merge.issues)
            if patch.unresolved_questions:
                qa_issues.append(
                    MergeIssue(
                        code="unresolved_subtree",
                        severity="warning",
                        node_id=context.parent_id,
                        message="; ".join(patch.unresolved_questions),
                    )
                )
            if (
                policy.enable_local_qa
                and qa_issues
                and (
                    not merge.accepted
                    or context.dispatch_score >= policy.dispatch.semantic_qa_score
                    or bool(patch.unresolved_questions)
                )
            ):
                qa_requests.extend(local_qa_requests(context.parent_id, qa_issues, current))

        fingerprint = _graph_fingerprint(current)
        if fingerprint in seen_fingerprints or accepted_in_wave == 0:
            if wave_stop_reasons and all(
                reason == StopReason.EVIDENCE_EXHAUSTED for reason in wave_stop_reasons
            ):
                final_reason = StopReason.EVIDENCE_EXHAUSTED
            elif StopReason.BUDGET_EXHAUSTED in wave_stop_reasons:
                final_reason = StopReason.BUDGET_EXHAUSTED
                budget_exhausted = True
            else:
                final_reason = StopReason.FIXED_POINT
                stop_counts[StopReason.FIXED_POINT.value] += 1
            break
        seen_fingerprints.add(fingerprint)

    return _result(
        current,
        policy,
        evidence,
        usage,
        _unique_qa_requests(qa_requests),
        stop_counts,
        final_reason,
        started,
        budget_exhausted,
    )


def _dispatch_candidates(
    result: ScorerDecompositionResult,
    request: DecompositionRequest,
    evidence: EvidenceBundle,
    policy: DecompositionPolicy,
    leaf_stops: dict[str, StopReason],
) -> list[_DispatchCandidate]:
    children = child_index(result)
    candidates: list[_DispatchCandidate] = []
    for node in result.nodes:
        if children.get(node.node_id) or node.node_id in leaf_stops:
            continue
        if node.kind not in _EXPANDABLE_KINDS:
            continue
        score, reasons = _dispatch_score(node, request, evidence, policy)
        candidates.append(
            _DispatchCandidate(
                node=node,
                score=score,
                reasons=tuple(reasons or ["v0_baseline_expansion"]),
                evidence=tuple(_local_evidence(node, evidence)),
            )
        )
    return sorted(candidates, key=lambda item: item.node.node_id)


def _dispatch_score(
    node: DecompositionNode,
    request: DecompositionRequest,
    evidence: EvidenceBundle,
    policy: DecompositionPolicy,
) -> tuple[int, list[str]]:
    # Routing uses only conditions observable at run time; the declared
    # request.complexity is a case/stratification label and is not read here.
    score = 0
    reasons: list[str] = []
    local_evidence = _local_evidence(node, evidence)
    if evidence.disclosed_conflicts or any(item.conflict_ids for item in local_evidence):
        score += 2
        reasons.append("evidence_conflict")
    if node.status != DecompositionNodeStatus.EVIDENCE_SUPPORTED:
        score += 2
        reasons.append("uncertain_node")
    if _accounting_important(node, request, policy):
        score += 2
        reasons.append("accounting_importance")
    if node.kind in {ConceptKind.ASSEMBLY, ConceptKind.PRODUCT}:
        score += 1
        reasons.append("non_mappable_assembly")
    return min(score, 8), reasons


def _accounting_important(
    node: DecompositionNode,
    request: DecompositionRequest,
    policy: DecompositionPolicy,
) -> bool:
    normalized_name = node.name.casefold()
    if any(
        term.casefold() in normalized_name
        for term in policy.dispatch.low_mass_high_impact_terms
    ):
        return True
    if request.total_mass_kg is None or node.quantity_value is None or not node.quantity_unit:
        return False
    multiplier = _MASS_TO_KG.get(node.quantity_unit.casefold())
    if multiplier is None:
        return False
    fraction = node.quantity_value * multiplier / request.total_mass_kg
    return fraction >= policy.dispatch.accounting_importance_mass_fraction


def _leaf_stop_reasons(
    result: ScorerDecompositionResult,
    request: DecompositionRequest,
    evidence: EvidenceBundle,
    policy: DecompositionPolicy,
) -> dict[str, StopReason]:
    children = child_index(result)
    stops: dict[str, StopReason] = {}
    for node in result.nodes:
        if children.get(node.node_id):
            continue
        if node.kind not in _EXPANDABLE_KINDS:
            stops[node.node_id] = StopReason.MAPPABLE_LEAF
        elif _at_target_granularity(node, request.target_granularity):
            stops[node.node_id] = StopReason.TARGET_GRANULARITY
        elif node_depth(result, node.node_id) >= policy.max_depth:
            stops[node.node_id] = StopReason.MAX_DEPTH
        elif node.status in {
            DecompositionNodeStatus.UNKNOWN,
            DecompositionNodeStatus.MISSING,
        } and not _local_evidence(node, evidence):
            stops[node.node_id] = StopReason.EVIDENCE_EXHAUSTED
    return stops


def _at_target_granularity(node: DecompositionNode, target: str) -> bool:
    normalized = target.casefold()
    if node.kind == ConceptKind.MATERIAL:
        return True
    if node.kind == ConceptKind.COMPONENT and any(
        token in normalized for token in ("component", "组件", "part-level", "部件级")
    ):
        return True
    if node.kind == ConceptKind.ASSEMBLY and any(
        token in normalized for token in ("assembly", "总成", "模块级")
    ):
        return True
    return False


def _terminal_reason(
    leaf_stops: dict[str, StopReason],
    result: ScorerDecompositionResult,
    request: DecompositionRequest,
    evidence: EvidenceBundle,
    policy: DecompositionPolicy,
) -> StopReason:
    children = child_index(result)
    if any(
        node.kind in _EXPANDABLE_KINDS
        and not children.get(node.node_id)
        and node.node_id not in leaf_stops
        for node in result.nodes
    ):
        return StopReason.FIXED_POINT
    if not leaf_stops:
        return StopReason.FIXED_POINT
    reasons = set(leaf_stops.values())
    for preferred in (
        StopReason.EVIDENCE_EXHAUSTED,
        StopReason.MAX_DEPTH,
        StopReason.TARGET_GRANULARITY,
        StopReason.MAPPABLE_LEAF,
    ):
        if preferred in reasons:
            return preferred
    return StopReason.MODE_COMPLETE


def _local_evidence(node: DecompositionNode, evidence: EvidenceBundle) -> list[EvidenceArtifact]:
    needle = node.name.casefold().strip()
    selected = [
        item
        for item in evidence.artifacts
        if node.node_id in item.node_hints
        or any(tag.casefold() in needle or needle in tag.casefold() for tag in item.relevance_tags)
        or (needle and needle in item.content.casefold())
        or any(ref in node.evidence_ids for ref in [item.evidence_id])
    ]
    if selected:
        return selected
    generic = [
        item
        for item in evidence.artifacts
        if not item.node_hints and not item.relevance_tags
    ]
    return generic if len(generic) <= 3 else []


def _worker_context(
    result: ScorerDecompositionResult,
    candidate: _DispatchCandidate,
    request: DecompositionRequest,
    evidence: EvidenceBundle,
    policy: DecompositionPolicy,
    *,
    sequence: int,
    max_output_tokens: int,
) -> WorkerContext:
    path = ancestor_path(result, candidate.node.node_id)
    siblings = [
        node
        for node in result.nodes
        if node.parent_id == candidate.node.parent_id and node.node_id != candidate.node.node_id
    ]
    return WorkerContext(
        worker_id=f"worker-{sequence:04d}:{candidate.node.node_id}",
        parent_id=candidate.node.node_id,
        depth=node_depth(result, candidate.node.node_id),
        dispatch_score=candidate.score,
        dispatch_reasons=list(candidate.reasons),
        ancestor_path=[_summary(node) for node in path],
        sibling_summaries=[
            _summary(node)
            for node in sorted(siblings, key=lambda item: item.node_id)
        ],
        parent_constraint=ParentConstraint(
            parent_id=candidate.node.node_id,
            allowed_kinds=[
                ConceptKind.ASSEMBLY,
                ConceptKind.COMPONENT,
                ConceptKind.MATERIAL,
                ConceptKind.PROCESS,
                ConceptKind.ENERGY,
                ConceptKind.TRANSPORT,
                ConceptKind.WASTE,
            ],
            expected_quantity_range=_quantity_range(candidate.node),
            preserve_siblings=True,
            require_evidence_for_assertions=True,
        ),
        local_evidence=list(candidate.evidence),
        skills=evidence.skills,
        target_granularity=request.target_granularity,
        stop_rules=_STOP_RULES,
        max_output_tokens=max_output_tokens,
    )


def _summary(node: DecompositionNode) -> NodeSummary:
    quantity = None
    if node.quantity_value is not None:
        quantity = f"{node.quantity_value:g} {node.quantity_unit}"
    elif node.quantity_range is not None:
        lower = "?" if node.quantity_range.lower is None else f"{node.quantity_range.lower:g}"
        upper = "?" if node.quantity_range.upper is None else f"{node.quantity_range.upper:g}"
        quantity = f"{lower}-{upper} {node.quantity_range.unit}"
    return NodeSummary(
        node_id=node.node_id,
        name=node.name,
        kind=node.kind,
        status=node.status.value,
        quantity=quantity,
    )


def _quantity_range(node: DecompositionNode) -> NumericRange | None:
    if node.quantity_range is not None:
        return node.quantity_range
    if node.quantity_value is not None and node.quantity_unit:
        return NumericRange(
            lower=node.quantity_value,
            upper=node.quantity_value,
            unit=node.quantity_unit,
        )
    return None


async def _run_workers(
    request: DecompositionRequest,
    contexts: list[WorkerContext],
    policy: DecompositionPolicy,
    executor: DecompositionExecutor,
    *,
    remaining_elapsed_seconds: float,
) -> list[_WorkerResult]:
    semaphore = asyncio.Semaphore(policy.budget.max_parallel_workers)

    async def run(context: WorkerContext) -> _WorkerResult:
        try:
            async def execute() -> SubtreePatch:
                async with semaphore:
                    return await executor.decompose_subtree(request, context, policy)

            patch = await asyncio.wait_for(
                execute(),
                timeout=min(
                    policy.budget.per_worker_timeout_seconds,
                    remaining_elapsed_seconds,
                ),
            )
            return _WorkerResult(context=context, patch=patch, status="completed")
        except TimeoutError:
            return _WorkerResult(
                context=context,
                patch=None,
                status="timeout",
                error="worker exceeded its per-worker or remaining case-time budget",
            )
        except Exception as exc:  # noqa: BLE001 - executor boundary is isolated per worker
            return _WorkerResult(
                context=context,
                patch=None,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )

    return list(await asyncio.gather(*(run(context) for context in contexts)))


def _patch_stop_reason(patch: SubtreePatch, accepted: bool) -> StopReason:
    if not accepted:
        return StopReason.INVALID_PATCH
    if not patch.nodes or patch.unresolved_questions:
        return StopReason.EVIDENCE_EXHAUSTED
    return StopReason.MODE_COMPLETE


def _conflicting_evidence_pairs(evidence: EvidenceBundle) -> set[frozenset[str]]:
    available = {item.evidence_id for item in evidence.artifacts}
    return {
        frozenset((item.evidence_id, conflict_id))
        for item in evidence.artifacts
        for conflict_id in item.conflict_ids
        if conflict_id in available and conflict_id != item.evidence_id
    }


def _budget_exhausted(
    usage: _Usage,
    policy: DecompositionPolicy,
    started: float,
) -> bool:
    budget = policy.budget
    return (
        len(usage.model_calls) >= budget.max_model_calls
        or usage.worker_calls >= budget.max_worker_calls
        or usage.total_tokens >= budget.max_total_tokens
        or usage.cost_usd >= budget.max_cost_usd
        or monotonic() - started >= budget.max_elapsed_seconds
    )


def _can_reserve_calls(
    usage: _Usage,
    policy: DecompositionPolicy,
    call_count: int,
) -> bool:
    if call_count <= 0:
        return True
    budget = policy.budget
    minimum_tokens = call_count * (
        budget.reserved_input_tokens_per_call + budget.min_output_tokens_per_call
    )
    if usage.total_tokens + minimum_tokens > budget.max_total_tokens:
        return False
    minimum_cost = call_count * (
        budget.reserved_input_tokens_per_call
        * budget.input_cost_per_1k_tokens
        + budget.min_output_tokens_per_call
        * budget.output_cost_per_1k_tokens
    ) / 1000
    return usage.cost_usd + minimum_cost <= budget.max_cost_usd


def _reserved_output_cap(
    usage: _Usage,
    policy: DecompositionPolicy,
    *,
    call_count: int,
    requested_output_tokens: int,
) -> int:
    """Return one per-call decoder cap after reserving all calls in a wave."""

    if call_count <= 0:
        raise ValueError("call_count must be positive")
    budget = policy.budget
    remaining_tokens = budget.max_total_tokens - usage.total_tokens
    token_cap = (
        remaining_tokens
        - call_count * budget.reserved_input_tokens_per_call
    ) // call_count
    cap = min(requested_output_tokens, token_cap)
    if budget.output_cost_per_1k_tokens > 0:
        remaining_cost = budget.max_cost_usd - usage.cost_usd
        reserved_input_cost = (
            call_count
            * budget.reserved_input_tokens_per_call
            * budget.input_cost_per_1k_tokens
            / 1000
        )
        affordable_output = int(
            max(0.0, remaining_cost - reserved_input_cost)
            * 1000
            / (call_count * budget.output_cost_per_1k_tokens)
        )
        cap = min(cap, affordable_output)
    if cap < budget.min_output_tokens_per_call:
        raise ValueError("worker call wave lacks its pre-call budget reservation")
    return cap


def _graph_fingerprint(result: ScorerDecompositionResult) -> tuple[tuple[object, ...], ...]:
    return tuple(
        sorted(
            (
                node.node_id,
                node.parent_id,
                node.name,
                node.kind.value,
                node.status.value,
                node.quantity_value,
                node.quantity_unit,
                tuple(node.evidence_ids),
            )
            for node in result.nodes
        )
    )


def _unique_qa_requests(requests: list[QARepairRequest]) -> list[QARepairRequest]:
    unique = {
        (request.parent_id, request.issue_code, request.instruction): request
        for request in requests
    }
    return sorted(
        unique.values(),
        key=lambda item: (item.parent_id, item.issue_code, item.request_id),
    )


def _result(
    result: ScorerDecompositionResult,
    policy: DecompositionPolicy,
    evidence: EvidenceBundle,
    usage: _Usage,
    qa_requests: list[QARepairRequest],
    stop_counts: Counter[str],
    final_reason: StopReason,
    started: float,
    budget_exhausted: bool,
) -> DecompositionResult:
    if final_reason.value not in stop_counts:
        stop_counts[final_reason.value] = 1
    audit = DecompositionRunAudit(
        mode=policy.mode,
        model_calls=usage.model_calls,
        tool_calls=usage.tool_calls,
        retrievals=evidence.retrievals,
        workers=usage.workers,
        total_input_tokens=usage.input_tokens,
        total_output_tokens=usage.output_tokens,
        total_cost_usd=round(usage.cost_usd, 8),
        elapsed_seconds=max(0.0, monotonic() - started),
        worker_calls=usage.worker_calls,
        qa_request_count=len(qa_requests),
        stop_reasons=dict(sorted(stop_counts.items())),
        final_stop_reason=final_reason,
        budget_exhausted=budget_exhausted,
    )
    return DecompositionResult.model_validate(
        {
            **result.model_dump(mode="python"),
            "run_audit": audit,
            "qa_repair_requests": qa_requests,
        }
    )


__all__ = ["DecompositionServiceError", "decompose_product"]
