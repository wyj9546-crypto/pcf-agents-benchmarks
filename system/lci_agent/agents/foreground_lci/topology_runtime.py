"""Comparable Foreground LCI Agent topology executor.

The executor keeps the stable two-stage construction service as the common
root for every structured arm. Bounded workers receive frozen local contexts,
return add-only patches, and are merged deterministically by the service rather
than being allowed to rewrite a complete graph.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any, Iterable, Literal, Sequence

from pydantic import ValidationError

from agents.foreground_lci.canonicalization import (
    LCICanonicalizationError,
    canonicalize_foreground_lci_answer,
)
from agents.foreground_lci.contracts import (
    ForegroundLCIBuildResult,
    ForegroundLCIPolicy,
    FrozenLCIEvidenceBundle,
    LCIBuildStage,
    LCIBuildStatus,
    LCIModelCallAudit,
    LCIModelGateway,
    LCIModelResponse,
    LCIPromptContext,
    LCIRelationDraft,
    LCIValidationFinding,
    LCIValidationSeverity,
)
from agents.foreground_lci.service import build_foreground_lci
from agents.foreground_lci.topology_contracts import (
    LCIAgentTopology,
    LCIBudgetRegime,
    LCIDispatchAudit,
    LCIInputModality,
    LCIImageReference,
    LCILocalPatch,
    LCIMultimodalModelGateway,
    LCIOneShotPayload,
    LCIPatchDisposition,
    LCIPatchMergeAudit,
    LCIRawModelGateway,
    LCIRootStrategy,
    LCITopologyBudget,
    LCITopologyCallAudit,
    LCITopologyCallRole,
    LCITopologyExecutionConfig,
    LCITopologyProfile,
    LCITopologyResourceAudit,
    LCITopologyRunAudit,
    LCITopologyRunResult,
    LCIWorkerContext,
    prompt_context_for_profile,
)
from agents.foreground_lci.topology_merge import (
    make_lci_qa_context,
    merge_lci_local_patches,
    select_lci_worker_contexts,
)
from agents.foreground_lci.validation import (
    scan_raw_contract_violations,
    validate_foreground_lci_candidate,
)
from datamodel.schemas.inventory import (
    EvidenceAndUncertainty,
    ForegroundLCIAnswer,
    ForegroundLCITask,
    LCIRelation,
    RelationType,
    make_relation_id,
    make_stable_id,
)
from datamodel.schemas.inventory.serialization import model_sha256


TOPOLOGY_PROMPT_VERSION = "foreground_lci_topology_v1"
_NORMAL_FINISH_REASONS = {"completed", "end_turn", "stop", "stop_sequence", "success"}
_JSON_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_MAX_AUDIT_MESSAGE_CHARACTERS = 16_384
_RAW_SYSTEM_PROMPT = (
    "You construct a foreground life-cycle inventory from only the supplied task "
    "and visible evidence. Do not select databases, factors, or LCIA results. "
    "Return one JSON object and no commentary."
)
_WORKER_SYSTEM_PROMPT = (
    "You are a bounded Foreground LCI worker. Use only the frozen local context. "
    "Return one add-only local patch under parent_id. Never rewrite an existing "
    "object or reach an ancestor, sibling, hidden Gold, factor registry, or "
    "Mapping record."
)
_QA_SYSTEM_PROMPT = (
    "You are a Gold-blind local Foreground LCI QA worker. Inspect only the assigned "
    "branch. Return an add-only patch when visible evidence supports a missing local "
    "item; otherwise return an empty patch and list unresolved questions. Never "
    "rewrite the graph."
)


def default_lci_topology_profiles() -> dict[LCIAgentTopology, LCITopologyProfile]:
    """Return the fixed nine-condition comparison matrix."""

    rows = {
        LCIAgentTopology.RAW_MODEL: (
            LCIRootStrategy.RAW_ONE_SHOT, False, False, False, False, 0, False, 0
        ),
        LCIAgentTopology.STRUCTURED_SINGLE_AGENT: (
            LCIRootStrategy.STRUCTURED_TWO_STAGE,
            True, False, False, False, 0, False, 0,
        ),
        LCIAgentTopology.SINGLE_AGENT_SKILL: (
            LCIRootStrategy.STRUCTURED_TWO_STAGE,
            True, True, False, False, 0, False, 0,
        ),
        LCIAgentTopology.SINGLE_AGENT_RAG: (
            LCIRootStrategy.STRUCTURED_TWO_STAGE,
            True, False, True, False, 0, False, 0,
        ),
        LCIAgentTopology.SINGLE_AGENT_SKILL_RAG: (
            LCIRootStrategy.STRUCTURED_TWO_STAGE,
            True, True, True, False, 0, False, 0,
        ),
        LCIAgentTopology.SINGLE_AGENT_QA: (
            LCIRootStrategy.STRUCTURED_TWO_STAGE,
            True, False, False, True, 0, False, 1,
        ),
        LCIAgentTopology.SINGLE_AGENT_BOUNDED_SUBAGENT: (
            LCIRootStrategy.STRUCTURED_TWO_STAGE,
            True, False, False, False, 1, False, 0,
        ),
        LCIAgentTopology.ADAPTIVE_MULTI_AGENT: (
            LCIRootStrategy.STRUCTURED_TWO_STAGE,
            True, False, False, False, 4, True, 0,
        ),
        LCIAgentTopology.FULL_LCI_AGENT: (
            LCIRootStrategy.STRUCTURED_TWO_STAGE,
            True, True, True, True, 4, True, 1,
        ),
    }
    profiles: dict[LCIAgentTopology, LCITopologyProfile] = {}
    for topology, row in rows.items():
        root, structured, skill, rag, qa, workers, adaptive, qa_calls = row
        profiles[topology] = LCITopologyProfile(
            topology=topology,
            root_strategy=root,
            use_structured_contract=structured,
            use_skills=skill,
            use_rag=rag,
            use_qa=qa,
            use_workers=workers > 0,
            adaptive_dispatch=adaptive,
            maximum_workers=workers,
            maximum_qa_calls=qa_calls,
        )
    return profiles


def default_lci_topology_budget(
    topology: LCIAgentTopology,
    *,
    regime: LCIBudgetRegime = LCIBudgetRegime.NATURAL,
) -> LCITopologyBudget:
    """Return declared caps, not an instruction to spend the entire allowance."""

    profile = default_lci_topology_profiles()[topology]
    if regime == LCIBudgetRegime.MATCHED_DIAGNOSTIC:
        return LCITopologyBudget(
            regime=regime,
            max_model_calls=9,
            max_worker_calls=profile.maximum_workers,
            max_qa_calls=profile.maximum_qa_calls,
            max_parallel_workers=1,
            max_total_tokens=48_000,
            max_cost_usd=10.0,
            max_elapsed_ms=600_000,
        )
    # Structured construction can expand into structure QA, a process skeleton,
    # process-scoped flow shards, interface QA, and final QA. This is a natural
    # cap rather than a spending target; the old four-call allowance incorrectly
    # marked a scientifically complete complex answer as budget-incomplete.
    root_calls = 1 if profile.root_strategy == LCIRootStrategy.RAW_ONE_SHOT else 20
    max_calls = root_calls + profile.maximum_workers + profile.maximum_qa_calls
    return LCITopologyBudget(
        regime=regime,
        max_model_calls=max_calls,
        max_worker_calls=profile.maximum_workers,
        max_qa_calls=profile.maximum_qa_calls,
        max_parallel_workers=max(1, min(profile.maximum_workers, 4)),
        max_total_tokens=max(24_000, max_calls * 16_000),
        max_cost_usd=10.0,
        max_elapsed_ms=900_000,
    )


def topology_prompt_template_hash() -> str:
    prompt_module_hash = "sha256:" + hashlib.sha256(
        Path(__file__).with_name("prompts.py").read_bytes()
    ).hexdigest()
    payload = _json(
        {
            "version": TOPOLOGY_PROMPT_VERSION,
            "raw_system": _RAW_SYSTEM_PROMPT,
            "worker_system": _WORKER_SYSTEM_PROMPT,
            "qa_system": _QA_SYSTEM_PROMPT,
            "structured_prompt_module_hash": prompt_module_hash,
            "local_patch_schema": LCILocalPatch.model_json_schema(),
        }
    )
    return _hash_text(payload)


async def execute_foreground_lci_topology(
    request: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    policy: ForegroundLCIPolicy,
    config: LCITopologyExecutionConfig,
    *,
    gateway: LCIModelGateway | LCIRawModelGateway | None = None,
    prompt_context: LCIPromptContext | None = None,
    multimodal_gateway: LCIMultimodalModelGateway | None = None,
    shared_root: ForegroundLCIAnswer | None = None,
) -> LCITopologyRunResult:
    """Execute one frozen topology condition and retain a complete resource audit."""

    request = ForegroundLCITask.model_validate(
        request.model_dump(mode="python", round_trip=True)
    )
    evidence = FrozenLCIEvidenceBundle.model_validate(
        evidence.model_dump(mode="python", round_trip=True)
    )
    policy = ForegroundLCIPolicy.model_validate(
        policy.model_dump(mode="python", round_trip=True)
    )
    config = LCITopologyExecutionConfig.model_validate(
        config.model_dump(mode="python", round_trip=True)
    )
    if prompt_context is not None:
        prompt_context = LCIPromptContext.model_validate(
            prompt_context.model_dump(mode="python", round_trip=True)
        )
    if shared_root is not None:
        shared_root = ForegroundLCIAnswer.model_validate(
            shared_root.model_dump(mode="python", round_trip=True)
        )

    started_at = datetime.now(UTC)
    started_clock = monotonic()
    answer_id = make_stable_id(
        "ans", request.case_id, request.task_id, evidence.canonical_hash(), "foreground-lci-v3"
    )
    run_id = make_stable_id(
        "ltr", request.case_id, config.condition_id, started_at.isoformat()
    )
    calls: list[LCITopologyCallAudit] = []
    dispatches: list[LCIDispatchAudit] = []
    merges: list[LCIPatchMergeAudit] = []
    budget_stops: list[str] = []
    findings: list[LCIValidationFinding] = []
    root_build: ForegroundLCIBuildResult | None = None
    raw_candidate: LCIOneShotPayload | None = None
    answer: ForegroundLCIAnswer | None = None
    status = LCIBuildStatus.FAILED

    setup_error = _setup_error(
        request,
        evidence,
        config,
        shared_root=shared_root,
        expected_answer_id=answer_id,
    )
    try:
        selected_context = prompt_context_for_profile(
            prompt_context,
            config.profile,
            enabled_rag_modules=config.enabled_rag_modules,
        )
    except ValueError as exc:
        selected_context = None
        setup_error = str(exc)
    if config.modality == LCIInputModality.TEXT_PLUS_IMAGES and multimodal_gateway is None:
        setup_error = "text_plus_images requires an explicit multimodal gateway"

    needs_gateway = (
        shared_root is None or config.profile.use_workers or config.profile.use_qa
    )
    if (
        setup_error is None
        and needs_gateway
        and gateway is None
        and multimodal_gateway is None
    ):
        try:
            from agents.foreground_lci.runtime import get_runtime_lci_gateway

            gateway = get_runtime_lci_gateway(policy)
        except Exception as exc:  # noqa: BLE001 - converted into a stable audited result
            setup_error = f"model gateway could not be initialized: {exc}"

    effective_policy = policy.model_copy(
        update={
            "max_prompt_characters": min(
                policy.max_prompt_characters,
                config.budget.max_prompt_characters_per_call,
            )
        },
        deep=True,
    )
    active_gateway: Any = gateway
    if multimodal_gateway is not None:
        active_gateway = _MultimodalGatewayAdapter(
            gateway=multimodal_gateway,
            images=config.images,
        )

    if setup_error is not None:
        findings.append(_finding("topology_configuration_error", setup_error))
    elif shared_root is not None:
        try:
            answer = canonicalize_foreground_lci_answer(shared_root)
            status = LCIBuildStatus.COMPLETED
        except (LCICanonicalizationError, ValidationError, ValueError) as exc:
            findings.append(
                _finding(getattr(exc, "code", "canonicalization_failed"), str(exc))
            )
            status = LCIBuildStatus.INVALID
    elif config.profile.root_strategy == LCIRootStrategy.RAW_ONE_SHOT:
        raw_outcome = await _run_raw_root(
            request=request,
            evidence=evidence,
            policy=effective_policy,
            config=config,
            gateway=active_gateway,
            answer_id=answer_id,
            run_id=run_id,
        )
        calls.extend(raw_outcome.calls)
        findings.extend(raw_outcome.findings)
        raw_candidate = raw_outcome.raw_candidate
        answer = raw_outcome.answer
        status = raw_outcome.status
    else:
        root_build = await build_foreground_lci(
            request,
            evidence,
            effective_policy,
            gateway=active_gateway,
            prompt_context=selected_context,
        )
        root_context_ids = _context_ids(selected_context)
        calls.extend(_root_call_audits(root_build.audit.calls, root_context_ids))
        findings.extend(root_build.validation_findings)
        status = root_build.status
        if root_build.status == LCIBuildStatus.COMPLETED:
            answer = root_build.to_answer()

    if answer is not None and status == LCIBuildStatus.COMPLETED:
        budget_stops.extend(_budget_stop_reasons(config, calls, started_clock))
        if config.profile.use_workers and len(calls) >= config.budget.max_model_calls:
            budget_stops.append("model_call_budget_exhausted_before_workers")
        if not budget_stops and config.profile.use_workers:
            contexts, dispatch_audit = select_lci_worker_contexts(
                answer=answer,
                task=request,
                evidence=evidence,
                prompt_context=selected_context,
                config=config,
            )
            dispatches.extend(dispatch_audit)
            remaining_calls = max(0, config.budget.max_model_calls - len(calls))
            if len(contexts) > remaining_calls:
                budget_stops.append("model_call_budget_truncated_worker_dispatch")
            contexts = contexts[:remaining_calls]
            worker_results = await _run_patch_calls(
                role=LCITopologyCallRole.WORKER,
                contexts=contexts,
                request=request,
                evidence=evidence,
                policy=effective_policy,
                config=config,
                gateway=active_gateway,
            )
            calls.extend(item.call for item in worker_results if item.call is not None)
            merges.extend(item.audit for item in worker_results if item.audit is not None)
            if any(
                item.audit is not None
                and item.audit.disposition == LCIPatchDisposition.BUDGET_BLOCKED
                for item in worker_results
            ):
                budget_stops.append("worker_prompt_budget_exceeded")
            valid_patches = [
                (item.context, item.patch)
                for item in worker_results
                if item.patch is not None
            ]
            if valid_patches:
                merged = merge_lci_local_patches(
                    answer=answer,
                    task=request,
                    evidence=evidence,
                    context_patches=valid_patches,
                    role="worker",
                )
                answer = merged.answer
                merges.extend(merged.audits)
                if any(
                    item.disposition == LCIPatchDisposition.REJECTED
                    for item in merged.audits
                ):
                    status = LCIBuildStatus.INCOMPLETE
            if any(item.failed for item in worker_results):
                status = LCIBuildStatus.INCOMPLETE

        budget_stops.extend(_budget_stop_reasons(config, calls, started_clock))
        if not budget_stops and config.profile.use_qa:
            for sequence in range(1, config.profile.maximum_qa_calls + 1):
                if len(calls) >= config.budget.max_model_calls:
                    budget_stops.append("model_call_budget_exhausted_before_qa")
                    status = LCIBuildStatus.INCOMPLETE
                    break
                qa_context = make_lci_qa_context(
                    answer=answer,
                    task=request,
                    evidence=evidence,
                    prompt_context=selected_context,
                    config=config,
                    max_output_tokens=config.budget.qa_max_output_tokens,
                    sequence=sequence,
                )
                qa_result = await _run_patch_call(
                    role=LCITopologyCallRole.QA,
                    context=qa_context,
                    request=request,
                    evidence=evidence,
                    policy=effective_policy,
                    config=config,
                    gateway=active_gateway,
                )
                if qa_result.call is not None:
                    calls.append(qa_result.call)
                if qa_result.audit is not None:
                    merges.append(qa_result.audit)
                    if qa_result.audit.disposition == LCIPatchDisposition.BUDGET_BLOCKED:
                        budget_stops.append("qa_prompt_budget_exceeded")
                if qa_result.patch is not None:
                    merged = merge_lci_local_patches(
                        answer=answer,
                        task=request,
                        evidence=evidence,
                        context_patches=[(qa_context, qa_result.patch)],
                        role="qa",
                    )
                    answer = merged.answer
                    merges.extend(merged.audits)
                    if any(
                        item.disposition == LCIPatchDisposition.REJECTED
                        for item in merged.audits
                    ):
                        status = LCIBuildStatus.INCOMPLETE
                if qa_result.failed:
                    status = LCIBuildStatus.INCOMPLETE
                    break
                budget_stops.extend(_budget_stop_reasons(config, calls, started_clock))
                if budget_stops:
                    status = LCIBuildStatus.INCOMPLETE
                    break

    if answer is not None:
        final_findings, checked_answer = validate_foreground_lci_candidate(
            task=request,
            evidence=evidence,
            answer_id=answer.answer_id,
            product_structure=answer.product_structure,
            foreground_processes=answer.foreground_processes,
            exchanges=answer.exchanges,
            relations=answer.relations,
            evidence_and_uncertainty=answer.evidence_and_uncertainty,
            activity_descriptors=answer.activity_descriptors,
        )
        findings = final_findings
        if checked_answer is None or _has_errors(final_findings):
            status = LCIBuildStatus.INVALID
        else:
            try:
                answer = canonicalize_foreground_lci_answer(checked_answer)
            except (LCICanonicalizationError, ValidationError, ValueError) as exc:
                findings = [
                    _finding(
                        getattr(exc, "code", "canonicalization_failed"),
                        str(exc),
                    )
                ]
                answer = None
                status = LCIBuildStatus.INVALID
    if budget_stops and status == LCIBuildStatus.COMPLETED:
        status = LCIBuildStatus.INCOMPLETE

    final_hash = model_sha256(answer) if answer is not None else None
    audit = _run_audit(
        run_id=run_id,
        config=config,
        evidence=evidence,
        prompt_context=selected_context,
        started_at=started_at,
        started_clock=started_clock,
        calls=calls,
        dispatches=dispatches,
        merges=merges,
        budget_stops=budget_stops,
        final_hash=final_hash,
    )
    return LCITopologyRunResult(
        case_id=request.case_id,
        task_id=request.task_id,
        answer_id=answer_id,
        topology=config.profile.topology,
        status=status,
        answer=answer,
        root_build=root_build,
        raw_candidate=raw_candidate,
        validation_findings=_unique_findings(findings),
        audit=audit,
    )


class _RawRootOutcome:
    def __init__(
        self,
        *,
        status: LCIBuildStatus,
        answer: ForegroundLCIAnswer | None,
        raw_candidate: LCIOneShotPayload | None,
        findings: list[LCIValidationFinding],
        calls: list[LCITopologyCallAudit],
    ) -> None:
        self.status = status
        self.answer = answer
        self.raw_candidate = raw_candidate
        self.findings = findings
        self.calls = calls


async def _run_raw_root(
    *,
    request: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    policy: ForegroundLCIPolicy,
    config: LCITopologyExecutionConfig,
    gateway: Any,
    answer_id: str,
    run_id: str,
) -> _RawRootOutcome:
    system_prompt, user_prompt = _raw_prompts(request, evidence)
    if len(system_prompt) + len(user_prompt) > config.budget.max_prompt_characters_per_call:
        return _RawRootOutcome(
            status=LCIBuildStatus.FAILED,
            answer=None,
            raw_candidate=None,
            findings=[_finding("prompt_budget_exceeded", "raw root prompt exceeds its frozen cap")],
            calls=[],
        )
    generate = getattr(gateway, "generate_unstructured", None)
    if not callable(generate):
        return _RawRootOutcome(
            status=LCIBuildStatus.FAILED,
            answer=None,
            raw_candidate=None,
            findings=[_finding("raw_gateway_required", "raw_model requires generate_unstructured")],
            calls=[],
        )
    started = monotonic()
    try:
        response = await generate(
            stage=LCIBuildStage.RAW_ROOT,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_output_tokens=policy.inventory_max_output_tokens,
            policy=policy,
        )
    except Exception as exc:  # noqa: BLE001 - provider errors are audited, not raised
        call = _failed_topology_call(
            call_id=make_stable_id("tcall", run_id, "raw", "1"),
            role=LCITopologyCallRole.RAW_ROOT,
            stage=LCIBuildStage.RAW_ROOT,
            policy=policy,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            error_message=f"provider call failed: {exc}",
            latency_ms=max(0, round((monotonic() - started) * 1000)),
        )
        return _RawRootOutcome(
            status=LCIBuildStatus.FAILED,
            answer=None,
            raw_candidate=None,
            findings=[_finding("provider_call_failed", "raw root provider call failed")],
            calls=[call],
        )

    payload, error = _parse_json_object(response.raw_response)
    contract_findings = scan_raw_contract_violations(payload) if payload is not None else []
    identity_error = _response_error(response, policy)
    error = identity_error or error
    if contract_findings:
        error = "raw response contains content outside Foreground LCI construction"
    if error is not None:
        call = _topology_call(
            call_id=make_stable_id("tcall", run_id, "raw", "1"),
            role=LCITopologyCallRole.RAW_ROOT,
            stage=LCIBuildStage.RAW_ROOT,
            response=response,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            parse_status="failed",
            error_message=error,
        )
        return _RawRootOutcome(
            status=LCIBuildStatus.FAILED,
            answer=None,
            raw_candidate=None,
            findings=contract_findings or [_finding("raw_parse_failed", error)],
            calls=[call],
        )
    try:
        candidate = LCIOneShotPayload.model_validate(payload)
    except (ValidationError, ValueError, RecursionError) as exc:
        message = f"raw one-shot contract validation failed: {exc}"
        call = _topology_call(
            call_id=make_stable_id("tcall", run_id, "raw", "1"),
            role=LCITopologyCallRole.RAW_ROOT,
            stage=LCIBuildStage.RAW_ROOT,
            response=response,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            parse_status="failed",
            error_message=message,
        )
        return _RawRootOutcome(
            status=LCIBuildStatus.FAILED,
            answer=None,
            raw_candidate=None,
            findings=[_finding("raw_contract_invalid", message)],
            calls=[call],
        )

    call = _topology_call(
        call_id=make_stable_id("tcall", run_id, "raw", "1"),
        role=LCITopologyCallRole.RAW_ROOT,
        stage=LCIBuildStage.RAW_ROOT,
        response=response,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        parse_status="succeeded",
    )
    relations = _materialize_relations(candidate.relations)
    evidence_section = EvidenceAndUncertainty(
        evidence_references=[item.as_reference() for item in evidence.artifacts],
        assumptions_or_unknowns=candidate.assumptions_or_unknowns,
    )
    findings, answer = validate_foreground_lci_candidate(
        task=request,
        evidence=evidence,
        answer_id=answer_id,
        product_structure=candidate.product_structure,
        foreground_processes=candidate.foreground_processes,
        exchanges=candidate.exchanges,
        relations=relations,
        evidence_and_uncertainty=evidence_section,
        activity_descriptors=candidate.activity_descriptors,
    )
    if answer is None or _has_errors(findings):
        return _RawRootOutcome(
            status=LCIBuildStatus.INVALID,
            answer=None,
            raw_candidate=candidate,
            findings=findings,
            calls=[call],
        )
    try:
        answer = canonicalize_foreground_lci_answer(answer)
    except (LCICanonicalizationError, ValidationError, ValueError) as exc:
        return _RawRootOutcome(
            status=LCIBuildStatus.INVALID,
            answer=None,
            raw_candidate=candidate,
            findings=[_finding(getattr(exc, "code", "canonicalization_failed"), str(exc))],
            calls=[call],
        )
    return _RawRootOutcome(
        status=LCIBuildStatus.COMPLETED,
        answer=answer,
        raw_candidate=candidate,
        findings=findings,
        calls=[call],
    )


class _PatchCallOutcome:
    def __init__(
        self,
        *,
        context: LCIWorkerContext,
        patch: LCILocalPatch | None,
        call: LCITopologyCallAudit | None,
        audit: LCIPatchMergeAudit | None,
        failed: bool,
    ) -> None:
        self.context = context
        self.patch = patch
        self.call = call
        self.audit = audit
        self.failed = failed


async def _run_patch_calls(
    *,
    role: LCITopologyCallRole,
    contexts: Sequence[LCIWorkerContext],
    request: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    policy: ForegroundLCIPolicy,
    config: LCITopologyExecutionConfig,
    gateway: Any,
) -> list[_PatchCallOutcome]:
    semaphore = asyncio.Semaphore(config.budget.max_parallel_workers)

    async def bounded(context: LCIWorkerContext) -> _PatchCallOutcome:
        async with semaphore:
            return await _run_patch_call(
                role=role,
                context=context,
                request=request,
                evidence=evidence,
                policy=policy,
                config=config,
                gateway=gateway,
            )

    return list(await asyncio.gather(*(bounded(context) for context in contexts)))


async def _run_patch_call(
    *,
    role: LCITopologyCallRole,
    context: LCIWorkerContext,
    request: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    policy: ForegroundLCIPolicy,
    config: LCITopologyExecutionConfig,
    gateway: Any,
) -> _PatchCallOutcome:
    system_prompt = _QA_SYSTEM_PROMPT if role == LCITopologyCallRole.QA else _WORKER_SYSTEM_PROMPT
    user_prompt = _patch_user_prompt(context, request, evidence)
    max_output_tokens = (
        config.budget.qa_max_output_tokens
        if role == LCITopologyCallRole.QA
        else config.budget.worker_max_output_tokens
    )
    if len(system_prompt) + len(user_prompt) > config.budget.max_prompt_characters_per_call:
        audit = _patch_audit(
            context=context,
            role=role,
            disposition=LCIPatchDisposition.BUDGET_BLOCKED,
            finding_codes=["prompt_budget_exceeded"],
        )
        return _PatchCallOutcome(
            context=context, patch=None, call=None, audit=audit, failed=True
        )
    generate = getattr(gateway, "generate", None)
    if not callable(generate):
        audit = _patch_audit(
            context=context,
            role=role,
            disposition=LCIPatchDisposition.FAILED,
            finding_codes=["structured_gateway_required"],
        )
        return _PatchCallOutcome(
            context=context, patch=None, call=None, audit=audit, failed=True
        )
    stage = LCIBuildStage.QA if role == LCITopologyCallRole.QA else LCIBuildStage.WORKER
    started = monotonic()
    call_id = make_stable_id("tcall", context.worker_id, role.value, "1")
    try:
        response = await generate(
            stage=stage,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_output_tokens=max_output_tokens,
            policy=policy,
        )
    except Exception as exc:  # noqa: BLE001 - provider errors are retained in audit
        call = _failed_topology_call(
            call_id=call_id,
            role=role,
            stage=stage,
            policy=policy,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            error_message=f"provider call failed: {exc}",
            latency_ms=max(0, round((monotonic() - started) * 1000)),
            parent_id=context.parent_id,
            prompt_context_ids=[item.context_id for item in context.targeted_knowledge],
        )
        return _PatchCallOutcome(
            context=context,
            patch=None,
            call=call,
            audit=_patch_audit(
                context=context,
                role=role,
                disposition=LCIPatchDisposition.FAILED,
                finding_codes=["provider_call_failed"],
            ),
            failed=True,
        )
    payload, error = _parse_json_object(response.raw_response)
    contract_findings = scan_raw_contract_violations(payload) if payload is not None else []
    error = _response_error(response, policy) or error
    if contract_findings:
        error = "patch response contains content outside Foreground LCI construction"
    patch: LCILocalPatch | None = None
    if error is None:
        try:
            patch = LCILocalPatch.model_validate(payload)
        except (ValidationError, ValueError, RecursionError) as exc:
            error = f"local patch contract validation failed: {exc}"
    call = _topology_call(
        call_id=call_id,
        role=role,
        stage=stage,
        response=response,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        parse_status="failed" if error else "succeeded",
        error_message=error,
        parent_id=context.parent_id,
        prompt_context_ids=[item.context_id for item in context.targeted_knowledge],
    )
    if patch is None:
        codes = [item.code for item in contract_findings] or ["local_patch_parse_failed"]
        return _PatchCallOutcome(
            context=context,
            patch=None,
            call=call,
            audit=_patch_audit(
                context=context,
                role=role,
                disposition=LCIPatchDisposition.FAILED,
                finding_codes=codes,
            ),
            failed=True,
        )
    return _PatchCallOutcome(
        context=context, patch=patch, call=call, audit=None, failed=False
    )


def _raw_prompts(
    request: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
) -> tuple[str, str]:
    payload = {
        "task": request.model_dump(mode="json"),
        "visible_evidence": evidence.model_dump(mode="json"),
        "response_instruction": (
            "Answer directly in one JSON object with the top-level keys "
            "product_structure, foreground_processes, exchanges, relations, "
            "assumptions_or_unknowns, and activity_descriptors."
        ),
    }
    return _RAW_SYSTEM_PROMPT, _json(payload)


def _patch_user_prompt(
    context: LCIWorkerContext,
    request: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
) -> str:
    payload = {
        "task_identity": {"case_id": request.case_id, "task_id": request.task_id},
        "evidence_bundle_hash": evidence.canonical_hash(),
        "local_context": context.model_dump(mode="json"),
        "required_output_shape": LCILocalPatch.model_json_schema(),
    }
    return _json(payload)


class _MultimodalGatewayAdapter:
    def __init__(
        self,
        *,
        gateway: LCIMultimodalModelGateway,
        images: list[LCIImageReference],
    ) -> None:
        self._gateway = gateway
        self._images = images

    async def generate(self, **kwargs) -> LCIModelResponse:
        return await self._gateway.generate_multimodal(
            **kwargs,
            images=self._images,
            structured_output=True,
        )

    async def generate_unstructured(self, **kwargs) -> LCIModelResponse:
        return await self._gateway.generate_multimodal(
            **kwargs,
            images=self._images,
            structured_output=False,
        )


def _root_call_audits(
    calls: Sequence[LCIModelCallAudit],
    prompt_context_ids: list[str],
) -> list[LCITopologyCallAudit]:
    result: list[LCITopologyCallAudit] = []
    for call in calls:
        role = {
            LCIBuildStage.PRODUCT_STRUCTURE: LCITopologyCallRole.STRUCTURE_ROOT,
            LCIBuildStage.STRUCTURE_RELATION_QA: (
                LCITopologyCallRole.STRUCTURE_RELATION_QA
            ),
            LCIBuildStage.STRUCTURE_QUANTITY_QA: (
                LCITopologyCallRole.STRUCTURE_QUANTITY_QA
            ),
            LCIBuildStage.STRUCTURE_STOP_QA: LCITopologyCallRole.STRUCTURE_STOP_QA,
            LCIBuildStage.INVENTORY_FLOW_SHARD: LCITopologyCallRole.INVENTORY_FLOW_SHARD,
            LCIBuildStage.INVENTORY_FLOW_SHARD_QA: (
                LCITopologyCallRole.INVENTORY_FLOW_SHARD_QA
            ),
            LCIBuildStage.INVENTORY_INTERFACE_QA: (
                LCITopologyCallRole.INVENTORY_INTERFACE_QA
            ),
            LCIBuildStage.FINAL_GRAPH_QA: LCITopologyCallRole.FINAL_GRAPH_QA,
        }.get(call.stage, LCITopologyCallRole.INVENTORY_ROOT)
        result.append(
            LCITopologyCallAudit(
                call_id=call.call_id,
                role=role,
                stage=call.stage,
                attempt=call.attempt,
                structured_output=True,
                prompt_context_ids=prompt_context_ids,
                provider=call.provider,
                requested_model=call.requested_model,
                response_model=call.response_model,
                response_model_verified=call.response_model_verified,
                finish_reason=call.finish_reason,
                input_tokens=call.input_tokens,
                output_tokens=call.output_tokens,
                total_tokens=call.total_tokens,
                latency_ms=call.latency_ms,
                cost_usd=call.cost_usd,
                system_prompt_hash=call.system_prompt_hash,
                user_prompt_hash=call.user_prompt_hash,
                raw_response=call.raw_response,
                raw_response_hash=call.raw_response_hash,
                parse_status=call.parse_status,
                error_message=call.error_message,
            )
        )
    return result


def _topology_call(
    *,
    call_id: str,
    role: LCITopologyCallRole,
    stage: LCIBuildStage,
    response: LCIModelResponse,
    system_prompt: str,
    user_prompt: str,
    parse_status: Literal["succeeded", "failed"],
    error_message: str | None = None,
    parent_id: str | None = None,
    prompt_context_ids: Sequence[str] = (),
) -> LCITopologyCallAudit:
    return LCITopologyCallAudit(
        call_id=call_id,
        role=role,
        stage=stage,
        parent_id=parent_id,
        structured_output=role != LCITopologyCallRole.RAW_ROOT,
        prompt_context_ids=sorted(set(prompt_context_ids)),
        provider=response.provider,
        requested_model=response.requested_model,
        response_model=response.response_model,
        response_model_verified=response.response_model_verified,
        finish_reason=response.finish_reason,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        total_tokens=response.input_tokens + response.output_tokens,
        latency_ms=response.latency_ms,
        cost_usd=response.cost_usd,
        system_prompt_hash=_hash_text(system_prompt),
        user_prompt_hash=_hash_text(user_prompt),
        raw_response=response.raw_response,
        raw_response_hash=_hash_text(response.raw_response),
        parse_status=parse_status,
        error_message=_bounded(error_message) if error_message else None,
    )


def _failed_topology_call(
    *,
    call_id: str,
    role: LCITopologyCallRole,
    stage: LCIBuildStage,
    policy: ForegroundLCIPolicy,
    system_prompt: str,
    user_prompt: str,
    error_message: str,
    latency_ms: int,
    parent_id: str | None = None,
    prompt_context_ids: Sequence[str] = (),
) -> LCITopologyCallAudit:
    response = LCIModelResponse(
        raw_response="",
        provider=policy.provider,
        requested_model=policy.requested_model,
        response_model=policy.requested_model,
        response_model_verified=False,
        finish_reason="provider_error",
        latency_ms=latency_ms,
    )
    return _topology_call(
        call_id=call_id,
        role=role,
        stage=stage,
        response=response,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        parse_status="failed",
        error_message=error_message,
        parent_id=parent_id,
        prompt_context_ids=prompt_context_ids,
    )


def _patch_audit(
    *,
    context: LCIWorkerContext,
    role: LCITopologyCallRole,
    disposition: LCIPatchDisposition,
    finding_codes: Sequence[str],
) -> LCIPatchMergeAudit:
    return LCIPatchMergeAudit(
        worker_id=context.worker_id,
        parent_id=context.parent_id,
        role="qa" if role == LCITopologyCallRole.QA else "worker",
        disposition=disposition,
        finding_codes=sorted(set(finding_codes)),
    )


def _run_audit(
    *,
    run_id: str,
    config: LCITopologyExecutionConfig,
    evidence: FrozenLCIEvidenceBundle,
    prompt_context: LCIPromptContext | None,
    started_at: datetime,
    started_clock: float,
    calls: list[LCITopologyCallAudit],
    dispatches: list[LCIDispatchAudit],
    merges: list[LCIPatchMergeAudit],
    budget_stops: list[str],
    final_hash: str | None,
) -> LCITopologyRunAudit:
    finished_at = datetime.now(UTC)
    resources = LCITopologyResourceAudit(
        input_tokens=sum(item.input_tokens for item in calls),
        output_tokens=sum(item.output_tokens for item in calls),
        total_tokens=sum(item.total_tokens for item in calls),
        model_call_count=len(calls),
        worker_call_count=sum(item.role == LCITopologyCallRole.WORKER for item in calls),
        qa_call_count=sum(
            item.role
            in {
                LCITopologyCallRole.QA,
                LCITopologyCallRole.STRUCTURE_RELATION_QA,
                LCITopologyCallRole.STRUCTURE_QUANTITY_QA,
                LCITopologyCallRole.STRUCTURE_STOP_QA,
                LCITopologyCallRole.INVENTORY_FLOW_SHARD_QA,
                LCITopologyCallRole.INVENTORY_INTERFACE_QA,
                LCITopologyCallRole.FINAL_GRAPH_QA,
            }
            for item in calls
        ),
        model_latency_ms=sum(item.latency_ms for item in calls),
        wall_latency_ms=max(0, round((monotonic() - started_clock) * 1000)),
        cost_usd=round(sum(item.cost_usd for item in calls), 8),
    )
    blocks = list(prompt_context.blocks if prompt_context is not None else [])
    return LCITopologyRunAudit(
        run_id=run_id,
        condition_id=config.condition_id,
        topology=config.profile.topology,
        budget_regime=config.budget.regime,
        modality=config.modality,
        prompt_version=config.prompt_version,
        prompt_template_hash=config.prompt_template_hash,
        pricing_snapshot_id=config.pricing_snapshot_id,
        pricing_snapshot_hash=config.pricing_snapshot_hash,
        evidence_bundle_hash=evidence.canonical_hash(),
        prompt_context_hash=(prompt_context.canonical_hash() if prompt_context else None),
        context_snapshot_hashes=sorted({item.snapshot_hash for item in blocks}),
        skill_context_ids=sorted(
            {item.context_id for item in blocks if item.kind.value == "skill"}
        ),
        retrieval_query_hashes=sorted(
            {item.retrieval_query_hash for item in blocks if item.retrieval_query_hash}
        ),
        retrieval_hit_ids=sorted(
            {item.context_id for item in blocks if item.kind.value.endswith("_rag")}
        ),
        shared_root_hash=config.shared_root_hash,
        started_at=started_at,
        finished_at=finished_at,
        calls=calls,
        dispatches=dispatches,
        patch_merges=merges,
        budget_stop_reasons=sorted(set(budget_stops)),
        resources=resources,
        final_output_hash=final_hash,
    )


def _setup_error(
    request: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    config: LCITopologyExecutionConfig,
    *,
    shared_root: ForegroundLCIAnswer | None,
    expected_answer_id: str,
) -> str | None:
    if request.case_id != evidence.case_id:
        return "task and evidence bundle use different case IDs"
    if request.evidence_manifest_id != evidence.bundle_id:
        return "task evidence_manifest_id differs from the supplied bundle"
    if config.prompt_version != TOPOLOGY_PROMPT_VERSION:
        return "topology prompt version differs from the runtime version"
    if config.prompt_template_hash != topology_prompt_template_hash():
        return "topology prompt template hash differs from the runtime template"
    if config.shared_root_hash is None and shared_root is not None:
        return "shared_root was supplied without a frozen shared_root_hash"
    if config.shared_root_hash is not None:
        if config.budget.regime != LCIBudgetRegime.MATCHED_DIAGNOSTIC:
            return "shared roots are limited to matched-budget diagnostics"
        if config.profile.root_strategy == LCIRootStrategy.RAW_ONE_SHOT:
            return "raw_model cannot consume a structured shared root"
        if shared_root is None:
            return "matched diagnostic requires the frozen shared_root object"
        if model_sha256(shared_root) != config.shared_root_hash:
            return "shared_root content differs from its frozen hash"
        if shared_root.case_id != request.case_id:
            return "shared_root belongs to another case"
        if shared_root.answer_id != expected_answer_id:
            return "shared_root answer identity differs from the frozen task and evidence"
    return None


def _budget_stop_reasons(
    config: LCITopologyExecutionConfig,
    calls: Sequence[LCITopologyCallAudit],
    started_clock: float,
) -> list[str]:
    reasons: list[str] = []
    if sum(item.total_tokens for item in calls) > config.budget.max_total_tokens:
        reasons.append("token_budget_exceeded")
    if sum(item.cost_usd for item in calls) > config.budget.max_cost_usd:
        reasons.append("cost_budget_exceeded")
    if round((monotonic() - started_clock) * 1000) > config.budget.max_elapsed_ms:
        reasons.append("elapsed_time_budget_exceeded")
    return reasons


def _response_error(
    response: LCIModelResponse,
    policy: ForegroundLCIPolicy,
) -> str | None:
    if response.provider != policy.provider:
        return "provider identity differs from the frozen policy"
    if response.requested_model != policy.requested_model:
        return "requested model differs from the frozen policy"
    if response.response_model_verified is not True:
        return "provider response model could not be verified"
    if response.finish_reason.casefold() not in _NORMAL_FINISH_REASONS:
        return f"provider returned non-normal finish_reason={response.finish_reason!r}"
    return None


def _materialize_relations(drafts: Iterable[LCIRelationDraft]) -> list[LCIRelation]:
    relations: list[LCIRelation] = []
    for draft in drafts:
        subject_id, object_id = draft.subject_id, draft.object_id
        if draft.relation_type == RelationType.EQUIVALENT_TO:
            subject_id, object_id = sorted((subject_id, object_id))
        relations.append(
            LCIRelation(
                relation_id=make_relation_id(draft.relation_type.value, subject_id, object_id),
                relation_type=draft.relation_type,
                subject_id=subject_id,
                object_id=object_id,
                evidence_ids=draft.evidence_ids,
                uncertainty_ids=draft.uncertainty_ids,
                rationale=draft.rationale,
            )
        )
    return relations


def _parse_json_object(raw_response: str) -> tuple[dict[str, Any] | None, str | None]:
    candidate = raw_response.strip()
    fence = _JSON_FENCE.fullmatch(candidate)
    if fence:
        candidate = fence.group(1).strip()
    if not candidate:
        return None, "empty provider response"
    try:
        payload = json.loads(candidate, object_pairs_hook=_strict_json_object)
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
    except (ValueError, RecursionError) as exc:
        return None, f"invalid JSON value: {exc}"
    if not isinstance(payload, dict):
        return None, "provider response must be one JSON object"
    return payload, None


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _context_ids(context: LCIPromptContext | None) -> list[str]:
    return sorted(item.context_id for item in context.blocks) if context else []


def _finding(code: str, message: str, *target_ids: str) -> LCIValidationFinding:
    return LCIValidationFinding(
        code=code,
        severity=LCIValidationSeverity.ERROR,
        target_ids=sorted(set(target_ids)),
        message=_bounded(message),
    )


def _has_errors(findings: Iterable[LCIValidationFinding]) -> bool:
    return any(item.severity == LCIValidationSeverity.ERROR for item in findings)


def _unique_findings(
    findings: Iterable[LCIValidationFinding],
) -> list[LCIValidationFinding]:
    unique = {
        (item.code, item.severity.value, tuple(item.target_ids), item.message): item
        for item in findings
    }
    return sorted(
        unique.values(),
        key=lambda item: (item.severity.value, item.code, item.target_ids, item.message),
    )


def _bounded(message: str) -> str:
    if len(message) <= _MAX_AUDIT_MESSAGE_CHARACTERS:
        return message
    digest = hashlib.sha256(message.encode("utf-8")).hexdigest()
    suffix = f" ... [truncated; sha256:{digest}]"
    return message[: _MAX_AUDIT_MESSAGE_CHARACTERS - len(suffix)] + suffix


def _hash_text(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


__all__ = [
    "TOPOLOGY_PROMPT_VERSION",
    "default_lci_topology_budget",
    "default_lci_topology_profiles",
    "execute_foreground_lci_topology",
    "topology_prompt_template_hash",
]
