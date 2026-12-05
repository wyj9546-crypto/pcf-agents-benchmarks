"""Stable two-stage Foreground LCI construction service."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from time import monotonic
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from agents.observability import get_run_id
from agents.foreground_lci.canonicalization import (
    CanonicalLCIGraph,
    LCICanonicalizationError,
    canonical_scientific_hash,
    canonicalize_lci_graph,
    canonicalize_validation_findings,
)
from agents.foreground_lci.contracts import (
    FinalGraphLocalQA,
    ForegroundLCIBuildResult,
    ForegroundLCIPolicy,
    FrozenLCIEvidenceBundle,
    InventoryFlowShardPayload,
    InventoryFlowShardUncertaintyQA,
    InventoryFlowStagePayload,
    InventoryInterfaceLocalQA,
    InventoryProcessStagePayload,
    InventoryStagePayload,
    LCIBuildAudit,
    LCIBuildStage,
    LCIBuildStatus,
    LCIModelCallAudit,
    LCIModelGateway,
    LCIModelResponse,
    LCIPromptContext,
    LCIRelationDraft,
    ProductStructureRelationQA,
    ProductStructureQuantityQA,
    ProductStructureStopQA,
    LCIValidationFinding,
    LCIValidationSeverity,
    ProductStructureStagePayload,
)
from agents.foreground_lci.prompts import (
    build_final_graph_qa_prompts,
    build_inventory_interface_qa_prompts,
    build_inventory_flow_prompts,
    build_inventory_flow_shard_prompts,
    build_inventory_flow_shard_qa_prompts,
    build_inventory_process_prompts,
    build_inventory_prompts,
    build_product_structure_prompts,
    build_structure_relation_qa_prompts,
    build_structure_quantity_qa_prompts,
    build_structure_stop_qa_prompts,
    declared_process_slot_limit,
)
from agents.foreground_lci.uncertainty_binding import bind_uncertainty_backlinks
from agents.foreground_lci.validation import (
    scan_raw_contract_violations,
    validate_foreground_lci_candidate,
)
from datamodel.schemas.inventory import (
    AssumptionOrUnknown,
    BoundaryRole,
    EvidenceAndUncertainty,
    FlowCategory,
    ForegroundLCITask,
    LCIRelation,
    ProductStructureKind,
    ProductStructureNode,
    QuantityState,
    QuantityStatus,
    RelationType,
    UncertaintyRecordType,
    UncertaintyScope,
    make_relation_id,
    make_stable_id,
)
from datamodel.schemas.inventory.common import MAX_LCI_EVIDENCE_RECORDS


_PayloadT = TypeVar("_PayloadT", bound=BaseModel)
_JSON_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_MAX_AUDIT_MESSAGE_CHARACTERS = 16_384
_NORMAL_FINISH_REASONS = {"completed", "end_turn", "stop", "stop_sequence", "success"}
_FINAL_GRAPH_QA_CODES = {
    "ambiguous_retained_exchange",
    "boundary_conflict",
    "boundary_exchange_endpoint_missing",
    "disconnected_inventory_exchange_subgraph",
    "disclosed_conflict_unrepresented",
    "disclosed_missing_information_unrepresented",
    "duplicate_quantity_authority",
    "incompatible_exchange_unit",
    "multiple_exchange_consumers",
    "multiple_exchange_producers",
    "numeric_quantity_conflicts_with_unknown",
    "orphan_exchange",
    "unbound_unknown_quantity",
}
_INVENTORY_INTERFACE_QA_CODES = {
    "disconnected_foreground_process_subgraph",
    "disconnected_inventory_exchange_subgraph",
    "illegal_relation",
    "missing_product_inventory_bridge",
    "multiple_exchange_consumers",
    "multiple_exchange_producers",
}
_INVENTORY_INTERFACE_TRIGGER_CODES = {
    "disconnected_foreground_process_subgraph",
    "disconnected_inventory_exchange_subgraph",
    "illegal_relation",
    "missing_product_inventory_bridge",
}
_SAFE_UNIT_ALIAS_REWRITES = {
    "can": "item",
    "cans": "item",
    "piece": "item",
    "pieces": "item",
    "unit": "item",
    "units": "item",
    "kilogram": "kg",
    "kilograms": "kg",
    "gram": "g",
    "grams": "g",
    "liters": "l",
    "litres": "l",
}
_QUANTITY_SCOPE_TEXT = re.compile(
    r"(?:^|[._\s])(?:quantity|amount|mass|weight|volume)(?:$|[._\s])|"
    r"(?:数量|质量|重量)",
    re.IGNORECASE,
)


@dataclass
class _AuditState:
    started_at: datetime
    started_clock: float
    run_id: str
    calls: list[LCIModelCallAudit] = field(default_factory=list)
    error_stage: LCIBuildStage | None = None
    response_model: str | None = None


async def build_foreground_lci(
    request: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    policy: ForegroundLCIPolicy,
    *,
    gateway: LCIModelGateway | None = None,
    prompt_context: LCIPromptContext | None = None,
) -> ForegroundLCIBuildResult:
    """Build an evidence-bounded A-F foreground inventory without Mapping.

    The scientific answer is generated in two ordered calls. All provider text
    and resource metadata are retained per attempt, including failed parses.
    The function returns a stable result envelope for completed, partial,
    invalid, and failed runs rather than discarding failed provider output.
    """

    # Caller-owned Pydantic models remain mutable. Take a validated deep
    # snapshot before the first await so both stages and the final audit use
    # exactly the same task, evidence, and policy bytes.
    request = ForegroundLCITask.model_validate(
        request.model_dump(mode="python", round_trip=True)
    )
    evidence = FrozenLCIEvidenceBundle.model_validate(
        evidence.model_dump(mode="python", round_trip=True)
    )
    policy = ForegroundLCIPolicy.model_validate(
        policy.model_dump(mode="python", round_trip=True)
    )
    if prompt_context is not None:
        prompt_context = LCIPromptContext.model_validate(
            prompt_context.model_dump(mode="python", round_trip=True)
        )

    started_at = datetime.now(UTC)
    started_clock = monotonic()
    answer_id = make_stable_id(
        "ans",
        request.case_id,
        request.task_id,
        evidence.canonical_hash(),
        "foreground-lci-v3",
    )
    context_run_id = get_run_id()
    if context_run_id and re.fullmatch(
        r"[A-Za-z][A-Za-z0-9_.:-]{2,127}", context_run_id
    ):
        run_id = context_run_id
    else:
        run_id = make_stable_id(
            "run",
            context_run_id or request.task_id,
            policy.requested_model,
            started_at.isoformat(),
        )
    audit_state = _AuditState(started_at, started_clock, run_id)
    evidence_section = EvidenceAndUncertainty(
        evidence_references=[item.as_reference() for item in evidence.artifacts]
    )

    request_findings = _request_findings(request, evidence)
    if request_findings:
        audit_state.error_stage = LCIBuildStage.REQUEST_VALIDATION
        return _final_result(
            request=request,
            evidence=evidence,
            policy=policy,
            answer_id=answer_id,
            audit_state=audit_state,
            status=LCIBuildStatus.FAILED,
            evidence_and_uncertainty=evidence_section,
            findings=request_findings,
        )

    if gateway is None:
        try:
            from agents.foreground_lci.runtime import get_runtime_lci_gateway

            gateway = get_runtime_lci_gateway(policy)
        except Exception as exc:  # noqa: BLE001 - returned as an audited service failure
            audit_state.error_stage = LCIBuildStage.REQUEST_VALIDATION
            return _final_result(
                request=request,
                evidence=evidence,
                policy=policy,
                answer_id=answer_id,
                audit_state=audit_state,
                status=LCIBuildStatus.FAILED,
                evidence_and_uncertainty=evidence_section,
                findings=[
                    _finding(
                        "model_configuration_error",
                        f"model gateway could not be initialized: {exc}",
                    )
                ],
            )

    structure_system, structure_user = build_product_structure_prompts(
        request,
        evidence,
        prompt_context=prompt_context,
    )
    if not _prompts_fit(structure_system, structure_user, policy):
        audit_state.error_stage = LCIBuildStage.REQUEST_VALIDATION
        return _final_result(
            request=request,
            evidence=evidence,
            policy=policy,
            answer_id=answer_id,
            audit_state=audit_state,
            status=LCIBuildStatus.FAILED,
            evidence_and_uncertainty=evidence_section,
            findings=[
                _finding(
                    "prompt_budget_exceeded",
                    "product-structure prompt exceeds max_prompt_characters; "
                    "evidence was not truncated",
                )
            ],
        )

    structure, stage_findings = await _run_stage(
        stage=LCIBuildStage.PRODUCT_STRUCTURE,
        response_model=ProductStructureStagePayload,
        system_prompt=structure_system,
        user_prompt=structure_user,
        max_output_tokens=policy.structure_max_output_tokens,
        policy=policy,
        gateway=gateway,
        audit_state=audit_state,
    )
    if structure is None:
        audit_state.error_stage = LCIBuildStage.PRODUCT_STRUCTURE
        return _final_result(
            request=request,
            evidence=evidence,
            policy=policy,
            answer_id=answer_id,
            audit_state=audit_state,
            status=LCIBuildStatus.FAILED,
            evidence_and_uncertainty=evidence_section,
            findings=stage_findings,
        )

    structure_relations = _materialize_relations(structure.relations)
    structure_records, merge_findings = _merge_uncertainty_records(
        structure.assumptions_or_unknowns
    )
    (
        bound_structure,
        _,
        _,
        structure_relations,
        _,
    ) = bind_uncertainty_backlinks(
        records=structure_records,
        product_structure=structure.product_structure,
        relations=structure_relations,
    )
    structure = structure.model_copy(update={"product_structure": bound_structure})
    evidence_section = EvidenceAndUncertainty(
        evidence_references=evidence_section.evidence_references,
        assumptions_or_unknowns=structure_records,
    )
    structure_budget_findings = _budget_interruption_findings(structure_records)
    provider_structure_findings, _ = validate_foreground_lci_candidate(
        task=request,
        evidence=evidence,
        answer_id=answer_id,
        product_structure=structure.product_structure,
        foreground_processes=[],
        exchanges=[],
        relations=structure_relations,
        evidence_and_uncertainty=evidence_section,
        activity_descriptors=[],
        initial_findings=[*merge_findings, *structure_budget_findings],
    )
    qa_targets = _invalid_structure_relation_type_targets(structure)
    structure_error_codes = {
        item.code
        for item in provider_structure_findings
        if item.severity == LCIValidationSeverity.ERROR
    }
    # Relation QA is independent of quantity consistency.  A structure response
    # may contain both an illegal component/material edge and a point quantity
    # conflicting with an E record; the relation-only patch must still be
    # requested before quantity QA, rather than being suppressed by the second
    # finding.  Keep the allowlist narrow so unrelated graph errors remain
    # fail-closed and cannot be "repaired" by this worker.
    if (
        qa_targets
        and _has_errors(provider_structure_findings)
        and "illegal_relation" in structure_error_codes
        and structure_error_codes
        <= {"illegal_relation", "numeric_quantity_conflicts_with_unknown"}
    ):
        qa_system, qa_user = build_structure_relation_qa_prompts(
            request,
            structure,
            qa_targets,
        )
        qa_policy = policy.model_copy(
            update={
                "max_attempts_per_stage": 1,
                "retry_parse_failures": False,
                "retry_provider_failures": False,
            }
        )
        if _prompts_fit(qa_system, qa_user, qa_policy):
            relation_qa, qa_findings = await _run_stage(
                stage=LCIBuildStage.STRUCTURE_RELATION_QA,
                response_model=ProductStructureRelationQA,
                system_prompt=qa_system,
                user_prompt=qa_user,
                max_output_tokens=min(2_048, policy.structure_max_output_tokens),
                policy=qa_policy,
                gateway=gateway,
                audit_state=audit_state,
            )
            if relation_qa is not None:
                repaired_relations, repair_findings = _apply_structure_relation_qa(
                    structure.relations,
                    relation_qa,
                    qa_targets,
                )
                if not repair_findings:
                    structure = structure.model_copy(
                        update={"relations": repaired_relations}
                    )
                    structure_relations = _materialize_relations(structure.relations)
                    (
                        rebound_structure,
                        _,
                        _,
                        structure_relations,
                        _,
                    ) = bind_uncertainty_backlinks(
                        records=structure_records,
                        product_structure=structure.product_structure,
                        relations=structure_relations,
                    )
                    structure = structure.model_copy(
                        update={"product_structure": rebound_structure}
                    )
                    provider_structure_findings, _ = validate_foreground_lci_candidate(
                        task=request,
                        evidence=evidence,
                        answer_id=answer_id,
                        product_structure=structure.product_structure,
                        foreground_processes=[],
                        exchanges=[],
                        relations=structure_relations,
                        evidence_and_uncertainty=evidence_section,
                        activity_descriptors=[],
                        initial_findings=[
                            *merge_findings,
                            *structure_budget_findings,
                        ],
                    )
                else:
                    provider_structure_findings = [
                        *provider_structure_findings,
                        *repair_findings,
                    ]
            else:
                provider_structure_findings = [
                    *provider_structure_findings,
                    *qa_findings,
                ]
        else:
            provider_structure_findings = [
                *provider_structure_findings,
                _finding(
                    "relation_type_qa_prompt_budget_exceeded",
                    "bounded relation QA prompt exceeds max_prompt_characters",
                ),
            ]
    quantity_targets = _structure_quantity_conflict_targets(
        structure,
        provider_structure_findings,
    )
    unbound_quantity_targets = _structure_unbound_quantity_targets(
        structure,
        provider_structure_findings,
    )
    quantity_error_codes = {
        item.code
        for item in provider_structure_findings
        if item.severity == LCIValidationSeverity.ERROR
    }
    if (
        (quantity_targets or unbound_quantity_targets)
        and quantity_error_codes
        & {"numeric_quantity_conflicts_with_unknown", "unbound_unknown_quantity"}
        and quantity_error_codes
        <= {
            "numeric_quantity_conflicts_with_unknown",
            "unbound_unknown_quantity",
            "missing_structure_stop",
        }
    ):
        qa_system, qa_user = build_structure_quantity_qa_prompts(
            request,
            structure,
            [*quantity_targets, *unbound_quantity_targets],
        )
        qa_policy = policy.model_copy(
            update={
                "max_attempts_per_stage": 1,
                "retry_parse_failures": False,
                "retry_provider_failures": False,
            }
        )
        if _prompts_fit(qa_system, qa_user, qa_policy):
            quantity_qa, qa_findings = await _run_stage(
                stage=LCIBuildStage.STRUCTURE_QUANTITY_QA,
                response_model=ProductStructureQuantityQA,
                system_prompt=qa_system,
                user_prompt=qa_user,
                max_output_tokens=min(2_048, policy.structure_max_output_tokens),
                policy=qa_policy,
                gateway=gateway,
                audit_state=audit_state,
            )
            if quantity_qa is not None:
                structure, repair_findings = _apply_structure_quantity_qa(
                    structure,
                    quantity_qa,
                    quantity_targets,
                    unbound_quantity_targets,
                )
                if not repair_findings:
                    structure_records, merge_findings = _merge_uncertainty_records(
                        structure.assumptions_or_unknowns
                    )
                    structure_relations = _materialize_relations(structure.relations)
                    (
                        rebound_structure,
                        _,
                        _,
                        structure_relations,
                        _,
                    ) = bind_uncertainty_backlinks(
                        records=structure_records,
                        product_structure=structure.product_structure,
                        relations=structure_relations,
                    )
                    structure = structure.model_copy(
                        update={"product_structure": rebound_structure}
                    )
                    evidence_section = EvidenceAndUncertainty(
                        evidence_references=evidence_section.evidence_references,
                        assumptions_or_unknowns=structure_records,
                    )
                    structure_budget_findings = _budget_interruption_findings(
                        structure_records
                    )
                    provider_structure_findings, _ = validate_foreground_lci_candidate(
                        task=request,
                        evidence=evidence,
                        answer_id=answer_id,
                        product_structure=structure.product_structure,
                        foreground_processes=[],
                        exchanges=[],
                        relations=structure_relations,
                        evidence_and_uncertainty=evidence_section,
                        activity_descriptors=[],
                        initial_findings=[
                            *merge_findings,
                            *structure_budget_findings,
                        ],
                    )
                else:
                    provider_structure_findings = [
                        *provider_structure_findings,
                        *repair_findings,
                    ]
            else:
                provider_structure_findings = [
                    *provider_structure_findings,
                    *qa_findings,
                ]
        else:
            provider_structure_findings = [
                *provider_structure_findings,
                _finding(
                    "structure_quantity_qa_prompt_budget_exceeded",
                    "bounded quantity QA prompt exceeds max_prompt_characters",
                ),
            ]
    stop_targets = _structure_stop_targets(structure, provider_structure_findings)
    stop_error_codes = {
        item.code
        for item in provider_structure_findings
        if item.severity == LCIValidationSeverity.ERROR
    }
    if stop_targets and stop_error_codes == {"missing_structure_stop"}:
        qa_system, qa_user = build_structure_stop_qa_prompts(
            request,
            stop_targets,
        )
        qa_policy = policy.model_copy(
            update={
                "max_attempts_per_stage": 1,
                "retry_parse_failures": False,
                "retry_provider_failures": False,
            }
        )
        if _prompts_fit(qa_system, qa_user, qa_policy):
            stop_qa, qa_findings = await _run_stage(
                stage=LCIBuildStage.STRUCTURE_STOP_QA,
                response_model=ProductStructureStopQA,
                system_prompt=qa_system,
                user_prompt=qa_user,
                max_output_tokens=min(2_048, policy.structure_max_output_tokens),
                policy=qa_policy,
                gateway=gateway,
                audit_state=audit_state,
            )
            if stop_qa is not None:
                structure, repair_findings = _apply_structure_stop_qa(
                    structure,
                    stop_qa,
                    stop_targets,
                )
                if not repair_findings:
                    structure_records, merge_findings = _merge_uncertainty_records(
                        structure.assumptions_or_unknowns
                    )
                    structure_relations = _materialize_relations(structure.relations)
                    (
                        rebound_structure,
                        _,
                        _,
                        structure_relations,
                        _,
                    ) = bind_uncertainty_backlinks(
                        records=structure_records,
                        product_structure=structure.product_structure,
                        relations=structure_relations,
                    )
                    structure = structure.model_copy(
                        update={"product_structure": rebound_structure}
                    )
                    evidence_section = EvidenceAndUncertainty(
                        evidence_references=evidence_section.evidence_references,
                        assumptions_or_unknowns=structure_records,
                    )
                    structure_budget_findings = _budget_interruption_findings(
                        structure_records
                    )
                    provider_structure_findings, _ = validate_foreground_lci_candidate(
                        task=request,
                        evidence=evidence,
                        answer_id=answer_id,
                        product_structure=structure.product_structure,
                        foreground_processes=[],
                        exchanges=[],
                        relations=structure_relations,
                        evidence_and_uncertainty=evidence_section,
                        activity_descriptors=[],
                        initial_findings=[
                            *merge_findings,
                            *structure_budget_findings,
                        ],
                    )
                else:
                    provider_structure_findings = [
                        *provider_structure_findings,
                        *repair_findings,
                    ]
            else:
                provider_structure_findings = [
                    *provider_structure_findings,
                    *qa_findings,
                ]
        else:
            provider_structure_findings = [
                *provider_structure_findings,
                _finding(
                    "structure_stop_qa_prompt_budget_exceeded",
                    "bounded structure-stop QA prompt exceeds max_prompt_characters",
                ),
            ]
    if _has_errors(provider_structure_findings):
        audit_state.error_stage = LCIBuildStage.GRAPH_VALIDATION
        return _final_result(
            request=request,
            evidence=evidence,
            policy=policy,
            answer_id=answer_id,
            audit_state=audit_state,
            status=LCIBuildStatus.INVALID,
            product_structure=structure.product_structure,
            relations=structure_relations,
            evidence_and_uncertainty=evidence_section,
            findings=provider_structure_findings,
        )
    structure_graph, canonical_findings = _canonicalize_candidate(
        scope_id=answer_id,
        product_structure=structure.product_structure,
        foreground_processes=[],
        exchanges=[],
        relations=structure_relations,
        evidence_and_uncertainty=evidence_section,
        activity_descriptors=[],
    )
    if structure_graph is None:
        audit_state.error_stage = LCIBuildStage.GRAPH_VALIDATION
        return _final_result(
            request=request,
            evidence=evidence,
            policy=policy,
            answer_id=answer_id,
            audit_state=audit_state,
            status=LCIBuildStatus.INVALID,
            product_structure=structure.product_structure,
            relations=structure_relations,
            evidence_and_uncertainty=evidence_section,
            findings=[*merge_findings, *canonical_findings],
        )
    merge_findings = canonicalize_validation_findings(
        merge_findings, structure_graph.identifier_map
    )
    structure_relations = structure_graph.relations
    evidence_section = structure_graph.evidence_and_uncertainty
    structure_records = evidence_section.assumptions_or_unknowns
    structure = ProductStructureStagePayload(
        product_structure=structure_graph.product_structure,
        relations=[_relation_to_draft(item) for item in structure_graph.relations],
        assumptions_or_unknowns=(
            structure_graph.evidence_and_uncertainty.assumptions_or_unknowns
        ),
    )
    structure_budget_findings = _budget_interruption_findings(structure_records)
    structure_findings, _ = validate_foreground_lci_candidate(
        task=request,
        evidence=evidence,
        answer_id=answer_id,
        product_structure=structure.product_structure,
        foreground_processes=[],
        exchanges=[],
        relations=structure_relations,
        evidence_and_uncertainty=evidence_section,
        activity_descriptors=[],
        initial_findings=[*merge_findings, *structure_budget_findings],
    )
    if _has_errors(structure_findings):
        audit_state.error_stage = LCIBuildStage.GRAPH_VALIDATION
        return _final_result(
            request=request,
            evidence=evidence,
            policy=policy,
            answer_id=answer_id,
            audit_state=audit_state,
            status=LCIBuildStatus.INVALID,
            product_structure=structure.product_structure,
            relations=structure_relations,
            evidence_and_uncertainty=evidence_section,
            findings=structure_findings,
        )
    if structure_budget_findings:
        audit_state.error_stage = LCIBuildStage.PRODUCT_STRUCTURE
        return _final_result(
            request=request,
            evidence=evidence,
            policy=policy,
            answer_id=answer_id,
            audit_state=audit_state,
            status=LCIBuildStatus.INCOMPLETE,
            product_structure=structure.product_structure,
            relations=structure_relations,
            evidence_and_uncertainty=evidence_section,
            findings=structure_findings,
        )

    inventory, inventory_findings = await _run_inventory(
        request=request,
        evidence=evidence,
        structure=structure,
        policy=policy,
        gateway=gateway,
        audit_state=audit_state,
        prompt_context=prompt_context,
    )
    if inventory is None:
        audit_state.error_stage = LCIBuildStage.INVENTORY
        return _final_result(
            request=request,
            evidence=evidence,
            policy=policy,
            answer_id=answer_id,
            audit_state=audit_state,
            status=LCIBuildStatus.INCOMPLETE,
            product_structure=structure.product_structure,
            relations=structure_relations,
            evidence_and_uncertainty=evidence_section,
            findings=[*merge_findings, *inventory_findings],
        )
    rewrite_findings = _inventory_structure_rewrite_findings(
        inventory.relations,
        {item.node_id for item in structure.product_structure},
    )
    if rewrite_findings:
        audit_state.error_stage = LCIBuildStage.GRAPH_VALIDATION
        return _final_result(
            request=request,
            evidence=evidence,
            policy=policy,
            answer_id=answer_id,
            audit_state=audit_state,
            status=LCIBuildStatus.INCOMPLETE,
            product_structure=structure.product_structure,
            relations=structure_relations,
            evidence_and_uncertainty=evidence_section,
            findings=[*merge_findings, *rewrite_findings],
        )

    combined_records = [*structure_records, *inventory.assumptions_or_unknowns]
    if len({item.record_id for item in combined_records}) > MAX_LCI_EVIDENCE_RECORDS:
        audit_state.error_stage = LCIBuildStage.GRAPH_VALIDATION
        return _final_result(
            request=request,
            evidence=evidence,
            policy=policy,
            answer_id=answer_id,
            audit_state=audit_state,
            status=LCIBuildStatus.INCOMPLETE,
            product_structure=structure.product_structure,
            relations=structure_relations,
            evidence_and_uncertainty=evidence_section,
            findings=[
                *merge_findings,
                _finding(
                    "uncertainty_record_limit_exceeded",
                    "combined structure and inventory E records exceed the v3 LCI cap; "
                    "the accepted structure was preserved",
                ),
            ],
        )
    all_records, record_findings = _merge_uncertainty_records(combined_records)
    evidence_section = EvidenceAndUncertainty(
        evidence_references=evidence_section.evidence_references,
        assumptions_or_unknowns=all_records,
    )
    relations = [
        *structure_relations,
        *_materialize_relations(inventory.relations),
    ]
    product_structure, retained_pointer_findings = _bind_retained_exchange_pointers(
        structure.product_structure,
        relations,
    )
    (
        product_structure,
        foreground_processes,
        exchanges,
        relations,
        activity_descriptors,
    ) = bind_uncertainty_backlinks(
        records=all_records,
        product_structure=product_structure,
        foreground_processes=inventory.foreground_processes,
        exchanges=inventory.exchanges,
        relations=relations,
        activity_descriptors=inventory.activity_descriptors,
    )
    foreground_processes, exchanges = _bind_interface_backlinks(
        foreground_processes=foreground_processes,
        exchanges=exchanges,
        relations=relations,
        activity_descriptors=activity_descriptors,
    )
    budget_findings = _budget_interruption_findings(all_records)
    initial_findings = [
        *merge_findings,
        *record_findings,
        *retained_pointer_findings,
        *budget_findings,
    ]
    if not foreground_processes:
        initial_findings.append(
            _finding(
                "missing_foreground_processes",
                "LCI construction returned no foreground lifecycle process",
            )
        )
    if not exchanges:
        initial_findings.append(
            _finding(
                "missing_inventory_exchanges",
                "LCI construction returned no inventory exchange",
            )
        )

    provider_findings, provider_answer = validate_foreground_lci_candidate(
        task=request,
        evidence=evidence,
        answer_id=answer_id,
        product_structure=product_structure,
        foreground_processes=foreground_processes,
        exchanges=exchanges,
        relations=relations,
        evidence_and_uncertainty=evidence_section,
        activity_descriptors=activity_descriptors,
        initial_findings=initial_findings,
    )
    interface_codes = {
        item.code
        for item in provider_findings
        if item.severity == LCIValidationSeverity.ERROR
    }
    if (
        provider_answer is None
        and interface_codes & _INVENTORY_INTERFACE_TRIGGER_CODES
        and interface_codes <= (_INVENTORY_INTERFACE_QA_CODES | _FINAL_GRAPH_QA_CODES)
    ):
        qa_system, qa_user = build_inventory_interface_qa_prompts(
            request,
            product_structure=product_structure,
            foreground_processes=foreground_processes,
            exchanges=exchanges,
            relations=relations,
            findings=[
                item.model_dump(mode="json", exclude_none=True)
                for item in provider_findings
                if item.code in _INVENTORY_INTERFACE_QA_CODES
                and item.severity == LCIValidationSeverity.ERROR
            ],
        )
        qa_policy = policy.model_copy(
            update={
                "max_attempts_per_stage": 1,
                "retry_parse_failures": False,
                "retry_provider_failures": False,
            }
        )
        if _prompts_fit(qa_system, qa_user, qa_policy):
            interface_qa, qa_findings = await _run_stage(
                stage=LCIBuildStage.INVENTORY_INTERFACE_QA,
                response_model=InventoryInterfaceLocalQA,
                system_prompt=qa_system,
                user_prompt=qa_user,
                max_output_tokens=min(4_096, policy.inventory_max_output_tokens),
                policy=qa_policy,
                gateway=gateway,
                audit_state=audit_state,
            )
            if interface_qa is not None:
                relations, repair_findings = _apply_inventory_interface_qa(
                    qa=interface_qa,
                    product_structure=product_structure,
                    foreground_processes=foreground_processes,
                    exchanges=exchanges,
                    relations=relations,
                    findings=provider_findings,
                )
                if not repair_findings:
                    foreground_processes, exchanges = _bind_interface_backlinks(
                        foreground_processes=foreground_processes,
                        exchanges=exchanges,
                        relations=relations,
                        activity_descriptors=activity_descriptors,
                    )
                    provider_findings, provider_answer = (
                        validate_foreground_lci_candidate(
                            task=request,
                            evidence=evidence,
                            answer_id=answer_id,
                            product_structure=product_structure,
                            foreground_processes=foreground_processes,
                            exchanges=exchanges,
                            relations=relations,
                            evidence_and_uncertainty=evidence_section,
                            activity_descriptors=activity_descriptors,
                            initial_findings=initial_findings,
                        )
                    )
                else:
                    provider_findings = [*provider_findings, *repair_findings]
            else:
                provider_findings = [*provider_findings, *qa_findings]
        else:
            provider_findings = [
                *provider_findings,
                _finding(
                    "inventory_interface_qa_prompt_budget_exceeded",
                    "bounded inventory-interface QA prompt exceeds max_prompt_characters",
                ),
            ]
    repairable_codes = {
        item.code
        for item in provider_findings
        if item.severity == LCIValidationSeverity.ERROR
    }
    if (
        provider_answer is None
        and repairable_codes
        and repairable_codes <= _FINAL_GRAPH_QA_CODES
    ):
        qa_system, qa_user = build_final_graph_qa_prompts(
            request,
            evidence,
            product_structure=product_structure,
            foreground_processes=foreground_processes,
            exchanges=exchanges,
            relations=relations,
            evidence_and_uncertainty=evidence_section,
            findings=[
                item.model_dump(mode="json", exclude_none=True)
                for item in provider_findings
                if item.severity == LCIValidationSeverity.ERROR
            ],
        )
        qa_policy = policy.model_copy(
            update={
                "max_attempts_per_stage": 1,
                "retry_parse_failures": False,
                "retry_provider_failures": False,
            }
        )
        if _prompts_fit(qa_system, qa_user, qa_policy):
            final_qa, qa_findings = await _run_stage(
                stage=LCIBuildStage.FINAL_GRAPH_QA,
                response_model=FinalGraphLocalQA,
                system_prompt=qa_system,
                user_prompt=qa_user,
                max_output_tokens=min(4_096, policy.inventory_max_output_tokens),
                policy=qa_policy,
                gateway=gateway,
                audit_state=audit_state,
            )
            if final_qa is not None:
                (
                    product_structure,
                    exchanges,
                    relations,
                    evidence_section,
                    repair_findings,
                ) = _apply_final_graph_qa(
                    qa=final_qa,
                    evidence=evidence,
                    product_structure=product_structure,
                    foreground_processes=foreground_processes,
                    exchanges=exchanges,
                    relations=relations,
                    evidence_and_uncertainty=evidence_section,
                    findings=provider_findings,
                )
                if not repair_findings:
                    (
                        product_structure,
                        foreground_processes,
                        exchanges,
                        relations,
                        activity_descriptors,
                    ) = bind_uncertainty_backlinks(
                        records=evidence_section.assumptions_or_unknowns,
                        product_structure=product_structure,
                        foreground_processes=foreground_processes,
                        exchanges=exchanges,
                        relations=relations,
                        activity_descriptors=activity_descriptors,
                    )
                    provider_findings, provider_answer = (
                        validate_foreground_lci_candidate(
                            task=request,
                            evidence=evidence,
                            answer_id=answer_id,
                            product_structure=product_structure,
                            foreground_processes=foreground_processes,
                            exchanges=exchanges,
                            relations=relations,
                            evidence_and_uncertainty=evidence_section,
                            activity_descriptors=activity_descriptors,
                            initial_findings=[
                                *merge_findings,
                                *record_findings,
                                *budget_findings,
                            ],
                        )
                    )
                    initial_findings = [
                        *merge_findings,
                        *record_findings,
                        *budget_findings,
                    ]
                else:
                    provider_findings = [*provider_findings, *repair_findings]
            else:
                provider_findings = [*provider_findings, *qa_findings]
        else:
            provider_findings = [
                *provider_findings,
                _finding(
                    "final_graph_qa_prompt_budget_exceeded",
                    "bounded final graph QA prompt exceeds max_prompt_characters",
                ),
            ]
    if provider_answer is None:
        audit_state.error_stage = LCIBuildStage.GRAPH_VALIDATION
        return _final_result(
            request=request,
            evidence=evidence,
            policy=policy,
            answer_id=answer_id,
            audit_state=audit_state,
            status=LCIBuildStatus.INVALID,
            product_structure=product_structure,
            foreground_processes=foreground_processes,
            exchanges=exchanges,
            relations=relations,
            evidence_and_uncertainty=evidence_section,
            activity_descriptors=activity_descriptors,
            findings=provider_findings,
        )

    complete_graph, canonical_findings = _canonicalize_candidate(
        scope_id=answer_id,
        product_structure=product_structure,
        foreground_processes=foreground_processes,
        exchanges=exchanges,
        relations=relations,
        evidence_and_uncertainty=evidence_section,
        activity_descriptors=activity_descriptors,
    )
    if complete_graph is None:
        audit_state.error_stage = LCIBuildStage.GRAPH_VALIDATION
        return _final_result(
            request=request,
            evidence=evidence,
            policy=policy,
            answer_id=answer_id,
            audit_state=audit_state,
            status=LCIBuildStatus.INVALID,
            product_structure=product_structure,
            foreground_processes=foreground_processes,
            exchanges=exchanges,
            relations=relations,
            evidence_and_uncertainty=evidence_section,
            activity_descriptors=activity_descriptors,
            findings=[*initial_findings, *canonical_findings],
        )
    initial_findings = canonicalize_validation_findings(
        initial_findings, complete_graph.identifier_map
    )
    product_structure = complete_graph.product_structure
    relations = complete_graph.relations
    evidence_section = complete_graph.evidence_and_uncertainty
    foreground_processes = complete_graph.foreground_processes
    exchanges = complete_graph.exchanges
    activity_descriptors = complete_graph.activity_descriptors

    findings, answer = validate_foreground_lci_candidate(
        task=request,
        evidence=evidence,
        answer_id=answer_id,
        product_structure=product_structure,
        foreground_processes=foreground_processes,
        exchanges=exchanges,
        relations=relations,
        evidence_and_uncertainty=evidence_section,
        activity_descriptors=activity_descriptors,
        initial_findings=initial_findings,
    )
    if answer is None:
        status = LCIBuildStatus.INVALID
        audit_state.error_stage = LCIBuildStage.GRAPH_VALIDATION
    elif budget_findings:
        status = LCIBuildStatus.INCOMPLETE
        audit_state.error_stage = LCIBuildStage.INVENTORY
    else:
        status = LCIBuildStatus.COMPLETED
    return _final_result(
        request=request,
        evidence=evidence,
        policy=policy,
        answer_id=answer_id,
        audit_state=audit_state,
        status=status,
        product_structure=product_structure,
        foreground_processes=foreground_processes,
        exchanges=exchanges,
        relations=relations,
        evidence_and_uncertainty=evidence_section,
        activity_descriptors=activity_descriptors,
        findings=findings,
    )


async def _run_inventory(
    *,
    request: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    structure: ProductStructureStagePayload,
    policy: ForegroundLCIPolicy,
    gateway: LCIModelGateway,
    audit_state: _AuditState,
    prompt_context: LCIPromptContext | None,
) -> tuple[InventoryStagePayload | None, list[LCIValidationFinding]]:
    system_prompt, user_prompt = build_inventory_prompts(
        request,
        evidence,
        structure,
        prompt_context=prompt_context,
    )
    if not _requires_staged_inventory(
        request=request,
        structure=structure,
        monolithic_prompt_characters=len(system_prompt) + len(user_prompt),
        policy=policy,
    ):
        if not _prompts_fit(system_prompt, user_prompt, policy):
            return None, [
                _finding(
                    "prompt_budget_exceeded",
                    "inventory prompt exceeds max_prompt_characters; evidence was not truncated",
                )
            ]
        return await _run_stage(
            stage=LCIBuildStage.INVENTORY,
            response_model=InventoryStagePayload,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_output_tokens=policy.inventory_max_output_tokens,
            policy=policy,
            gateway=gateway,
            audit_state=audit_state,
        )

    process_system, process_user = build_inventory_process_prompts(
        request,
        evidence,
        structure,
        prompt_context=prompt_context,
    )
    if not _prompts_fit(process_system, process_user, policy):
        return None, [
            _finding(
                "prompt_budget_exceeded",
                "inventory process prompt exceeds max_prompt_characters; "
                "evidence was not truncated",
            )
        ]
    processes, process_findings = await _run_stage(
        stage=LCIBuildStage.INVENTORY,
        response_model=InventoryProcessStagePayload,
        system_prompt=process_system,
        user_prompt=process_user,
        max_output_tokens=policy.inventory_max_output_tokens,
        policy=policy,
        gateway=gateway,
        audit_state=audit_state,
    )
    if processes is None:
        return None, process_findings
    process_limit = declared_process_slot_limit(request)
    if len(processes.foreground_processes) > process_limit:
        return None, [
            _finding(
                "inventory_process_scope_invalid",
                "inventory process skeleton exceeds the deterministic limit derived "
                f"from declared lifecycle-stage slots ({process_limit})",
            )
        ]

    # Preserve the single-process legacy flow contract for small/simple cases,
    # but split larger process skeletons into bounded, process-scoped shards.  A
    # model response for one process can no longer truncate all sibling flows or
    # silently attach an exchange to the wrong process.
    flow_system, flow_user = build_inventory_flow_prompts(
        request,
        evidence,
        structure,
        processes,
        prompt_context=prompt_context,
    )
    if len(processes.foreground_processes) <= 1 and _prompts_fit(
        flow_system, flow_user, policy
    ):
        flows, flow_findings = await _run_stage(
            stage=LCIBuildStage.INVENTORY,
            response_model=InventoryFlowStagePayload,
            system_prompt=flow_system,
            user_prompt=flow_user,
            max_output_tokens=policy.inventory_max_output_tokens,
            policy=policy,
            gateway=gateway,
            audit_state=audit_state,
        )
        if flows is None:
            return None, [*process_findings, *flow_findings]
        try:
            return (
                InventoryStagePayload(
                    foreground_processes=processes.foreground_processes,
                    exchanges=flows.exchanges,
                    relations=flows.relations,
                    assumptions_or_unknowns=[
                        *processes.assumptions_or_unknowns,
                        *flows.assumptions_or_unknowns,
                    ],
                    activity_descriptors=flows.activity_descriptors,
                ),
                [*process_findings, *flow_findings],
            )
        except ValidationError as exc:
            return None, [
                *process_findings,
                *flow_findings,
                _finding(
                    "staged_inventory_merge_failed",
                    _compact_validation_error(exc),
                ),
            ]

    merged_exchanges = []
    merged_relations: list[LCIRelationDraft] = []
    merged_records: list[AssumptionOrUnknown] = []
    merged_descriptors = []
    shard_findings = list(process_findings)
    for target_process in processes.foreground_processes:
        existing_relations = _materialize_relations(merged_relations)
        shard_system, shard_user = build_inventory_flow_shard_prompts(
            request,
            evidence,
            structure,
            processes,
            target_process,
            merged_exchanges,
            existing_relations,
            prompt_context=prompt_context,
        )
        if not _prompts_fit(shard_system, shard_user, policy):
            return None, [
                *shard_findings,
                _finding(
                    "prompt_budget_exceeded",
                    "inventory flow shard prompt exceeds max_prompt_characters; "
                    f"process={target_process.node_id}; evidence was not truncated",
                    target_process.node_id,
                ),
            ]
        shard, findings = await _run_stage(
            stage=LCIBuildStage.INVENTORY_FLOW_SHARD,
            response_model=InventoryFlowShardPayload,
            system_prompt=shard_system,
            user_prompt=shard_user,
            max_output_tokens=policy.inventory_max_output_tokens,
            policy=policy,
            gateway=gateway,
            audit_state=audit_state,
        )
        shard_findings.extend(findings)
        if shard is None:
            return None, shard_findings
        scope_findings = _validate_inventory_flow_shard_scope(
            shard,
            target_process_id=target_process.node_id,
            expected_reference_output_exchange_id=(
                target_process.reference_output_exchange_id
            ),
            existing_exchange_ids={item.exchange_id for item in merged_exchanges},
            existing_process_ids={
                item.node_id
                for item in processes.foreground_processes
                if item.node_id != target_process.node_id
            },
            structure_ids={item.node_id for item in structure.product_structure},
        )
        if scope_findings and {
            item.code for item in scope_findings
        } == {"inventory_flow_shard_unknown_quantity_unbound"}:
            targets = _inventory_flow_shard_uncertainty_targets(shard)
            if targets and all(item["candidate_records"] for item in targets):
                qa_system, qa_user = build_inventory_flow_shard_qa_prompts(
                    request,
                    shard,
                    targets,
                )
                qa_policy = policy.model_copy(
                    update={
                        "max_attempts_per_stage": 1,
                        "retry_parse_failures": False,
                        "retry_provider_failures": False,
                    }
                )
                if not _prompts_fit(qa_system, qa_user, qa_policy):
                    return None, [
                        *shard_findings,
                        _finding(
                            "inventory_flow_shard_qa_prompt_budget_exceeded",
                            "bounded shard uncertainty QA prompt exceeds "
                            "max_prompt_characters",
                            target_process.node_id,
                        ),
                    ]
                shard_qa, qa_findings = await _run_stage(
                    stage=LCIBuildStage.INVENTORY_FLOW_SHARD_QA,
                    response_model=InventoryFlowShardUncertaintyQA,
                    system_prompt=qa_system,
                    user_prompt=qa_user,
                    max_output_tokens=min(2_048, policy.inventory_max_output_tokens),
                    policy=qa_policy,
                    gateway=gateway,
                    audit_state=audit_state,
                )
                shard_findings.extend(qa_findings)
                if shard_qa is None:
                    return None, shard_findings
                shard, repair_findings = _apply_inventory_flow_shard_qa(
                    shard,
                    shard_qa,
                    targets,
                )
                if repair_findings:
                    return None, [*shard_findings, *repair_findings]
                scope_findings = _validate_inventory_flow_shard_scope(
                    shard,
                    target_process_id=target_process.node_id,
                    expected_reference_output_exchange_id=(
                        target_process.reference_output_exchange_id
                    ),
                    existing_exchange_ids={
                        item.exchange_id for item in merged_exchanges
                    },
                    existing_process_ids={
                        item.node_id
                        for item in processes.foreground_processes
                        if item.node_id != target_process.node_id
                    },
                    structure_ids={
                        item.node_id for item in structure.product_structure
                    },
                )
        if scope_findings:
            return None, [*shard_findings, *scope_findings]
        duplicate_findings = _merge_inventory_flow_shard(
            shard,
            target_process_id=target_process.node_id,
            exchanges=merged_exchanges,
            relations=merged_relations,
            records=merged_records,
            descriptors=merged_descriptors,
        )
        if duplicate_findings:
            return None, [*shard_findings, *duplicate_findings]
    try:
        return (
            InventoryStagePayload(
                foreground_processes=processes.foreground_processes,
                exchanges=merged_exchanges,
                relations=merged_relations,
                assumptions_or_unknowns=[
                    *processes.assumptions_or_unknowns,
                    *merged_records,
                ],
                activity_descriptors=merged_descriptors,
            ),
            shard_findings,
        )
    except ValidationError as exc:
        return None, [
            *shard_findings,
            _finding(
                "staged_inventory_merge_failed",
                _compact_validation_error(exc),
            ),
        ]


def _requires_staged_inventory(
    *,
    request: ForegroundLCITask,
    structure: ProductStructureStagePayload,
    monolithic_prompt_characters: int,
    policy: ForegroundLCIPolicy,
) -> bool:
    """Estimate inventory workload without inspecting hidden answers or Gold."""

    structure_nodes = len(structure.product_structure)
    lifecycle_stages = max(1, len(request.included_lifecycle_stages))
    # Forecast the process/exchange workload from independent signals rather than
    # treating product-node count as a proxy for inventory complexity.  Stage names
    # provide a lower bound; structure breadth adds likely process branches but is
    # deliberately capped so a large BOM cannot create an unbounded fan-out.
    estimated_processes = max(
        lifecycle_stages,
        min(64, lifecycle_stages + max(0, structure_nodes // 12)),
    )
    estimated_exchanges = max(
        3,
        estimated_processes * 3 + structure_nodes // 4,
    )
    estimated_output_characters = (
        structure_nodes * 450
        + estimated_processes * 900
        + estimated_exchanges * 700
        + monolithic_prompt_characters // 20
    )
    return (
        structure_nodes >= policy.staged_inventory_node_threshold
        or estimated_output_characters
        >= policy.staged_inventory_estimated_output_characters
    )


def _inventory_flow_shard_uncertainty_targets(
    shard: InventoryFlowShardPayload,
) -> list[dict[str, object]]:
    """List unknown exchanges whose local E record omits quantity authority."""

    markers = ("quantity", "amount", "mass", "weight", "volume")
    targets: list[dict[str, object]] = []
    for exchange in shard.exchanges:
        if exchange.quantity.state != QuantityStatus.UNKNOWN:
            continue
        matching_records = [
            record
            for record in shard.assumptions_or_unknowns
            if record.scope == UncertaintyScope.OBJECT
            and record.record_type
            in {UncertaintyRecordType.UNKNOWN, UncertaintyRecordType.DATA_GAP}
            and exchange.exchange_id in record.affected_object_ids
        ]
        if any(
            any(
                any(marker in field.casefold() for marker in markers)
                for field in record.unresolved_fields
            )
            for record in matching_records
        ):
            continue
        candidates = [
            record
            for record in shard.assumptions_or_unknowns
            if record.scope == UncertaintyScope.OBJECT
            and record.record_type
            in {UncertaintyRecordType.UNKNOWN, UncertaintyRecordType.DATA_GAP}
            and (
                exchange.exchange_id in record.affected_object_ids
                or shard.process_id in record.affected_object_ids
            )
            and bool(set(exchange.evidence_ids) & set(record.evidence_ids))
        ]
        targets.append(
            {
                "exchange_id": exchange.exchange_id,
                "exchange_name": exchange.name,
                "allowed_unresolved_fields": ["quantity"],
                "candidate_records": [
                    item.model_dump(mode="json", exclude_none=True)
                    for item in candidates
                ],
            }
        )
    return targets


def _validate_inventory_flow_shard_scope(
    shard: InventoryFlowShardPayload,
    *,
    target_process_id: str,
    expected_reference_output_exchange_id: str | None = None,
    existing_exchange_ids: set[str],
    existing_process_ids: set[str],
    structure_ids: set[str] | None = None,
) -> list[LCIValidationFinding]:
    """Reject a shard that writes outside its assigned process scope."""

    structure_ids = structure_ids or set()
    new_exchange_ids = {item.exchange_id for item in shard.exchanges}
    descriptor_ids = {item.descriptor_id for item in shard.activity_descriptors}
    allowed_exchange_ids = existing_exchange_ids | new_exchange_ids
    allowed_ids = {target_process_id, *allowed_exchange_ids, *structure_ids}
    findings: list[LCIValidationFinding] = []
    if shard.process_id != target_process_id:
        findings.append(
            _finding(
                "inventory_flow_shard_scope_invalid",
                "inventory flow shard process_id does not match its assigned process",
                target_process_id,
            )
        )
    if (
        shard.required_reference_output_exchange_id
        != expected_reference_output_exchange_id
    ):
        findings.append(
            _finding(
                "inventory_flow_shard_scope_invalid",
                "inventory shard reference-output scope token differs from its process",
                target_process_id,
            )
        )
    for relation in shard.relations:
        if relation.subject_id in existing_process_ids or relation.object_id in existing_process_ids:
            findings.append(
                _finding(
                    "inventory_flow_shard_scope_invalid",
                    "inventory flow shard relation references a sibling process",
                    target_process_id,
                )
            )
            continue
        if relation.subject_id not in allowed_ids or relation.object_id not in allowed_ids:
            findings.append(
                _finding(
                    "inventory_flow_shard_scope_invalid",
                    "inventory flow shard relation endpoint is outside its local ledger",
                    target_process_id,
                )
            )
            continue
        if relation.relation_type == RelationType.DERIVED_FROM:
            if relation.subject_id not in structure_ids or relation.object_id not in allowed_exchange_ids:
                findings.append(
                    _finding(
                        "inventory_flow_shard_scope_invalid",
                        "derived_from must connect a product node to a local exchange",
                        target_process_id,
                    )
                )
        elif relation.subject_id in structure_ids or relation.object_id in structure_ids:
            findings.append(
                _finding(
                    "inventory_flow_shard_scope_invalid",
                    "only derived_from may reference product structure from an inventory shard",
                    target_process_id,
                )
            )
        if (
            relation.subject_id != target_process_id
            and relation.object_id != target_process_id
            and relation.relation_type != RelationType.DERIVED_FROM
        ):
            findings.append(
                _finding(
                    "inventory_flow_shard_scope_invalid",
                    "non-derived inventory relation must attach to the target process",
                    target_process_id,
                )
            )
    for record in shard.assumptions_or_unknowns:
        if record.scope == UncertaintyScope.TASK_GLOBAL:
            if record.affected_object_ids:
                findings.append(
                    _finding(
                        "inventory_flow_shard_scope_invalid",
                        "task-global inventory E record must not list object IDs",
                        record.record_id,
                    )
                )
            continue
        if not set(record.affected_object_ids) <= (
            allowed_ids | descriptor_ids
        ):
            findings.append(
                _finding(
                    "inventory_flow_shard_scope_invalid",
                    "inventory flow shard E record references an object outside its local scope",
                    record.record_id,
                )
            )
    for descriptor in shard.activity_descriptors:
        if descriptor.source_exchange_id not in allowed_exchange_ids:
            findings.append(
                _finding(
                    "inventory_flow_shard_scope_invalid",
                    "activity descriptor source exchange is outside its local ledger",
                    descriptor.descriptor_id,
                )
            )
    for exchange in shard.exchanges:
        descriptor_id = exchange.future_activity_descriptor_id
        if descriptor_id is not None and descriptor_id not in descriptor_ids:
            findings.append(
                _finding(
                    "inventory_flow_shard_scope_invalid",
                    "exchange points to a descriptor not returned by this shard",
                    exchange.exchange_id,
                )
            )
    for target in _inventory_flow_shard_uncertainty_targets(shard):
        findings.append(
            _finding(
                "inventory_flow_shard_unknown_quantity_unbound",
                "unknown shard exchange needs an existing local E record with a "
                "quantity-like unresolved field",
                str(target["exchange_id"]),
            )
        )
    return findings


def _apply_inventory_flow_shard_qa(
    shard: InventoryFlowShardPayload,
    qa: InventoryFlowShardUncertaintyQA,
    targets: list[dict[str, object]],
) -> tuple[InventoryFlowShardPayload, list[LCIValidationFinding]]:
    """Apply only exact E backlink/quantity-field additions to a parsed shard."""

    expected = {str(item["exchange_id"]): item for item in targets}
    rewrites = {item.exchange_id: item for item in qa.rewrites}
    if set(rewrites) != set(expected):
        return shard, [
            _finding(
                "inventory_flow_shard_qa_invalid",
                "shard uncertainty QA must rewrite every listed exchange exactly once",
                shard.process_id,
            )
        ]
    record_updates: dict[str, tuple[set[str], set[str]]] = {}
    for exchange_id, rewrite in rewrites.items():
        target = expected[exchange_id]
        candidate_ids = {
            str(item["record_id"])
            for item in target["candidate_records"]
            if isinstance(item, dict) and "record_id" in item
        }
        allowed_fields = {
            str(item) for item in target["allowed_unresolved_fields"]
        }
        if (
            rewrite.record_id not in candidate_ids
            or not set(rewrite.unresolved_fields) <= allowed_fields
        ):
            return shard, [
                _finding(
                    "inventory_flow_shard_qa_invalid",
                    "shard uncertainty QA selected an unlisted record or field",
                    exchange_id,
                )
            ]
        exchange_ids, fields = record_updates.setdefault(
            rewrite.record_id,
            (set(), set()),
        )
        exchange_ids.add(exchange_id)
        fields.update(rewrite.unresolved_fields)
    records: list[dict[str, Any]] = []
    for record in shard.assumptions_or_unknowns:
        payload = record.model_dump(mode="json", exclude_none=True)
        update = record_updates.get(record.record_id)
        if update is not None:
            exchange_ids, fields = update
            payload["affected_object_ids"] = sorted(
                {*record.affected_object_ids, *exchange_ids}
            )
            payload["unresolved_fields"] = sorted(
                {*record.unresolved_fields, *fields}
            )
        records.append(payload)
    try:
        payload = shard.model_dump(mode="json", exclude_none=True)
        payload["assumptions_or_unknowns"] = records
        return InventoryFlowShardPayload.model_validate(payload), []
    except ValidationError as exc:
        return shard, [
            _finding(
                "inventory_flow_shard_qa_invalid",
                _compact_validation_error(exc),
                shard.process_id,
            )
        ]


def _merge_inventory_flow_shard(
    shard: InventoryFlowShardPayload,
    *,
    target_process_id: str,
    exchanges: list[Any],
    relations: list[LCIRelationDraft],
    records: list[AssumptionOrUnknown],
    descriptors: list[Any],
) -> list[LCIValidationFinding]:
    """Merge a validated shard without letting later shards overwrite IDs."""

    findings: list[LCIValidationFinding] = []
    exchange_ids = {item.exchange_id for item in exchanges}
    for item in shard.exchanges:
        if item.exchange_id in exchange_ids:
            findings.append(
                _finding(
                    "inventory_flow_shard_duplicate_id",
                    "inventory flow shards must not emit the same exchange ID twice",
                    item.exchange_id,
                )
            )
        else:
            exchanges.append(item)
            exchange_ids.add(item.exchange_id)
    relation_keys = {
        (item.relation_type, item.subject_id, item.object_id) for item in relations
    }
    for item in shard.relations:
        key = (item.relation_type, item.subject_id, item.object_id)
        if key in relation_keys:
            findings.append(
                _finding(
                    "inventory_flow_shard_duplicate_relation",
                    "inventory flow shards must not emit the same relation twice",
                    target_process_id,
                )
            )
        else:
            relations.append(item)
            relation_keys.add(key)
    record_by_id = {item.record_id: item for item in records}
    for item in shard.assumptions_or_unknowns:
        previous = record_by_id.get(item.record_id)
        if previous is None:
            records.append(item)
            record_by_id[item.record_id] = item
        elif previous.model_dump(mode="json", exclude_none=True) != item.model_dump(
            mode="json", exclude_none=True
        ):
            findings.append(
                _finding(
                    "inventory_flow_shard_duplicate_record_conflict",
                    "the same E record ID was emitted with different content",
                    item.record_id,
                )
            )
    descriptor_ids = {item.descriptor_id for item in descriptors}
    for item in shard.activity_descriptors:
        if item.descriptor_id in descriptor_ids:
            findings.append(
                _finding(
                    "inventory_flow_shard_duplicate_id",
                    "inventory flow shards must not emit the same descriptor ID twice",
                    item.descriptor_id,
                )
            )
        else:
            descriptors.append(item)
            descriptor_ids.add(item.descriptor_id)
    return findings


async def _run_stage(
    *,
    stage: LCIBuildStage,
    response_model: type[_PayloadT],
    system_prompt: str,
    user_prompt: str,
    max_output_tokens: int,
    policy: ForegroundLCIPolicy,
    gateway: LCIModelGateway,
    audit_state: _AuditState,
) -> tuple[_PayloadT | None, list[LCIValidationFinding]]:
    last_findings: list[LCIValidationFinding] = []
    for attempt in range(1, policy.max_attempts_per_stage + 1):
        prompt = user_prompt if attempt == 1 else _retry_prompt(user_prompt)
        if not _prompts_fit(system_prompt, prompt, policy):
            return None, [
                _finding(
                    "prompt_budget_exceeded",
                    f"{stage.value} retry prompt exceeds max_prompt_characters; "
                    "the provider was not called",
                )
            ]
        call_started_clock = monotonic()
        try:
            response = await gateway.generate(
                stage=stage,
                system_prompt=system_prompt,
                user_prompt=prompt,
                max_output_tokens=max_output_tokens,
                policy=policy,
            )
        except Exception as exc:  # noqa: BLE001 - preserve an auditable failed attempt
            error_message = str(exc).strip() or type(exc).__name__
            retry_requested = (
                policy.retry_provider_failures
                and attempt < policy.max_attempts_per_stage
            )
            retry_allowed = retry_requested and _prompts_fit(
                system_prompt, _retry_prompt(user_prompt), policy
            )
            audit_state.calls.append(
                _failed_call_audit(
                    stage=stage,
                    attempt=attempt,
                    policy=policy,
                    system_prompt=system_prompt,
                    user_prompt=prompt,
                    error_stage=LCIBuildStage.PROVIDER_CALL,
                    error_message=error_message,
                    latency_ms=max(0, round((monotonic() - call_started_clock) * 1000)),
                    retry_allowed=retry_allowed,
                )
            )
            last_findings = [
                _finding("provider_call_failed", f"provider call failed: {error_message}")
            ]
            if retry_requested and not retry_allowed:
                last_findings.append(
                    _finding(
                        "prompt_budget_exceeded",
                        f"{stage.value} retry prompt exceeds max_prompt_characters; "
                        "the provider was not called again",
                    )
                )
            if retry_allowed:
                continue
            return None, last_findings

        parsed, parse_error = _parse_json_object(response.raw_response)
        raw_findings = scan_raw_contract_violations(parsed if parsed is not None else {})
        if response.provider != policy.provider:
            raw_findings.append(
                _finding(
                    "provider_identity_mismatch",
                    f"response provider {response.provider!r} differs from frozen policy",
                )
            )
        if response.requested_model != policy.requested_model:
            raw_findings.append(
                _finding(
                    "requested_model_mismatch",
                    "model gateway returned a different requested-model identity",
                )
            )
        if response.response_model_verified is not True:
            raw_findings.append(
                _finding(
                    "provider_response_model_mismatch",
                    "provider response model identity is unverified or does not match "
                    "the frozen configured model",
                )
            )
        elif (
            response.provider == policy.provider
            and response.requested_model == policy.requested_model
        ):
            if audit_state.response_model is None:
                audit_state.response_model = response.response_model
            elif response.response_model != audit_state.response_model:
                raw_findings.append(
                    _finding(
                        "provider_response_model_changed",
                        "provider response model changed within one frozen LCI run",
                    )
                )
        finish_reason = re.sub(
            r"[^a-z0-9]+", "_", response.finish_reason.casefold()
        ).strip("_")
        if finish_reason not in _NORMAL_FINISH_REASONS:
            raw_findings.append(
                _finding(
                    "provider_non_normal_finish",
                    "provider ended the response with a non-success finish reason: "
                    f"{response.finish_reason}",
                )
            )
            if finish_reason in {"length", "max_tokens", "max_token"}:
                parse_error = "provider response was truncated at the output-token limit"
            else:
                parse_error = (
                    "provider response ended with non-success finish reason "
                    f"{response.finish_reason!r}"
                )

        payload: _PayloadT | None = None
        if parsed is not None and parse_error is None and not _has_errors(raw_findings):
            try:
                payload = response_model.model_validate(parsed)
            except ValidationError as exc:
                parse_error = _compact_validation_error(exc)

        if payload is not None:
            audit_state.calls.append(
                _call_audit(
                    stage=stage,
                    attempt=attempt,
                    response=response,
                    system_prompt=system_prompt,
                    user_prompt=prompt,
                    parse_status="succeeded",
                )
            )
            return payload, raw_findings

        retry_requested = (
            policy.retry_parse_failures
            and attempt < policy.max_attempts_per_stage
            and not any(
                item.code
                in {
                    "provider_identity_mismatch",
                    "provider_non_normal_finish",
                    "provider_response_model_changed",
                    "provider_response_model_mismatch",
                    "requested_model_mismatch",
                }
                for item in raw_findings
            )
        )
        retry_allowed = retry_requested and _prompts_fit(
            system_prompt, _retry_prompt(user_prompt), policy
        )
        message = parse_error or "; ".join(item.message for item in raw_findings)
        audit_state.calls.append(
            _call_audit(
                stage=stage,
                attempt=attempt,
                response=response,
                system_prompt=system_prompt,
                user_prompt=prompt,
                parse_status="failed",
                error_stage=stage,
                error_message=message or "response failed the stage contract",
                retry_allowed=retry_allowed,
            )
        )
        last_findings = [
            *raw_findings,
            _finding(
                f"{stage.value}_parse_failed",
                message or "response failed the stage contract",
            ),
        ]
        if retry_requested and not retry_allowed:
            last_findings.append(
                _finding(
                    "prompt_budget_exceeded",
                    f"{stage.value} retry prompt exceeds max_prompt_characters; "
                    "the provider was not called again",
                )
            )
        if not retry_allowed:
            return None, last_findings
    return None, last_findings


def _retry_prompt(user_prompt: str) -> str:
    return (
        user_prompt
        + "\n\nThe previous response failed the declared contract. Return a fresh, "
        "complete strict JSON object that satisfies the schema."
    )


def _materialize_relations(drafts: list[LCIRelationDraft]) -> list[LCIRelation]:
    relations: list[LCIRelation] = []
    for draft in drafts:
        subject_id, object_id = draft.subject_id, draft.object_id
        if draft.relation_type == RelationType.EQUIVALENT_TO and subject_id > object_id:
            subject_id, object_id = object_id, subject_id
        relations.append(
            LCIRelation(
                relation_id=make_relation_id(
                    draft.relation_type.value, subject_id, object_id
                ),
                relation_type=draft.relation_type,
                subject_id=subject_id,
                object_id=object_id,
                evidence_ids=draft.evidence_ids,
                uncertainty_ids=draft.uncertainty_ids,
                rationale=draft.rationale,
            )
        )
    return relations


def _relation_to_draft(relation: LCIRelation) -> LCIRelationDraft:
    return LCIRelationDraft(
        relation_type=relation.relation_type,
        subject_id=relation.subject_id,
        object_id=relation.object_id,
        evidence_ids=relation.evidence_ids,
        uncertainty_ids=relation.uncertainty_ids,
        rationale=relation.rationale,
    )


def _invalid_structure_relation_type_targets(
    structure: ProductStructureStagePayload,
) -> list[dict[str, str]]:
    node_types = {item.node_id: item.node_type for item in structure.product_structure}
    targets: list[dict[str, str]] = []
    for relation in structure.relations:
        if relation.relation_type not in {
            RelationType.COMPONENT_OF,
            RelationType.MATERIAL_OF,
        }:
            continue
        subject_type = node_types.get(relation.subject_id)
        object_type = node_types.get(relation.object_id)
        valid = object_type is not None and object_type != ProductStructureKind.MATERIAL
        if relation.relation_type == RelationType.COMPONENT_OF:
            valid = valid and subject_type in {
                ProductStructureKind.SUBSYSTEM,
                ProductStructureKind.COMPONENT,
            }
        else:
            valid = valid and subject_type == ProductStructureKind.MATERIAL
        if valid:
            continue
        targets.append(
            {
                "original_relation_type": relation.relation_type.value,
                "subject_id": relation.subject_id,
                "subject_type": subject_type.value if subject_type else "unknown",
                "object_id": relation.object_id,
                "object_type": object_type.value if object_type else "unknown",
            }
        )
    return targets


def _apply_structure_relation_qa(
    relations: list[LCIRelationDraft],
    qa: ProductStructureRelationQA,
    targets: list[dict[str, str]],
) -> tuple[list[LCIRelationDraft], list[LCIValidationFinding]]:
    expected = {
        (
            item["original_relation_type"],
            item["subject_id"],
            item["object_id"],
        )
        for item in targets
    }
    supplied = {
        (
            item.original_relation_type.value,
            item.subject_id,
            item.object_id,
        )
        for item in qa.rewrites
    }
    if supplied != expected:
        return relations, [
            _finding(
                "relation_type_qa_scope_invalid",
                "relation QA must rewrite exactly the frozen invalid relation set",
            )
        ]
    replacements = {
        (
            item.original_relation_type.value,
            item.subject_id,
            item.object_id,
        ): item
        for item in qa.rewrites
    }
    repaired: list[LCIRelationDraft] = []
    for relation in relations:
        key = (
            relation.relation_type.value,
            relation.subject_id,
            relation.object_id,
        )
        rewrite = replacements.get(key)
        if rewrite is None:
            repaired.append(relation)
            continue
        repaired.append(
            relation.model_copy(
                update={
                    "relation_type": rewrite.replacement_relation_type,
                    "rationale": rewrite.rationale,
                }
            )
        )
    return repaired, []


def _structure_quantity_conflict_targets(
    structure: ProductStructureStagePayload,
    findings: list[LCIValidationFinding],
) -> list[dict[str, object]]:
    conflicted_ids = {
        target_id
        for finding in findings
        if finding.code == "numeric_quantity_conflicts_with_unknown"
        for target_id in finding.target_ids
    }
    records = {item.record_id: item for item in structure.assumptions_or_unknowns}
    targets: list[dict[str, object]] = []
    for node in structure.product_structure:
        if node.node_id not in conflicted_ids or node.retained_quantity is None:
            continue
        linked = [
            records[record_id]
            for record_id in node.uncertainty_ids
            if record_id in records
            and records[record_id].record_type
            in {UncertaintyRecordType.UNKNOWN, UncertaintyRecordType.DATA_GAP}
            and node.node_id in records[record_id].affected_object_ids
            and _record_has_quantity_scope(records[record_id])
        ]
        if not linked:
            continue
        targets.append(
            {
                "object_id": node.node_id,
                "object_name": node.name,
                "quantity": node.retained_quantity.model_dump(
                    mode="json", exclude_none=True
                ),
                "conflicting_records": [
                    item.model_dump(mode="json", exclude_none=True) for item in linked
                ],
                "visible_derivation_evidence_id": (
                    node.retained_quantity.derivation_evidence_id
                ),
                "issue": "numeric_conflict",
            }
        )
    return targets


def _structure_unbound_quantity_targets(
    structure: ProductStructureStagePayload,
    findings: list[LCIValidationFinding],
) -> list[dict[str, object]]:
    unbound_ids = {
        target_id
        for finding in findings
        if finding.code == "unbound_unknown_quantity"
        for target_id in finding.target_ids
    }
    return [
        {
            "object_id": node.node_id,
            "object_name": node.name,
            "quantity": node.retained_quantity.model_dump(
                mode="json", exclude_none=True
            ),
            "visible_evidence_ids": list(node.evidence_ids),
            "issue": "unbound_unknown_quantity",
        }
        for node in structure.product_structure
        if node.node_id in unbound_ids
        and node.retained_quantity is not None
        and node.retained_quantity.state == QuantityStatus.UNKNOWN
    ]


def _record_has_quantity_scope(record: AssumptionOrUnknown) -> bool:
    return any(_QUANTITY_SCOPE_TEXT.search(item) for item in record.unresolved_fields) or (
        _QUANTITY_SCOPE_TEXT.search(record.statement) is not None
    )


def _apply_structure_quantity_qa(
    structure: ProductStructureStagePayload,
    qa: ProductStructureQuantityQA,
    targets: list[dict[str, object]],
    unbound_targets: list[dict[str, object]],
) -> tuple[ProductStructureStagePayload, list[LCIValidationFinding]]:
    expected = {
        str(item["object_id"]): {
            str(record["record_id"])
            for record in item["conflicting_records"]  # type: ignore[index]
        }
        for item in targets
    }
    supplied = {
        item.object_id: set(item.conflicting_record_ids) for item in qa.rewrites
    }
    if supplied != expected:
        return structure, [
            _finding(
                "structure_quantity_qa_scope_invalid",
                "quantity QA must resolve exactly the frozen object/record targets",
            )
        ]
    expected_unbound = {str(item["object_id"]) for item in unbound_targets}
    # A keep_unknown rewrite already names the authoritative conflicting E
    # records. The service can add their reverse link and canonical quantity
    # field deterministically, so a duplicate unknown_binding is optional.
    keep_unknown_targets = {
        item.object_id for item in qa.rewrites if item.resolution == "keep_unknown"
    }
    supplied_unbound = {item.object_id for item in qa.unknown_bindings}
    if not expected_unbound <= supplied_unbound or not supplied_unbound <= (
        expected_unbound | keep_unknown_targets
    ):
        return structure, [
            _finding(
                "structure_quantity_qa_scope_invalid",
                "quantity QA must bind every frozen UNKNOWN quantity target",
                *(expected_unbound | supplied_unbound),
            )
        ]
    rewrites = {item.object_id: item for item in qa.rewrites}
    nodes: list[ProductStructureNode] = []
    records = list(structure.assumptions_or_unknowns)
    for node in structure.product_structure:
        rewrite = rewrites.get(node.node_id)
        if rewrite is None:
            nodes.append(node)
            continue
        if rewrite.resolution == "keep_unknown":
            nodes.append(
                ProductStructureNode.model_validate(
                    {
                        **node.model_dump(mode="json", exclude_none=True),
                        "retained_quantity": QuantityState(state="unknown").model_dump(
                            mode="json"
                        ),
                    }
                )
            )
            updated_records: list[AssumptionOrUnknown] = []
            for record in records:
                if record.record_id not in rewrite.conflicting_record_ids:
                    updated_records.append(record)
                    continue
                payload = record.model_dump(mode="json", exclude_none=True)
                payload["unresolved_fields"] = sorted(
                    {*record.unresolved_fields, "quantity"}
                )
                updated_records.append(AssumptionOrUnknown.model_validate(payload))
            records = updated_records
            continue
        if (
            node.retained_quantity is None
            or node.retained_quantity.derivation_evidence_id is None
        ):
            return structure, [
                _finding(
                    "structure_quantity_qa_numeric_evidence_missing",
                    "keep_numeric requires an existing visible derivation evidence ID",
                    node.node_id,
                )
            ]
        nodes.append(node)
        updated_records: list[AssumptionOrUnknown] = []
        for record in records:
            if record.record_id not in rewrite.conflicting_record_ids:
                updated_records.append(record)
                continue
            remaining = [
                item for item in record.affected_object_ids if item != node.node_id
            ]
            payload = record.model_dump(mode="json", exclude_none=True)
            payload["affected_object_ids"] = remaining
            if not remaining:
                payload["scope"] = UncertaintyScope.TASK_GLOBAL.value
            updated_records.append(AssumptionOrUnknown.model_validate(payload))
        records = updated_records
    node_map = {item.node_id: item for item in nodes}
    existing_record_ids = {item.record_id for item in records}
    for binding in qa.unknown_bindings:
        node = node_map.get(binding.object_id)
        if (
            node is None
            or node.retained_quantity is None
            or node.retained_quantity.state != QuantityStatus.UNKNOWN
        ):
            return structure, [
                _finding(
                    "structure_quantity_qa_unknown_binding_invalid",
                    "unknown binding must target one listed UNKNOWN quantity and use "
                    "a new E record ID",
                    binding.object_id,
                    binding.record_id,
                )
            ]
        if binding.record_id in existing_record_ids:
            rewrite = rewrites.get(binding.object_id)
            record_index = next(
                (
                    index
                    for index, record in enumerate(records)
                    if record.record_id == binding.record_id
                ),
                None,
            )
            if (
                rewrite is None
                or rewrite.resolution != "keep_unknown"
                or binding.record_id not in rewrite.conflicting_record_ids
                or record_index is None
                or binding.object_id
                not in records[record_index].affected_object_ids
            ):
                return structure, [
                    _finding(
                        "structure_quantity_qa_unknown_binding_invalid",
                        "an existing E record may be reused only when the model "
                        "explicitly keeps UNKNOWN for that same conflict",
                        binding.object_id,
                        binding.record_id,
                    )
                ]
            payload = records[record_index].model_dump(mode="json", exclude_none=True)
            payload["unresolved_fields"] = sorted(
                {*payload.get("unresolved_fields", []), "quantity"}
            )
            records[record_index] = AssumptionOrUnknown.model_validate(payload)
            continue
        records.append(
            AssumptionOrUnknown(
                record_id=binding.record_id,
                record_type=binding.record_type,
                scope=UncertaintyScope.OBJECT,
                statement=binding.statement,
                affected_object_ids=[binding.object_id],
                unresolved_fields=binding.unresolved_fields,
                evidence_ids=list(node.evidence_ids),
            )
        )
        existing_record_ids.add(binding.record_id)
    try:
        return (
            ProductStructureStagePayload(
                product_structure=nodes,
                relations=structure.relations,
                assumptions_or_unknowns=records,
            ),
            [],
        )
    except ValidationError as exc:
        return structure, [
            _finding(
                "structure_quantity_qa_result_invalid",
                _compact_validation_error(exc),
            )
        ]


def _structure_stop_targets(
    structure: ProductStructureStagePayload,
    findings: list[LCIValidationFinding],
) -> list[dict[str, object]]:
    missing_ids = {
        target_id
        for finding in findings
        if finding.code == "missing_structure_stop"
        for target_id in finding.target_ids
    }
    return [
        {
            "object_id": node.node_id,
            "object_name": node.name,
            "node_type": node.node_type.value,
            "evidence_ids": node.evidence_ids,
        }
        for node in structure.product_structure
        if node.node_id in missing_ids
    ]


def _apply_structure_stop_qa(
    structure: ProductStructureStagePayload,
    qa: ProductStructureStopQA,
    targets: list[dict[str, object]],
) -> tuple[ProductStructureStagePayload, list[LCIValidationFinding]]:
    expected_ids = {str(item["object_id"]) for item in targets}
    supplied_ids = {item.object_id for item in qa.stops}
    if supplied_ids != expected_ids:
        return structure, [
            _finding(
                "structure_stop_qa_scope_invalid",
                "structure-stop QA must cover exactly the frozen terminal targets",
            )
        ]
    node_map = {item.node_id: item for item in structure.product_structure}
    records = list(structure.assumptions_or_unknowns)
    existing_record_ids = {item.record_id for item in records}
    for stop in qa.stops:
        node = node_map[stop.object_id]
        if not node.evidence_ids:
            return structure, [
                _finding(
                    "structure_stop_qa_evidence_missing",
                    "structure-stop target has no visible evidence citation",
                    stop.object_id,
                )
            ]
        record_id = make_stable_id(
            "unc",
            "structure_stop",
            stop.object_id,
            stop.stop_reason,
            stop.statement,
        )
        if record_id in existing_record_ids:
            return structure, [
                _finding(
                    "structure_stop_qa_duplicate_record",
                    "structure-stop QA duplicates an existing E record",
                    stop.object_id,
                )
            ]
        records.append(
            AssumptionOrUnknown(
                record_id=record_id,
                record_type=UncertaintyRecordType.STRUCTURE_STOP,
                scope=UncertaintyScope.OBJECT,
                statement=stop.statement,
                affected_object_ids=[stop.object_id],
                stop_reason=stop.stop_reason,
                evidence_ids=sorted(node.evidence_ids),
            )
        )
        existing_record_ids.add(record_id)
    return (
        ProductStructureStagePayload(
            product_structure=structure.product_structure,
            relations=structure.relations,
            assumptions_or_unknowns=records,
        ),
        [],
    )


def _bind_interface_backlinks(
    *,
    foreground_processes: list,
    exchanges: list,
    relations: list[LCIRelation],
    activity_descriptors: list,
) -> tuple[list, list]:
    """Derive reciprocal interface pointers from their single graph authority."""

    descriptor_ids_by_exchange: dict[str, list[str]] = {}
    for descriptor in activity_descriptors:
        descriptor_ids_by_exchange.setdefault(descriptor.source_exchange_id, []).append(
            descriptor.descriptor_id
        )
    rewritten_exchanges = []
    for exchange in exchanges:
        descriptor_ids = descriptor_ids_by_exchange.get(exchange.exchange_id, [])
        if len(descriptor_ids) != 1:
            rewritten_exchanges.append(exchange)
            continue
        payload = exchange.model_dump(mode="json", exclude_none=True)
        payload["future_activity_descriptor_id"] = descriptor_ids[0]
        rewritten_exchanges.append(type(exchange).model_validate(payload))

    exchange_map = {item.exchange_id: item for item in rewritten_exchanges}
    producers: dict[str, set[str]] = {}
    for relation in relations:
        if relation.relation_type != RelationType.OUTPUT_OF:
            continue
        if relation.subject_id not in exchange_map:
            continue
        producers.setdefault(relation.subject_id, set()).add(relation.object_id)
    reference_by_process: dict[str, list[str]] = {}
    for exchange_id, producer_ids in producers.items():
        exchange = exchange_map[exchange_id]
        if exchange.flow_category != FlowCategory.REFERENCE_PRODUCT:
            continue
        if len(producer_ids) == 1:
            producer_id = next(iter(producer_ids))
            reference_by_process.setdefault(producer_id, []).append(exchange_id)
    rewritten_processes = []
    for process in foreground_processes:
        reference_ids = reference_by_process.get(process.node_id, [])
        if len(reference_ids) != 1:
            rewritten_processes.append(process)
            continue
        payload = process.model_dump(mode="json", exclude_none=True)
        payload["reference_output_exchange_id"] = reference_ids[0]
        rewritten_processes.append(type(process).model_validate(payload))
    return rewritten_processes, rewritten_exchanges


def _apply_inventory_interface_qa(
    *,
    qa: InventoryInterfaceLocalQA,
    product_structure: list[ProductStructureNode],
    foreground_processes: list,
    exchanges: list,
    relations: list[LCIRelation],
    findings: list[LCIValidationFinding],
) -> tuple[list[LCIRelation], list[LCIValidationFinding]]:
    node_map = {item.node_id: item for item in product_structure}
    process_map = {item.node_id: item for item in foreground_processes}
    exchange_map = {item.exchange_id: item for item in exchanges}
    relation_map = {item.relation_id: item for item in relations}
    target_ids = {
        target_id
        for finding in findings
        if finding.code in _INVENTORY_INTERFACE_QA_CODES
        for target_id in finding.target_ids
    }
    errors: list[LCIValidationFinding] = []
    removed_ids: set[str] = set()
    producer_counts: dict[str, int] = {}
    for item in relations:
        if item.relation_type == RelationType.OUTPUT_OF:
            producer_counts[item.subject_id] = (
                producer_counts.get(item.subject_id, 0) + 1
            )
    replacement_producers = {
        item.subject_id
        for item in qa.relation_additions
        if item.relation_type == RelationType.OUTPUT_OF
    }
    for removal in qa.relation_removals:
        relation = relation_map.get(removal.relation_id)
        if (
            relation is None
            or relation.relation_type
            not in {
                RelationType.INPUT_TO,
                RelationType.OUTPUT_OF,
                RelationType.DERIVED_FROM,
            }
            or not ({relation.subject_id, relation.object_id} & target_ids)
        ):
            errors.append(
                _finding(
                    "inventory_interface_qa_scope_invalid",
                    "relation removal is outside the frozen interface findings",
                    removal.relation_id,
                )
            )
            continue
        exchange = exchange_map.get(relation.subject_id)
        if (
            relation.relation_type == RelationType.OUTPUT_OF
            and exchange is not None
            and exchange.system_boundary_role
            in {BoundaryRole.INTERNAL, BoundaryRole.OUTPUT}
            and producer_counts.get(relation.subject_id, 0) == 1
            and relation.subject_id not in replacement_producers
        ):
            # A downstream connection needs a consumer in addition to its
            # producer. Preserve the sole producer as a deterministic graph
            # invariant while still applying the model's safe additions.
            continue
        removed_ids.add(removal.relation_id)

    rewritten = [item for item in relations if item.relation_id not in removed_ids]
    existing_edges = {
        (item.relation_type, item.subject_id, item.object_id) for item in rewritten
    }
    for addition in qa.relation_additions:
        if not ({addition.subject_id, addition.object_id} & target_ids):
            errors.append(
                _finding(
                    "inventory_interface_qa_scope_invalid",
                    "relation addition is outside the frozen interface findings",
                    addition.subject_id,
                    addition.object_id,
                )
            )
            continue
        subject = None
        target = None
        if addition.relation_type in {RelationType.INPUT_TO, RelationType.OUTPUT_OF}:
            subject = exchange_map.get(addition.subject_id)
            target = process_map.get(addition.object_id)
        elif addition.relation_type == RelationType.DERIVED_FROM:
            subject = node_map.get(addition.subject_id)
            target = exchange_map.get(addition.object_id)
            if subject is not None and subject.node_type != ProductStructureKind.PRODUCT:
                subject = None
            if target is not None and target.flow_category != FlowCategory.REFERENCE_PRODUCT:
                target = None
        if subject is None or target is None:
            errors.append(
                _finding(
                    "inventory_interface_qa_endpoint_invalid",
                    "relation addition has incompatible existing endpoint types",
                    addition.subject_id,
                    addition.object_id,
                )
            )
            continue
        edge = (addition.relation_type, addition.subject_id, addition.object_id)
        if edge in existing_edges:
            errors.append(
                _finding(
                    "inventory_interface_qa_duplicate_relation",
                    "relation addition duplicates an existing graph edge",
                    addition.subject_id,
                    addition.object_id,
                )
            )
            continue
        shared_evidence = sorted(set(subject.evidence_ids) & set(target.evidence_ids))
        if not shared_evidence:
            errors.append(
                _finding(
                    "inventory_interface_qa_relation_evidence_missing",
                    "relation endpoints do not share visible evidence",
                    addition.subject_id,
                    addition.object_id,
                )
            )
            continue
        rewritten.append(
            LCIRelation(
                relation_id=make_relation_id(
                    addition.relation_type.value,
                    addition.subject_id,
                    addition.object_id,
                ),
                relation_type=addition.relation_type,
                subject_id=addition.subject_id,
                object_id=addition.object_id,
                evidence_ids=shared_evidence,
                rationale=addition.rationale,
            )
        )
        existing_edges.add(edge)
    return (relations, errors) if errors else (rewritten, [])


def _normalized_statement(value: str) -> str:
    return " ".join(value.casefold().split())


def _uncertainty_record_matches_exchange(
    record: AssumptionOrUnknown,
    exchange,
) -> bool:
    """Require a visible lexical category link before extending an E record."""

    text = _normalized_statement(record.statement)
    ignored = {
        "input",
        "output",
        "process",
        "material",
        "unknown",
        "quantity",
        "quantities",
    }
    tokens = {
        token
        for token in re.findall(
            r"[a-z0-9]+",
            f"{exchange.name} {exchange.flow_category.value}".casefold(),
        )
        if len(token) >= 4 and token not in ignored
    }
    return any(token in text for token in tokens)


def _apply_final_graph_qa(
    *,
    qa: FinalGraphLocalQA,
    evidence: FrozenLCIEvidenceBundle,
    product_structure: list[ProductStructureNode],
    foreground_processes: list,
    exchanges: list,
    relations: list[LCIRelation],
    evidence_and_uncertainty: EvidenceAndUncertainty,
    findings: list[LCIValidationFinding],
) -> tuple[
    list[ProductStructureNode],
    list,
    list[LCIRelation],
    EvidenceAndUncertainty,
    list[LCIValidationFinding],
]:
    exchange_map = {item.exchange_id: item for item in exchanges}
    process_map = {item.node_id: item for item in foreground_processes}
    node_map = {item.node_id: item for item in product_structure}
    object_map = {**node_map, **process_map, **exchange_map}
    repair_target_ids = {
        target_id
        for finding in findings
        if finding.code in _FINAL_GRAPH_QA_CODES
        for target_id in finding.target_ids
    }
    errors: list[LCIValidationFinding] = []

    rewritten_exchanges = dict(exchange_map)
    for rewrite in qa.boundary_rewrites:
        exchange = exchange_map.get(rewrite.exchange_id)
        if exchange is None or rewrite.exchange_id not in repair_target_ids:
            errors.append(
                _finding(
                    "final_graph_qa_scope_invalid",
                    "boundary rewrite targets an exchange outside the frozen findings",
                    rewrite.exchange_id,
                )
            )
            continue
        payload = exchange.model_dump(mode="json", exclude_none=True)
        payload["system_boundary_role"] = rewrite.replacement_role.value
        try:
            rewritten_exchanges[rewrite.exchange_id] = type(exchange).model_validate(
                payload
            )
        except ValidationError as exc:
            errors.append(
                _finding(
                    "final_graph_qa_boundary_invalid",
                    _compact_validation_error(exc),
                    rewrite.exchange_id,
                )
            )

    for rewrite in qa.unit_rewrites:
        exchange = rewritten_exchanges.get(rewrite.exchange_id)
        if exchange is None or rewrite.exchange_id not in repair_target_ids:
            errors.append(
                _finding(
                    "final_graph_qa_scope_invalid",
                    "unit rewrite targets an exchange outside the frozen findings",
                    rewrite.exchange_id,
                )
            )
            continue
        current_unit = (exchange.quantity.unit or "").strip().casefold()
        expected_unit = _SAFE_UNIT_ALIAS_REWRITES.get(current_unit)
        if expected_unit != rewrite.replacement_unit.strip().casefold():
            errors.append(
                _finding(
                    "final_graph_qa_unsafe_unit_rewrite",
                    "unit rewrite is not a frozen quantity-preserving alias",
                    rewrite.exchange_id,
                )
            )
            continue
        payload = exchange.model_dump(mode="json", exclude_none=True)
        payload["quantity"] = {
            **exchange.quantity.model_dump(mode="json", exclude_none=True),
            "unit": expected_unit,
        }
        try:
            rewritten_exchanges[rewrite.exchange_id] = type(exchange).model_validate(
                payload
            )
        except ValidationError as exc:
            errors.append(
                _finding(
                    "final_graph_qa_unit_invalid",
                    _compact_validation_error(exc),
                    rewrite.exchange_id,
                )
            )

    relation_map = {item.relation_id: item for item in relations}
    removed_relation_ids: set[str] = set()
    for removal in qa.relation_removals:
        relation = relation_map.get(removal.relation_id)
        if (
            relation is None
            or relation.relation_type
            not in {RelationType.INPUT_TO, RelationType.OUTPUT_OF}
            or not ({relation.subject_id, relation.object_id} & repair_target_ids)
        ):
            errors.append(
                _finding(
                    "final_graph_qa_scope_invalid",
                    "relation removal is outside the frozen endpoint findings",
                    removal.relation_id,
                )
            )
            continue
        removed_relation_ids.add(removal.relation_id)
    rewritten_relations = [
        item for item in relations if item.relation_id not in removed_relation_ids
    ]
    existing_edges = {
        (item.relation_type, item.subject_id, item.object_id)
        for item in rewritten_relations
    }
    for addition in qa.relation_additions:
        exchange = rewritten_exchanges.get(addition.exchange_id)
        process = process_map.get(addition.process_id)
        if (
            exchange is None
            or process is None
            or addition.exchange_id not in repair_target_ids
        ):
            errors.append(
                _finding(
                    "final_graph_qa_scope_invalid",
                    "relation addition must join a targeted exchange to an existing process",
                    addition.exchange_id,
                    addition.process_id,
                )
            )
            continue
        edge = (addition.relation_type, addition.exchange_id, addition.process_id)
        if edge in existing_edges:
            errors.append(
                _finding(
                    "final_graph_qa_duplicate_relation",
                    "relation addition duplicates an existing graph edge",
                    addition.exchange_id,
                    addition.process_id,
                )
            )
            continue
        shared_evidence = sorted(
            set(exchange.evidence_ids) & set(process.evidence_ids)
        )
        if not shared_evidence:
            errors.append(
                _finding(
                    "final_graph_qa_relation_evidence_missing",
                    "relation endpoints do not share visible evidence",
                    addition.exchange_id,
                    addition.process_id,
                )
            )
            continue
        rewritten_relations.append(
            LCIRelation(
                relation_id=make_relation_id(
                    addition.relation_type.value,
                    addition.exchange_id,
                    addition.process_id,
                ),
                relation_type=addition.relation_type,
                subject_id=addition.exchange_id,
                object_id=addition.process_id,
                evidence_ids=shared_evidence,
                rationale=addition.rationale,
            )
        )
        existing_edges.add(edge)

    rewritten_nodes = dict(node_map)
    quantity_authority_candidates: dict[str, set[str]] = {}
    for finding in findings:
        if finding.code not in {
            "ambiguous_retained_exchange",
            "duplicate_quantity_authority",
        }:
            continue
        nodes = [item for item in finding.target_ids if item in node_map]
        candidates = {item for item in finding.target_ids if item in exchange_map}
        for node_id in nodes:
            quantity_authority_candidates.setdefault(node_id, set()).update(candidates)
    duplicate_pairs = {
        (node_id, exchange_id)
        for finding in findings
        if finding.code == "duplicate_quantity_authority"
        for node_id in finding.target_ids
        for exchange_id in finding.target_ids
        if node_id in node_map and exchange_id in exchange_map
    }
    for rewrite in qa.quantity_authority_rewrites:
        pair = (rewrite.product_node_id, rewrite.exchange_id)
        node = node_map.get(rewrite.product_node_id)
        candidates = quantity_authority_candidates.get(rewrite.product_node_id, set())
        if node is None or rewrite.exchange_id not in candidates:
            errors.append(
                _finding(
                    "final_graph_qa_scope_invalid",
                    "quantity-authority rewrite is outside the frozen candidate set",
                    rewrite.product_node_id,
                    rewrite.exchange_id,
                )
            )
            continue
        if not any(
            item.relation_type == RelationType.DERIVED_FROM
            and item.subject_id == rewrite.product_node_id
            and item.object_id == rewrite.exchange_id
            for item in rewritten_relations
        ):
            errors.append(
                _finding(
                    "final_graph_qa_quantity_bridge_missing",
                    "exchange authority requires an existing derived_from bridge",
                    rewrite.product_node_id,
                    rewrite.exchange_id,
                )
            )
            continue
        # The QA worker chooses the authority; the service performs the only
        # permitted graph edit.  This removes competing A->C bridges for the
        # same A node without changing any quantity, evidence, or endpoint
        # outside the frozen ambiguity finding.
        rewritten_relations = [
            item
            for item in rewritten_relations
            if not (
                item.relation_type == RelationType.DERIVED_FROM
                and item.subject_id == rewrite.product_node_id
                and item.object_id != rewrite.exchange_id
            )
        ]
        payload = node.model_dump(mode="json", exclude_none=True)
        if pair in duplicate_pairs or node.retained_quantity is not None:
            payload.pop("retained_quantity", None)
        payload.pop("retained_exchange_id", None)
        rewritten_nodes[rewrite.product_node_id] = ProductStructureNode.model_validate(
            payload
        )

    records = list(evidence_and_uncertainty.assumptions_or_unknowns)
    unbound_targets = {
        target_id
        for finding in findings
        if finding.code == "unbound_unknown_quantity"
        for target_id in finding.target_ids
        if target_id in exchange_map
    }
    disclosure_covered_targets = {
        object_id
        for binding in qa.disclosure_bindings
        if binding.disclosure_kind == "missing_information"
        and any(
            marker in field.casefold()
            for field in binding.unresolved_fields
            for marker in ("quantity", "amount", "mass", "weight", "volume")
        )
        for object_id in binding.affected_object_ids
        if object_id in unbound_targets
    }
    unbound_targets -= disclosure_covered_targets
    uncertainty_bindings = {
        item.exchange_id: item for item in qa.uncertainty_bindings
    }
    if set(uncertainty_bindings) != unbound_targets:
        errors.append(
            _finding(
                "final_graph_qa_uncertainty_binding_incomplete",
                "final QA must bind every targeted unknown exchange exactly once",
                *sorted(unbound_targets | set(uncertainty_bindings)),
            )
        )
    record_updates: dict[str, tuple[set[str], set[str]]] = {}
    record_map = {item.record_id: item for item in records}
    for exchange_id, binding in uncertainty_bindings.items():
        exchange = exchange_map.get(exchange_id)
        record = record_map.get(binding.record_id)
        if (
            exchange_id not in unbound_targets
            or exchange is None
            or exchange.quantity.state != QuantityStatus.UNKNOWN
            or record is None
            or record.scope != UncertaintyScope.OBJECT
            or record.record_type
            not in {UncertaintyRecordType.UNKNOWN, UncertaintyRecordType.DATA_GAP}
            or not (set(exchange.evidence_ids) & set(record.evidence_ids))
            or not _uncertainty_record_matches_exchange(record, exchange)
        ):
            errors.append(
                _finding(
                    "final_graph_qa_uncertainty_binding_invalid",
                    "uncertainty binding must reuse a matching visible E record for "
                    "the targeted unknown exchange",
                    exchange_id,
                    binding.record_id,
                )
            )
            continue
        affected, fields = record_updates.setdefault(binding.record_id, (set(), set()))
        affected.add(exchange_id)
        fields.update(binding.unresolved_fields)
    if record_updates:
        rewritten_records: list[AssumptionOrUnknown] = []
        for record in records:
            update = record_updates.get(record.record_id)
            if update is None:
                rewritten_records.append(record)
                continue
            affected, fields = update
            payload = record.model_dump(mode="json", exclude_none=True)
            payload["affected_object_ids"] = sorted(
                set(record.affected_object_ids) | affected
            )
            payload["unresolved_fields"] = sorted(
                set(record.unresolved_fields) | fields
            )
            rewritten_records.append(AssumptionOrUnknown.model_validate(payload))
        records = rewritten_records
    disclosures = {
        "conflict": {
            _normalized_statement(item): item for item in evidence.disclosed_conflicts
        },
        "missing_information": {
            _normalized_statement(item): item
            for item in evidence.disclosed_missing_information
        },
    }
    for binding in qa.disclosure_bindings:
        normalized = _normalized_statement(binding.statement)
        exact_statement = disclosures[binding.disclosure_kind].get(normalized)
        is_task_global = binding.scope == UncertaintyScope.TASK_GLOBAL
        if exact_statement is None or (
            not is_task_global
            and any(item not in object_map for item in binding.affected_object_ids)
        ) or (is_task_global and binding.affected_object_ids):
            errors.append(
                _finding(
                    "final_graph_qa_disclosure_scope_invalid",
                    "disclosure binding must use an exact frozen statement and a valid object/global scope",
                    *binding.affected_object_ids,
                )
            )
            continue
        record_type = (
            UncertaintyRecordType.CONFLICT
            if binding.disclosure_kind == "conflict"
            else UncertaintyRecordType.DATA_GAP
        )
        records = [
            item
            for item in records
            if not (
                item.record_type == record_type
                and _normalized_statement(item.statement) == normalized
            )
        ]
        evidence_ids = sorted(
            {
                evidence_id
                for object_id in binding.affected_object_ids
                for evidence_id in object_map[object_id].evidence_ids
            }
        )
        if not is_task_global and not evidence_ids:
            errors.append(
                _finding(
                    "final_graph_qa_disclosure_evidence_missing",
                    "bound disclosure objects have no visible evidence citation",
                    *binding.affected_object_ids,
                )
            )
            continue
        records.append(
            AssumptionOrUnknown(
                record_id=make_stable_id(
                    "unc",
                    binding.disclosure_kind,
                    binding.scope.value,
                    exact_statement,
                    *sorted(binding.affected_object_ids),
                ),
                record_type=record_type,
                scope=binding.scope,
                statement=exact_statement,
                affected_object_ids=sorted(binding.affected_object_ids),
                unresolved_fields=binding.unresolved_fields,
                evidence_ids=evidence_ids,
            )
        )

    if errors:
        return (
            product_structure,
            exchanges,
            relations,
            evidence_and_uncertainty,
            errors,
        )
    return (
        list(rewritten_nodes.values()),
        [rewritten_exchanges[item.exchange_id] for item in exchanges],
        rewritten_relations,
        EvidenceAndUncertainty(
            evidence_references=evidence_and_uncertainty.evidence_references,
            assumptions_or_unknowns=records,
        ),
        [],
    )


def _canonicalize_candidate(
    *,
    scope_id: str,
    product_structure: list,
    foreground_processes: list,
    exchanges: list,
    relations: list[LCIRelation],
    evidence_and_uncertainty: EvidenceAndUncertainty,
    activity_descriptors: list,
) -> tuple[CanonicalLCIGraph | None, list[LCIValidationFinding]]:
    try:
        return (
            canonicalize_lci_graph(
                scope_id=scope_id,
                product_structure=product_structure,
                foreground_processes=foreground_processes,
                exchanges=exchanges,
                relations=relations,
                evidence_and_uncertainty=evidence_and_uncertainty,
                activity_descriptors=activity_descriptors,
            ),
            [],
        )
    except LCICanonicalizationError as exc:
        return None, [_finding(exc.code, str(exc), *exc.identifiers)]


def _inventory_structure_rewrite_findings(
    drafts: list[LCIRelationDraft],
    structure_ids: set[str],
) -> list[LCIValidationFinding]:
    return [
        _finding(
            "inventory_rewrites_product_structure",
            "inventory stage cannot add an equivalent_to edge between accepted "
            "product-structure nodes",
            draft.subject_id,
            draft.object_id,
        )
        for draft in drafts
        if draft.relation_type == RelationType.EQUIVALENT_TO
        and draft.subject_id in structure_ids
        and draft.object_id in structure_ids
    ]


def _bind_retained_exchange_pointers(
    product_structure: list[ProductStructureNode],
    relations: list[LCIRelation],
) -> tuple[list[ProductStructureNode], list[LCIValidationFinding]]:
    """Bind an unambiguous A node to its C ledger entry after stage two."""

    derived_targets: dict[str, set[str]] = {}
    for relation in relations:
        if relation.relation_type == RelationType.DERIVED_FROM:
            derived_targets.setdefault(relation.subject_id, set()).add(
                relation.object_id
            )
    findings: list[LCIValidationFinding] = []
    bound: list[ProductStructureNode] = []
    for node in product_structure:
        targets = sorted(derived_targets.get(node.node_id, set()))
        if len(targets) > 1:
            findings.append(
                _finding(
                    "ambiguous_retained_exchange",
                    "one product-structure node cannot bind multiple retained exchange "
                    "quantity authorities",
                    node.node_id,
                    *targets,
                )
            )
        if targets and node.retained_quantity is not None:
            findings.append(
                _finding(
                    "duplicate_quantity_authority",
                    "retained_quantity and a derived_from exchange cannot both be "
                    "authoritative for one product-structure node",
                    node.node_id,
                    *targets,
                )
            )
        if len(targets) == 1 and node.retained_quantity is None:
            node = node.model_copy(update={"retained_exchange_id": targets[0]})
        bound.append(node)
    return bound, findings


def _merge_uncertainty_records(
    records: list[AssumptionOrUnknown],
) -> tuple[list[AssumptionOrUnknown], list[LCIValidationFinding]]:
    accepted: dict[str, AssumptionOrUnknown] = {}
    findings: list[LCIValidationFinding] = []
    for record in records:
        existing = accepted.get(record.record_id)
        if existing is None:
            accepted[record.record_id] = record
            continue
        if existing != record:
            findings.append(
                _finding(
                    "conflicting_uncertainty_record",
                    "the same E record_id contains conflicting content",
                    record.record_id,
                )
            )
        else:
            findings.append(
                _finding(
                    "duplicate_uncertainty_record",
                    "identical E record was returned by both stages and was de-duplicated",
                    record.record_id,
                    severity=LCIValidationSeverity.WARNING,
                )
            )
    return list(accepted.values()), findings


def _budget_interruption_findings(
    records: list[AssumptionOrUnknown],
) -> list[LCIValidationFinding]:
    return [
        _finding(
            "budget_interruption",
            "construction stopped at an explicit runtime budget interruption",
            record.record_id,
            severity=LCIValidationSeverity.WARNING,
        )
        for record in records
        if record.record_type == UncertaintyRecordType.BUDGET_INTERRUPTION
    ]


def _request_findings(
    request: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    if request.case_id != evidence.case_id:
        findings.append(
            _finding(
                "evidence_case_mismatch",
                "task and frozen evidence bundle use different case IDs",
                request.case_id,
                evidence.case_id,
            )
        )
    if request.evidence_manifest_id != evidence.bundle_id:
        findings.append(
            _finding(
                "evidence_manifest_mismatch",
                "task evidence_manifest_id does not match the supplied frozen bundle",
                request.evidence_manifest_id,
                evidence.bundle_id,
            )
        )
    return findings


def _prompts_fit(
    system_prompt: str, user_prompt: str, policy: ForegroundLCIPolicy
) -> bool:
    return len(system_prompt) + len(user_prompt) <= policy.max_prompt_characters


def _parse_json_object(raw_response: str) -> tuple[dict[str, Any] | None, str | None]:
    candidate = raw_response.strip()
    fence = _JSON_FENCE.fullmatch(candidate)
    if fence:
        candidate = fence.group(1).strip()
    if not candidate:
        return None, "empty provider response"
    try:
        parsed = json.loads(candidate, object_pairs_hook=_strict_json_object)
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
    except (ValueError, RecursionError) as exc:
        return None, f"invalid JSON value: {exc}"
    if not isinstance(parsed, dict):
        return None, "provider response must be one JSON object"
    return parsed, None


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _call_audit(
    *,
    stage: LCIBuildStage,
    attempt: int,
    response: LCIModelResponse,
    system_prompt: str,
    user_prompt: str,
    parse_status: str,
    error_stage: LCIBuildStage | None = None,
    error_message: str | None = None,
    retry_allowed: bool = False,
) -> LCIModelCallAudit:
    return LCIModelCallAudit(
        call_id=make_stable_id(
            "call", stage.value, str(attempt), _hash_text(response.raw_response)
        ),
        stage=stage,
        attempt=attempt,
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
        raw_response=response.raw_response,
        raw_response_hash=_hash_text(response.raw_response),
        system_prompt_hash=_hash_text(system_prompt),
        user_prompt_hash=_hash_text(user_prompt),
        parse_status=parse_status,
        error_stage=error_stage,
        error_message=(
            _bounded_audit_message(error_message)
            if error_message is not None
            else None
        ),
        retry_allowed=retry_allowed,
    )


def _failed_call_audit(
    *,
    stage: LCIBuildStage,
    attempt: int,
    policy: ForegroundLCIPolicy,
    system_prompt: str,
    user_prompt: str,
    error_stage: LCIBuildStage,
    error_message: str,
    latency_ms: int,
    retry_allowed: bool,
) -> LCIModelCallAudit:
    response = LCIModelResponse(
        raw_response="",
        provider=policy.provider,
        requested_model=policy.requested_model,
        response_model=policy.requested_model,
        finish_reason="provider_error",
        latency_ms=latency_ms,
    )
    return _call_audit(
        stage=stage,
        attempt=attempt,
        response=response,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        parse_status="failed",
        error_stage=error_stage,
        error_message=error_message,
        retry_allowed=retry_allowed,
    )


def _final_result(
    *,
    request: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    policy: ForegroundLCIPolicy,
    answer_id: str,
    audit_state: _AuditState,
    status: LCIBuildStatus,
    product_structure: list | None = None,
    foreground_processes: list | None = None,
    exchanges: list | None = None,
    relations: list[LCIRelation] | None = None,
    evidence_and_uncertainty: EvidenceAndUncertainty,
    activity_descriptors: list | None = None,
    findings: list[LCIValidationFinding] | None = None,
) -> ForegroundLCIBuildResult:
    product_structure = product_structure or []
    foreground_processes = foreground_processes or []
    exchanges = exchanges or []
    relations = relations or []
    activity_descriptors = activity_descriptors or []
    findings = _deduplicate_findings(findings or [])
    final_graph, canonical_findings = _canonicalize_candidate(
        scope_id=answer_id,
        product_structure=product_structure,
        foreground_processes=foreground_processes,
        exchanges=exchanges,
        relations=relations,
        evidence_and_uncertainty=evidence_and_uncertainty,
        activity_descriptors=activity_descriptors,
    )
    if final_graph is not None:
        findings = canonicalize_validation_findings(
            findings, final_graph.identifier_map
        )
        product_structure = final_graph.product_structure
        foreground_processes = final_graph.foreground_processes
        exchanges = final_graph.exchanges
        relations = final_graph.relations
        evidence_and_uncertainty = final_graph.evidence_and_uncertainty
        activity_descriptors = final_graph.activity_descriptors
        final_output_hash = canonical_scientific_hash(
            case_id=request.case_id,
            task_id=request.task_id,
            answer_id=answer_id,
            status=status,
            graph=final_graph,
            validation_findings=findings,
        )
    else:
        findings = _deduplicate_findings([*findings, *canonical_findings])
        if status == LCIBuildStatus.COMPLETED:
            status = LCIBuildStatus.INVALID
            audit_state.error_stage = LCIBuildStage.GRAPH_VALIDATION
        # A provider-ID-independent scientific hash cannot be asserted when
        # canonicalization itself fails. Raw provider hashes remain preserved
        # per call; leaving this optional field empty avoids a false fingerprint.
        final_output_hash = None
    finished_at = datetime.now(UTC)
    calls = audit_state.calls
    audit = LCIBuildAudit(
        run_id=audit_state.run_id,
        case_id=request.case_id,
        task_id=request.task_id,
        provider=policy.provider,
        requested_model=policy.requested_model,
        response_models=[item.response_model for item in calls],
        finish_reasons=[item.finish_reason for item in calls],
        started_at=audit_state.started_at,
        finished_at=finished_at,
        model_latency_ms=sum(item.latency_ms for item in calls),
        wall_latency_ms=max(0, round((monotonic() - audit_state.started_clock) * 1000)),
        input_tokens=sum(item.input_tokens for item in calls),
        output_tokens=sum(item.output_tokens for item in calls),
        total_tokens=sum(item.input_tokens + item.output_tokens for item in calls),
        call_count=len(calls),
        cost_usd=round(sum(item.cost_usd for item in calls), 8),
        calls=calls,
        raw_response_hashes=[item.raw_response_hash for item in calls],
        evidence_snapshot_id=evidence.snapshot_id,
        evidence_bundle_hash=evidence.canonical_hash(),
        accessed_paths=[item.relative_path for item in evidence.artifacts],
        error_stage=audit_state.error_stage,
        retry_allowed=any(item.retry_allowed for item in calls),
        final_output_hash=final_output_hash,
    )
    return ForegroundLCIBuildResult(
        case_id=request.case_id,
        task_id=request.task_id,
        answer_id=answer_id,
        status=status,
        product_structure=product_structure,
        foreground_processes=foreground_processes,
        exchanges=exchanges,
        relations=relations,
        evidence_and_uncertainty=evidence_and_uncertainty,
        activity_descriptors=activity_descriptors,
        validation_findings=findings,
        audit=audit,
    )


def _finding(
    code: str,
    message: str,
    *targets: str,
    severity: LCIValidationSeverity = LCIValidationSeverity.ERROR,
) -> LCIValidationFinding:
    return LCIValidationFinding(
        code=code,
        severity=severity,
        target_ids=sorted(set(targets)),
        message=_bounded_audit_message(message),
    )


def _bounded_audit_message(value: str) -> str:
    if len(value) <= _MAX_AUDIT_MESSAGE_CHARACTERS:
        return value
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    suffix = f" ... [truncated; sha256:{digest}]"
    keep = _MAX_AUDIT_MESSAGE_CHARACTERS - len(suffix)
    return value[:keep] + suffix


def _has_errors(findings: list[LCIValidationFinding]) -> bool:
    return any(item.severity == LCIValidationSeverity.ERROR for item in findings)


def _compact_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors(include_url=False)[:10]:
        location = ".".join(str(item) for item in error.get("loc", ())) or "$"
        parts.append(f"{location}: {error.get('msg', 'invalid value')}")
    return "; ".join(parts)


def _hash_text(value: str) -> str:
    return f"sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()}"


def _deduplicate_findings(
    findings: list[LCIValidationFinding],
) -> list[LCIValidationFinding]:
    unique = {
        (item.code, item.severity.value, tuple(item.target_ids), item.message): item
        for item in findings
    }
    return [unique[key] for key in sorted(unique)]


__all__ = ["build_foreground_lci"]
