"""Adaptive dispatch and fail-closed local merging for LCI topologies."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

from agents.foreground_lci.canonicalization import (
    LCICanonicalizationError,
    canonicalize_lci_graph,
    canonicalize_validation_findings,
)
from agents.foreground_lci.contracts import (
    FrozenLCIEvidenceArtifact,
    FrozenLCIEvidenceBundle,
    LCIPromptContext,
    LCIPromptContextBlock,
    LCIValidationFinding,
    LCIValidationSeverity,
)
from agents.foreground_lci.topology_contracts import (
    LCIAgentTopology,
    LCIDispatchAudit,
    LCILocalPatch,
    LCIObjectSummary,
    LCIParentConstraint,
    LCIPatchDisposition,
    LCIPatchMergeAudit,
    LCITopologyExecutionConfig,
    LCIWorkerContext,
)
from agents.foreground_lci.validation import validate_foreground_lci_candidate
from datamodel.schemas.inventory import (
    AssumptionOrUnknown,
    EvidenceAndUncertainty,
    ForegroundLCIAnswer,
    ForegroundLCITask,
    ForegroundProcessNode,
    LCIRelation,
    ProductStructureKind,
    ProductStructureNode,
    RelationType,
    UncertaintyRecordType,
    make_relation_id,
    make_stable_id,
)
from datamodel.schemas.inventory.graph import Exchange
from datamodel.schemas.inventory.serialization import model_sha256


_CROSS_DOMAIN_TERMS = {
    "battery",
    "cell",
    "circuit",
    "controller",
    "electronics",
    "semiconductor",
    "textile",
    "coating",
    "chemical",
    "composite",
    "photovoltaic",
    "turbine",
    "电池",
    "电路",
    "电子",
    "纺织",
    "涂层",
    "化学",
    "复合材料",
}


@dataclass(frozen=True, slots=True)
class LCIMergeBatchOutcome:
    answer: ForegroundLCIAnswer
    findings: list[LCIValidationFinding]
    audits: list[LCIPatchMergeAudit]


def select_lci_worker_contexts(
    *,
    answer: ForegroundLCIAnswer,
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    prompt_context: LCIPromptContext | None,
    config: LCITopologyExecutionConfig,
) -> tuple[list[LCIWorkerContext], list[LCIDispatchAudit]]:
    """Select work by scientific signals rather than by a fixed depth schedule."""

    parent_by_child, children_by_parent = _structure_indexes(answer)
    candidates: list[tuple[int, str, list[str]]] = []
    for node in answer.product_structure:
        if node.node_type == ProductStructureKind.MATERIAL:
            continue
        score, reasons = _dispatch_score(
            node=node,
            answer=answer,
            task=task,
            evidence=evidence,
            children=children_by_parent.get(node.node_id, []),
            config=config,
        )
        candidates.append((score, node.node_id, reasons))
    candidates.sort(key=lambda item: (-item[0], item[1]))

    maximum = min(config.profile.maximum_workers, config.budget.max_worker_calls)
    if config.profile.topology == LCIAgentTopology.SINGLE_AGENT_BOUNDED_SUBAGENT:
        maximum = min(maximum, 1)
    if config.profile.topology == LCIAgentTopology.SINGLE_AGENT_BOUNDED_SUBAGENT:
        selected = [
            (score, parent_id, reasons or ["bounded_worker_diagnostic"])
            for score, parent_id, reasons in candidates[:maximum]
        ]
    else:
        selected = [
            item for item in candidates if item[0] >= config.dispatch_minimum_score
        ][:maximum]

    contexts: list[LCIWorkerContext] = []
    dispatches: list[LCIDispatchAudit] = []
    for index, (score, parent_id, reasons) in enumerate(selected, 1):
        context = _worker_context(
            sequence=index,
            score=score,
            reasons=reasons,
            parent_id=parent_id,
            answer=answer,
            task=task,
            evidence=evidence,
            prompt_context=prompt_context,
            parent_by_child=parent_by_child,
            children_by_parent=children_by_parent,
            max_output_tokens=config.budget.worker_max_output_tokens,
        )
        contexts.append(context)
        dispatches.append(
            LCIDispatchAudit(
                worker_id=context.worker_id,
                parent_id=context.parent_id,
                score=context.dispatch_score,
                reasons=context.dispatch_reasons,
                targeted_evidence_ids=[
                    item.evidence_id for item in context.targeted_evidence
                ],
                targeted_context_ids=[
                    item.context_id for item in context.targeted_knowledge
                ],
            )
        )
    return contexts, dispatches


def make_lci_qa_context(
    *,
    answer: ForegroundLCIAnswer,
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    prompt_context: LCIPromptContext | None,
    config: LCITopologyExecutionConfig,
    max_output_tokens: int,
    sequence: int = 1,
) -> LCIWorkerContext:
    """Build one Gold-blind local QA context around the most uncertain branch."""

    parent_by_child, children_by_parent = _structure_indexes(answer)
    eligible = [
        node
        for node in answer.product_structure
        if node.node_type != ProductStructureKind.MATERIAL
    ] or list(answer.product_structure)
    scored = [
        (
            _dispatch_score(
                node=node,
                answer=answer,
                task=task,
                evidence=evidence,
                children=children_by_parent.get(node.node_id, []),
                config=config,
            )[0],
            node.node_id,
        )
        for node in eligible
    ]
    parent_id = sorted(scored, key=lambda item: (-item[0], item[1]))[0][1]
    return _worker_context(
        sequence=sequence,
        score=max(item[0] for item in scored),
        reasons=["local_gold_blind_qa"],
        parent_id=parent_id,
        answer=answer,
        task=task,
        evidence=evidence,
        prompt_context=prompt_context,
        parent_by_child=parent_by_child,
        children_by_parent=children_by_parent,
        max_output_tokens=max_output_tokens,
        worker_prefix="qa",
    )


def merge_lci_local_patches(
    *,
    answer: ForegroundLCIAnswer,
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    context_patches: Sequence[tuple[LCIWorkerContext, LCILocalPatch]],
    role: Literal["worker", "qa"],
) -> LCIMergeBatchOutcome:
    """Merge add-only patches in stable order and canonicalize once at the end."""

    current = answer
    all_findings: list[LCIValidationFinding] = []
    audits: list[LCIPatchMergeAudit] = []
    ordered = sorted(
        context_patches,
        key=lambda item: (item[0].parent_id, item[0].worker_id),
    )
    for context, patch in ordered:
        current, findings, audit = _merge_one_patch(
            answer=current,
            task=task,
            evidence=evidence,
            context=context,
            patch=patch,
            role=role,
        )
        all_findings.extend(findings)
        audits.append(audit)

    canonical, canonical_findings = _canonicalize_complete_answer(
        answer=current,
        task=task,
        evidence=evidence,
    )
    all_findings.extend(canonical_findings)
    return LCIMergeBatchOutcome(
        answer=canonical or current,
        findings=_unique_findings(all_findings),
        audits=audits,
    )


def _dispatch_score(
    *,
    node: ProductStructureNode,
    answer: ForegroundLCIAnswer,
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    children: list[str],
    config: LCITopologyExecutionConfig,
) -> tuple[int, list[str]]:
    score = 0
    reasons: list[str] = []
    records = answer.evidence_and_uncertainty.assumptions_or_unknowns
    affected = [item for item in records if node.node_id in item.affected_object_ids]
    if any(item.record_type == UncertaintyRecordType.CONFLICT for item in affected):
        score += config.conflict_weight
        reasons.append("evidence_conflict")
    elif any(node.name.casefold() in item.casefold() for item in evidence.disclosed_conflicts):
        score += config.conflict_weight
        reasons.append("evidence_conflict")
    if any(
        item.record_type
        in {
            UncertaintyRecordType.UNKNOWN,
            UncertaintyRecordType.DATA_GAP,
            UncertaintyRecordType.BUDGET_INTERRUPTION,
        }
        for item in affected
    ):
        score += config.low_confidence_weight
        reasons.append("low_confidence_or_gap")
    normalized_name = node.name.casefold()
    if any(term in normalized_name for term in _CROSS_DOMAIN_TERMS):
        score += config.cross_domain_weight
        reasons.append("cross_domain_component")
    if node.node_type in {ProductStructureKind.PRODUCT, ProductStructureKind.SUBSYSTEM}:
        if len(children) >= 3 or not children:
            score += config.complex_subtree_weight
            reasons.append("complex_subtree")

    derived_subjects = {
        item.subject_id
        for item in answer.relations
        if item.relation_type == RelationType.DERIVED_FROM
    }
    process_stages = {
        process.stage.casefold().strip() for process in answer.foreground_processes
    }
    missing_included_stage = bool(task.included_lifecycle_stages) and not all(
        stage.casefold().strip() in process_stages
        for stage in task.included_lifecycle_stages
    )
    if node.node_id not in derived_subjects or (
        node.node_type == ProductStructureKind.PRODUCT and missing_included_stage
    ):
        score += config.missing_process_weight
        reasons.append("important_missing_process_or_exchange")

    if node.stop_decision_ids and reasons == ["complex_subtree"]:
        return 0, []
    return score, reasons


def _worker_context(
    *,
    sequence: int,
    score: int,
    reasons: list[str],
    parent_id: str,
    answer: ForegroundLCIAnswer,
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    prompt_context: LCIPromptContext | None,
    parent_by_child: dict[str, str],
    children_by_parent: dict[str, list[str]],
    max_output_tokens: int,
    worker_prefix: str = "worker",
) -> LCIWorkerContext:
    node_by_id = {item.node_id: item for item in answer.product_structure}
    parent = node_by_id[parent_id]
    path_ids = _ancestor_ids(parent_id, parent_by_child)
    sibling_ids = sorted(
        item
        for item in children_by_parent.get(parent_by_child.get(parent_id, ""), [])
        if item != parent_id
    )
    targeted_evidence = _targeted_evidence(parent, answer, evidence)
    targeted_knowledge = _targeted_knowledge(parent, prompt_context)
    worker_id = make_stable_id(
        "lcw",
        answer.answer_id,
        worker_prefix,
        str(sequence),
        parent_id,
    )
    return LCIWorkerContext(
        worker_id=worker_id,
        parent_id=parent_id,
        dispatch_score=score,
        dispatch_reasons=reasons,
        ancestor_path=[_summary(node_by_id[item], answer) for item in path_ids],
        sibling_summaries=[_summary(node_by_id[item], answer) for item in sibling_ids],
        existing_local_objects=_local_object_summaries(
            parent_id,
            answer,
            children_by_parent,
        ),
        parent_constraint=LCIParentConstraint(
            parent_id=parent_id,
            allowed_object_classes=[
                "product_structure",
                "foreground_process",
                "exchange",
                "descriptor",
            ],
            allowed_product_kinds=_allowed_child_kinds(parent.node_type),
            allowed_relation_types=list(RelationType),
            reference_system=task.reference_system,
            functional_unit=task.functional_unit,
            system_boundary=task.system_boundary,
            boundary_description=task.boundary_description,
            included_lifecycle_stages=task.included_lifecycle_stages,
            excluded_lifecycle_stages=task.excluded_lifecycle_stages,
            geography=task.geography,
            temporal_coverage=task.temporal_coverage,
            allowed_assumptions=task.allowed_assumptions,
            prohibited_assumptions=task.prohibited_assumptions,
        ),
        targeted_evidence=targeted_evidence,
        targeted_knowledge=targeted_knowledge,
        target_product_structure_granularity=(
            task.target_product_structure_granularity
        ),
        target_process_granularity=task.target_process_granularity,
        stop_rules=task.stop_rules,
        max_output_tokens=max_output_tokens,
    )


def _structure_indexes(
    answer: ForegroundLCIAnswer,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    ids = {item.node_id for item in answer.product_structure}
    parent_by_child: dict[str, str] = {}
    children_by_parent: dict[str, list[str]] = defaultdict(list)
    for relation in answer.relations:
        if relation.relation_type not in {
            RelationType.COMPONENT_OF,
            RelationType.MATERIAL_OF,
        }:
            continue
        if relation.subject_id in ids and relation.object_id in ids:
            parent_by_child[relation.subject_id] = relation.object_id
            children_by_parent[relation.object_id].append(relation.subject_id)
    return parent_by_child, {
        key: sorted(value) for key, value in children_by_parent.items()
    }


def _ancestor_ids(node_id: str, parent_by_child: dict[str, str]) -> list[str]:
    reverse = [node_id]
    seen = {node_id}
    while reverse[-1] in parent_by_child:
        parent_id = parent_by_child[reverse[-1]]
        if parent_id in seen:
            break
        seen.add(parent_id)
        reverse.append(parent_id)
    return list(reversed(reverse))


def _summary(node: ProductStructureNode, answer: ForegroundLCIAnswer) -> LCIObjectSummary:
    status = "stopped" if node.stop_decision_ids else "open"
    if node.uncertainty_ids:
        status = "uncertain"
    quantity = None
    if node.retained_quantity is not None:
        quantity = node.retained_quantity.model_dump_json(exclude_none=True)
    elif node.retained_exchange_id is not None:
        quantity = f"exchange:{node.retained_exchange_id}"
    return LCIObjectSummary(
        object_id=node.node_id,
        name=node.name,
        object_class="product_structure",
        subtype=node.node_type.value,
        status=status,
        quantity=quantity,
    )


def _local_object_summaries(
    parent_id: str,
    answer: ForegroundLCIAnswer,
    children_by_parent: dict[str, list[str]],
) -> list[LCIObjectSummary]:
    product_by_id = {item.node_id: item for item in answer.product_structure}
    process_by_id = {item.node_id: item for item in answer.foreground_processes}
    exchange_by_id = {item.exchange_id: item for item in answer.exchanges}
    child_ids = set(children_by_parent.get(parent_id, []))
    structure_scope = child_ids | {parent_id}
    exchange_ids = {
        relation.object_id
        for relation in answer.relations
        if relation.relation_type == RelationType.DERIVED_FROM
        and relation.subject_id in structure_scope
        and relation.object_id in exchange_by_id
    }
    process_ids = {
        relation.object_id
        for relation in answer.relations
        if relation.subject_id in exchange_ids
        and relation.object_id in process_by_id
    }
    exchange_ids.update(
        relation.subject_id
        for relation in answer.relations
        if relation.object_id in process_ids and relation.subject_id in exchange_by_id
    )
    summaries = [
        *(_summary(product_by_id[item], answer) for item in sorted(child_ids)),
        *(_process_summary(process_by_id[item]) for item in sorted(process_ids)),
        *(_exchange_summary(exchange_by_id[item]) for item in sorted(exchange_ids)),
    ]
    return sorted(summaries, key=lambda item: (item.object_class, item.object_id))


def _process_summary(process: ForegroundProcessNode) -> LCIObjectSummary:
    status = "stopped" if process.stop_decision_ids else "open"
    if process.uncertainty_ids:
        status = "uncertain"
    return LCIObjectSummary(
        object_id=process.node_id,
        name=process.name,
        object_class="foreground_process",
        subtype=process.role.value,
        status=status,
        quantity=(
            f"reference_output:{process.reference_output_exchange_id}"
            if process.reference_output_exchange_id
            else None
        ),
    )


def _exchange_summary(exchange: Exchange) -> LCIObjectSummary:
    status = "uncertain" if exchange.uncertainty_ids else "recorded"
    return LCIObjectSummary(
        object_id=exchange.exchange_id,
        name=exchange.name,
        object_class="exchange",
        subtype=exchange.exchange_type.value,
        status=status,
        quantity=exchange.quantity.model_dump_json(exclude_none=True),
    )


def _targeted_evidence(
    parent: ProductStructureNode,
    answer: ForegroundLCIAnswer,
    evidence: FrozenLCIEvidenceBundle,
) -> list[FrozenLCIEvidenceArtifact]:
    uncertainty_by_id = {
        item.record_id: item
        for item in answer.evidence_and_uncertainty.assumptions_or_unknowns
    }
    evidence_ids = set(parent.evidence_ids)
    for record_id in [*parent.uncertainty_ids, *parent.stop_decision_ids]:
        record = uncertainty_by_id.get(record_id)
        if record is not None:
            evidence_ids.update(record.evidence_ids)
    needle = parent.name.casefold()
    return [
        item
        for item in evidence.artifacts
        if item.evidence_id in evidence_ids
        or needle in item.claim.casefold()
        or needle in item.content.casefold()
    ]


def _targeted_knowledge(
    parent: ProductStructureNode,
    prompt_context: LCIPromptContext | None,
) -> list[LCIPromptContextBlock]:
    del parent
    if prompt_context is None:
        return []
    # RAG blocks were already retrieved and frozen for this condition. Do not
    # apply a second lexical filter that could silently remove a relevant
    # process card (for example, "metal forming" for a "product shell").
    return sorted(
        prompt_context.blocks,
        key=lambda item: (item.kind.value, item.context_id),
    )


def _allowed_child_kinds(parent: ProductStructureKind) -> list[ProductStructureKind]:
    if parent == ProductStructureKind.PRODUCT:
        return [
            ProductStructureKind.SUBSYSTEM,
            ProductStructureKind.COMPONENT,
            ProductStructureKind.MATERIAL,
        ]
    if parent == ProductStructureKind.SUBSYSTEM:
        return [
            ProductStructureKind.SUBSYSTEM,
            ProductStructureKind.COMPONENT,
            ProductStructureKind.MATERIAL,
        ]
    if parent == ProductStructureKind.COMPONENT:
        return [ProductStructureKind.COMPONENT, ProductStructureKind.MATERIAL]
    return [ProductStructureKind.MATERIAL]


def _merge_one_patch(
    *,
    answer: ForegroundLCIAnswer,
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    context: LCIWorkerContext,
    patch: LCILocalPatch,
    role: Literal["worker", "qa"],
) -> tuple[ForegroundLCIAnswer, list[LCIValidationFinding], LCIPatchMergeAudit]:
    patch_hash = model_sha256(patch)
    if patch.parent_id != context.parent_id or patch.worker_run_id != context.worker_id:
        findings = [
            _finding(
                "patch_context_mismatch",
                "local patch parent or worker ID differs from its frozen context",
                patch.parent_id,
            )
        ]
        return answer, findings, _merge_audit(
            context, role, LCIPatchDisposition.REJECTED, patch_hash, patch, findings
        )
    if not _patch_has_content(patch):
        return answer, [], _merge_audit(
            context, role, LCIPatchDisposition.EMPTY, patch_hash, patch, []
        )

    scope_findings = _patch_scope_findings(answer, context, patch)
    if _has_errors(scope_findings):
        return answer, scope_findings, _merge_audit(
            context, role, LCIPatchDisposition.REJECTED, patch_hash, patch, scope_findings
        )

    product_structure = list(answer.product_structure)
    records = list(answer.evidence_and_uncertainty.assumptions_or_unknowns)
    normalization_codes: list[str] = []
    if patch.product_structure:
        product_structure, records, reopened = _reopen_parent_structure_stop(
            product_structure,
            records,
            context.parent_id,
        )
        if reopened:
            normalization_codes.append("parent_terminal_stop_reopened")

    relations = [*answer.relations, *_materialize_relations(patch.relations)]
    evidence_section = EvidenceAndUncertainty(
        evidence_references=answer.evidence_and_uncertainty.evidence_references,
        assumptions_or_unknowns=[*records, *patch.assumptions_or_unknowns],
    )
    findings, candidate = validate_foreground_lci_candidate(
        task=task,
        evidence=evidence,
        answer_id=answer.answer_id,
        product_structure=[*product_structure, *patch.product_structure],
        foreground_processes=[
            *answer.foreground_processes,
            *patch.foreground_processes,
        ],
        exchanges=[*answer.exchanges, *patch.exchanges],
        relations=relations,
        evidence_and_uncertainty=evidence_section,
        activity_descriptors=[
            *answer.activity_descriptors,
            *patch.activity_descriptors,
        ],
    )
    if candidate is None or _has_errors(findings):
        return answer, findings, _merge_audit(
            context,
            role,
            LCIPatchDisposition.REJECTED,
            patch_hash,
            patch,
            findings,
            extra_codes=normalization_codes,
        )
    return candidate, findings, _merge_audit(
        context,
        role,
        LCIPatchDisposition.ACCEPTED,
        patch_hash,
        patch,
        findings,
        extra_codes=normalization_codes,
    )


def _patch_scope_findings(
    answer: ForegroundLCIAnswer,
    context: LCIWorkerContext,
    patch: LCILocalPatch,
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    existing_ids = _answer_ids(answer)
    new_by_class = _patch_ids_by_class(patch)
    new_ids = {item for values in new_by_class.values() for item in values}
    repeated = sorted(_repeated_patch_ids(patch))
    if repeated:
        findings.append(
            _finding("duplicate_patch_id", f"patch repeats object IDs: {repeated}")
        )
    overlap = sorted(existing_ids & new_ids)
    if overlap:
        findings.append(
            _finding("protected_object_mutation", f"patch collides with existing IDs: {overlap}")
        )

    disallowed_kinds = sorted(
        {
            item.node_type.value
            for item in patch.product_structure
            if item.node_type not in context.parent_constraint.allowed_product_kinds
        }
    )
    if disallowed_kinds:
        findings.append(
            _finding(
                "out_of_scope_product_kind",
                f"patch contains product kinds outside the parent contract: {disallowed_kinds}",
            )
        )

    allowed_evidence = {item.evidence_id for item in context.targeted_evidence}
    unknown_refs = sorted(set(patch.evidence_refs) - allowed_evidence)
    if unknown_refs:
        findings.append(
            _finding(
                "untargeted_evidence_reference",
                f"patch cites evidence outside its targeted allowlist: {unknown_refs}",
            )
        )
    cited = _patch_cited_evidence(patch)
    undeclared = sorted(cited - set(patch.evidence_refs))
    if undeclared:
        findings.append(
            _finding(
                "undeclared_patch_evidence",
                f"patch object evidence is absent from evidence_refs: {undeclared}",
            )
        )

    allowed_endpoints = new_ids | {context.parent_id}
    existing_relations = {
        (item.relation_type, item.subject_id, item.object_id)
        for item in answer.relations
    }
    for relation in patch.relations:
        if relation.relation_type not in context.parent_constraint.allowed_relation_types:
            findings.append(
                _finding(
                    "out_of_scope_relation_type",
                    "patch relation type is outside the frozen parent contract",
                    relation.subject_id,
                    relation.object_id,
                )
            )
            continue
        endpoints = {relation.subject_id, relation.object_id}
        if not endpoints <= allowed_endpoints:
            findings.append(
                _finding(
                    "out_of_scope_relation_endpoint",
                    "patch relation reaches an ancestor, sibling, or unrelated object",
                    relation.subject_id,
                    relation.object_id,
                )
            )
            continue
        if relation.relation_type == RelationType.EQUIVALENT_TO and (
            context.parent_id in endpoints
        ):
            findings.append(
                _finding(
                    "parent_equivalence_mutation",
                    "patch cannot change the assigned parent's semantic identity",
                    context.parent_id,
                )
            )
        findings.extend(_relation_scope_findings(relation, context, new_by_class))
        key = (relation.relation_type, relation.subject_id, relation.object_id)
        if key in existing_relations:
            findings.append(
                _finding("duplicate_existing_relation", "patch repeats an existing relation")
            )

    findings.extend(_pointer_scope_findings(patch, new_ids))
    findings.extend(_structure_attachment_findings(patch, context.parent_id))
    return _unique_findings(findings)


def _relation_scope_findings(
    relation,
    context: LCIWorkerContext,
    ids: dict[str, set[str]],
) -> list[LCIValidationFinding]:
    valid = False
    if relation.relation_type in {RelationType.COMPONENT_OF, RelationType.MATERIAL_OF}:
        valid = (
            relation.subject_id in ids["product"]
            and relation.object_id in (ids["product"] | {context.parent_id})
        )
    elif relation.relation_type in {
        RelationType.INPUT_TO,
        RelationType.OUTPUT_OF,
        RelationType.TRANSPORTED_BY,
        RelationType.TREATED_BY,
    }:
        valid = relation.subject_id in ids["exchange"] and relation.object_id in ids["process"]
    elif relation.relation_type == RelationType.DERIVED_FROM:
        valid = (
            relation.subject_id in (ids["product"] | {context.parent_id})
            and relation.object_id in ids["exchange"]
        )
    elif relation.relation_type == RelationType.EQUIVALENT_TO:
        valid = any(
            {relation.subject_id, relation.object_id} <= values
            for values in ids.values()
        )
    if valid:
        return []
    return [
        _finding(
            "invalid_local_relation_scope",
            "patch relation type or endpoint classes are invalid for the local scope",
            relation.subject_id,
            relation.object_id,
        )
    ]


def _pointer_scope_findings(
    patch: LCILocalPatch,
    new_ids: set[str],
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    uncertainty_ids = {item.record_id for item in patch.assumptions_or_unknowns}
    descriptor_ids = {item.descriptor_id for item in patch.activity_descriptors}
    exchange_ids = {item.exchange_id for item in patch.exchanges}
    for node in patch.product_structure:
        if not set([*node.uncertainty_ids, *node.stop_decision_ids]) <= uncertainty_ids:
            findings.append(_finding("out_of_scope_patch_pointer", "node points outside patch"))
    for process in patch.foreground_processes:
        refs = set([*process.uncertainty_ids, *process.stop_decision_ids])
        if not refs <= uncertainty_ids:
            findings.append(_finding("out_of_scope_patch_pointer", "process points outside patch"))
        if (
            process.reference_output_exchange_id is not None
            and process.reference_output_exchange_id not in exchange_ids
        ):
            findings.append(
                _finding("out_of_scope_patch_pointer", "process reference output is not local")
            )
    for exchange in patch.exchanges:
        if not set(exchange.uncertainty_ids) <= uncertainty_ids:
            findings.append(_finding("out_of_scope_patch_pointer", "exchange points outside patch"))
        if (
            exchange.future_activity_descriptor_id is not None
            and exchange.future_activity_descriptor_id not in descriptor_ids
        ):
            findings.append(
                _finding("out_of_scope_patch_pointer", "exchange descriptor is not local")
            )
    for record in patch.assumptions_or_unknowns:
        if not set(record.affected_object_ids) <= new_ids:
            findings.append(
                _finding("out_of_scope_uncertainty_target", "uncertainty targets existing graph")
            )
    for descriptor in patch.activity_descriptors:
        if descriptor.source_exchange_id not in exchange_ids:
            findings.append(
                _finding("out_of_scope_descriptor", "descriptor source exchange is not local")
            )
    return findings


def _structure_attachment_findings(
    patch: LCILocalPatch,
    parent_id: str,
) -> list[LCIValidationFinding]:
    node_ids = {item.node_id for item in patch.product_structure}
    if not node_ids:
        return []
    parent_by_child = {
        item.subject_id: item.object_id
        for item in patch.relations
        if item.relation_type in {RelationType.COMPONENT_OF, RelationType.MATERIAL_OF}
    }
    missing: list[str] = []
    for node_id in sorted(node_ids):
        current = node_id
        seen = {current}
        while current in parent_by_child:
            current = parent_by_child[current]
            if current == parent_id:
                break
            if current in seen:
                break
            seen.add(current)
        if current != parent_id:
            missing.append(node_id)
    if not missing:
        return []
    return [
        _finding(
            "unattached_local_structure",
            f"new structure nodes do not reach assigned parent: {missing}",
            *missing,
        )
    ]


def _reopen_parent_structure_stop(
    nodes: list[ProductStructureNode],
    records: list[AssumptionOrUnknown],
    parent_id: str,
) -> tuple[list[ProductStructureNode], list[AssumptionOrUnknown], bool]:
    record_by_id = {item.record_id: item for item in records}
    parent = next(item for item in nodes if item.node_id == parent_id)
    removed = {
        item
        for item in parent.stop_decision_ids
        if item in record_by_id
        and record_by_id[item].record_type == UncertaintyRecordType.STRUCTURE_STOP
    }
    if not removed:
        return nodes, records, False
    updated_nodes = [
        item.model_copy(
            update={
                "stop_decision_ids": [
                    value for value in item.stop_decision_ids if value not in removed
                ]
            },
            deep=True,
        )
        if item.node_id == parent_id
        else item
        for item in nodes
    ]
    updated_records: list[AssumptionOrUnknown] = []
    for record in records:
        if record.record_id not in removed:
            updated_records.append(record)
            continue
        affected = [item for item in record.affected_object_ids if item != parent_id]
        if affected:
            updated_records.append(
                record.model_copy(update={"affected_object_ids": affected}, deep=True)
            )
    return updated_nodes, updated_records, True


def _canonicalize_complete_answer(
    *,
    answer: ForegroundLCIAnswer,
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
) -> tuple[ForegroundLCIAnswer | None, list[LCIValidationFinding]]:
    try:
        graph = canonicalize_lci_graph(
            scope_id=answer.answer_id,
            product_structure=answer.product_structure,
            foreground_processes=answer.foreground_processes,
            exchanges=answer.exchanges,
            relations=answer.relations,
            evidence_and_uncertainty=answer.evidence_and_uncertainty,
            activity_descriptors=answer.activity_descriptors,
        )
    except (LCICanonicalizationError, ValueError) as exc:
        return None, [_finding(getattr(exc, "code", "canonicalization_failed"), str(exc))]
    findings, canonical_answer = validate_foreground_lci_candidate(
        task=task,
        evidence=evidence,
        answer_id=answer.answer_id,
        product_structure=graph.product_structure,
        foreground_processes=graph.foreground_processes,
        exchanges=graph.exchanges,
        relations=graph.relations,
        evidence_and_uncertainty=graph.evidence_and_uncertainty,
        activity_descriptors=graph.activity_descriptors,
    )
    return canonical_answer, canonicalize_validation_findings(findings, graph.identifier_map)


def _materialize_relations(drafts: Iterable) -> list[LCIRelation]:
    relations: list[LCIRelation] = []
    for draft in drafts:
        subject_id = draft.subject_id
        object_id = draft.object_id
        if draft.relation_type == RelationType.EQUIVALENT_TO:
            subject_id, object_id = sorted((subject_id, object_id))
        relations.append(
            LCIRelation(
                relation_id=make_relation_id(
                    draft.relation_type.value,
                    subject_id,
                    object_id,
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


def _answer_ids(answer: ForegroundLCIAnswer) -> set[str]:
    return {
        *(item.node_id for item in answer.product_structure),
        *(item.node_id for item in answer.foreground_processes),
        *(item.exchange_id for item in answer.exchanges),
        *(item.descriptor_id for item in answer.activity_descriptors),
        *(item.record_id for item in answer.evidence_and_uncertainty.assumptions_or_unknowns),
        *(item.relation_id for item in answer.relations),
    }


def _patch_ids_by_class(patch: LCILocalPatch) -> dict[str, set[str]]:
    return {
        "product": {item.node_id for item in patch.product_structure},
        "process": {item.node_id for item in patch.foreground_processes},
        "exchange": {item.exchange_id for item in patch.exchanges},
        "descriptor": {item.descriptor_id for item in patch.activity_descriptors},
        "uncertainty": {item.record_id for item in patch.assumptions_or_unknowns},
    }


def _repeated_patch_ids(patch: LCILocalPatch) -> set[str]:
    values = [
        *(item.node_id for item in patch.product_structure),
        *(item.node_id for item in patch.foreground_processes),
        *(item.exchange_id for item in patch.exchanges),
        *(item.descriptor_id for item in patch.activity_descriptors),
        *(item.record_id for item in patch.assumptions_or_unknowns),
    ]
    counts: dict[str, int] = defaultdict(int)
    for item in values:
        counts[item] += 1
    return {item for item, count in counts.items() if count > 1}


def _patch_cited_evidence(patch: LCILocalPatch) -> set[str]:
    objects = [
        *patch.product_structure,
        *patch.foreground_processes,
        *patch.exchanges,
        *patch.relations,
        *patch.assumptions_or_unknowns,
        *patch.activity_descriptors,
    ]
    return {evidence_id for item in objects for evidence_id in item.evidence_ids}


def _patch_has_content(patch: LCILocalPatch) -> bool:
    return any(
        (
            patch.product_structure,
            patch.foreground_processes,
            patch.exchanges,
            patch.relations,
            patch.assumptions_or_unknowns,
            patch.activity_descriptors,
        )
    )


def _merge_audit(
    context: LCIWorkerContext,
    role: Literal["worker", "qa"],
    disposition: LCIPatchDisposition,
    patch_hash: str,
    patch: LCILocalPatch,
    findings: list[LCIValidationFinding],
    *,
    extra_codes: Sequence[str] = (),
) -> LCIPatchMergeAudit:
    object_count = (
        len(patch.product_structure)
        + len(patch.foreground_processes)
        + len(patch.exchanges)
        + len(patch.assumptions_or_unknowns)
        + len(patch.activity_descriptors)
    )
    return LCIPatchMergeAudit(
        worker_id=context.worker_id,
        parent_id=context.parent_id,
        role="qa" if role == "qa" else "worker",
        disposition=disposition,
        patch_hash=patch_hash,
        added_object_count=object_count if disposition == LCIPatchDisposition.ACCEPTED else 0,
        added_relation_count=(
            len(patch.relations) if disposition == LCIPatchDisposition.ACCEPTED else 0
        ),
        finding_codes=sorted(
            {item.code for item in findings} | set(extra_codes)
        ),
    )


def _finding(code: str, message: str, *target_ids: str) -> LCIValidationFinding:
    return LCIValidationFinding(
        code=code,
        severity=LCIValidationSeverity.ERROR,
        target_ids=sorted(set(target_ids)),
        message=message,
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


__all__ = [
    "LCIMergeBatchOutcome",
    "make_lci_qa_context",
    "merge_lci_local_patches",
    "select_lci_worker_contexts",
]
