"""Explicit, lossy compatibility for legacy decomposition *outputs* only."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from datamodel.schemas.inventory.common import make_relation_id, make_stable_id
from datamodel.schemas.inventory.graph import (
    AssumptionOrUnknown,
    EvidenceAndUncertainty,
    EvidenceReference,
    ForegroundLCIAnswer,
    LCIRelation,
    ProductStructureKind,
    ProductStructureNode,
    RelationType,
    UncertaintyRecordType,
)


class LegacyCompatibilityError(ValueError):
    """Raised when legacy output cannot be safely represented as v3 LCI."""


class LegacyGoldPromotionForbidden(LegacyCompatibilityError):
    """Raised for every attempted legacy BOM Gold promotion."""


_GOLD_MARKERS = {
    "gold_id",
    "concepts",
    "allowed_structures",
    "required_concepts",
    "scoring_weights",
    "gold_answer",
}
_MAPPING_RESULT_MARKERS = {
    "factor_id",
    "emission_factor",
    "selected_factor",
    "candidate_factor_ids",
    "database_record_id",
}
_PHYSICAL_KIND_MAP = {
    "product": ProductStructureKind.PRODUCT,
    "assembly": ProductStructureKind.SUBSYSTEM,
    "subsystem": ProductStructureKind.SUBSYSTEM,
    "component": ProductStructureKind.COMPONENT,
    "material": ProductStructureKind.MATERIAL,
}


def _contains_marker(value: object, markers: set[str]) -> bool:
    if isinstance(value, Mapping):
        if any(str(key).casefold() in markers for key in value):
            return True
        return any(_contains_marker(item, markers) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_contains_marker(item, markers) for item in value)
    return False


def _legacy_nodes(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    nodes = payload.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise LegacyCompatibilityError(
            "legacy adapter accepts only explicit flat decomposition outputs with nodes[]"
        )
    if not all(isinstance(item, Mapping) for item in nodes):
        raise LegacyCompatibilityError("every legacy node must be an object")
    return nodes


def adapt_legacy_decomposition_output(
    payload: Mapping[str, Any],
    *,
    case_id: str,
    evidence_references: list[EvidenceReference],
    explicit_opt_in: bool = False,
) -> ForegroundLCIAnswer:
    """Convert only physical legacy nodes; never infer a complete LCI graph.

    Legacy quantities, process/energy/transport/waste nodes, parentage through
    omitted nodes, and all Gold semantics are deliberately not promoted. The
    resulting answer records these losses as data gaps and leaves B/C/F empty.
    """

    if explicit_opt_in is not True:
        raise LegacyCompatibilityError("legacy adaptation requires explicit_opt_in=True")
    if _contains_marker(payload, _GOLD_MARKERS):
        raise LegacyGoldPromotionForbidden("legacy BOM Gold cannot be promoted to LCI Gold")
    if _contains_marker(payload, _MAPPING_RESULT_MARKERS):
        raise LegacyCompatibilityError("decomposition adapter rejects Mapping result fields")
    if not evidence_references:
        raise LegacyCompatibilityError("legacy adaptation requires explicit evidence references")

    legacy_nodes = _legacy_nodes(payload)
    evidence_ids = {item.evidence_id for item in evidence_references}
    default_evidence_id = evidence_references[0].evidence_id
    limitation_id = make_stable_id("gap", case_id, "legacy_adapter_scope")
    converted: list[ProductStructureNode] = []
    id_map: dict[str, str] = {}
    omitted_ids: set[str] = set()
    quantity_ids: set[str] = set()

    for item in legacy_nodes:
        legacy_id = str(item.get("node_id", "")).strip()
        name = str(item.get("name", "")).strip()
        kind = str(item.get("kind", "")).strip().casefold()
        if not legacy_id or not name:
            raise LegacyCompatibilityError("legacy nodes require node_id and name")
        if kind not in _PHYSICAL_KIND_MAP:
            omitted_ids.add(legacy_id)
            continue
        node_id = make_stable_id("ps", case_id, legacy_id)
        id_map[legacy_id] = node_id
        legacy_evidence = item.get("evidence_ids", [])
        selected_evidence = [
            str(evidence_id)
            for evidence_id in legacy_evidence
            if str(evidence_id) in evidence_ids
        ]
        if not selected_evidence:
            selected_evidence = [default_evidence_id]
        if any(
            item.get(field_name) is not None
            for field_name in ("quantity_value", "quantity_unit", "quantity_range")
        ):
            quantity_ids.add(legacy_id)
        converted.append(
            ProductStructureNode(
                node_id=node_id,
                name=name,
                node_type=_PHYSICAL_KIND_MAP[kind],
                evidence_ids=selected_evidence,
                uncertainty_ids=[limitation_id],
                description="Imported physical identity from an explicit legacy output adapter.",
            )
        )

    if not converted:
        raise LegacyCompatibilityError("legacy output contains no convertible physical nodes")

    uncertainty: list[AssumptionOrUnknown] = []
    uncertainty.append(
        AssumptionOrUnknown(
            record_id=limitation_id,
            record_type=UncertaintyRecordType.DATA_GAP,
            statement=(
                "Legacy adaptation imported physical identities only; lifecycle processes, "
                "inventory exchanges, quantities, and future activity descriptors require "
                "new source-grounded authoring."
            ),
            affected_object_ids=[item.node_id for item in converted],
            evidence_ids=[default_evidence_id],
            unresolved_fields=[
                "foreground_processes",
                "exchanges",
                "quantities",
                "activity_descriptors",
            ],
        )
    )
    if omitted_ids:
        uncertainty.append(
            AssumptionOrUnknown(
                record_id=make_stable_id("gap", case_id, "nonphysical_legacy_nodes"),
                record_type=UncertaintyRecordType.DATA_GAP,
                statement=(
                    "Legacy process, energy, transport, or waste BOM nodes were omitted instead "
                    "of being misclassified as physical product structure."
                ),
                evidence_ids=[default_evidence_id],
                unresolved_fields=[f"legacy_node:{item}" for item in sorted(omitted_ids)],
            )
        )
    if quantity_ids:
        uncertainty.append(
            AssumptionOrUnknown(
                record_id=make_stable_id("gap", case_id, "legacy_quantities_not_promoted"),
                record_type=UncertaintyRecordType.DATA_GAP,
                statement=(
                    "Legacy quantity fields were not promoted because the old output does not "
                    "establish the v3 exchange-ledger authority or derivation contract."
                ),
                evidence_ids=[default_evidence_id],
                unresolved_fields=[f"legacy_quantity:{item}" for item in sorted(quantity_ids)],
            )
        )

    relations: list[LCIRelation] = []
    for item in legacy_nodes:
        legacy_id = str(item.get("node_id", "")).strip()
        parent_id = item.get("parent_id")
        if legacy_id not in id_map or parent_id is None:
            continue
        parent_key = str(parent_id)
        if parent_key not in id_map:
            continue
        child = next(node for node in converted if node.node_id == id_map[legacy_id])
        relation_type = (
            RelationType.MATERIAL_OF
            if child.node_type == ProductStructureKind.MATERIAL
            else RelationType.COMPONENT_OF
        )
        relations.append(
            LCIRelation(
                relation_id=make_relation_id(
                    relation_type.value, id_map[legacy_id], id_map[parent_key]
                ),
                relation_type=relation_type,
                subject_id=id_map[legacy_id],
                object_id=id_map[parent_key],
                evidence_ids=[default_evidence_id],
                uncertainty_ids=[limitation_id],
                rationale="Legacy parent link imported as a physical relation only.",
            )
        )

    answer_id = make_stable_id(
        "ans", case_id, str(payload.get("answer_id", "legacy_decomposition"))
    )
    return ForegroundLCIAnswer(
        case_id=case_id,
        answer_id=answer_id,
        product_structure=converted,
        foreground_processes=[],
        exchanges=[],
        relations=relations,
        evidence_and_uncertainty=EvidenceAndUncertainty(
            evidence_references=evidence_references,
            assumptions_or_unknowns=uncertainty,
        ),
        activity_descriptors=[],
    )


def promote_legacy_bom_gold(*_args: object, **_kwargs: object) -> None:
    """Unconditionally reject a forbidden compatibility shortcut."""

    raise LegacyGoldPromotionForbidden("legacy BOM Gold cannot be promoted to LCI Gold")


__all__ = [
    "LegacyCompatibilityError",
    "LegacyGoldPromotionForbidden",
    "adapt_legacy_decomposition_output",
    "promote_legacy_bom_gold",
]
