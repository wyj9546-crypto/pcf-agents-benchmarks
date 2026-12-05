"""Agent-output contract consumed by the deterministic v2 decomposition scorer.

Structural defects such as cycles, duplicate IDs, dangling parents, and duplicate
accounting are intentionally not rejected here. They remain representable so
the pure scorer can report and penalize them deterministically.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from datamodel.schemas.task.common import (
    NonEmptyStr,
    NumericRange,
    SchemaVersion,
    TaskType,
    V2SchemaModel,
    validate_unique,
)
from datamodel.schemas.task.decomposition import ConceptKind


class DecompositionNodeStatus(str, Enum):
    """Evidence/uncertainty state explicitly asserted for one answer node."""

    EVIDENCE_SUPPORTED = "evidence_supported"
    ESTIMATED = "estimated"
    PROXY = "proxy"
    UNKNOWN = "unknown"
    MISSING = "missing"
    NOT_APPLICABLE = "not_applicable"


class AccountingAttributeValueOrigin(str, Enum):
    """How the numeric value of a non-tree accounting fact was obtained."""

    SOURCE_REPORTED = "source_reported"
    CALCULATED = "calculated"
    ESTIMATED = "estimated"
    UNKNOWN = "unknown"


class DecompositionNode(V2SchemaModel):
    """One flat, parent-linked node in a predicted accounting BOM."""

    node_id: NonEmptyStr
    parent_id: str | None = None
    name: NonEmptyStr
    kind: ConceptKind
    status: DecompositionNodeStatus
    quantity_value: float | None = Field(None, ge=0)
    quantity_unit: str | None = None
    quantity_range: NumericRange | None = None
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    uncertainty_note: str | None = None
    lifecycle_stage: str | None = None
    notes: str | None = None

    @field_validator("evidence_ids")
    @classmethod
    def _unique_evidence_ids(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "evidence_ids")

    @model_validator(mode="after")
    def _quantity_and_disclosure_are_coherent(self) -> Self:
        if self.quantity_value is not None and self.quantity_range is not None:
            raise ValueError("use quantity_value or quantity_range, not both")
        if self.quantity_value is not None and not self.quantity_unit:
            raise ValueError("quantity_value requires quantity_unit")
        if self.quantity_value is None and self.quantity_unit is not None:
            raise ValueError("quantity_unit requires quantity_value")
        if self.status in {
            DecompositionNodeStatus.PROXY,
            DecompositionNodeStatus.UNKNOWN,
            DecompositionNodeStatus.MISSING,
        } and not self.uncertainty_note:
            raise ValueError(f"{self.status.value} nodes require uncertainty_note")
        return self


class DecompositionAccountingAttribute(V2SchemaModel):
    """One sourced product-level fact that is not a physical BOM node.

    Examples include a source-reported total mass or another accounting control
    total. Keeping these facts outside ``nodes`` prevents them from becoming
    additive siblings in the physical product tree.
    """

    attribute_id: NonEmptyStr
    name: NonEmptyStr
    status: DecompositionNodeStatus
    value_origin: AccountingAttributeValueOrigin
    quantity_value: float | None = Field(None, ge=0)
    quantity_unit: str | None = None
    quantity_range: NumericRange | None = None
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    uncertainty_note: str | None = None
    notes: str | None = None

    @field_validator("evidence_ids")
    @classmethod
    def _unique_evidence_ids(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "evidence_ids")

    @model_validator(mode="after")
    def _quantity_and_disclosure_are_coherent(self) -> Self:
        if self.quantity_value is not None and self.quantity_range is not None:
            raise ValueError("use quantity_value or quantity_range, not both")
        if self.quantity_value is not None and not self.quantity_unit:
            raise ValueError("quantity_value requires quantity_unit")
        if self.quantity_value is None and self.quantity_unit is not None:
            raise ValueError("quantity_unit requires quantity_value")
        if self.status in {
            DecompositionNodeStatus.PROXY,
            DecompositionNodeStatus.UNKNOWN,
            DecompositionNodeStatus.MISSING,
        } and not self.uncertainty_note:
            raise ValueError(
                f"{self.status.value} accounting attributes require uncertainty_note"
            )
        return self


class DecompositionResult(V2SchemaModel):
    """Complete predicted decomposition submitted to the v2 scorer."""

    schema_version: SchemaVersion
    task_type: Literal[TaskType.DECOMPOSITION]
    case_id: NonEmptyStr
    answer_id: NonEmptyStr
    root_node_id: NonEmptyStr
    nodes: list[DecompositionNode] = Field(..., min_length=1)
    accounting_attributes: list[DecompositionAccountingAttribute] = Field(
        default_factory=list
    )
    answer_notes: list[NonEmptyStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def _identifiers_are_unique(self) -> Self:
        attribute_ids = [item.attribute_id for item in self.accounting_attributes]
        validate_unique(attribute_ids, "accounting attribute IDs")
        node_ids = {item.node_id for item in self.nodes}
        collisions = sorted(node_ids & set(attribute_ids))
        if collisions:
            raise ValueError(
                "node and accounting attribute IDs must not collide: "
                + ", ".join(collisions)
            )
        return self


__all__ = [
    "AccountingAttributeValueOrigin",
    "DecompositionAccountingAttribute",
    "DecompositionNode",
    "DecompositionNodeStatus",
    "DecompositionResult",
]

