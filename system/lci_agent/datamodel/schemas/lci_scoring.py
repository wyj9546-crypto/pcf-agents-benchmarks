"""Public, reference-free scoring interchange; does not load evaluation material."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from datamodel.schemas.inventory.common import LCISchemaModel
from datamodel.schemas.inventory.quantity import QuantityState, QuantityStatus


class FunctionalUnitV2(LCISchemaModel):
    product: str = Field(min_length=1)
    amount: float = Field(gt=0)
    unit: str = Field(min_length=1)


class PublicTaskV2(LCISchemaModel):
    schema_version: Literal["lci-v2-public/1"] = "lci-v2-public/1"
    case_id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    functional_unit: FunctionalUnitV2
    boundary_stages: list[str] = Field(min_length=1)
    # Only literal source excerpts, never directories or hidden reference paths.
    source_excerpts: dict[str, str] = Field(default_factory=dict)


class CitationV2(LCISchemaModel):
    source_id: str = Field(min_length=1)
    locator: str = Field(min_length=1)


class InventoryNodeV2(LCISchemaModel):
    node_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    parent_id: str | None = None
    kind: Literal["component", "flow", "process", "group"]
    role: Literal["component", "input", "output", "internal", "context"]
    stage: str
    accounted: bool = True
    quantity: QuantityState | None = None
    interval: QuantityState | None = None
    quantity_basis: str = "per_functional_unit"
    citations: list[CitationV2] = Field(default_factory=list)
    basis_tier: Literal["T1", "T2", "T3", "T4", "T5"] | None = None
    method: str | None = None
    assumption: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    dataset_id: str | None = None
    stop_level: str | None = None
    status: Literal["delivered", "proxy", "truncated", "unknown"] = "delivered"

    @model_validator(mode="after")
    def _interval_is_interval(self) -> Self:
        if self.interval and self.interval.state != QuantityStatus.RANGE:
            raise ValueError("interval must have state=range")
        if self.interval and self.quantity and self.quantity.state == QuantityStatus.RANGE:
            raise ValueError("a range-only quantity must not submit a second interval")
        return self


class AnswerV2(LCISchemaModel):
    """Lossless projection must be separately audited for older four-table answers."""

    schema_version: Literal["lci-v2-answer/1"] = "lci-v2-answer/1"
    case_id: str = Field(min_length=1)
    answer_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    condition_id: str = Field(min_length=1)
    replicate_id: str = "1"
    public_input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    functional_unit: FunctionalUnitV2
    boundary_stages: list[str]
    nodes: list[InventoryNodeV2] = Field(default_factory=list, max_length=2000)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [n.node_id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate node_id is an invalid interchange, not a zero score")
        return self
