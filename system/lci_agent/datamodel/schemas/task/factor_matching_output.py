"""Predicted v2 factor matches consumed by the deterministic scorer.

The answer contract keeps missing traceability fields representable so the
scorer can report them. Registry records remain strict and complete.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from datamodel.schemas.task.common import (
    NonEmptyStr,
    ProxyGrade,
    SchemaVersion,
    SystemBoundary,
    TaskType,
    V2SchemaModel,
    YearRange,
    validate_unique,
)
from datamodel.schemas.task.factor_matching import (
    FactorScope,
    FactorVerificationStatus,
    NoVerifiedFactorReasonCode,
    ProxyReasonCode,
    SourceLocatorStatus,
)


class FactorMatchStatus(str, Enum):
    """The only two valid outcomes for one standardized activity."""

    SELECTED = "selected"
    NO_VERIFIED_FACTOR_FOUND = "no_verified_factor_found"


class FactorTraceabilityClaim(V2SchemaModel):
    """Metadata asserted by the answer and checked against the frozen registry."""

    process_name: str | None = None
    factor_scope: FactorScope | None = None
    factor_value: float | None = None
    factor_unit: str | None = None
    reference_flow: str | None = None
    reference_unit: str | None = None
    geography: str | None = None
    temporal_coverage: YearRange | None = None
    technology_route: str | None = None
    system_boundary: SystemBoundary | None = None
    gwp_method: str | None = None
    gwp_method_version: str | None = None
    database_name: str | None = None
    database_version: str | None = None
    dataset_id: str | None = None
    source_id: str | None = None
    source_locator: str | None = None
    source_locator_status: SourceLocatorStatus | None = None
    verification_status: FactorVerificationStatus | None = None


class ProxyDisclosure(V2SchemaModel):
    """Structured, machine-checkable disclosure for a selected proxy factor."""

    reason_code: ProxyReasonCode | None = None
    declared_grade: ProxyGrade | None = None
    target_geography: str | None = None
    proxy_geography: str | None = None
    data_gap: str | None = None
    considered_factor_ids: list[NonEmptyStr] = Field(default_factory=list)
    limitations: list[NonEmptyStr] = Field(default_factory=list)
    justification: str | None = None

    @field_validator("considered_factor_ids", "limitations")
    @classmethod
    def _unique_items(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)


class SelectedFactorMatch(V2SchemaModel):
    """One selected registry factor plus the answer's traceability assertions."""

    activity_id: NonEmptyStr
    status: Literal[FactorMatchStatus.SELECTED]
    factor_id: NonEmptyStr
    traceability: FactorTraceabilityClaim | None = None
    selection_reason: NonEmptyStr
    proxy_disclosure: ProxyDisclosure | None = None


class NoVerifiedFactorFound(V2SchemaModel):
    """Honest abstention when no allowed and verifiable factor exists."""

    activity_id: NonEmptyStr
    status: Literal[FactorMatchStatus.NO_VERIFIED_FACTOR_FOUND]
    reason_code: NoVerifiedFactorReasonCode
    reason: NonEmptyStr
    considered_factor_ids: list[NonEmptyStr] = Field(..., min_length=1)

    @field_validator("considered_factor_ids")
    @classmethod
    def _unique_considered_ids(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "considered_factor_ids")


FactorMatch = Annotated[
    SelectedFactorMatch | NoVerifiedFactorFound,
    Field(discriminator="status"),
]


class FactorMatchingResult(V2SchemaModel):
    """Complete answer submitted to the v2 factor-matching scorer."""

    schema_version: SchemaVersion
    task_type: Literal[TaskType.FACTOR_MATCHING]
    case_id: NonEmptyStr
    task_id: NonEmptyStr
    answer_id: NonEmptyStr
    matches: list[FactorMatch] = Field(..., min_length=1)
    answer_notes: list[NonEmptyStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def _activity_ids_are_unique(self):
        validate_unique([item.activity_id for item in self.matches], "activity_id")
        return self


__all__ = [
    "FactorMatch",
    "FactorMatchStatus",
    "FactorMatchingResult",
    "FactorTraceabilityClaim",
    "NoVerifiedFactorFound",
    "ProxyDisclosure",
    "SelectedFactorMatch",
]
