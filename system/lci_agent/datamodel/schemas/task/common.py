"""Shared primitives for the isolated v2 decomposition and matching schemas.

The v2 contracts intentionally live beside the legacy A-F and six-stage
schemas.  They are strict so a misspelled benchmark field cannot be silently
discarded, while the legacy models keep their existing compatibility behavior.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from enum import Enum
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


SCHEMA_VERSION = "2.0"
SchemaVersion = Literal["2.0"]
NonEmptyStr = Annotated[str, Field(min_length=1)]
Sha256Digest = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]


class V2SchemaModel(BaseModel):
    """Strict base class for all v2 persisted contracts."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
        validate_default=True,
    )


class BenchmarkSplit(str, Enum):
    """Dataset split used for lineage and contamination control."""

    DEV = "dev"
    PILOT = "pilot"
    SEALED = "sealed"


class EvaluationUse(str, Enum):
    """Whether a case is only a schema fixture or eligible for evaluation."""

    SCHEMA_SMOKE = "schema_smoke"
    DEVELOPMENT = "development"
    PILOT = "pilot"
    SEALED = "sealed"


class TaskType(str, Enum):
    """The two independently evaluated tasks."""

    DECOMPOSITION = "decomposition"
    FACTOR_MATCHING = "factor_matching"


class ProductComplexity(str, Enum):
    """Case stratum used for decomposition reporting."""

    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"


class ProxyGrade(str, Enum):
    """Ordered disclosure grade for an accepted decomposition or factor proxy."""

    GRADE_A_EQUIVALENT = "grade_a_equivalent"
    GRADE_B_CLOSE = "grade_b_close"
    GRADE_C_GENERIC = "grade_c_generic"


class V2GoldStatus(str, Enum):
    """Gold admission state from the v2 construction protocol."""

    G0_AI_CANDIDATE = "G0_ai_candidate"
    G1_SOURCE_GROUNDED_DRAFT = "G1_source_grounded_draft"
    G2_EXPERT_VERIFIED = "G2_expert_verified"
    G3_CALIBRATED = "G3_calibrated"
    G4_SEALED = "G4_sealed"


class SystemBoundary(str, Enum):
    """Common lifecycle boundaries; custom details stay in case notes."""

    CRADLE_TO_GATE = "cradle-to-gate"
    CRADLE_TO_GRAVE = "cradle-to-grave"
    GATE_TO_GATE = "gate-to-gate"
    WELL_TO_TANK = "well-to-tank"
    TANK_TO_WHEEL = "tank-to-wheel"
    CUSTOM = "custom"


class FunctionalUnit(V2SchemaModel):
    """Functional unit shared by both task inputs."""

    amount: float = Field(..., gt=0)
    unit: NonEmptyStr
    description: NonEmptyStr


class YearRange(V2SchemaModel):
    """Inclusive calendar-year range."""

    start_year: int = Field(..., ge=1900, le=2200)
    end_year: int = Field(..., ge=1900, le=2200)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start_year > self.end_year:
            raise ValueError("start_year must be <= end_year")
        return self


class NumericRange(V2SchemaModel):
    """A bounded or one-sided numeric range without false point precision."""

    lower: float | None = None
    upper: float | None = None
    unit: NonEmptyStr

    @model_validator(mode="after")
    def _valid_bounds(self) -> Self:
        if self.lower is None and self.upper is None:
            raise ValueError("at least one numeric range bound is required")
        for value in (self.lower, self.upper):
            if value is not None and not math.isfinite(value):
                raise ValueError("numeric range bounds must be finite")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("numeric range lower must be <= upper")
        return self


class ReviewStamp(V2SchemaModel):
    """Human review metadata; authorization is checked by an external gate."""

    reviewer_ids: list[NonEmptyStr] = Field(default_factory=list)
    reviewed_at: datetime | None = None
    review_notes: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator("reviewer_ids")
    @classmethod
    def _unique_reviewers(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("reviewer_ids must be unique")
        return value


def require_review_for_status(
    status: V2GoldStatus,
    review: ReviewStamp,
    *,
    sealed_hash: str | None = None,
) -> None:
    """Apply the common G2+ and G4 metadata rules."""

    if status in {
        V2GoldStatus.G2_EXPERT_VERIFIED,
        V2GoldStatus.G3_CALIBRATED,
        V2GoldStatus.G4_SEALED,
    }:
        if not review.reviewer_ids or review.reviewed_at is None:
            raise ValueError("G2+ gold requires reviewer_ids and reviewed_at")
    if status == V2GoldStatus.G4_SEALED and sealed_hash is None:
        raise ValueError("G4 sealed gold requires sealed_hash")


def validate_unique(values: list[str], field_name: str) -> list[str]:
    """Return ``values`` after enforcing uniqueness."""

    if len(values) != len(set(values)):
        raise ValueError(f"{field_name} must be unique")
    return values


_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:")


def validate_relative_posix_path(value: str) -> str:
    """Reject absolute, Windows-drive, backslash, and traversal paths."""

    if "\\" in value:
        raise ValueError("paths must use POSIX separators")
    if _WINDOWS_DRIVE.match(value):
        raise ValueError("paths must not contain a Windows drive prefix")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("paths must be relative and must not contain '..'")
    if value in {"", "."}:
        raise ValueError("path must identify a file")
    return value


def validate_timezone_aware(value: datetime | None, field_name: str) -> datetime | None:
    """Require timezone-aware persisted timestamps when present."""

    if value is not None and (value.tzinfo is None or value.utcoffset() is None):
        raise ValueError(f"{field_name} must include a timezone")
    return value


def reject_non_finite_mapping(value: dict[str, Any]) -> dict[str, Any]:
    """Reject NaN/Inf hidden inside arbitrary activity attributes."""

    for key, item in value.items():
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"attribute {key!r} must be finite")
    return value


__all__ = [
    "BenchmarkSplit",
    "EvaluationUse",
    "FunctionalUnit",
    "NonEmptyStr",
    "NumericRange",
    "ProductComplexity",
    "ProxyGrade",
    "ReviewStamp",
    "SCHEMA_VERSION",
    "SchemaVersion",
    "Sha256Digest",
    "SystemBoundary",
    "TaskType",
    "V2GoldStatus",
    "V2SchemaModel",
    "YearRange",
    "reject_non_finite_mapping",
    "require_review_for_status",
    "validate_relative_posix_path",
    "validate_timezone_aware",
    "validate_unique",
]
