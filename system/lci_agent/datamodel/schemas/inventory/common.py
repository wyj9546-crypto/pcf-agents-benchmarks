"""Shared primitives for the additive Foreground LCI v3 contracts."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import datetime
from enum import Enum
from pathlib import PurePosixPath
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


SCHEMA_VERSION = "3.0-lci"
MAX_LCI_OBJECTS = 2_000
MAX_LCI_RELATIONS = 10_000
MAX_LCI_EVIDENCE_RECORDS = 10_000
MAX_LCI_GOLD_CONSTRAINTS = 5_000
MAX_LCI_GRAPH_VARIANTS = 64
MAX_LCI_REFERENCES_PER_ITEM = 256
SchemaVersion = Annotated[str, Field(pattern=r"^3\.0-lci$")]
NonEmptyStr = Annotated[str, Field(min_length=1, max_length=16_384)]
StableId = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_.:-]{2,127}$")]
Sha256Digest = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]


class LCISchemaModel(BaseModel):
    """Strict base class for persisted v3 LCI contracts."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
        validate_default=True,
    )


class BenchmarkSplit(str, Enum):
    DEV = "dev"
    PILOT = "pilot"
    SEALED = "sealed"


class EvaluationUse(str, Enum):
    SCHEMA_SMOKE = "schema_smoke"
    DEVELOPMENT = "development"
    PILOT = "pilot"
    SEALED = "sealed"


class MappingInterfaceMode(str, Enum):
    """The only Mapping-related value allowed in Phase 1."""

    FUTURE_INTERFACE = "future_interface"


def _canonical_id_part(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    return re.sub(r"\s+", " ", normalized)


def make_stable_id(prefix: str, *parts: str) -> str:
    """Create a deterministic identifier without random or clock state."""

    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,15}", prefix):
        raise ValueError("stable ID prefix must be 1-16 ASCII letters/digits/underscores")
    if not parts or any(not _canonical_id_part(part) for part in parts):
        raise ValueError("stable ID generation requires non-empty canonical parts")
    canonical = "\x1f".join(_canonical_id_part(part) for part in parts)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    return f"{prefix}_{digest}"


def make_relation_id(relation_type: str, subject_id: str, object_id: str) -> str:
    """Create a stable relation ID; symmetric equivalence has one canonical ID."""

    endpoints = (subject_id, object_id)
    if relation_type == "equivalent_to":
        endpoints = tuple(sorted(endpoints))
    return make_stable_id("rel", relation_type, *endpoints)


def validate_unique(values: list[str], field_name: str) -> list[str]:
    if len(values) != len(set(values)):
        raise ValueError(f"{field_name} must be unique")
    return values


_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:")


def validate_relative_posix_path(value: str) -> str:
    if "\\" in value or _WINDOWS_DRIVE.match(value):
        raise ValueError("paths must be safe POSIX relative paths")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or value in {"", "."}:
        raise ValueError("paths must not be absolute, empty, or contain '..'")
    return value


def validate_timezone_aware(value: datetime | None, field_name: str) -> datetime | None:
    if value is not None and (value.tzinfo is None or value.utcoffset() is None):
        raise ValueError(f"{field_name} must include a timezone")
    return value


class TimeRange(LCISchemaModel):
    start_year: int = Field(..., ge=1900, le=2200)
    end_year: int = Field(..., ge=1900, le=2200)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start_year > self.end_year:
            raise ValueError("start_year must be <= end_year")
        return self


class FunctionalUnit(LCISchemaModel):
    amount: float = Field(..., gt=0)
    unit: NonEmptyStr
    description: NonEmptyStr


class EvidenceBoundModel(LCISchemaModel):
    """Base for graph objects that can bind evidence and uncertainty records."""

    evidence_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    uncertainty_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )

    @field_validator("evidence_ids", "uncertainty_ids")
    @classmethod
    def _unique_references(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)


__all__ = [
    "BenchmarkSplit",
    "EvaluationUse",
    "EvidenceBoundModel",
    "FunctionalUnit",
    "LCISchemaModel",
    "MappingInterfaceMode",
    "MAX_LCI_EVIDENCE_RECORDS",
    "MAX_LCI_GOLD_CONSTRAINTS",
    "MAX_LCI_GRAPH_VARIANTS",
    "MAX_LCI_OBJECTS",
    "MAX_LCI_REFERENCES_PER_ITEM",
    "MAX_LCI_RELATIONS",
    "NonEmptyStr",
    "SCHEMA_VERSION",
    "SchemaVersion",
    "Sha256Digest",
    "StableId",
    "TimeRange",
    "make_relation_id",
    "make_stable_id",
    "validate_relative_posix_path",
    "validate_timezone_aware",
    "validate_unique",
]
