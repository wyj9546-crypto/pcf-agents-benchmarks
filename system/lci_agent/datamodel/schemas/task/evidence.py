"""Visible evidence and source-lineage contracts for benchmark v2."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from datamodel.schemas.task.common import (
    BenchmarkSplit,
    EvaluationUse,
    NonEmptyStr,
    SchemaVersion,
    Sha256Digest,
    V2SchemaModel,
    validate_relative_posix_path,
    validate_timezone_aware,
    validate_unique,
)


class VisibleEvidenceArtifact(V2SchemaModel):
    """One Agent-visible artifact in a frozen evidence snapshot."""

    evidence_id: NonEmptyStr
    source_id: NonEmptyStr
    title: NonEmptyStr
    artifact_type: Literal["document", "extracted_text", "table", "image", "metadata"]
    media_type: NonEmptyStr
    relative_path: NonEmptyStr
    content_hash: Sha256Digest
    source_url: str | None = None
    source_version: str | None = None
    captured_at: datetime | None = None
    license: str | None = None
    page_locator: str | None = None
    is_distractor: bool = False

    @field_validator("relative_path")
    @classmethod
    def _safe_relative_path(cls, value: str) -> str:
        return validate_relative_posix_path(value)

    @field_validator("captured_at")
    @classmethod
    def _timezone_aware(cls, value: datetime | None) -> datetime | None:
        return validate_timezone_aware(value, "captured_at")


class VisibleEvidenceManifest(V2SchemaModel):
    """Frozen list of all case evidence visible to the tested system."""

    schema_version: SchemaVersion
    manifest_id: NonEmptyStr
    case_id: NonEmptyStr
    snapshot_id: NonEmptyStr
    created_at: datetime
    artifacts: list[VisibleEvidenceArtifact] = Field(..., min_length=1)
    disclosed_conflicts: list[NonEmptyStr] = Field(default_factory=list)
    disclosed_missing_information: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator("created_at")
    @classmethod
    def _timezone_aware(cls, value: datetime) -> datetime:
        checked = validate_timezone_aware(value, "created_at")
        assert checked is not None
        return checked

    @model_validator(mode="after")
    def _unique_artifact_ids_and_paths(self) -> Self:
        validate_unique([item.evidence_id for item in self.artifacts], "evidence_id")
        validate_unique([item.relative_path for item in self.artifacts], "relative_path")
        for item in self.artifacts:
            if item.relative_path == "hidden" or item.relative_path.startswith("hidden/"):
                raise ValueError("visible evidence must not reference hidden paths")
        return self


class CaseLineage(V2SchemaModel):
    """Grouping information used for family/source-aware dataset splitting."""

    schema_version: SchemaVersion
    case_id: NonEmptyStr
    family_id: NonEmptyStr
    source_lineage_id: NonEmptyStr
    split: BenchmarkSplit
    evaluation_use: EvaluationUse
    product_name: NonEmptyStr
    brand: str | None = None
    model: str | None = None
    source_ids: list[NonEmptyStr] = Field(default_factory=list)
    source_document_ids: list[NonEmptyStr] = Field(default_factory=list)
    derived_from_case_ids: list[NonEmptyStr] = Field(default_factory=list)
    near_duplicate_case_ids: list[NonEmptyStr] = Field(default_factory=list)
    created_by: NonEmptyStr
    created_at: datetime
    license_summary: str | None = None
    lineage_hash: Sha256Digest | None = None
    fixture_only: bool = False

    @field_validator("created_at")
    @classmethod
    def _timezone_aware(cls, value: datetime) -> datetime:
        checked = validate_timezone_aware(value, "created_at")
        assert checked is not None
        return checked

    @model_validator(mode="after")
    def _lineage_consistency(self) -> Self:
        validate_unique(self.source_ids, "source_ids")
        validate_unique(self.source_document_ids, "source_document_ids")
        validate_unique(self.derived_from_case_ids, "derived_from_case_ids")
        validate_unique(self.near_duplicate_case_ids, "near_duplicate_case_ids")
        if self.case_id in self.derived_from_case_ids:
            raise ValueError("a case cannot derive from itself")
        if self.case_id in self.near_duplicate_case_ids:
            raise ValueError("a case cannot be its own near duplicate")
        if self.fixture_only:
            if self.split != BenchmarkSplit.DEV:
                raise ValueError("fixture-only cases must stay in the dev split")
            if self.evaluation_use != EvaluationUse.SCHEMA_SMOKE:
                raise ValueError("fixture-only cases must use evaluation_use=schema_smoke")
        elif not self.source_ids:
            raise ValueError("non-fixture cases require at least one source_id")
        if self.split == BenchmarkSplit.SEALED and self.evaluation_use != EvaluationUse.SEALED:
            raise ValueError("sealed split cases must use evaluation_use=sealed")
        return self


__all__ = [
    "CaseLineage",
    "VisibleEvidenceArtifact",
    "VisibleEvidenceManifest",
]
