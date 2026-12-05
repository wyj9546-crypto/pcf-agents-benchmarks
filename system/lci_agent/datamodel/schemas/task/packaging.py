"""Persisted contracts for benchmark-v2 case packages and validation."""

from __future__ import annotations

from enum import Enum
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
    validate_unique,
)


class ScanTargetKind(str, Enum):
    RAG = "rag"
    SKILL = "skill"
    PROMPT = "prompt"
    FALLBACK = "fallback"
    PRODUCT_CODE = "product_code"


class PackagePaths(V2SchemaModel):
    visible_manifest: NonEmptyStr
    decomposition_input: NonEmptyStr | None = None
    factor_matching_input: NonEmptyStr | None = None
    factor_registry: NonEmptyStr | None = None
    evaluation_policy: NonEmptyStr | None = None
    decomposition_gold: NonEmptyStr | None = None
    factor_acceptance: NonEmptyStr | None = None

    @field_validator("*")
    @classmethod
    def _safe_paths(cls, value: str | None) -> str | None:
        return None if value is None else validate_relative_posix_path(value)

    @model_validator(mode="after")
    def _scoped_paths(self) -> Self:
        visible = [self.visible_manifest]
        inputs = [
            self.decomposition_input,
            self.factor_matching_input,
            self.factor_registry,
            self.evaluation_policy,
        ]
        hidden = [self.decomposition_gold, self.factor_acceptance]
        if any(not path.startswith("visible/") for path in visible):
            raise ValueError("visible_manifest must be under visible/")
        if any(path is not None and not path.startswith("inputs/") for path in inputs):
            raise ValueError("Agent inputs must be under inputs/")
        if any(path is not None and not path.startswith("hidden/") for path in hidden):
            raise ValueError("Gold and acceptance constraints must be under hidden/")
        if self.decomposition_input is None and self.factor_matching_input is None:
            raise ValueError("at least one task input is required")
        return self

    def agent_paths(self) -> list[str]:
        return [
            path
            for path in (
                self.visible_manifest,
                self.decomposition_input,
                self.factor_matching_input,
                self.factor_registry,
                self.evaluation_policy,
            )
            if path is not None
        ]

    def hidden_paths(self) -> list[str]:
        return [
            path
            for path in (self.decomposition_gold, self.factor_acceptance)
            if path is not None
        ]


class VersionSources(V2SchemaModel):
    rag: list[NonEmptyStr] = Field(default_factory=list)
    skills: list[NonEmptyStr] = Field(default_factory=list)
    prompts: list[NonEmptyStr] = Field(default_factory=list)
    scorer: list[NonEmptyStr] = Field(default_factory=list)
    code: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator("*")
    @classmethod
    def _safe_unique_paths(cls, value: list[str], info) -> list[str]:
        checked = [validate_relative_posix_path(path) for path in value]
        return validate_unique(checked, info.field_name)


class ComponentHashes(V2SchemaModel):
    case: Sha256Digest
    gold: Sha256Digest
    rag: Sha256Digest
    skills: Sha256Digest
    prompt: Sha256Digest
    scorer: Sha256Digest
    code: Sha256Digest


class CasePackageManifest(V2SchemaModel):
    schema_version: SchemaVersion
    package_version: NonEmptyStr
    case_id: NonEmptyStr
    split: BenchmarkSplit
    evaluation_use: EvaluationUse
    product_name: NonEmptyStr
    family_id: NonEmptyStr
    brand: str | None = None
    model: str | None = None
    fixture_only: bool = False
    paths: PackagePaths
    version_sources: VersionSources = Field(default_factory=VersionSources)
    component_hashes: ComponentHashes | None = None

    @model_validator(mode="after")
    def _split_rules(self) -> Self:
        expected = {
            BenchmarkSplit.DEV: {EvaluationUse.SCHEMA_SMOKE, EvaluationUse.DEVELOPMENT},
            BenchmarkSplit.PILOT: {EvaluationUse.PILOT},
            BenchmarkSplit.SEALED: {EvaluationUse.SEALED},
        }
        if self.evaluation_use not in expected[self.split]:
            raise ValueError("split and evaluation_use are inconsistent")
        if self.fixture_only and (
            self.split != BenchmarkSplit.DEV
            or self.evaluation_use != EvaluationUse.SCHEMA_SMOKE
        ):
            raise ValueError("fixture-only cases must be dev/schema_smoke")
        return self


class SourceLineageRecord(V2SchemaModel):
    schema_version: SchemaVersion
    case_id: NonEmptyStr
    source_id: NonEmptyStr
    source_lineage_id: NonEmptyStr
    document_id: NonEmptyStr
    source_url: str | None = None
    family_id: NonEmptyStr
    brand: str | None = None
    model: str | None = None
    relation: Literal["primary", "derived", "supporting", "distractor"]
    parent_source_ids: list[NonEmptyStr] = Field(default_factory=list)
    content_hash: Sha256Digest

    @field_validator("parent_source_ids")
    @classmethod
    def _unique_parents(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "parent_source_ids")


class ScanTarget(V2SchemaModel):
    target_id: NonEmptyStr
    kind: ScanTargetKind
    relative_path: NonEmptyStr

    @field_validator("relative_path")
    @classmethod
    def _safe_path(cls, value: str) -> str:
        return validate_relative_posix_path(value)


class RagPolicy(V2SchemaModel):
    schema_version: SchemaVersion
    policy_id: NonEmptyStr
    case_id: NonEmptyStr
    allowed_source_ids: list[NonEmptyStr] = Field(default_factory=list)
    denied_source_ids: list[NonEmptyStr] = Field(default_factory=list)
    denied_document_ids: list[NonEmptyStr] = Field(default_factory=list)
    allow_exact_product_oracle: bool = False
    high_risk_action: Literal["block", "invalidate"] = "block"
    ngram_threshold: float = Field(default=0.72, ge=0, le=1)
    minhash_threshold: float = Field(default=0.72, ge=0, le=1)
    semantic_threshold: float = Field(default=0.88, ge=0, le=1)
    scan_targets: list[ScanTarget] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        validate_unique(self.allowed_source_ids, "allowed_source_ids")
        validate_unique(self.denied_source_ids, "denied_source_ids")
        validate_unique(self.denied_document_ids, "denied_document_ids")
        validate_unique([target.target_id for target in self.scan_targets], "target_id")
        overlap = set(self.allowed_source_ids) & set(self.denied_source_ids)
        if overlap:
            raise ValueError(f"source IDs cannot be both allowed and denied: {sorted(overlap)}")
        return self


class ValidationFinding(V2SchemaModel):
    code: NonEmptyStr
    severity: Literal["info", "warning", "high", "critical"]
    action: Literal["allow", "warn", "block", "invalidate"]
    target: NonEmptyStr
    message: NonEmptyStr
    score: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _high_risk_is_enforced(self) -> Self:
        if self.severity in {"high", "critical"} and self.action not in {
            "block",
            "invalidate",
        }:
            raise ValueError("high-risk findings must block or invalidate")
        return self


class PackageValidationReport(V2SchemaModel):
    schema_version: SchemaVersion
    case_id: NonEmptyStr
    status: Literal["valid", "invalid"]
    component_hashes: ComponentHashes
    findings: list[ValidationFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def _status_matches_findings(self) -> Self:
        blocked = any(item.action in {"block", "invalidate"} for item in self.findings)
        if blocked and self.status != "invalid":
            raise ValueError("blocking findings require status=invalid")
        return self


__all__ = [
    "CasePackageManifest",
    "ComponentHashes",
    "PackagePaths",
    "PackageValidationReport",
    "RagPolicy",
    "ScanTarget",
    "ScanTargetKind",
    "SourceLineageRecord",
    "ValidationFinding",
    "VersionSources",
]
