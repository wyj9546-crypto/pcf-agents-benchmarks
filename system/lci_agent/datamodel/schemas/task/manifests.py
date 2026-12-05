"""Evaluation-policy and run-audit contracts for benchmark v2."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Self

from pydantic import Field, field_validator, model_validator

from datamodel.schemas.task.common import (
    NonEmptyStr,
    SchemaVersion,
    Sha256Digest,
    TaskType,
    V2SchemaModel,
    validate_relative_posix_path,
    validate_timezone_aware,
    validate_unique,
)


class EvaluationMode(str, Enum):
    """Research execution mode, independent of a runtime QA profile."""

    DEVELOPMENT = "development"
    SEALED = "sealed"
    OPEN_WEB = "open_web"


class PolicyViolationAction(str, Enum):
    """What a future runtime gate must do on a prohibited path."""

    WARN = "warn"
    INVALIDATE = "invalidate"
    FAIL = "fail"


class KnowledgeLayer(str, Enum):
    """Knowledge stores whose visibility must be explicit per condition."""

    METHOD_RAG = "method_rag"
    CASE_EVIDENCE = "case_evidence"
    INDUSTRY_PROCESS = "industry_process"
    FACTOR_REGISTRY = "factor_registry"
    OPEN_WEB = "open_web"


class EvaluationPolicy(V2SchemaModel):
    """Versioned permissions for an evaluation run."""

    schema_version: SchemaVersion
    policy_id: NonEmptyStr
    policy_version: NonEmptyStr
    mode: EvaluationMode
    qa_profile: NonEmptyStr
    allowed_knowledge_layers: list[KnowledgeLayer] = Field(default_factory=list)
    allowed_tools: list[NonEmptyStr] = Field(default_factory=list)
    allow_source_reported_answers: bool = False
    allow_product_specific_fallbacks: bool = False
    allow_builtin_factor_fallbacks: bool = False
    allow_placeholder_factors: bool = False
    allow_exact_product_oracle: bool = False
    allow_gold_access: bool = False
    allow_open_web: bool = False
    allow_cross_condition_cache: bool = False
    allow_unrecorded_tool_calls: bool = False
    allow_unverified_factors: bool = False
    violation_action: PolicyViolationAction = PolicyViolationAction.INVALIDATE
    max_model_calls: int | None = Field(None, ge=0)
    max_total_tokens: int | None = Field(None, ge=0)

    @field_validator("allowed_knowledge_layers", "allowed_tools")
    @classmethod
    def _unique_permissions(cls, value: list, info) -> list:
        rendered = [str(item.value if isinstance(item, Enum) else item) for item in value]
        validate_unique(rendered, info.field_name)
        return value

    @model_validator(mode="after")
    def _sealed_mode_is_conservative(self) -> Self:
        if self.mode == EvaluationMode.SEALED:
            prohibited = {
                "allow_source_reported_answers": self.allow_source_reported_answers,
                "allow_product_specific_fallbacks": self.allow_product_specific_fallbacks,
                "allow_builtin_factor_fallbacks": self.allow_builtin_factor_fallbacks,
                "allow_placeholder_factors": self.allow_placeholder_factors,
                "allow_exact_product_oracle": self.allow_exact_product_oracle,
                "allow_gold_access": self.allow_gold_access,
                "allow_open_web": self.allow_open_web,
                "allow_cross_condition_cache": self.allow_cross_condition_cache,
                "allow_unrecorded_tool_calls": self.allow_unrecorded_tool_calls,
                "allow_unverified_factors": self.allow_unverified_factors,
            }
            enabled = sorted(name for name, flag in prohibited.items() if flag)
            if enabled:
                raise ValueError(f"sealed policy enables prohibited permissions: {enabled}")
            if KnowledgeLayer.OPEN_WEB in self.allowed_knowledge_layers:
                raise ValueError("sealed policy cannot expose the open_web knowledge layer")
            if self.violation_action != PolicyViolationAction.INVALIDATE:
                raise ValueError("sealed policy must use violation_action=invalidate")
        if self.mode == EvaluationMode.OPEN_WEB and not self.allow_open_web:
            raise ValueError("open_web mode requires allow_open_web=true")
        return self


class RunStatus(str, Enum):
    """Lifecycle and validity state of one task run."""

    PENDING = "pending"
    RUNNING = "running"
    VALID = "valid"
    INVALID = "invalid"
    FAILED = "failed"


class RunManifest(V2SchemaModel):
    """Reproducibility and integrity audit for one isolated task run."""

    schema_version: SchemaVersion
    run_id: NonEmptyStr
    case_id: NonEmptyStr
    task_id: NonEmptyStr
    task_type: TaskType
    evaluation_policy_id: NonEmptyStr
    evaluation_policy_version: NonEmptyStr
    provider: NonEmptyStr
    model_name: NonEmptyStr
    code_revision: NonEmptyStr
    prompt_hash: Sha256Digest
    evidence_snapshot_id: NonEmptyStr
    factor_registry_snapshot_id: str | None = None
    factor_registry_snapshot_hash: Sha256Digest | None = None
    skill_versions: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    rag_snapshot_ids: list[NonEmptyStr] = Field(default_factory=list)
    tool_versions: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    scorer_version: str | None = None
    seed: int | None = None
    temperature: float | None = Field(None, ge=0)
    started_at: datetime
    completed_at: datetime | None = None
    input_tokens: int | None = Field(None, ge=0)
    output_tokens: int | None = Field(None, ge=0)
    total_tokens: int | None = Field(None, ge=0)
    model_call_count: int = Field(0, ge=0)
    tool_call_count: int = Field(0, ge=0)
    retrieval_call_count: int = Field(0, ge=0)
    retrieval_query_hashes: list[Sha256Digest] = Field(default_factory=list)
    source_reported_used: bool = False
    product_specific_fallback_used: bool = False
    builtin_factor_fallback_used: bool = False
    placeholder_factor_used: bool = False
    exact_product_oracle_used: bool = False
    gold_accessed: bool = False
    cross_condition_cache_used: bool = False
    unrecorded_tool_call_count: int = Field(0, ge=0)
    recorded_tool_call_count: int = Field(0, ge=0)
    no_verified_factor_found_count: int = Field(0, ge=0)
    fallback_events: list[NonEmptyStr] = Field(default_factory=list)
    status: RunStatus
    invalid_reasons: list[NonEmptyStr] = Field(default_factory=list)
    output_hash: Sha256Digest | None = None
    result_path: str | None = None

    @field_validator("started_at", "completed_at")
    @classmethod
    def _timezone_aware(cls, value: datetime | None, info) -> datetime | None:
        return validate_timezone_aware(value, info.field_name)

    @field_validator("rag_snapshot_ids", "retrieval_query_hashes", "invalid_reasons")
    @classmethod
    def _unique_lists(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @field_validator("result_path")
    @classmethod
    def _safe_result_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_relative_posix_path(value)

    @model_validator(mode="after")
    def _manifest_is_internally_consistent(self) -> Self:
        if self.completed_at is not None and self.completed_at < self.started_at:
            raise ValueError("completed_at must not precede started_at")
        if self.task_type == TaskType.FACTOR_MATCHING:
            if not self.factor_registry_snapshot_id or not self.factor_registry_snapshot_hash:
                raise ValueError("factor-matching runs require a factor registry snapshot")
        if (self.factor_registry_snapshot_id is None) != (
            self.factor_registry_snapshot_hash is None
        ):
            raise ValueError("factor registry snapshot ID and hash must be provided together")
        if self.input_tokens is not None and self.output_tokens is not None:
            expected_total = self.input_tokens + self.output_tokens
            if self.total_tokens is None:
                self.total_tokens = expected_total
            elif self.total_tokens != expected_total:
                raise ValueError("total_tokens must equal input_tokens + output_tokens")
        if self.status == RunStatus.INVALID and not self.invalid_reasons:
            raise ValueError("invalid runs require invalid_reasons")
        if self.status != RunStatus.INVALID and self.invalid_reasons:
            raise ValueError("invalid_reasons are only valid when status=invalid")
        prohibited_flags = {
            "source_reported_used": self.source_reported_used,
            "product_specific_fallback_used": self.product_specific_fallback_used,
            "builtin_factor_fallback_used": self.builtin_factor_fallback_used,
            "placeholder_factor_used": self.placeholder_factor_used,
            "exact_product_oracle_used": self.exact_product_oracle_used,
            "gold_accessed": self.gold_accessed,
            "cross_condition_cache_used": self.cross_condition_cache_used,
            "unrecorded_tool_calls_used": self.unrecorded_tool_call_count > 0,
        }
        if self.status == RunStatus.VALID:
            used = sorted(name for name, flag in prohibited_flags.items() if flag)
            if used:
                raise ValueError(f"valid run records prohibited integrity events: {used}")
        return self


__all__ = [
    "EvaluationMode",
    "EvaluationPolicy",
    "KnowledgeLayer",
    "PolicyViolationAction",
    "RunManifest",
    "RunStatus",
]
