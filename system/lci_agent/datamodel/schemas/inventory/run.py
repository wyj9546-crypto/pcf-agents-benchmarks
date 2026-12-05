"""Auditable run records for successful and failed LCI generations."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from datamodel.schemas.inventory.common import (
    LCISchemaModel,
    MappingInterfaceMode,
    NonEmptyStr,
    SCHEMA_VERSION,
    SchemaVersion,
    Sha256Digest,
    StableId,
    validate_relative_posix_path,
    validate_timezone_aware,
    validate_unique,
)


class ParseStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class RunStatus(str, Enum):
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    INVALID = "invalid"
    FAILED = "failed"


class TokenUsage(LCISchemaModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _total_is_consistent(self) -> Self:
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("total_tokens must equal input_tokens + output_tokens")
        if self.cached_tokens > self.input_tokens:
            raise ValueError("cached_tokens must not exceed input_tokens")
        return self


class LCIRunLog(LCISchemaModel):
    schema_version: SchemaVersion = SCHEMA_VERSION
    contract_type: Literal["lci_run_log"] = "lci_run_log"
    run_id: StableId
    case_id: StableId
    answer_id: StableId | None = None
    model_provider: NonEmptyStr
    requested_model: NonEmptyStr
    response_model: NonEmptyStr
    started_at: datetime
    finished_at: datetime
    latency_ms: int = Field(..., ge=0)
    token_usage: TokenUsage
    cost_usd: float = Field(..., ge=0)
    raw_response_hash: Sha256Digest
    parsed_answer_hash: Sha256Digest | None = None
    parse_status: ParseStatus
    run_status: RunStatus
    error_type: str | None = None
    error_message: str | None = None
    accessed_paths: list[NonEmptyStr] = Field(default_factory=list)
    visibility_scope: Literal["visible_inputs_only"] = "visible_inputs_only"
    mapping_interface: Literal[MappingInterfaceMode.FUTURE_INTERFACE] = (
        MappingInterfaceMode.FUTURE_INTERFACE
    )

    @field_validator("started_at", "finished_at")
    @classmethod
    def _aware_time(cls, value: datetime, info) -> datetime:
        checked = validate_timezone_aware(value, info.field_name)
        assert checked is not None
        return checked

    @field_validator("accessed_paths")
    @classmethod
    def _agent_paths_only(cls, value: list[str]) -> list[str]:
        validate_unique(value, "accessed_paths")
        for path in value:
            checked = validate_relative_posix_path(path)
            if not checked.startswith(("visible/", "inputs/")):
                raise ValueError("LCI run logs may record only Agent-visible paths")
        return value

    @model_validator(mode="after")
    def _status_is_coherent(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at must be >= started_at")
        if self.parse_status == ParseStatus.SUCCEEDED:
            if self.answer_id is None or self.parsed_answer_hash is None:
                raise ValueError("successful parsing requires answer_id and parsed_answer_hash")
            if self.error_type is not None or self.error_message is not None:
                raise ValueError("successful parsing must not contain parse errors")
        else:
            if not self.error_type or not self.error_message:
                raise ValueError("parse failure requires error_type and error_message")
            if self.run_status == RunStatus.COMPLETED:
                raise ValueError("parse failure cannot be a completed run")
            if self.answer_id is not None or self.parsed_answer_hash is not None:
                raise ValueError("parse failure must not claim a parsed answer")
        return self


__all__ = ["LCIRunLog", "ParseStatus", "RunStatus", "TokenUsage"]
