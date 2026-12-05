"""Typed contracts for the product-decomposition service boundary."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Protocol, Self

from pydantic import Field, field_validator, model_validator

from datamodel.schemas.task.common import (
    NonEmptyStr,
    NumericRange,
    ProductComplexity,
    Sha256Digest,
    SystemBoundary,
    V2SchemaModel,
    validate_unique,
)
from datamodel.schemas.task.decomposition import ConceptKind
from datamodel.schemas.task.decomposition_output import (
    DecompositionNode,
    DecompositionResult as ScorerDecompositionResult,
)


class DecompositionMode(str, Enum):
    SINGLE_AGENT = "single_agent"
    V0_TREE = "v0_tree"
    ADAPTIVE = "adaptive"


class RootPromptProfile(str, Enum):
    MODE_DEFAULT = "mode_default"
    SINGLE_AGENT_COMPLETE = "single_agent_complete"


class StopReason(str, Enum):
    MAPPABLE_LEAF = "mappable_leaf"
    TARGET_GRANULARITY = "target_granularity"
    EVIDENCE_EXHAUSTED = "evidence_exhausted"
    FIXED_POINT = "fixed_point"
    BUDGET_EXHAUSTED = "budget_exhausted"
    MAX_DEPTH = "max_depth"
    MODE_COMPLETE = "mode_complete"
    INVALID_PATCH = "invalid_patch"


class EvidenceArtifact(V2SchemaModel):
    evidence_id: NonEmptyStr
    title: NonEmptyStr
    content: NonEmptyStr
    source_locator: NonEmptyStr
    relevance_tags: list[NonEmptyStr] = Field(default_factory=list)
    node_hints: list[NonEmptyStr] = Field(default_factory=list)
    conflict_ids: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator("relevance_tags", "node_hints", "conflict_ids")
    @classmethod
    def _unique_lists(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)


class SkillReference(V2SchemaModel):
    skill_id: NonEmptyStr
    version: NonEmptyStr
    content: NonEmptyStr


class RetrievalRecord(V2SchemaModel):
    retrieval_id: NonEmptyStr
    query: NonEmptyStr
    returned_evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    source_layer: NonEmptyStr
    hit_count: int = Field(..., ge=0)


class EvidenceBundle(V2SchemaModel):
    bundle_id: NonEmptyStr
    artifacts: list[EvidenceArtifact] = Field(..., min_length=1)
    disclosed_conflicts: list[NonEmptyStr] = Field(default_factory=list)
    disclosed_missing_information: list[NonEmptyStr] = Field(default_factory=list)
    skills: list[SkillReference] = Field(default_factory=list)
    retrievals: list[RetrievalRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        validate_unique([item.evidence_id for item in self.artifacts], "evidence_id")
        validate_unique([item.skill_id for item in self.skills], "skill_id")
        validate_unique([item.retrieval_id for item in self.retrievals], "retrieval_id")
        return self


class DecompositionRequest(V2SchemaModel):
    case_id: NonEmptyStr
    answer_id: NonEmptyStr
    product_name: NonEmptyStr
    product_model: str | None = None
    product_context: str = ""
    functional_unit: NonEmptyStr
    system_boundary: SystemBoundary
    target_granularity: NonEmptyStr
    complexity: ProductComplexity
    geography: str | None = None
    total_mass_kg: float | None = Field(default=None, gt=0)


class DecompositionBudget(V2SchemaModel):
    max_model_calls: int = Field(default=20, ge=1, le=200)
    max_worker_calls: int = Field(default=12, ge=0, le=100)
    max_parallel_workers: int = Field(default=4, ge=1, le=16)
    max_total_tokens: int = Field(default=80_000, ge=1)
    max_cost_usd: float = Field(default=20.0, ge=0)
    max_elapsed_seconds: float = Field(default=600.0, gt=0, le=7200)
    per_worker_timeout_seconds: float = Field(default=90.0, gt=0, le=600)
    input_cost_per_1k_tokens: float = Field(default=0.0, ge=0)
    output_cost_per_1k_tokens: float = Field(default=0.0, ge=0)
    root_max_output_tokens: int = Field(default=4096, ge=1)
    worker_max_output_tokens: int = Field(default=2048, ge=1)
    reserved_input_tokens_per_call: int = Field(default=0, ge=0)
    min_output_tokens_per_call: int = Field(default=1, ge=1)
    max_prompt_characters_per_call: int | None = Field(default=None, ge=1)


class DispatchPolicy(V2SchemaModel):
    minimum_score: int = Field(default=3, ge=1, le=8)
    semantic_qa_score: int = Field(default=5, ge=1, le=8)
    accounting_importance_mass_fraction: float = Field(default=0.05, ge=0, le=1)
    uncertainty_threshold: float = Field(default=0.6, ge=0, le=1)
    low_mass_high_impact_terms: list[NonEmptyStr] = Field(
        default_factory=lambda: [
            "chip",
            "semiconductor",
            "pcb",
            "circuit",
            "battery",
            "rare earth",
            "precious metal",
            "芯片",
            "电路",
            "电池",
            "稀土",
            "贵金属",
        ]
    )


class DecompositionPolicy(V2SchemaModel):
    mode: DecompositionMode
    root_prompt_profile: RootPromptProfile = RootPromptProfile.MODE_DEFAULT
    max_depth: int = Field(default=6, ge=1, le=20)
    budget: DecompositionBudget = Field(default_factory=DecompositionBudget)
    dispatch: DispatchPolicy = Field(default_factory=DispatchPolicy)
    enable_local_qa: bool = True
    allow_replace_existing_children: bool = False
    temperature: float = Field(default=0.0, ge=0, le=2)
    model_slug: str | None = None


class NodeSummary(V2SchemaModel):
    node_id: NonEmptyStr
    name: NonEmptyStr
    kind: ConceptKind
    status: NonEmptyStr
    quantity: str | None = None


class ParentConstraint(V2SchemaModel):
    parent_id: NonEmptyStr
    allowed_kinds: list[ConceptKind] = Field(..., min_length=1)
    expected_quantity_range: NumericRange | None = None
    require_evidence_for_assertions: bool = True
    preserve_siblings: bool = True


class WorkerContext(V2SchemaModel):
    worker_id: NonEmptyStr
    parent_id: NonEmptyStr
    depth: int = Field(..., ge=1)
    dispatch_score: int = Field(..., ge=0, le=8)
    dispatch_reasons: list[NonEmptyStr] = Field(..., min_length=1)
    ancestor_path: list[NodeSummary] = Field(..., min_length=1)
    sibling_summaries: list[NodeSummary] = Field(default_factory=list)
    parent_constraint: ParentConstraint
    local_evidence: list[EvidenceArtifact] = Field(default_factory=list)
    skills: list[SkillReference] = Field(default_factory=list)
    target_granularity: NonEmptyStr
    stop_rules: list[StopReason] = Field(..., min_length=1)
    max_output_tokens: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _scope_is_consistent(self) -> Self:
        if self.ancestor_path[-1].node_id != self.parent_id:
            raise ValueError("ancestor_path must terminate at parent_id")
        if self.parent_constraint.parent_id != self.parent_id:
            raise ValueError("parent_constraint must target parent_id")
        return self


class ModelCallAudit(V2SchemaModel):
    call_id: NonEmptyStr
    role: Literal["root", "worker"]
    model_name: NonEmptyStr
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    latency_seconds: float = Field(..., ge=0)
    cost_usd: float = Field(default=0.0, ge=0)
    parse_error: str | None = None
    cache_status: Literal["not_used", "hit", "miss", "unknown"] = "unknown"
    requested_model: str | None = None
    provider_response_model: str | None = None
    system_fingerprint: str | None = None
    system_prompt_hash: Sha256Digest | None = None
    user_prompt_hash: Sha256Digest | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_output_tokens: int | None = Field(default=None, ge=1)
    system_prompt_characters: int | None = Field(default=None, ge=0)
    user_prompt_characters: int | None = Field(default=None, ge=0)
    total_prompt_characters: int | None = Field(default=None, ge=0)
    max_prompt_characters_per_call: int | None = Field(default=None, ge=1)
    raw_response_hash: Sha256Digest | None = None
    finish_reason: str | None = None
    response_normalizations: list[NonEmptyStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def _prompt_character_audit_is_complete(self) -> Self:
        values = (
            self.system_prompt_characters,
            self.user_prompt_characters,
            self.total_prompt_characters,
            self.max_prompt_characters_per_call,
        )
        if not any(value is not None for value in values):
            return self
        if any(value is None for value in values):
            raise ValueError("prompt character audit fields must be supplied together")
        assert self.system_prompt_characters is not None
        assert self.user_prompt_characters is not None
        assert self.total_prompt_characters is not None
        assert self.max_prompt_characters_per_call is not None
        if self.total_prompt_characters != (
            self.system_prompt_characters + self.user_prompt_characters
        ):
            raise ValueError("total prompt characters must equal system plus user")
        if self.total_prompt_characters > self.max_prompt_characters_per_call:
            raise ValueError("model prompt exceeds the declared character budget")
        return self


class ToolCallAudit(V2SchemaModel):
    tool_call_id: NonEmptyStr
    tool_name: NonEmptyStr
    worker_id: str | None = None
    status: Literal["succeeded", "failed", "blocked"]
    detail: str | None = None


class InitialDecomposition(V2SchemaModel):
    result: ScorerDecompositionResult
    model_call: ModelCallAudit
    tool_calls: list[ToolCallAudit] = Field(default_factory=list)

    @model_validator(mode="after")
    def _root_call_role(self) -> Self:
        if self.model_call.role != "root":
            raise ValueError("initial decomposition requires a root model-call audit")
        return self


class SubtreePatch(V2SchemaModel):
    parent_id: NonEmptyStr
    operation: Literal["replace_children"] = "replace_children"
    nodes: list[DecompositionNode] = Field(default_factory=list)
    unresolved_questions: list[NonEmptyStr] = Field(default_factory=list)
    evidence_refs: list[NonEmptyStr] = Field(default_factory=list)
    normalization_notes: list[NonEmptyStr] = Field(default_factory=list)
    worker_run_id: NonEmptyStr
    skill_versions: list[NonEmptyStr] = Field(default_factory=list)
    model_call: ModelCallAudit
    tool_calls: list[ToolCallAudit] = Field(default_factory=list)

    @model_validator(mode="after")
    def _worker_call_role(self) -> Self:
        if self.model_call.role != "worker":
            raise ValueError("subtree patch requires a worker model-call audit")
        return self


class MergeIssue(V2SchemaModel):
    code: NonEmptyStr
    severity: Literal["warning", "error"]
    node_id: str | None = None
    message: NonEmptyStr


class MergeOutcome(V2SchemaModel):
    accepted: bool
    result: ScorerDecompositionResult
    issues: list[MergeIssue] = Field(default_factory=list)


class QARepairRequest(V2SchemaModel):
    request_id: NonEmptyStr
    parent_id: NonEmptyStr
    issue_code: NonEmptyStr
    severity: Literal["warning", "error"]
    instruction: NonEmptyStr
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    scope: Literal["local_subtree"] = "local_subtree"


class WorkerAudit(V2SchemaModel):
    worker_id: NonEmptyStr
    parent_id: NonEmptyStr
    dispatch_score: int = Field(..., ge=0, le=8)
    dispatch_reasons: list[NonEmptyStr]
    status: Literal["completed", "rejected", "timeout", "failed"]
    patch_node_count: int = Field(default=0, ge=0)
    stop_reason: StopReason
    issue_codes: list[NonEmptyStr] = Field(default_factory=list)
    normalization_notes: list[NonEmptyStr] = Field(default_factory=list)


class DecompositionRunAudit(V2SchemaModel):
    mode: DecompositionMode
    model_calls: list[ModelCallAudit] = Field(default_factory=list)
    tool_calls: list[ToolCallAudit] = Field(default_factory=list)
    retrievals: list[RetrievalRecord] = Field(default_factory=list)
    workers: list[WorkerAudit] = Field(default_factory=list)
    total_input_tokens: int = Field(default=0, ge=0)
    total_output_tokens: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0)
    worker_calls: int = Field(default=0, ge=0)
    qa_request_count: int = Field(default=0, ge=0)
    stop_reasons: dict[NonEmptyStr, int] = Field(default_factory=dict)
    final_stop_reason: StopReason
    budget_exhausted: bool = False


class DecompositionResult(ScorerDecompositionResult):
    run_audit: DecompositionRunAudit
    qa_repair_requests: list[QARepairRequest] = Field(default_factory=list)


class DecompositionExecutor(Protocol):
    async def initial_decomposition(
        self,
        request: DecompositionRequest,
        evidence: EvidenceBundle,
        policy: DecompositionPolicy,
    ) -> InitialDecomposition: ...

    async def decompose_subtree(
        self,
        request: DecompositionRequest,
        context: WorkerContext,
        policy: DecompositionPolicy,
    ) -> SubtreePatch: ...


__all__ = [
    "DecompositionBudget",
    "DecompositionExecutor",
    "DecompositionMode",
    "DecompositionPolicy",
    "DecompositionRequest",
    "DecompositionResult",
    "DecompositionRunAudit",
    "DispatchPolicy",
    "EvidenceArtifact",
    "EvidenceBundle",
    "InitialDecomposition",
    "MergeIssue",
    "MergeOutcome",
    "ModelCallAudit",
    "NodeSummary",
    "ParentConstraint",
    "QARepairRequest",
    "RootPromptProfile",
    "RetrievalRecord",
    "SkillReference",
    "StopReason",
    "SubtreePatch",
    "ToolCallAudit",
    "WorkerAudit",
    "WorkerContext",
]
