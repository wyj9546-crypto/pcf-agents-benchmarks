"""Opt-in BOM v2 contracts; the frozen v1 service contracts are unchanged."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Protocol, Self

from pydantic import Field, model_validator

from agents.decomposition.contracts import (
    DecompositionBudget, DecompositionRequest, DispatchPolicy, EvidenceBundle,
    InitialDecomposition, ModelCallAudit, SubtreePatch,
)
from datamodel.schemas.task.common import NonEmptyStr, NumericRange, SystemBoundary, V2SchemaModel
from datamodel.schemas.task.decomposition_output import DecompositionNode, DecompositionResult


class StopRule(str, Enum):
    DATABASE = "database"
    FIXED_DEPTH = "fixed_depth"
    EXHAUSTIVE = "exhaustive"


class DispatchRule(str, Enum):
    CONDITIONAL = "conditional"
    NONE = "none"
    ALL = "all"


class BOMPolicyV2(V2SchemaModel):
    mode: Literal["bom_v2"] = "bom_v2"
    threshold_status: Literal["待开发集诊断确定"] = "待开发集诊断确定"
    stop_rule: StopRule = StopRule.DATABASE
    dispatch_rule: DispatchRule = DispatchRule.CONDITIONAL
    c: float = Field(default=0.01, ge=0, le=1)
    max_truncated_upper: float = Field(default=0.05, ge=0, le=0.05)
    x: float = Field(default=0.10, ge=0, le=1)
    n: int = Field(default=4, ge=0)
    max_depth: int = Field(default=6, ge=1, le=20)
    fixed_depth: int = Field(default=3, ge=1, le=20)
    round_max_depth: int = Field(default=2, ge=1, le=20)
    round_max_nodes: int = Field(default=24, ge=1, le=500)
    K: int = Field(default=4, ge=0, le=100)
    R: int = Field(default=2, ge=1, le=20)
    minimum_score: int = Field(default=1, ge=1, le=3)
    low_confidence: float = Field(default=0.6, ge=0, le=1)
    group_small_nodes: bool = True
    high_impact_terms: list[NonEmptyStr] = Field(
        default_factory=lambda: DispatchPolicy().low_mass_high_impact_terms
    )
    catalog_limit: int = Field(default=10, ge=1, le=50)
    budget: DecompositionBudget = Field(default_factory=DecompositionBudget)
    model_slug: str | None = None
    temperature: float = Field(default=0, ge=0, le=2)


class PublicBOMRequest(V2SchemaModel):
    """Deliberately has no complexity/stratification or hidden-reference fields."""

    case_id: NonEmptyStr
    answer_id: NonEmptyStr
    product_name: NonEmptyStr
    product_model: str | None = None
    product_context: str = ""
    functional_unit: NonEmptyStr
    system_boundary: SystemBoundary
    target_granularity: NonEmptyStr
    geography: str | None = None
    total_mass_kg: float | None = Field(default=None, gt=0)

    @classmethod
    def from_request(cls, request: DecompositionRequest) -> PublicBOMRequest:
        return cls.model_validate(request.model_dump(exclude={"complexity"}))


class ScreeningShare(V2SchemaModel):
    """A whole-product share, not a fraction relative to the immediate parent."""

    lower: float = Field(default=0, ge=0, le=1)
    upper: float = Field(..., ge=0, le=1)
    basis_tier: Literal["T1", "T2", "T3", "T4", "T5"]
    derivation: NonEmptyStr
    source_ids: list[NonEmptyStr] = Field(default_factory=list)
    assumption_id: str | None = None

    @model_validator(mode="after")
    def _supported_interval(self) -> Self:
        if self.lower > self.upper:
            raise ValueError("screening share lower exceeds upper")
        if not self.source_ids and not self.assumption_id:
            raise ValueError("screening share needs a source or disclosed assumption")
        return self


class NodeObservation(V2SchemaModel):
    """Only observations obtainable from visible runtime inputs may be supplied."""

    screening_share: ScreeningShare | None = None
    estimated_children: int | None = Field(default=None, ge=0)
    multi_material: bool = False
    multi_process: bool = False
    evidence_conflict: bool = False
    confidence: float | None = Field(default=None, ge=0, le=1)
    category: str | None = None
    irreducible: bool = False
    irreducible_reason: str | None = None
    basis_tier: Literal["T1", "T2", "T3", "T4", "T5"] | None = None
    method: str | None = None
    derivation: str | None = None
    source_ids: list[NonEmptyStr] = Field(default_factory=list)
    assumption_id: str | None = None

    @model_validator(mode="after")
    def _irreducibility_has_reason(self) -> Self:
        if self.irreducible and not self.irreducible_reason:
            raise ValueError("irreducible requires an observable reason, not just a node kind")
        return self


class BOMInitial(InitialDecomposition):
    observations: dict[str, NodeObservation] = Field(default_factory=dict)


class BOMTask(V2SchemaModel):
    task_id: NonEmptyStr
    actor: Literal["main", "subagent"]
    subagent_id: str | None = None
    round_index: int = Field(..., ge=1)
    parent_ids: list[NonEmptyStr] = Field(..., min_length=1)
    first_level_root_ids: list[NonEmptyStr] = Field(..., min_length=1)
    parents: list[DecompositionNode] = Field(..., min_length=1)
    paths: dict[str, list[str]]
    observations: dict[str, NodeObservation]
    evidence: EvidenceBundle
    requires_estimation: list[str] = Field(default_factory=list)
    can_dispatch_subagents: Literal[False] = False
    max_output_tokens: int = Field(..., ge=1)


class BOMExpansion(V2SchemaModel):
    patches: list[SubtreePatch]
    observations: dict[str, NodeObservation] = Field(default_factory=dict)
    model_call: ModelCallAudit


class DatabaseContext(V2SchemaModel):
    node: DecompositionNode
    target_granularity: NonEmptyStr
    functional_unit: NonEmptyStr
    system_boundary: SystemBoundary
    geography: str | None = None
    records: list[dict[str, Any]] = Field(default_factory=list)
    at_hard_limit: bool = False
    catalog_errors: list[str] = Field(default_factory=list)
    max_output_tokens: int = Field(..., ge=1)


class DatabaseDecision(V2SchemaModel):
    action: Literal["stop", "continue", "proxy"]
    reason: NonEmptyStr
    candidate_ids: list[NonEmptyStr] = Field(default_factory=list)
    granularity_met: bool = False
    # All five comparisons must be justified for stop/proxy. They express
    # compatibility, including an explicitly justified proxy, not exact identity.
    compatibility: dict[str, bool] = Field(default_factory=dict)
    proxy_disclosure: str | None = None


class DatabaseReply(V2SchemaModel):
    decision: DatabaseDecision
    model_call: ModelCallAudit


class EstimationRequest(V2SchemaModel):
    node_id: NonEmptyStr
    reason_code: Literal[
        "estimate_missing_quantity", "estimate_missing_evidence", "estimate_incomplete_basis",
    ]
    tiers: list[str] = Field(default_factory=lambda: ["T1", "T2", "T3", "T4", "T5"])
    required_fields: list[str] = Field(default_factory=lambda: [
        "basis_tier", "method", "derivation_or_source", "value", "range",
        "confidence", "assumption_id",
    ])
    status: Literal["requested", "fulfilled"] = "requested"


class NodeQuantity(V2SchemaModel):
    value: float | None = None
    unit: str | None = None
    range: NumericRange | None = None
    basis_tier: str | None = None
    confidence: float | None = None
    method: str | None = None
    derivation: str | None = None
    source: list[str] = Field(default_factory=list)
    assumption_id: str | None = None


class BOMNodeRecord(V2SchemaModel):
    node_id: NonEmptyStr
    parent_id: str | None
    path: list[str]
    depth: int = Field(..., ge=0)
    status: Literal["stopped", "truncated", "proxy", "needs_expansion"]
    reason_code: NonEmptyStr
    quantity: NodeQuantity
    evidence_or_assumption: list[str]
    candidate_dataset: list[str] = Field(default_factory=list)
    subagent_id: str | None = None
    screening_share_upper: float | None = None
    incomplete: bool = False
    proxy_disclosure: str | None = None
    estimate_pending: bool = False
    proxy_assumption_id: str | None = None


class BOMRunAudit(V2SchemaModel):
    policy_hash: NonEmptyStr
    events: list[dict[str, Any]] = Field(default_factory=list)
    calls: list[dict[str, Any]] = Field(default_factory=list)
    rounds_completed: int = 0
    subagent_tasks: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0
    usage_incomplete: bool = False
    truncated_upper_total: float = 0
    incomplete_node_count: int = 0
    pending_estimation_count: int = 0
    elapsed_seconds: float = 0


class BOMResultV2(DecompositionResult):
    policy: BOMPolicyV2
    node_records: list[BOMNodeRecord]
    estimation_requests: list[EstimationRequest]
    run_audit: BOMRunAudit


class BOMExecutor(Protocol):
    async def initial_decomposition(
        self, request: PublicBOMRequest, evidence: EvidenceBundle,
        policy: BOMPolicyV2, *, max_output_tokens: int,
    ) -> BOMInitial: ...

    async def expand(
        self, request: PublicBOMRequest, task: BOMTask, policy: BOMPolicyV2,
    ) -> BOMExpansion: ...

    async def assess_database(
        self, request: PublicBOMRequest, context: DatabaseContext, policy: BOMPolicyV2,
    ) -> DatabaseReply: ...


class ScreeningUpdater(Protocol):
    """A4 integration port: pure/local recomputation, never an unmetered LLM call."""

    def __call__(
        self, request: PublicBOMRequest, tree: DecompositionResult,
        observations: dict[str, NodeObservation],
    ) -> dict[str, ScreeningShare]: ...
