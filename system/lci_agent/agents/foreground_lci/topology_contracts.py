"""Typed contracts for comparable Foreground LCI Agent topologies."""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import Enum
from typing import Literal, Protocol, Self

from pydantic import Field, field_validator, model_validator

from agents.foreground_lci.contracts import (
    ForegroundLCIBuildResult,
    ForegroundLCIPolicy,
    FrozenLCIEvidenceArtifact,
    LCIBuildStage,
    LCIBuildStatus,
    LCIPromptContext,
    LCIPromptContextBlock,
    LCIPromptContextKind,
    LCIRelationDraft,
    LCIModelResponse,
    LCIValidationFinding,
    LCIValidationSeverity,
)
from datamodel.schemas.inventory import (
    ActivityDescriptor,
    AssumptionOrUnknown,
    ForegroundLCIAnswer,
    ForegroundProcessNode,
    ProductStructureKind,
    ProductStructureNode,
    RelationType,
    StopRule,
)
from datamodel.schemas.inventory.graph import Exchange
from datamodel.schemas.inventory.common import (
    LCISchemaModel,
    MAX_LCI_EVIDENCE_RECORDS,
    MAX_LCI_OBJECTS,
    MAX_LCI_RELATIONS,
    NonEmptyStr,
    FunctionalUnit,
    Sha256Digest,
    StableId,
    TimeRange,
    validate_relative_posix_path,
    validate_timezone_aware,
    validate_unique,
)


class LCIAgentTopology(str, Enum):
    RAW_MODEL = "raw_model"
    STRUCTURED_SINGLE_AGENT = "structured_single_agent"
    SINGLE_AGENT_SKILL = "single_agent_skill"
    SINGLE_AGENT_RAG = "single_agent_rag"
    SINGLE_AGENT_SKILL_RAG = "single_agent_skill_rag"
    SINGLE_AGENT_QA = "single_agent_qa"
    SINGLE_AGENT_BOUNDED_SUBAGENT = "single_agent_bounded_subagent"
    ADAPTIVE_MULTI_AGENT = "adaptive_multi_agent"
    FULL_LCI_AGENT = "full_lci_agent"


class LCIRootStrategy(str, Enum):
    RAW_ONE_SHOT = "raw_one_shot"
    STRUCTURED_TWO_STAGE = "structured_two_stage"


class LCIInputModality(str, Enum):
    TEXT_ONLY = "text_only"
    TEXT_PLUS_IMAGES = "text_plus_images"


class LCIBudgetRegime(str, Enum):
    NATURAL = "natural"
    MATCHED_DIAGNOSTIC = "matched_diagnostic"


class LCITopologyCallRole(str, Enum):
    RAW_ROOT = "raw_root"
    STRUCTURE_ROOT = "structure_root"
    INVENTORY_ROOT = "inventory_root"
    INVENTORY_FLOW_SHARD = "inventory_flow_shard"
    INVENTORY_FLOW_SHARD_QA = "inventory_flow_shard_qa"
    STRUCTURE_RELATION_QA = "structure_relation_qa"
    STRUCTURE_QUANTITY_QA = "structure_quantity_qa"
    STRUCTURE_STOP_QA = "structure_stop_qa"
    INVENTORY_INTERFACE_QA = "inventory_interface_qa"
    FINAL_GRAPH_QA = "final_graph_qa"
    WORKER = "worker"
    QA = "qa"


class LCIPatchDisposition(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    EMPTY = "empty"
    FAILED = "failed"
    BUDGET_BLOCKED = "budget_blocked"


class LCITopologyProfile(LCISchemaModel):
    topology: LCIAgentTopology
    root_strategy: LCIRootStrategy
    use_structured_contract: bool
    use_skills: bool
    use_rag: bool
    use_qa: bool
    use_workers: bool
    adaptive_dispatch: bool
    maximum_workers: int = Field(default=0, ge=0, le=16)
    maximum_qa_calls: int = Field(default=0, ge=0, le=8)

    @model_validator(mode="after")
    def _features_are_coherent(self) -> Self:
        if self.root_strategy == LCIRootStrategy.RAW_ONE_SHOT and self.use_structured_contract:
            raise ValueError("raw_one_shot cannot claim the structured root contract")
        if self.root_strategy == LCIRootStrategy.STRUCTURED_TWO_STAGE and not (
            self.use_structured_contract
        ):
            raise ValueError("structured_two_stage requires the structured root contract")
        if self.use_workers != (self.maximum_workers > 0):
            raise ValueError("worker enablement and maximum_workers disagree")
        if self.use_qa != (self.maximum_qa_calls > 0):
            raise ValueError("QA enablement and maximum_qa_calls disagree")
        if self.adaptive_dispatch and not self.use_workers:
            raise ValueError("adaptive dispatch requires workers")
        expected = {
            LCIAgentTopology.RAW_MODEL: (
                LCIRootStrategy.RAW_ONE_SHOT, False, False, False, False, False, False
            ),
            LCIAgentTopology.STRUCTURED_SINGLE_AGENT: (
                LCIRootStrategy.STRUCTURED_TWO_STAGE, True, False, False, False, False, False
            ),
            LCIAgentTopology.SINGLE_AGENT_SKILL: (
                LCIRootStrategy.STRUCTURED_TWO_STAGE, True, True, False, False, False, False
            ),
            LCIAgentTopology.SINGLE_AGENT_RAG: (
                LCIRootStrategy.STRUCTURED_TWO_STAGE, True, False, True, False, False, False
            ),
            LCIAgentTopology.SINGLE_AGENT_SKILL_RAG: (
                LCIRootStrategy.STRUCTURED_TWO_STAGE, True, True, True, False, False, False
            ),
            LCIAgentTopology.SINGLE_AGENT_QA: (
                LCIRootStrategy.STRUCTURED_TWO_STAGE, True, False, False, True, False, False
            ),
            LCIAgentTopology.SINGLE_AGENT_BOUNDED_SUBAGENT: (
                LCIRootStrategy.STRUCTURED_TWO_STAGE, True, False, False, False, True, False
            ),
            LCIAgentTopology.ADAPTIVE_MULTI_AGENT: (
                LCIRootStrategy.STRUCTURED_TWO_STAGE, True, False, False, False, True, True
            ),
            LCIAgentTopology.FULL_LCI_AGENT: (
                LCIRootStrategy.STRUCTURED_TWO_STAGE, True, True, True, True, True, True
            ),
        }[self.topology]
        observed = (
            self.root_strategy,
            self.use_structured_contract,
            self.use_skills,
            self.use_rag,
            self.use_qa,
            self.use_workers,
            self.adaptive_dispatch,
        )
        if observed != expected:
            raise ValueError("topology feature flags differ from the fixed comparison matrix")
        if self.topology == LCIAgentTopology.SINGLE_AGENT_BOUNDED_SUBAGENT:
            if self.maximum_workers != 1:
                raise ValueError("bounded-subagent topology requires exactly one worker")
        return self


class LCITopologyBudget(LCISchemaModel):
    regime: LCIBudgetRegime = LCIBudgetRegime.NATURAL
    max_model_calls: int = Field(..., ge=1, le=64)
    max_worker_calls: int = Field(default=0, ge=0, le=32)
    max_qa_calls: int = Field(default=0, ge=0, le=16)
    max_parallel_workers: int = Field(default=1, ge=1, le=16)
    max_total_tokens: int = Field(..., ge=256, le=2_000_000)
    max_cost_usd: float = Field(..., ge=0.0)
    max_elapsed_ms: int = Field(..., ge=1, le=7_200_000)
    worker_max_output_tokens: int = Field(default=2_048, ge=128, le=131_072)
    qa_max_output_tokens: int = Field(default=2_048, ge=128, le=131_072)
    max_prompt_characters_per_call: int = Field(
        default=500_000, ge=1_000, le=4_000_000
    )

    @model_validator(mode="after")
    def _call_subbudgets_fit(self) -> Self:
        if self.max_worker_calls + self.max_qa_calls > self.max_model_calls:
            raise ValueError("worker and QA call caps exceed the total model-call cap")
        return self


class LCIImageReference(LCISchemaModel):
    image_id: StableId
    relative_path: NonEmptyStr
    media_type: Literal["image/jpeg", "image/png", "image/webp", "image/tiff"]
    content_hash: Sha256Digest
    caption: str | None = None
    locator: str | None = None

    @field_validator("relative_path")
    @classmethod
    def _visible_image_path(cls, value: str) -> str:
        checked = validate_relative_posix_path(value)
        if not checked.startswith("visible/"):
            raise ValueError("multimodal inputs must be Agent-visible artifacts")
        return checked


class LCIRawModelGateway(Protocol):
    """Port for the true bare-model arm without provider JSON mode."""

    async def generate_unstructured(
        self,
        *,
        stage: LCIBuildStage,
        system_prompt: str,
        user_prompt: str,
        max_output_tokens: int,
        policy: ForegroundLCIPolicy,
    ) -> LCIModelResponse: ...


class LCIMultimodalModelGateway(Protocol):
    """Reserved text-plus-images port; main text-only scoring never requires it."""

    async def generate_multimodal(
        self,
        *,
        stage: LCIBuildStage,
        system_prompt: str,
        user_prompt: str,
        images: list[LCIImageReference],
        structured_output: bool,
        max_output_tokens: int,
        policy: ForegroundLCIPolicy,
    ) -> LCIModelResponse: ...


class LCITopologyExecutionConfig(LCISchemaModel):
    condition_id: StableId
    profile: LCITopologyProfile
    budget: LCITopologyBudget
    modality: LCIInputModality = LCIInputModality.TEXT_ONLY
    images: list[LCIImageReference] = Field(default_factory=list, max_length=128)
    prompt_version: NonEmptyStr
    prompt_template_hash: Sha256Digest
    pricing_snapshot_id: StableId
    pricing_snapshot_hash: Sha256Digest
    shared_root_hash: Sha256Digest | None = None
    cross_condition_response_cache: Literal[False] = False
    enabled_rag_modules: list[
        Literal["method", "lifecycle_step", "industry_process"]
    ] = Field(
        default_factory=lambda: ["method", "lifecycle_step", "industry_process"]
    )
    dispatch_minimum_score: int = Field(default=3, ge=1, le=10)
    conflict_weight: int = Field(default=3, ge=0, le=5)
    low_confidence_weight: int = Field(default=2, ge=0, le=5)
    cross_domain_weight: int = Field(default=2, ge=0, le=5)
    complex_subtree_weight: int = Field(default=2, ge=0, le=5)
    missing_process_weight: int = Field(default=3, ge=0, le=5)

    @model_validator(mode="after")
    def _modality_and_budget_match(self) -> Self:
        if len(self.enabled_rag_modules) != len(set(self.enabled_rag_modules)):
            raise ValueError("enabled_rag_modules must be unique")
        if self.profile.use_rag and not self.enabled_rag_modules:
            raise ValueError("RAG-enabled topology requires at least one RAG module")
        if self.modality == LCIInputModality.TEXT_ONLY and self.images:
            raise ValueError("text_only conditions cannot carry image references")
        if self.modality == LCIInputModality.TEXT_PLUS_IMAGES and not self.images:
            raise ValueError("text_plus_images requires at least one image")
        if (
            self.shared_root_hash is not None
            and self.budget.regime != LCIBudgetRegime.MATCHED_DIAGNOSTIC
        ):
            raise ValueError("shared_root_hash is limited to matched-budget diagnostics")
        if self.profile.maximum_workers > self.budget.max_worker_calls:
            raise ValueError("profile maximum_workers exceeds the worker-call budget")
        if self.profile.maximum_qa_calls > self.budget.max_qa_calls:
            raise ValueError("profile maximum_qa_calls exceeds the QA-call budget")
        root_calls = 1 if self.profile.root_strategy == LCIRootStrategy.RAW_ONE_SHOT else 2
        reserved_calls = (
            root_calls + self.profile.maximum_workers + self.profile.maximum_qa_calls
        )
        if reserved_calls > self.budget.max_model_calls:
            raise ValueError("model-call budget cannot reserve the configured topology")
        return self


class LCIObjectSummary(LCISchemaModel):
    object_id: StableId
    name: NonEmptyStr
    object_class: Literal["product_structure", "foreground_process", "exchange"]
    subtype: NonEmptyStr
    status: NonEmptyStr
    quantity: str | None = None


class LCIParentConstraint(LCISchemaModel):
    parent_id: StableId
    assigned_scope: Literal["product_subtree"] = "product_subtree"
    allowed_object_classes: list[
        Literal["product_structure", "foreground_process", "exchange", "descriptor"]
    ] = Field(..., min_length=1)
    allowed_product_kinds: list[ProductStructureKind] = Field(..., min_length=1)
    allowed_relation_types: list[RelationType] = Field(..., min_length=1)
    preserve_existing_graph: Literal[True] = True
    require_visible_evidence: Literal[True] = True
    reference_system: NonEmptyStr
    functional_unit: FunctionalUnit
    system_boundary: NonEmptyStr
    boundary_description: NonEmptyStr
    included_lifecycle_stages: list[NonEmptyStr] = Field(default_factory=list)
    excluded_lifecycle_stages: list[NonEmptyStr] = Field(default_factory=list)
    geography: NonEmptyStr
    temporal_coverage: TimeRange
    allowed_assumptions: list[NonEmptyStr] = Field(default_factory=list)
    prohibited_assumptions: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator(
        "allowed_object_classes", "allowed_product_kinds", "allowed_relation_types"
    )
    @classmethod
    def _unique_enum_values(cls, value: list[Enum | str], info) -> list[Enum | str]:
        validate_unique(
            [str(item.value if isinstance(item, Enum) else item) for item in value],
            info.field_name,
        )
        return value

    @field_validator(
        "included_lifecycle_stages",
        "excluded_lifecycle_stages",
        "allowed_assumptions",
        "prohibited_assumptions",
    )
    @classmethod
    def _unique_text_constraints(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)


class LCIWorkerContext(LCISchemaModel):
    worker_id: StableId
    parent_id: StableId
    assigned_scope: Literal["product_subtree"] = "product_subtree"
    dispatch_score: int = Field(..., ge=0, le=25)
    dispatch_reasons: list[NonEmptyStr] = Field(..., min_length=1)
    ancestor_path: list[LCIObjectSummary] = Field(..., min_length=1)
    sibling_summaries: list[LCIObjectSummary] = Field(default_factory=list)
    existing_local_objects: list[LCIObjectSummary] = Field(default_factory=list)
    parent_constraint: LCIParentConstraint
    targeted_evidence: list[FrozenLCIEvidenceArtifact] = Field(default_factory=list)
    targeted_knowledge: list[LCIPromptContextBlock] = Field(default_factory=list)
    target_product_structure_granularity: NonEmptyStr
    target_process_granularity: NonEmptyStr
    stop_rules: list[StopRule] = Field(..., min_length=2)
    max_output_tokens: int = Field(..., ge=128)

    @model_validator(mode="after")
    def _scope_is_consistent(self) -> Self:
        if self.ancestor_path[-1].object_id != self.parent_id:
            raise ValueError("ancestor_path must terminate at parent_id")
        if self.parent_constraint.parent_id != self.parent_id:
            raise ValueError("parent_constraint must target parent_id")
        if self.parent_constraint.assigned_scope != self.assigned_scope:
            raise ValueError("parent_constraint must match the assigned scope")
        scopes = {item.scope for item in self.stop_rules}
        if scopes != {"product_structure", "process_chain"}:
            raise ValueError("worker requires both product and process stopping rules")
        return self


class LCILocalPatch(LCISchemaModel):
    """Add-only local patch; the assigned parent and all existing objects are immutable."""

    parent_id: StableId
    patch_mode: Literal["add_only_below_parent"] = "add_only_below_parent"
    product_structure: list[ProductStructureNode] = Field(
        default_factory=list, max_length=MAX_LCI_OBJECTS
    )
    foreground_processes: list[ForegroundProcessNode] = Field(
        default_factory=list, max_length=MAX_LCI_OBJECTS
    )
    exchanges: list[Exchange] = Field(default_factory=list, max_length=MAX_LCI_OBJECTS)
    relations: list[LCIRelationDraft] = Field(
        default_factory=list, max_length=MAX_LCI_RELATIONS
    )
    assumptions_or_unknowns: list[AssumptionOrUnknown] = Field(
        default_factory=list, max_length=MAX_LCI_EVIDENCE_RECORDS
    )
    activity_descriptors: list[ActivityDescriptor] = Field(
        default_factory=list, max_length=MAX_LCI_OBJECTS
    )
    evidence_refs: list[StableId] = Field(default_factory=list)
    unresolved_questions: list[NonEmptyStr] = Field(default_factory=list)
    worker_run_id: StableId

    @field_validator("evidence_refs")
    @classmethod
    def _unique_evidence_refs(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "evidence_refs")

    @model_validator(mode="after")
    def _contains_no_parent_replacement(self) -> Self:
        ids = [item.node_id for item in self.product_structure]
        if self.parent_id in ids:
            raise ValueError("local patch cannot replace or mutate its parent")
        return self


class LCIOneShotPayload(LCISchemaModel):
    """One-call baseline payload before deterministic service normalization."""

    product_structure: list[ProductStructureNode] = Field(
        ..., min_length=1, max_length=MAX_LCI_OBJECTS
    )
    foreground_processes: list[ForegroundProcessNode] = Field(
        default_factory=list, max_length=MAX_LCI_OBJECTS
    )
    exchanges: list[Exchange] = Field(default_factory=list, max_length=MAX_LCI_OBJECTS)
    relations: list[LCIRelationDraft] = Field(
        default_factory=list, max_length=MAX_LCI_RELATIONS
    )
    assumptions_or_unknowns: list[AssumptionOrUnknown] = Field(
        default_factory=list, max_length=MAX_LCI_EVIDENCE_RECORDS
    )
    activity_descriptors: list[ActivityDescriptor] = Field(
        default_factory=list, max_length=MAX_LCI_OBJECTS
    )


class LCITopologyCallAudit(LCISchemaModel):
    call_id: StableId
    role: LCITopologyCallRole
    stage: LCIBuildStage
    attempt: int = Field(default=1, ge=1, le=16)
    parent_id: StableId | None = None
    structured_output: bool
    prompt_context_ids: list[StableId] = Field(default_factory=list)
    provider: NonEmptyStr
    requested_model: NonEmptyStr
    response_model: NonEmptyStr
    response_model_verified: bool | None = None
    finish_reason: NonEmptyStr
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    system_prompt_hash: Sha256Digest
    user_prompt_hash: Sha256Digest
    raw_response: str
    raw_response_hash: Sha256Digest
    parse_status: Literal["succeeded", "failed"]
    error_message: str | None = None

    @field_validator("prompt_context_ids")
    @classmethod
    def _unique_prompt_context_ids(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "prompt_context_ids")

    @model_validator(mode="after")
    def _audit_is_coherent(self) -> Self:
        expected = "sha256:" + hashlib.sha256(self.raw_response.encode("utf-8")).hexdigest()
        if self.raw_response_hash != expected:
            raise ValueError("raw_response_hash does not match raw_response")
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("total_tokens must equal input_tokens + output_tokens")
        if self.parse_status == "succeeded" and self.error_message is not None:
            raise ValueError("successful call cannot carry an error message")
        if self.parse_status == "failed" and not self.error_message:
            raise ValueError("failed call requires an error message")
        if self.role in {LCITopologyCallRole.WORKER, LCITopologyCallRole.QA}:
            if self.parent_id is None:
                raise ValueError("worker and QA calls require parent_id")
        elif self.parent_id is not None:
            raise ValueError("root calls cannot claim a parent_id")
        expected_stage = {
            LCITopologyCallRole.RAW_ROOT: LCIBuildStage.RAW_ROOT,
            LCITopologyCallRole.STRUCTURE_ROOT: LCIBuildStage.PRODUCT_STRUCTURE,
            LCITopologyCallRole.INVENTORY_ROOT: LCIBuildStage.INVENTORY,
            LCITopologyCallRole.INVENTORY_FLOW_SHARD: LCIBuildStage.INVENTORY_FLOW_SHARD,
            LCITopologyCallRole.INVENTORY_FLOW_SHARD_QA: (
                LCIBuildStage.INVENTORY_FLOW_SHARD_QA
            ),
            LCITopologyCallRole.STRUCTURE_RELATION_QA: (
                LCIBuildStage.STRUCTURE_RELATION_QA
            ),
            LCITopologyCallRole.STRUCTURE_QUANTITY_QA: (
                LCIBuildStage.STRUCTURE_QUANTITY_QA
            ),
            LCITopologyCallRole.STRUCTURE_STOP_QA: LCIBuildStage.STRUCTURE_STOP_QA,
            LCITopologyCallRole.INVENTORY_INTERFACE_QA: (
                LCIBuildStage.INVENTORY_INTERFACE_QA
            ),
            LCITopologyCallRole.FINAL_GRAPH_QA: LCIBuildStage.FINAL_GRAPH_QA,
            LCITopologyCallRole.WORKER: LCIBuildStage.WORKER,
            LCITopologyCallRole.QA: LCIBuildStage.QA,
        }[self.role]
        if self.stage != expected_stage:
            raise ValueError("call role differs from its LCI build stage")
        if self.structured_output != (self.role != LCITopologyCallRole.RAW_ROOT):
            raise ValueError("structured_output differs from the topology call role")
        return self


class LCIDispatchAudit(LCISchemaModel):
    worker_id: StableId
    parent_id: StableId
    score: int = Field(..., ge=0, le=25)
    reasons: list[NonEmptyStr] = Field(..., min_length=1)
    targeted_evidence_ids: list[StableId] = Field(default_factory=list)
    targeted_context_ids: list[StableId] = Field(default_factory=list)


class LCIPatchMergeAudit(LCISchemaModel):
    worker_id: StableId
    parent_id: StableId
    role: Literal["worker", "qa"]
    disposition: LCIPatchDisposition
    patch_hash: Sha256Digest | None = None
    added_object_count: int = Field(default=0, ge=0)
    added_relation_count: int = Field(default=0, ge=0)
    finding_codes: list[NonEmptyStr] = Field(default_factory=list)


class LCITopologyResourceAudit(LCISchemaModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    model_call_count: int = Field(default=0, ge=0)
    worker_call_count: int = Field(default=0, ge=0)
    qa_call_count: int = Field(default=0, ge=0)
    model_latency_ms: int = Field(default=0, ge=0)
    wall_latency_ms: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _totals_are_coherent(self) -> Self:
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("total_tokens must equal input_tokens + output_tokens")
        if self.worker_call_count + self.qa_call_count > self.model_call_count:
            raise ValueError("specialized calls cannot exceed total model calls")
        return self


class LCITopologyRunAudit(LCISchemaModel):
    run_id: StableId
    condition_id: StableId
    topology: LCIAgentTopology
    budget_regime: LCIBudgetRegime
    modality: LCIInputModality
    prompt_version: NonEmptyStr
    prompt_template_hash: Sha256Digest
    pricing_snapshot_id: StableId
    pricing_snapshot_hash: Sha256Digest
    evidence_bundle_hash: Sha256Digest
    prompt_context_hash: Sha256Digest | None = None
    context_snapshot_hashes: list[Sha256Digest] = Field(default_factory=list)
    skill_context_ids: list[StableId] = Field(default_factory=list)
    retrieval_query_hashes: list[Sha256Digest] = Field(default_factory=list)
    retrieval_hit_ids: list[StableId] = Field(default_factory=list)
    shared_root_hash: Sha256Digest | None = None
    cache_status: Literal["disabled"] = "disabled"
    started_at: datetime
    finished_at: datetime
    calls: list[LCITopologyCallAudit] = Field(default_factory=list)
    dispatches: list[LCIDispatchAudit] = Field(default_factory=list)
    patch_merges: list[LCIPatchMergeAudit] = Field(default_factory=list)
    budget_stop_reasons: list[NonEmptyStr] = Field(default_factory=list)
    resources: LCITopologyResourceAudit
    final_output_hash: Sha256Digest | None = None
    deterministic_merge_version: Literal["lci_local_additive_v1"] = (
        "lci_local_additive_v1"
    )
    mapping_registry_accessed: Literal[False] = False
    hidden_gold_accessed: Literal[False] = False
    raw_responses_preserved: Literal[True] = True

    @field_validator("started_at", "finished_at")
    @classmethod
    def _aware_time(cls, value: datetime, info) -> datetime:
        checked = validate_timezone_aware(value, info.field_name)
        assert checked is not None
        return checked

    @field_validator(
        "context_snapshot_hashes",
        "skill_context_ids",
        "retrieval_query_hashes",
        "retrieval_hit_ids",
        "budget_stop_reasons",
    )
    @classmethod
    def _unique_audit_values(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _resources_match_calls(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at must be >= started_at")
        if self.resources.model_call_count != len(self.calls):
            raise ValueError("model_call_count must equal len(calls)")
        validate_unique([item.call_id for item in self.calls], "topology call IDs")
        validate_unique(
            [item.worker_id for item in self.dispatches], "dispatched worker IDs"
        )
        worker_calls = sum(item.role == LCITopologyCallRole.WORKER for item in self.calls)
        qa_calls = sum(
            item.role
            in {
                LCITopologyCallRole.QA,
                LCITopologyCallRole.STRUCTURE_RELATION_QA,
                LCITopologyCallRole.STRUCTURE_QUANTITY_QA,
                LCITopologyCallRole.STRUCTURE_STOP_QA,
                LCITopologyCallRole.INVENTORY_FLOW_SHARD_QA,
                LCITopologyCallRole.INVENTORY_INTERFACE_QA,
                LCITopologyCallRole.FINAL_GRAPH_QA,
            }
            for item in self.calls
        )
        if self.resources.worker_call_count != worker_calls:
            raise ValueError("worker_call_count differs from call roles")
        if self.resources.qa_call_count != qa_calls:
            raise ValueError("qa_call_count differs from call roles")
        if self.resources.input_tokens != sum(item.input_tokens for item in self.calls):
            raise ValueError("input token total differs from call audit")
        if self.resources.output_tokens != sum(item.output_tokens for item in self.calls):
            raise ValueError("output token total differs from call audit")
        if self.resources.model_latency_ms != sum(item.latency_ms for item in self.calls):
            raise ValueError("model latency total differs from call audit")
        if abs(self.resources.cost_usd - sum(item.cost_usd for item in self.calls)) > 1e-8:
            raise ValueError("cost total differs from call audit")
        return self


class LCITopologyRunResult(LCISchemaModel):
    contract_type: Literal["foreground_lci_topology_run_result"] = (
        "foreground_lci_topology_run_result"
    )
    case_id: StableId
    task_id: StableId
    answer_id: StableId
    topology: LCIAgentTopology
    status: LCIBuildStatus
    answer: ForegroundLCIAnswer | None = None
    root_build: ForegroundLCIBuildResult | None = None
    raw_candidate: LCIOneShotPayload | None = None
    validation_findings: list[LCIValidationFinding] = Field(default_factory=list)
    audit: LCITopologyRunAudit

    @model_validator(mode="after")
    def _status_matches_answer(self) -> Self:
        if self.status == LCIBuildStatus.COMPLETED and self.answer is None:
            raise ValueError("completed topology run requires a canonical answer")
        if self.answer is not None and self.answer.answer_id != self.answer_id:
            raise ValueError("answer_id differs from the canonical answer")
        if (self.answer is None) != (self.audit.final_output_hash is None):
            raise ValueError("answer presence differs from final_output_hash presence")
        errors = [
            item
            for item in self.validation_findings
            if item.severity == LCIValidationSeverity.ERROR
        ]
        if self.status == LCIBuildStatus.COMPLETED and errors:
            raise ValueError("completed topology run cannot carry error findings")
        if self.status in {LCIBuildStatus.INVALID, LCIBuildStatus.FAILED} and not errors:
            raise ValueError("invalid or failed topology run requires an error finding")
        if self.audit.topology != self.topology:
            raise ValueError("topology audit differs from result topology")
        if self.topology == LCIAgentTopology.RAW_MODEL and self.root_build is not None:
            raise ValueError("raw_model cannot contain a structured root build")
        if self.topology != LCIAgentTopology.RAW_MODEL and self.raw_candidate is not None:
            raise ValueError("structured topologies cannot contain a raw candidate")
        return self


def prompt_context_for_profile(
    context: LCIPromptContext | None,
    profile: LCITopologyProfile,
    *,
    enabled_rag_modules: list[str] | None = None,
) -> LCIPromptContext | None:
    """Return the exact profile-specific context or fail on missing treatments."""

    blocks = list(context.blocks if context is not None else [])
    module_kinds = {
        "method": LCIPromptContextKind.METHOD_RAG,
        "lifecycle_step": LCIPromptContextKind.LIFECYCLE_STEP_RAG,
        "industry_process": LCIPromptContextKind.INDUSTRY_PROCESS_RAG,
    }
    enabled_kinds = {
        module_kinds[item]
        for item in (
            enabled_rag_modules
            if enabled_rag_modules is not None
            else list(module_kinds)
        )
    }
    selected = [
        item
        for item in blocks
        if (profile.use_skills and item.kind.value == "skill")
        or (profile.use_rag and item.kind in enabled_kinds)
    ]
    if profile.use_skills and not any(item.kind.value == "skill" for item in selected):
        raise ValueError("Skill-enabled topology requires frozen Skill context")
    if profile.use_rag and not any(item.kind in enabled_kinds for item in selected):
        raise ValueError("RAG-enabled topology requires frozen RAG context")
    if not selected:
        return None
    assert context is not None
    selected = sorted(selected, key=lambda item: (item.kind.value, item.context_id))
    selected_ids = [item.context_id for item in selected]
    return LCIPromptContext(
        context_bundle_id=(
            context.context_bundle_id
            if len(selected) == len(context.blocks)
            else _derived_context_id(context.context_bundle_id, selected_ids)
        ),
        blocks=selected,
    )


def _derived_context_id(bundle_id: str, context_ids: list[str]) -> str:
    digest = hashlib.sha256("\x1f".join([bundle_id, *context_ids]).encode("utf-8"))
    return f"ctx_{digest.hexdigest()[:24]}"


__all__ = [
    "LCIAgentTopology",
    "LCIBudgetRegime",
    "LCIDispatchAudit",
    "LCIImageReference",
    "LCIInputModality",
    "LCIMultimodalModelGateway",
    "LCILocalPatch",
    "LCIObjectSummary",
    "LCIOneShotPayload",
    "LCIParentConstraint",
    "LCIPatchDisposition",
    "LCIPatchMergeAudit",
    "LCIRootStrategy",
    "LCIRawModelGateway",
    "LCITopologyBudget",
    "LCITopologyCallAudit",
    "LCITopologyCallRole",
    "LCITopologyExecutionConfig",
    "LCITopologyProfile",
    "LCITopologyResourceAudit",
    "LCITopologyRunAudit",
    "LCITopologyRunResult",
    "LCIWorkerContext",
    "prompt_context_for_profile",
]
