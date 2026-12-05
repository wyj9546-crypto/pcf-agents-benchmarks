"""Public-input contracts for the two QA checkpoints (design contract section 5)."""
from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import Field, model_validator

from agents.decomposition.bom_contracts import BOMNodeRecord, BOMResultV2, DatabaseDecision, NodeObservation
from agents.decomposition.contracts import ModelCallAudit
from agents.estimation_protocol import Contract, EstimationPolicy, QuantityEstimate
from datamodel.schemas.task.decomposition_output import DecompositionNode
from datamodel.schemas.inventory.graph import ForegroundLCIAnswer

Mode = Literal["bom_review", "lci_review"]
IssueType = Literal[
    "mass_closure", "quantity", "double_counting", "missing_basis", "unit",
    "hierarchy", "functional_unit", "first_layer_omission", "high_share_t5",
    "stop", "cutoff", "lifecycle", "material_process", "purchased_transport",
    "packaging_waste", "infrastructure",
]


class QABudget(Contract):
    # A separate allocation, never inherited from a producer or another experiment.
    max_model_calls: int = Field(default=0, ge=0)
    max_total_tokens: int = Field(default=0, ge=0)
    max_cost_usd: float = Field(default=0, ge=0)
    max_output_tokens: int = Field(default=2048, ge=1)
    max_prompt_characters_per_call: int = Field(default=60000, ge=1)
    input_cost_per_1k_tokens: float = Field(default=0, ge=0)
    output_cost_per_1k_tokens: float = Field(default=0, ge=0)
    timeout_seconds: float = Field(default=90, gt=0, le=600)


class QAReviewPolicy(Contract):
    version: Literal["qa-review/2"] = "qa-review/2"
    enabled: bool = False
    model_review: bool = False
    repair_enabled: bool = False
    reviewer: Literal["independent", "self_check"] = "independent"
    max_repair_rounds: int = Field(default=2, ge=0, le=2)
    repair_errors_only: bool = False
    max_repairs_per_round: int | None = Field(default=None, ge=1)
    enforce_rules: bool = True  # False leaves repaired answers without code's format/unit/mass rules
    model_slug: str | None = None
    temperature: float = Field(default=0, ge=0, le=2)
    budget: QABudget = Field(default_factory=QABudget)
    estimation: EstimationPolicy = Field(default_factory=EstimationPolicy)
    threshold_status: Literal["待开发集诊断确定"] = "待开发集诊断确定"


class ReviewDocument(Contract):
    """The existing BOM and LCI contracts plus a small provenance sidecar.

    No unrestricted AgentState, worker transcript, scorer, or reference answer is
    accepted. Explanatory children are explicitly non-additive. Coverage keys are
    accounting object IDs, not dataset search hits.
    """
    bom: BOMResultV2
    functional_unit: str = Field(min_length=1)
    lci: ForegroundLCIAnswer | None = None
    producer_id: str = "main_agent"
    object_owners: dict[str, str] = Field(default_factory=dict)
    estimates: dict[str, QuantityEstimate] = Field(default_factory=dict)
    explanatory_node_ids: list[str] = Field(default_factory=list)
    dataset_coverage: dict[str, list[str]] = Field(default_factory=dict)


class ModuleObligation(Contract):
    module_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    applicability: Literal["required", "conditional"] = "conditional"
    condition: str = Field(min_length=1)


class ObligationReply(Contract):
    modules: list[ModuleObligation]

    @model_validator(mode="after")
    def unique_modules(self):
        if len({m.module_id for m in self.modules}) != len(self.modules):
            raise ValueError("duplicate module IDs")
        return self


class Finding(Contract):
    node_ids: list[str] = Field(min_length=1)
    issue_type: IssueType
    severity: Literal["error", "warning"] = "error"
    summary: str = Field(min_length=1)
    obligation_id: str | None = None
    certainty: Literal["confirmed", "conditional"] = "confirmed"


class ReviewReply(Contract):
    findings: list[Finding] = Field(default_factory=list)


class QAIssue(Finding):
    issue_id: str
    owner: str
    origin: Literal["program", "model", "controller"]
    check_key: str = ""
    status: Literal["open", "resolved", "unresolved"] = "open"
    details: dict[str, Any] = Field(default_factory=dict)


class RepairRoute(Contract):
    issue_id: str
    owner: str
    target: str
    role: Literal["main_agent", "bom_subagent", "database_judge", "lifecycle_agent"]
    allowed_node_ids: list[str]
    new_node_ids: list[str] = Field(default_factory=list)
    dependency: str | None = None


class LCIRowPatch(Contract):
    table: Literal["product_structure", "foreground_processes", "exchanges", "relations", "activity_descriptors"]
    object_id: str
    replacement: dict[str, Any]


class RepairPatch(Contract):
    base_version: str
    issue_ids: list[str] = Field(min_length=1)
    bom_nodes: list[DecompositionNode] = Field(default_factory=list)
    bom_records: list[BOMNodeRecord] = Field(default_factory=list)
    lci_rows: list[LCIRowPatch] = Field(default_factory=list)
    estimates: dict[str, QuantityEstimate] = Field(default_factory=dict)
    observations: dict[str, NodeObservation] = Field(default_factory=dict)
    database_decisions: dict[str, DatabaseDecision] = Field(default_factory=dict)
    functional_unit: str | None = None
    explanatory_node_ids: list[str] | None = None
    dataset_coverage: dict[str, list[str]] = Field(default_factory=dict)
    # Deletion is deliberately absent. A larger structural rewrite is handed back.


class QAResponse(Contract):
    payload: dict[str, Any]
    model_call: ModelCallAudit


class QAExecutor(Protocol):
    async def execute(self, *, operation: str, actor: str, payload: dict[str, Any],
                      policy: QAReviewPolicy, max_output_tokens: int) -> QAResponse: ...


class SpendLedger(Protocol):
    """B1 port: shared hard cap, reservations, and the project's 85% warning.

    Unknown cost must remain an unsettled reservation, never a free request.
    """
    def reserve(self, *, call_id: str, model_slug: str, max_cost_usd: float) -> bool: ...

    def record(self, *, call_id: str, cost_usd: float | None,
               input_tokens: int | None, output_tokens: int | None) -> None: ...


class DiffResult(Contract):
    accepted: bool
    changed_node_ids: list[str] = Field(default_factory=list)
    added_node_ids: list[str] = Field(default_factory=list)
    unauthorized_node_ids: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ReviewResult(Contract):
    document: ReviewDocument
    mode: Mode
    status: Literal["disabled", "completed", "unresolved"]
    issues: list[QAIssue] = Field(default_factory=list)
    rounds_completed: int = 0
    requires_rebuild: list[str] = Field(default_factory=list)
    dispatch_requests: list[dict[str, Any]] = Field(default_factory=list)
    audit: dict[str, Any] = Field(default_factory=dict)
    archive_path: str | None = None
