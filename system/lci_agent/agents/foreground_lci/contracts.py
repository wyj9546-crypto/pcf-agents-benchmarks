"""Typed boundary contracts for the additive Foreground LCI v3 service."""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import Enum
from typing import Annotated, Literal, Protocol, Self

from pydantic import Field, StringConstraints, field_validator, model_validator

from datamodel.schemas.inventory import (
    ActivityDescriptor,
    AssumptionOrUnknown,
    EvidenceAndUncertainty,
    EvidenceReference,
    ForegroundLCIAnswer,
    ForegroundLCITask,
    ForegroundProcessNode,
    LCIRelation,
    MappingInterfaceMode,
    ProductStructureNode,
    UncertaintyRecordType,
    UncertaintyScope,
)
from datamodel.schemas.inventory.common import (
    LCISchemaModel,
    MAX_LCI_EVIDENCE_RECORDS,
    MAX_LCI_OBJECTS,
    MAX_LCI_RELATIONS,
    NonEmptyStr,
    SCHEMA_VERSION,
    SchemaVersion,
    Sha256Digest,
    StableId,
    validate_relative_posix_path,
    validate_timezone_aware,
    validate_unique,
)
from datamodel.schemas.inventory.graph import Exchange, FlowCategory, RelationType
from datamodel.schemas.inventory.graph import BoundaryRole


_MAX_LCI_EVIDENCE_ARTIFACTS = 512
_MAX_LCI_EVIDENCE_CONTENT_CHARACTERS = 4_000_000
_MAX_LCI_PROMPT_CONTEXT_BLOCKS = 256
_MAX_LCI_PROMPT_CONTEXT_CHARACTERS = 500_000


class LCIBuildStage(str, Enum):
    RAW_ROOT = "raw_root"
    PRODUCT_STRUCTURE = "product_structure"
    STRUCTURE_RELATION_QA = "structure_relation_qa"
    STRUCTURE_QUANTITY_QA = "structure_quantity_qa"
    STRUCTURE_STOP_QA = "structure_stop_qa"
    INVENTORY = "inventory"
    INVENTORY_FLOW_SHARD = "inventory_flow_shard"
    INVENTORY_FLOW_SHARD_QA = "inventory_flow_shard_qa"
    INVENTORY_INTERFACE_QA = "inventory_interface_qa"
    FINAL_GRAPH_QA = "final_graph_qa"
    WORKER = "worker"
    QA = "qa"
    GRAPH_VALIDATION = "graph_validation"
    REQUEST_VALIDATION = "request_validation"
    PROVIDER_CALL = "provider_call"


class LCIBuildStatus(str, Enum):
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    INVALID = "invalid"
    FAILED = "failed"


class LCIValidationSeverity(str, Enum):
    WARNING = "warning"
    ERROR = "error"


class FrozenLCIEvidenceArtifact(LCISchemaModel):
    """One immutable, Agent-visible evidence artifact including its exact text."""

    evidence_id: StableId
    source_id: StableId
    title: NonEmptyStr
    locator: NonEmptyStr
    claim: NonEmptyStr
    content: Annotated[
        str,
        StringConstraints(strip_whitespace=False, min_length=1, max_length=2_000_000),
    ]
    content_hash: Sha256Digest
    relative_path: NonEmptyStr
    source_url: str | None = None
    visible_to_agent: Literal[True] = True

    @field_validator("relative_path")
    @classmethod
    def _visible_path_only(cls, value: str) -> str:
        checked = validate_relative_posix_path(value)
        if not checked.startswith("visible/"):
            raise ValueError("foreground LCI evidence must be under visible/")
        return checked

    @model_validator(mode="after")
    def _content_hash_matches(self) -> Self:
        expected = f"sha256:{hashlib.sha256(self.content.encode('utf-8')).hexdigest()}"
        if self.content_hash != expected:
            raise ValueError("content_hash does not match the frozen evidence content")
        return self

    def as_reference(self) -> EvidenceReference:
        return EvidenceReference(
            evidence_id=self.evidence_id,
            source_id=self.source_id,
            title=self.title,
            locator=self.locator,
            claim=self.claim,
            content_hash=self.content_hash,
            source_url=self.source_url,
        )


class FrozenLCIEvidenceBundle(LCISchemaModel):
    """Frozen evidence supplied to both generation stages without hidden files."""

    bundle_id: StableId
    snapshot_id: StableId
    case_id: StableId
    frozen: Literal[True] = True
    artifacts: list[FrozenLCIEvidenceArtifact] = Field(
        ..., min_length=1, max_length=_MAX_LCI_EVIDENCE_ARTIFACTS
    )
    disclosed_conflicts: list[NonEmptyStr] = Field(
        default_factory=list, max_length=MAX_LCI_EVIDENCE_RECORDS
    )
    disclosed_missing_information: list[NonEmptyStr] = Field(
        default_factory=list, max_length=MAX_LCI_EVIDENCE_RECORDS
    )

    @field_validator("disclosed_conflicts", "disclosed_missing_information")
    @classmethod
    def _unique_disclosures(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _identifiers_are_unique(self) -> Self:
        validate_unique([item.evidence_id for item in self.artifacts], "evidence IDs")
        validate_unique([item.relative_path for item in self.artifacts], "evidence paths")
        if (
            sum(len(item.content) for item in self.artifacts)
            > _MAX_LCI_EVIDENCE_CONTENT_CHARACTERS
        ):
            raise ValueError(
                "frozen evidence content exceeds the 4,000,000-character service cap"
            )
        return self

    def canonical_hash(self) -> str:
        payload = self.model_dump_json(exclude_none=True)
        return f"sha256:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"


class LCIPromptContextKind(str, Enum):
    """Governed procedural context that may augment fixed case evidence."""

    SKILL = "skill"
    METHOD_RAG = "method_rag"
    LIFECYCLE_STEP_RAG = "lifecycle_step_rag"
    INDUSTRY_PROCESS_RAG = "industry_process_rag"


class LCIPromptContextBlock(LCISchemaModel):
    """One hash-pinned Skill or RAG block supplied to the model prompt."""

    context_id: StableId
    kind: LCIPromptContextKind
    snapshot_id: StableId
    snapshot_hash: Sha256Digest
    relative_path: NonEmptyStr
    content: Annotated[
        str,
        StringConstraints(strip_whitespace=False, min_length=1, max_length=200_000),
    ]
    content_hash: Sha256Digest
    retrieval_query_hash: Sha256Digest | None = None
    retrieval_rank: int | None = Field(default=None, ge=1, le=1_000)

    @field_validator("relative_path")
    @classmethod
    def _safe_context_path(cls, value: str) -> str:
        checked = validate_relative_posix_path(value)
        forbidden = {"hidden", "gold", "factor_registry", "factor-registry"}
        if forbidden & {part.casefold() for part in checked.split("/")}:
            raise ValueError("prompt context cannot reference hidden Gold or factor registries")
        return checked

    @model_validator(mode="after")
    def _content_hash_matches(self) -> Self:
        expected = f"sha256:{hashlib.sha256(self.content.encode('utf-8')).hexdigest()}"
        if self.content_hash != expected:
            raise ValueError("prompt-context content_hash does not match content")
        if self.kind == LCIPromptContextKind.SKILL:
            if self.retrieval_query_hash is not None or self.retrieval_rank is not None:
                raise ValueError("Skill context cannot claim RAG retrieval metadata")
        elif self.retrieval_query_hash is None or self.retrieval_rank is None:
            raise ValueError("RAG context requires query hash and retrieval rank")
        return self


class LCIPromptContext(LCISchemaModel):
    """Frozen prompt overlay; case evidence remains a separate common input."""

    context_bundle_id: StableId
    frozen: Literal[True] = True
    blocks: list[LCIPromptContextBlock] = Field(
        default_factory=list, max_length=_MAX_LCI_PROMPT_CONTEXT_BLOCKS
    )

    @model_validator(mode="after")
    def _blocks_are_bounded_and_unique(self) -> Self:
        validate_unique([item.context_id for item in self.blocks], "context IDs")
        if sum(len(item.content) for item in self.blocks) > _MAX_LCI_PROMPT_CONTEXT_CHARACTERS:
            raise ValueError("prompt context exceeds the 500,000-character cap")
        return self

    def canonical_hash(self) -> str:
        payload = self.model_dump_json(exclude_none=True)
        return f"sha256:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"


class ForegroundLCIPolicy(LCISchemaModel):
    """Explicit opt-in policy; no legacy entry defaults to this mode."""

    mode: Literal["lci_v3"]
    provider: NonEmptyStr
    requested_model: NonEmptyStr
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_attempts_per_stage: int = Field(default=2, ge=1, le=4)
    retry_parse_failures: bool = True
    retry_provider_failures: bool = False
    structure_max_output_tokens: int = Field(default=8_192, ge=256, le=131_072)
    inventory_max_output_tokens: int = Field(default=8_192, ge=256, le=131_072)
    staged_inventory_node_threshold: int = Field(default=16, ge=2, le=2_000)
    staged_inventory_estimated_output_characters: int = Field(
        default=17_000, ge=4_000, le=2_000_000
    )
    max_prompt_characters: int = Field(default=500_000, ge=1_000, le=4_000_000)
    input_cost_per_million_tokens_usd: float = Field(default=0.0, ge=0.0)
    output_cost_per_million_tokens_usd: float = Field(default=0.0, ge=0.0)
    preserve_partial_results: Literal[True] = True
    mapping_interface: Literal[MappingInterfaceMode.FUTURE_INTERFACE] = (
        MappingInterfaceMode.FUTURE_INTERFACE
    )


class LCIRelationDraft(LCISchemaModel):
    """Provider-facing relation; the service supplies the deterministic ID."""

    relation_type: RelationType
    subject_id: StableId
    object_id: StableId
    evidence_ids: list[StableId] = Field(default_factory=list)
    uncertainty_ids: list[StableId] = Field(default_factory=list)
    rationale: str | None = None

    @field_validator("evidence_ids", "uncertainty_ids")
    @classmethod
    def _unique_refs(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _not_self_referential(self) -> Self:
        if self.subject_id == self.object_id:
            raise ValueError("relation drafts must not be self-referential")
        return self


class ProductStructureStagePayload(LCISchemaModel):
    product_structure: list[ProductStructureNode] = Field(
        ..., min_length=1, max_length=MAX_LCI_OBJECTS
    )
    relations: list[LCIRelationDraft] = Field(
        default_factory=list, max_length=MAX_LCI_RELATIONS
    )
    assumptions_or_unknowns: list[AssumptionOrUnknown] = Field(
        default_factory=list, max_length=MAX_LCI_EVIDENCE_RECORDS
    )

    @model_validator(mode="after")
    def _contains_only_structure_relations(self) -> Self:
        allowed = {
            RelationType.COMPONENT_OF,
            RelationType.MATERIAL_OF,
            RelationType.EQUIVALENT_TO,
        }
        unsupported = {item.relation_type for item in self.relations} - allowed
        if unsupported:
            raise ValueError(
                "product-structure stage contains non-structure relations: "
                + ", ".join(sorted(item.value for item in unsupported))
            )
        if any(item.retained_exchange_id is not None for item in self.product_structure):
            raise ValueError("structure stage cannot reference exchanges before inventory stage")
        return self


class LCIRelationTypeRewrite(LCISchemaModel):
    """One bounded relation-type rewrite; endpoints are immutable."""

    subject_id: StableId
    object_id: StableId
    original_relation_type: Literal[
        RelationType.COMPONENT_OF, RelationType.MATERIAL_OF
    ]
    replacement_relation_type: Literal[
        RelationType.COMPONENT_OF, RelationType.MATERIAL_OF
    ]
    rationale: NonEmptyStr


class ProductStructureRelationQA(LCISchemaModel):
    rewrites: list[LCIRelationTypeRewrite] = Field(
        ..., min_length=1, max_length=MAX_LCI_RELATIONS
    )

    @model_validator(mode="after")
    def _targets_are_unique(self) -> Self:
        validate_unique(
            [
                f"{item.original_relation_type.value}\x1f"
                f"{item.subject_id}\x1f{item.object_id}"
                for item in self.rewrites
            ],
            "relation QA targets",
        )
        return self


class LCIStructureQuantityRewrite(LCISchemaModel):
    """One model-directed resolution of a numeric/unknown contradiction."""

    object_id: StableId
    conflicting_record_ids: list[StableId] = Field(..., min_length=1)
    resolution: Literal["keep_numeric", "keep_unknown"]
    rationale: NonEmptyStr

    @field_validator("conflicting_record_ids")
    @classmethod
    def _unique_records(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "conflicting_record_ids")


class LCIStructureUnknownBinding(LCISchemaModel):
    """One model-authored E declaration for an existing UNKNOWN structure quantity."""

    object_id: StableId
    record_id: StableId
    record_type: Literal[
        UncertaintyRecordType.UNKNOWN,
        UncertaintyRecordType.DATA_GAP,
    ]
    statement: NonEmptyStr
    unresolved_fields: list[NonEmptyStr] = Field(
        default_factory=lambda: ["quantity"], min_length=1
    )

    @field_validator("unresolved_fields")
    @classmethod
    def _quantity_fields_only(cls, value: list[str]) -> list[str]:
        validate_unique(value, "structure unknown binding unresolved fields")
        # This bounded QA contract can only bind an UNKNOWN structure quantity.
        # The model may explain a narrower missing field, but the service owns the
        # canonical field path so wording cannot make the quantity status ambiguous.
        return ["quantity"]


class ProductStructureQuantityQA(LCISchemaModel):
    rewrites: list[LCIStructureQuantityRewrite] = Field(
        default_factory=list, max_length=MAX_LCI_OBJECTS
    )
    unknown_bindings: list[LCIStructureUnknownBinding] = Field(
        default_factory=list, max_length=MAX_LCI_OBJECTS
    )

    @model_validator(mode="after")
    def _targets_are_unique(self) -> Self:
        if not self.rewrites and not self.unknown_bindings:
            raise ValueError("quantity QA must contain a bounded repair")
        validate_unique([item.object_id for item in self.rewrites], "quantity QA targets")
        validate_unique(
            [item.object_id for item in self.unknown_bindings],
            "quantity QA unknown-binding targets",
        )
        return self


class LCIStructureStopAddition(LCISchemaModel):
    """One model-authored stop decision for an already identified terminal node."""

    object_id: StableId
    stop_reason: Literal[
        "boundary_excluded", "evidence_endpoint", "target_granularity_reached"
    ]
    statement: NonEmptyStr


class ProductStructureStopQA(LCISchemaModel):
    stops: list[LCIStructureStopAddition] = Field(
        ..., min_length=1, max_length=MAX_LCI_OBJECTS
    )

    @model_validator(mode="after")
    def _targets_are_unique(self) -> Self:
        validate_unique([item.object_id for item in self.stops], "structure stop targets")
        return self


class LCIInterfaceRelationRemoval(LCISchemaModel):
    relation_id: StableId
    rationale: NonEmptyStr


class LCIInterfaceRelationAddition(LCISchemaModel):
    relation_type: Literal[
        RelationType.INPUT_TO, RelationType.OUTPUT_OF, RelationType.DERIVED_FROM
    ]
    subject_id: StableId
    object_id: StableId
    rationale: NonEmptyStr


class InventoryInterfaceLocalQA(LCISchemaModel):
    """Bounded endpoint patch over existing A/B/C objects only."""

    relation_removals: list[LCIInterfaceRelationRemoval] = Field(default_factory=list)
    relation_additions: list[LCIInterfaceRelationAddition] = Field(default_factory=list)

    @model_validator(mode="after")
    def _is_nonempty_and_unique(self) -> Self:
        if not self.relation_removals and not self.relation_additions:
            raise ValueError("inventory interface QA must contain a bounded relation patch")
        validate_unique(
            [item.relation_id for item in self.relation_removals],
            "interface relation removals",
        )
        validate_unique(
            [
                f"{item.relation_type.value}\x1f{item.subject_id}\x1f{item.object_id}"
                for item in self.relation_additions
            ],
            "interface relation additions",
        )
        return self


class LCIFinalBoundaryRewrite(LCISchemaModel):
    exchange_id: StableId
    replacement_role: BoundaryRole
    rationale: NonEmptyStr


class LCIFinalRelationAddition(LCISchemaModel):
    exchange_id: StableId
    process_id: StableId
    relation_type: Literal[RelationType.INPUT_TO, RelationType.OUTPUT_OF]
    rationale: NonEmptyStr


class LCIFinalUnitRewrite(LCISchemaModel):
    exchange_id: StableId
    replacement_unit: NonEmptyStr
    rationale: NonEmptyStr


class LCIFinalQuantityAuthorityRewrite(LCISchemaModel):
    """Choose one existing C exchange as the sole quantity ledger for an A node."""

    product_node_id: StableId
    exchange_id: StableId
    resolution: Literal["use_exchange_ledger"]
    rationale: NonEmptyStr


class LCIFinalDisclosureBinding(LCISchemaModel):
    disclosure_kind: Literal["conflict", "missing_information"]
    statement: NonEmptyStr
    # Object-scoped disclosures receive deterministic reverse E backlinks.  A
    # task-global disclosure is intentionally backlink-free and is attached to
    # the case rather than to an arbitrary graph node.
    scope: UncertaintyScope = UncertaintyScope.OBJECT
    affected_object_ids: list[StableId] = Field(default_factory=list)
    unresolved_fields: list[NonEmptyStr] = Field(default_factory=list)
    rationale: NonEmptyStr

    @field_validator("affected_object_ids", "unresolved_fields")
    @classmethod
    def _unique_values(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _missing_information_names_fields(self) -> Self:
        if self.scope == UncertaintyScope.OBJECT and not self.affected_object_ids:
            raise ValueError("object disclosure bindings require affected_object_ids")
        if self.scope == UncertaintyScope.TASK_GLOBAL and self.affected_object_ids:
            raise ValueError("task-global disclosure bindings must not list objects")
        if self.disclosure_kind == "missing_information" and not self.unresolved_fields:
            raise ValueError("missing-information bindings require unresolved_fields")
        if self.disclosure_kind == "conflict" and self.unresolved_fields:
            raise ValueError("conflict bindings must not invent unresolved_fields")
        return self


class LCIFinalUncertaintyBinding(LCISchemaModel):
    """Bind an existing E record to an existing unknown exchange only."""

    exchange_id: StableId
    record_id: StableId
    unresolved_fields: list[NonEmptyStr] = Field(..., min_length=1)
    rationale: NonEmptyStr

    @field_validator("unresolved_fields")
    @classmethod
    def _only_quantity_fields(cls, value: list[str]) -> list[str]:
        validate_unique(value, "final QA unresolved fields")
        markers = ("quantity", "amount", "mass", "weight", "volume")
        if any(not any(marker in item.casefold() for marker in markers) for item in value):
            raise ValueError("final uncertainty binding may add quantity fields only")
        return value


class FinalGraphLocalQA(LCISchemaModel):
    """Bounded repair plan over existing graph objects and frozen disclosures."""

    boundary_rewrites: list[LCIFinalBoundaryRewrite] = Field(default_factory=list)
    relation_removals: list[LCIInterfaceRelationRemoval] = Field(default_factory=list)
    relation_additions: list[LCIFinalRelationAddition] = Field(default_factory=list)
    unit_rewrites: list[LCIFinalUnitRewrite] = Field(default_factory=list)
    quantity_authority_rewrites: list[LCIFinalQuantityAuthorityRewrite] = Field(
        default_factory=list
    )
    disclosure_bindings: list[LCIFinalDisclosureBinding] = Field(default_factory=list)
    uncertainty_bindings: list[LCIFinalUncertaintyBinding] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def _is_nonempty_and_unique(self) -> Self:
        if not any(
            (
                self.boundary_rewrites,
                self.relation_removals,
                self.relation_additions,
                self.unit_rewrites,
                self.quantity_authority_rewrites,
                self.disclosure_bindings,
                self.uncertainty_bindings,
            )
        ):
            raise ValueError("final graph QA must contain at least one bounded repair")
        validate_unique(
            [item.exchange_id for item in self.boundary_rewrites],
            "boundary rewrite exchange IDs",
        )
        validate_unique(
            [item.relation_id for item in self.relation_removals],
            "final relation removals",
        )
        validate_unique(
            [
                f"{item.relation_type.value}\x1f{item.exchange_id}\x1f{item.process_id}"
                for item in self.relation_additions
            ],
            "relation additions",
        )
        validate_unique(
            [item.exchange_id for item in self.unit_rewrites],
            "unit rewrite exchange IDs",
        )
        validate_unique(
            [item.product_node_id for item in self.quantity_authority_rewrites],
            "quantity authority product IDs",
        )
        validate_unique(
            [
                f"{item.disclosure_kind}\x1f{item.statement}"
                for item in self.disclosure_bindings
            ],
            "disclosure bindings",
        )
        validate_unique(
            [item.exchange_id for item in self.uncertainty_bindings],
            "final uncertainty binding exchange IDs",
        )
        return self


class InventoryProcessStagePayload(LCISchemaModel):
    foreground_processes: list[ForegroundProcessNode] = Field(
        default_factory=list, max_length=MAX_LCI_OBJECTS
    )
    assumptions_or_unknowns: list[AssumptionOrUnknown] = Field(
        default_factory=list, max_length=MAX_LCI_EVIDENCE_RECORDS
    )

    @model_validator(mode="after")
    def _predeclares_one_reference_output(self) -> Self:
        if not self.foreground_processes:
            return self
        reference_ids = [
            item.reference_output_exchange_id
            for item in self.foreground_processes
            if item.reference_output_exchange_id is not None
        ]
        if len(reference_ids) != 1:
            raise ValueError(
                "process skeleton must predeclare exactly one reference output ID"
            )
        validate_unique(reference_ids, "process reference output IDs")
        stopped_process_ids = {
            object_id
            for record in self.assumptions_or_unknowns
            if record.record_type == UncertaintyRecordType.PROCESS_STOP
            for object_id in record.affected_object_ids
        }
        missing_stops = {
            item.node_id for item in self.foreground_processes
        } - stopped_process_ids
        if missing_stops:
            raise ValueError(
                "process skeleton requires one process_stop E record for every "
                "accepted process: " + ", ".join(sorted(missing_stops))
            )
        return self


class InventoryFlowStagePayload(LCISchemaModel):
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

    @model_validator(mode="after")
    def _does_not_rewrite_structure(self) -> Self:
        forbidden = {RelationType.COMPONENT_OF, RelationType.MATERIAL_OF}
        unsupported = {item.relation_type for item in self.relations} & forbidden
        if unsupported:
            raise ValueError(
                "inventory flow stage must not rewrite product structure relations: "
                + ", ".join(sorted(item.value for item in unsupported))
            )
        return self


class LCIFlowShardUncertaintyRewrite(LCISchemaModel):
    """Bound one existing local E record to one existing unknown exchange."""

    exchange_id: StableId
    record_id: StableId
    unresolved_fields: list[NonEmptyStr] = Field(..., min_length=1)
    rationale: NonEmptyStr

    @field_validator("unresolved_fields")
    @classmethod
    def _only_quantity_fields(cls, value: list[str]) -> list[str]:
        validate_unique(value, "flow-shard QA unresolved fields")
        markers = ("quantity", "amount", "mass", "weight", "volume")
        if not all(any(marker in field.casefold() for marker in markers) for field in value):
            raise ValueError("flow-shard QA may add only quantity-like unresolved fields")
        return value


class InventoryFlowShardUncertaintyQA(LCISchemaModel):
    rewrites: list[LCIFlowShardUncertaintyRewrite] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _targets_are_unique(self) -> Self:
        validate_unique(
            [item.exchange_id for item in self.rewrites],
            "flow-shard QA exchange IDs",
        )
        return self


class InventoryFlowShardPayload(InventoryFlowStagePayload):
    """Bounded inventory patch for exactly one accepted foreground process.

    The process skeleton is immutable at this stage.  ``process_id`` is a
    required scope token so the service can reject a response that silently
    writes exchanges for a sibling process.
    """

    process_id: StableId
    required_reference_output_exchange_id: StableId | None = None

    @model_validator(mode="after")
    def _new_exchanges_are_complete_local_patches(self) -> Self:
        """Fail closed before a disconnected shard can be merged."""

        if not self.exchanges:
            raise ValueError(
                "every accepted foreground process shard must return at least one "
                "evidence-supported exchange"
            )

        flow_relations = {
            RelationType.INPUT_TO,
            RelationType.OUTPUT_OF,
            RelationType.TRANSPORTED_BY,
            RelationType.TREATED_BY,
        }
        disconnected = [
            exchange.exchange_id
            for exchange in self.exchanges
            if not any(
                relation.relation_type in flow_relations
                and relation.subject_id == exchange.exchange_id
                and relation.object_id == self.process_id
                for relation in self.relations
            )
        ]
        if disconnected:
            raise ValueError(
                "every new exchange must have a typed relation to process_id: "
                + ", ".join(sorted(disconnected))
            )

        reference_exchanges = [
            item
            for item in self.exchanges
            if item.flow_category == FlowCategory.REFERENCE_PRODUCT
        ]
        required_id = self.required_reference_output_exchange_id
        if required_id is None and reference_exchanges:
            raise ValueError(
                "only the designated process shard may emit a reference product"
            )
        if required_id is not None:
            if len(reference_exchanges) != 1 or reference_exchanges[0].exchange_id != required_id:
                raise ValueError(
                    "designated process shard must emit its predeclared reference output"
                )
            reference = reference_exchanges[0]
            if reference.system_boundary_role != BoundaryRole.OUTPUT:
                raise ValueError("reference output must use output boundary role")
            if not any(
                item.relation_type == RelationType.OUTPUT_OF
                and item.subject_id == required_id
                and item.object_id == self.process_id
                for item in self.relations
            ):
                raise ValueError("reference output must be output_of process_id")
            if not any(
                item.relation_type == RelationType.DERIVED_FROM
                and item.object_id == required_id
                for item in self.relations
            ):
                raise ValueError("reference output requires a product-root derived_from bridge")
        return self


class InventoryStagePayload(LCISchemaModel):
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

    @model_validator(mode="after")
    def _does_not_rewrite_structure(self) -> Self:
        forbidden = {RelationType.COMPONENT_OF, RelationType.MATERIAL_OF}
        unsupported = {item.relation_type for item in self.relations} & forbidden
        if unsupported:
            raise ValueError(
                "inventory stage must not rewrite product structure relations: "
                + ", ".join(sorted(item.value for item in unsupported))
            )
        return self


class LCIModelResponse(LCISchemaModel):
    """Infrastructure-port response with all resource fields needed for audit."""

    raw_response: str
    provider: NonEmptyStr
    requested_model: NonEmptyStr
    response_model: NonEmptyStr
    response_model_verified: bool | None = None
    finish_reason: NonEmptyStr = "unknown"
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)


class LCIModelGateway(Protocol):
    async def generate(
        self,
        *,
        stage: LCIBuildStage,
        system_prompt: str,
        user_prompt: str,
        max_output_tokens: int,
        policy: ForegroundLCIPolicy,
    ) -> LCIModelResponse: ...


class LCIModelCallAudit(LCISchemaModel):
    call_id: StableId
    stage: LCIBuildStage
    attempt: int = Field(..., ge=1)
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
    raw_response: str
    raw_response_hash: Sha256Digest
    system_prompt_hash: Sha256Digest
    user_prompt_hash: Sha256Digest
    parse_status: Literal["succeeded", "failed"]
    error_stage: LCIBuildStage | None = None
    error_message: str | None = None
    retry_allowed: bool = False

    @model_validator(mode="after")
    def _audit_is_coherent(self) -> Self:
        expected = f"sha256:{hashlib.sha256(self.raw_response.encode('utf-8')).hexdigest()}"
        if self.raw_response_hash != expected:
            raise ValueError("raw_response_hash does not match raw_response")
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("total_tokens must equal input_tokens + output_tokens")
        if self.parse_status == "succeeded":
            if self.error_stage is not None or self.error_message is not None:
                raise ValueError("successful call audit must not contain an error")
            if self.retry_allowed:
                raise ValueError("successful call audit cannot request a parse retry")
        elif self.error_stage is None or not self.error_message:
            raise ValueError("failed call audit requires error_stage and error_message")
        return self


class LCIValidationFinding(LCISchemaModel):
    code: NonEmptyStr
    severity: LCIValidationSeverity
    target_ids: list[StableId] = Field(default_factory=list)
    message: NonEmptyStr

    @field_validator("target_ids")
    @classmethod
    def _unique_targets(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "target_ids")


class LCIBuildAudit(LCISchemaModel):
    run_id: StableId
    case_id: StableId
    task_id: StableId
    provider: NonEmptyStr
    requested_model: NonEmptyStr
    response_models: list[NonEmptyStr] = Field(default_factory=list)
    finish_reasons: list[NonEmptyStr] = Field(default_factory=list)
    started_at: datetime
    finished_at: datetime
    model_latency_ms: int = Field(default=0, ge=0)
    wall_latency_ms: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    call_count: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    calls: list[LCIModelCallAudit] = Field(default_factory=list)
    raw_response_hashes: list[Sha256Digest] = Field(default_factory=list)
    evidence_snapshot_id: StableId
    evidence_bundle_hash: Sha256Digest
    accessed_paths: list[NonEmptyStr] = Field(default_factory=list)
    error_stage: LCIBuildStage | None = None
    retry_allowed: bool = False
    final_output_hash: Sha256Digest | None = None
    mapping_registry_accessed: Literal[False] = False
    hidden_gold_accessed: Literal[False] = False
    raw_responses_preserved: Literal[True] = True

    @field_validator("started_at", "finished_at")
    @classmethod
    def _aware_time(cls, value: datetime, info) -> datetime:
        checked = validate_timezone_aware(value, info.field_name)
        assert checked is not None
        return checked

    @field_validator("accessed_paths")
    @classmethod
    def _visible_paths_only(cls, value: list[str]) -> list[str]:
        validate_unique(value, "accessed_paths")
        for path in value:
            checked = validate_relative_posix_path(path)
            if not checked.startswith("visible/"):
                raise ValueError("LCI build audit may contain only visible evidence paths")
        return value

    @model_validator(mode="after")
    def _totals_match_calls(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at must be >= started_at")
        if self.call_count != len(self.calls):
            raise ValueError("call_count must equal len(calls)")
        if any(
            item.parse_status == "succeeded" and item.provider != self.provider
            for item in self.calls
        ):
            raise ValueError("every successful call provider must match the frozen run provider")
        if any(
            item.parse_status == "succeeded"
            and item.requested_model != self.requested_model
            for item in self.calls
        ):
            raise ValueError(
                "every successful call requested_model must match the frozen run model"
            )
        if self.input_tokens != sum(item.input_tokens for item in self.calls):
            raise ValueError("input_tokens must equal the call total")
        if self.output_tokens != sum(item.output_tokens for item in self.calls):
            raise ValueError("output_tokens must equal the call total")
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("total_tokens must equal input_tokens + output_tokens")
        if self.model_latency_ms != sum(item.latency_ms for item in self.calls):
            raise ValueError("model_latency_ms must equal the call total")
        if abs(self.cost_usd - sum(item.cost_usd for item in self.calls)) > 1e-8:
            raise ValueError("cost_usd must equal the call total")
        if self.raw_response_hashes != [item.raw_response_hash for item in self.calls]:
            raise ValueError("raw_response_hashes must preserve call order")
        if self.response_models != [item.response_model for item in self.calls]:
            raise ValueError("response_models must preserve call order")
        if self.finish_reasons != [item.finish_reason for item in self.calls]:
            raise ValueError("finish_reasons must preserve call order")
        return self


class ForegroundLCIBuildResult(LCISchemaModel):
    """Stable A-F-plus-audit result, including partial and failed generations."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    contract_type: Literal["foreground_lci_build_result"] = "foreground_lci_build_result"
    mode: Literal["lci_v3"] = "lci_v3"
    case_id: StableId
    task_id: StableId
    answer_id: StableId
    status: LCIBuildStatus
    product_structure: list[ProductStructureNode] = Field(default_factory=list)
    foreground_processes: list[ForegroundProcessNode] = Field(default_factory=list)
    exchanges: list[Exchange] = Field(default_factory=list)
    relations: list[LCIRelation] = Field(default_factory=list)
    evidence_and_uncertainty: EvidenceAndUncertainty = Field(
        default_factory=EvidenceAndUncertainty
    )
    activity_descriptors: list[ActivityDescriptor] = Field(default_factory=list)
    validation_findings: list[LCIValidationFinding] = Field(default_factory=list)
    audit: LCIBuildAudit
    mapping_interface: Literal[MappingInterfaceMode.FUTURE_INTERFACE] = (
        MappingInterfaceMode.FUTURE_INTERFACE
    )

    @model_validator(mode="after")
    def _status_matches_findings(self) -> Self:
        errors = [
            item for item in self.validation_findings
            if item.severity == LCIValidationSeverity.ERROR
        ]
        if self.status == LCIBuildStatus.COMPLETED:
            if errors or not self.product_structure:
                raise ValueError("completed LCI build requires structure and no error findings")
            if self.audit.error_stage is not None:
                raise ValueError("completed LCI build cannot carry an audit error stage")
        if self.status == LCIBuildStatus.INVALID and not errors:
            raise ValueError("invalid LCI build requires at least one error finding")
        return self

    def to_answer(self) -> ForegroundLCIAnswer:
        if self.status != LCIBuildStatus.COMPLETED:
            raise ValueError("only a completed build can be converted to ForegroundLCIAnswer")
        return ForegroundLCIAnswer(
            case_id=self.case_id,
            answer_id=self.answer_id,
            product_structure=self.product_structure,
            foreground_processes=self.foreground_processes,
            exchanges=self.exchanges,
            relations=self.relations,
            evidence_and_uncertainty=self.evidence_and_uncertainty,
            activity_descriptors=self.activity_descriptors,
        )


class ForegroundLCIAPIRequest(LCISchemaModel):
    """HTTP input with both top-level and policy-level explicit v3 opt-in."""

    mode: Literal["lci_v3"]
    request: ForegroundLCITask
    evidence: FrozenLCIEvidenceBundle
    policy: ForegroundLCIPolicy

    @model_validator(mode="after")
    def _explicit_modes_agree(self) -> Self:
        if self.policy.mode != self.mode:
            raise ValueError("top-level mode and policy.mode must both be lci_v3")
        return self


__all__ = [
    "ForegroundLCIBuildResult",
    "ForegroundLCIAPIRequest",
    "ForegroundLCIPolicy",
    "FrozenLCIEvidenceArtifact",
    "FrozenLCIEvidenceBundle",
    "InventoryStagePayload",
    "FinalGraphLocalQA",
    "InventoryInterfaceLocalQA",
    "LCIBuildAudit",
    "LCIBuildStage",
    "LCIBuildStatus",
    "LCIModelCallAudit",
    "LCIModelGateway",
    "LCIModelResponse",
    "LCIPromptContext",
    "LCIPromptContextBlock",
    "LCIPromptContextKind",
    "LCIRelationDraft",
    "LCIRelationTypeRewrite",
    "LCIValidationFinding",
    "LCIValidationSeverity",
    "ProductStructureStagePayload",
    "ProductStructureRelationQA",
    "ProductStructureQuantityQA",
    "ProductStructureStopQA",
    "InventoryProcessStagePayload",
    "InventoryFlowStagePayload",
]
