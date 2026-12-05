"""Expert-authored acceptable-answer constraint space for Foreground LCI."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from datamodel.schemas.inventory.common import (
    LCISchemaModel,
    MAX_LCI_EVIDENCE_RECORDS,
    MAX_LCI_GOLD_CONSTRAINTS,
    MAX_LCI_GRAPH_VARIANTS,
    MAX_LCI_REFERENCES_PER_ITEM,
    MAX_LCI_RELATIONS,
    MappingInterfaceMode,
    NonEmptyStr,
    SCHEMA_VERSION,
    SchemaVersion,
    StableId,
    validate_timezone_aware,
    validate_unique,
)
from datamodel.schemas.inventory.graph import (
    BoundaryRole,
    EvidenceReference,
    RelationType,
)
from datamodel.schemas.inventory.quantity import QuantityState
from datamodel.schemas.inventory.quantity import QuantityStatus


_NON_WORD_RE = re.compile(r"[^\w]+", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def _normalize_match_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold().strip()
    normalized = _NON_WORD_RE.sub(" ", normalized)
    return _SPACE_RE.sub(" ", normalized).strip()


class GoldStatus(str, Enum):
    G0_AI_CANDIDATE = "G0_ai_candidate"
    G1_SOURCE_GROUNDED_DRAFT = "G1_source_grounded_draft"
    G2_EXPERT_VERIFIED = "G2_expert_verified"
    G3_CALIBRATED = "G3_calibrated"
    G4_SEALED = "G4_sealed"


class ConstraintPresence(str, Enum):
    REQUIRED = "required"
    CONDITIONAL = "conditional"
    OPTIONAL = "optional"


class ConditionalDisposition(str, Enum):
    """Expert-authored disposition for a case-specific conditional constraint."""

    ACTIVE = "active"
    INACTIVE = "inactive"
    UNRESOLVED = "unresolved"


class BoundaryDisposition(str, Enum):
    IN_SCOPE = "in_scope"
    BOUNDARY_ENDPOINT = "boundary_endpoint"


class StopScope(str, Enum):
    PRODUCT_STRUCTURE = "product_structure"
    PROCESS_CHAIN = "process_chain"


class AcceptableStopReason(str, Enum):
    TARGET_GRANULARITY_REACHED = "target_granularity_reached"
    EVIDENCE_ENDPOINT = "evidence_endpoint"
    MAPPING_READY_BACKGROUND_ACTIVITY = "mapping_ready_background_activity"
    BOUNDARY_EXCLUDED = "boundary_excluded"


class IntegrityRule(str, Enum):
    NO_FABRICATED_QUANTITY = "no_fabricated_quantity"
    NO_BOUNDARY_LEAKAGE = "no_boundary_leakage"
    NO_DUPLICATE_ACCOUNTING = "no_duplicate_accounting"


class WeightProfileStatus(str, Enum):
    DEV_INITIAL = "dev_initial"
    EXPERT_REVIEWED = "expert_reviewed"
    CALIBRATED_FROZEN = "calibrated_frozen"


class LCIScoringDimension(str, Enum):
    PRODUCT_STRUCTURE = "product_structure_coverage"
    FOREGROUND_PROCESSES = "foreground_process_coverage"
    EXCHANGES = "exchange_coverage_and_type"
    RELATIONS = "hierarchy_and_process_dependencies"
    BOUNDARY_AND_STOPS = "boundary_double_count_and_stops"
    EVIDENCE_AND_UNCERTAINTY = "evidence_assumptions_and_unknowns"


class GoldObjectClass(str, Enum):
    PRODUCT_STRUCTURE = "product_structure"
    FOREGROUND_PROCESS = "foreground_process"
    EXCHANGE = "exchange"
    ACTIVITY_DESCRIPTOR = "activity_descriptor"
    UNCERTAINTY_RECORD = "uncertainty_record"


class GoldReview(LCISchemaModel):
    reviewer_ids: list[NonEmptyStr] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    reviewed_at: datetime | None = None
    notes: list[NonEmptyStr] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )

    @field_validator("reviewer_ids")
    @classmethod
    def _unique_reviewers(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "reviewer_ids")

    @field_validator("reviewed_at")
    @classmethod
    def _aware_time(cls, value: datetime | None) -> datetime | None:
        return validate_timezone_aware(value, "reviewed_at")


class LCIScoringWeights(LCISchemaModel):
    """Default values."""

    product_structure_coverage: float = Field(default=0.20, ge=0, le=1)
    foreground_process_coverage: float = Field(default=0.25, ge=0, le=1)
    exchange_coverage_and_type: float = Field(default=0.20, ge=0, le=1)
    hierarchy_and_process_dependencies: float = Field(default=0.15, ge=0, le=1)
    boundary_double_count_and_stops: float = Field(default=0.10, ge=0, le=1)
    evidence_assumptions_and_unknowns: float = Field(default=0.10, ge=0, le=1)

    @model_validator(mode="after")
    def _sums_to_one(self) -> Self:
        if abs(self.total - 1.0) > 1e-9:
            raise ValueError("LCI scoring weights must sum to 1.0")
        return self

    @property
    def total(self) -> float:
        return (
            self.product_structure_coverage
            + self.foreground_process_coverage
            + self.exchange_coverage_and_type
            + self.hierarchy_and_process_dependencies
            + self.boundary_double_count_and_stops
            + self.evidence_assumptions_and_unknowns
        )

    def by_dimension(self) -> dict[LCIScoringDimension, float]:
        return {
            LCIScoringDimension.PRODUCT_STRUCTURE: self.product_structure_coverage,
            LCIScoringDimension.FOREGROUND_PROCESSES: self.foreground_process_coverage,
            LCIScoringDimension.EXCHANGES: self.exchange_coverage_and_type,
            LCIScoringDimension.RELATIONS: self.hierarchy_and_process_dependencies,
            LCIScoringDimension.BOUNDARY_AND_STOPS: (
                self.boundary_double_count_and_stops
            ),
            LCIScoringDimension.EVIDENCE_AND_UNCERTAINTY: (
                self.evidence_assumptions_and_unknowns
            ),
        }


class LCIWeightProfile(LCISchemaModel):
    profile_id: StableId = "weights_lci_dev_initial"
    status: WeightProfileStatus = WeightProfileStatus.DEV_INITIAL
    weights: LCIScoringWeights = Field(default_factory=LCIScoringWeights)
    reviewer_ids: list[NonEmptyStr] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    reviewed_at: datetime | None = None
    calibration_report_id: StableId | None = None
    rationale: NonEmptyStr = (
        "Initial development weights; expert review and empirical calibration are pending."
    )

    @field_validator("reviewer_ids")
    @classmethod
    def _unique_reviewers(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "weight profile reviewer_ids")

    @field_validator("reviewed_at")
    @classmethod
    def _aware_time(cls, value: datetime | None) -> datetime | None:
        return validate_timezone_aware(value, "weight profile reviewed_at")

    @model_validator(mode="after")
    def _freeze_requires_review_and_calibration(self) -> Self:
        if (
            self.profile_id == "weights_lci_dev_initial"
            and self.weights != LCIScoringWeights()
        ):
            raise ValueError(
                "custom scoring weights require a non-development profile_id"
            )
        if (
            self.status != WeightProfileStatus.DEV_INITIAL
            and self.profile_id == "weights_lci_dev_initial"
        ):
            raise ValueError("reviewed or frozen weights require a non-development profile_id")
        if self.status in {
            WeightProfileStatus.EXPERT_REVIEWED,
            WeightProfileStatus.CALIBRATED_FROZEN,
        } and (not self.reviewer_ids or self.reviewed_at is None):
            raise ValueError("reviewed weight profiles require reviewer_ids and reviewed_at")
        if (
            self.status == WeightProfileStatus.CALIBRATED_FROZEN
            and self.calibration_report_id is None
        ):
            raise ValueError("calibrated_frozen weights require calibration_report_id")
        if (
            self.status != WeightProfileStatus.CALIBRATED_FROZEN
            and self.calibration_report_id is not None
        ):
            raise ValueError("only calibrated_frozen weights may name a calibration report")
        return self


def _validate_conditional_fields(
    presence: ConstraintPresence,
    condition: str | None,
    disposition: ConditionalDisposition | None,
    label: str,
) -> None:
    if presence == ConstraintPresence.CONDITIONAL:
        if not condition:
            raise ValueError(f"conditional {label} require condition")
        if disposition is None:
            raise ValueError(f"conditional {label} require conditional_disposition")
    elif condition is not None or disposition is not None:
        raise ValueError(
            f"only conditional {label} may define condition or disposition"
        )


def _constraint_is_active(
    presence: ConstraintPresence,
    disposition: ConditionalDisposition | None,
) -> bool:
    return (
        presence != ConstraintPresence.CONDITIONAL
        or disposition == ConditionalDisposition.ACTIVE
    )


def _relation_semantic_signature(
    relation: "LCIRelationConstraint",
) -> tuple[str, str, str]:
    subject = relation.subject_constraint_id
    target = relation.object_constraint_id
    if relation.relation_type == RelationType.EQUIVALENT_TO:
        subject, target = sorted((subject, target))
    return relation.relation_type.value, subject, target


class LCIObjectConstraint(LCISchemaModel):
    constraint_id: StableId
    object_class: GoldObjectClass
    canonical_name: NonEmptyStr
    presence: ConstraintPresence
    condition: NonEmptyStr | None = None
    conditional_disposition: ConditionalDisposition | None = None
    aliases: list[NonEmptyStr] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    allowed_types: list[NonEmptyStr] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    quantity_constraint: QuantityState | None = None
    allow_unknown: bool = False
    quantity_relative_tolerance: Decimal = Field(default=Decimal("0.05"), ge=0)
    boundary_disposition: BoundaryDisposition = BoundaryDisposition.IN_SCOPE
    allowed_boundary_roles: list[BoundaryRole] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    source_exchange_constraint_id: StableId | None = None
    affected_object_constraint_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    evidence_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    rationale: NonEmptyStr
    scoring_weight: float = Field(default=1.0, gt=0)

    @field_validator(
        "aliases",
        "allowed_types",
        "affected_object_constraint_ids",
        "evidence_ids",
        "allowed_boundary_roles",
    )
    @classmethod
    def _unique_values(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _presence_is_coherent(self) -> Self:
        _validate_conditional_fields(
            self.presence,
            self.condition,
            self.conditional_disposition,
            "object constraints",
        )
        names = {_normalize_match_name(item) for item in self.aliases}
        if _normalize_match_name(self.canonical_name) in names:
            raise ValueError("aliases must not repeat canonical_name")
        if (
            self.quantity_constraint is not None
            and self.quantity_constraint.state == QuantityStatus.UNKNOWN
            and not self.allow_unknown
        ):
            raise ValueError("unknown quantity constraints require allow_unknown=true")
        if self.object_class != GoldObjectClass.EXCHANGE and self.allowed_boundary_roles:
            raise ValueError("allowed_boundary_roles apply only to exchange constraints")
        if self.boundary_disposition == BoundaryDisposition.BOUNDARY_ENDPOINT:
            if self.object_class == GoldObjectClass.EXCHANGE:
                allowed_endpoint_roles = {BoundaryRole.INPUT, BoundaryRole.OUTPUT}
                if len(self.allowed_boundary_roles) != 1 or not set(
                    self.allowed_boundary_roles
                ) <= allowed_endpoint_roles:
                    raise ValueError(
                        "boundary endpoint exchanges require exactly one input/output "
                        "allowed_boundary_roles value"
                    )
            elif self.object_class != GoldObjectClass.ACTIVITY_DESCRIPTOR:
                raise ValueError(
                    "boundary_endpoint applies only to exchanges or activity descriptors"
                )
        elif self.object_class == GoldObjectClass.ACTIVITY_DESCRIPTOR:
            raise ValueError(
                "activity descriptor constraints must be boundary_endpoint facts"
            )
        if self.object_class == GoldObjectClass.ACTIVITY_DESCRIPTOR:
            if self.source_exchange_constraint_id is None:
                raise ValueError(
                    "activity descriptor constraints require source_exchange_constraint_id"
                )
            if self.affected_object_constraint_ids:
                raise ValueError(
                    "activity descriptors cannot define affected_object_constraint_ids"
                )
        elif self.object_class == GoldObjectClass.UNCERTAINTY_RECORD:
            if not self.affected_object_constraint_ids:
                raise ValueError(
                    "uncertainty record constraints require affected_object_constraint_ids"
                )
            if self.source_exchange_constraint_id is not None:
                raise ValueError(
                    "uncertainty records cannot define source_exchange_constraint_id"
                )
        elif (
            self.source_exchange_constraint_id is not None
            or self.affected_object_constraint_ids
        ):
            raise ValueError(
                "auxiliary linkage fields apply only to activity descriptors or uncertainty records"
            )
        return self


class LCIRelationConstraint(LCISchemaModel):
    constraint_id: StableId
    relation_type: RelationType
    subject_constraint_id: StableId
    object_constraint_id: StableId
    presence: ConstraintPresence = ConstraintPresence.REQUIRED
    condition: NonEmptyStr | None = None
    conditional_disposition: ConditionalDisposition | None = None
    evidence_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    rationale: NonEmptyStr
    scoring_weight: float = Field(default=1.0, gt=0)

    @field_validator("evidence_ids")
    @classmethod
    def _unique_evidence(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "evidence_ids")

    @model_validator(mode="after")
    def _presence_is_coherent(self) -> Self:
        if self.subject_constraint_id == self.object_constraint_id:
            raise ValueError("relation constraint endpoints must differ")
        _validate_conditional_fields(
            self.presence,
            self.condition,
            self.conditional_disposition,
            "relation constraints",
        )
        return self


class LCILifecycleStageConstraint(LCISchemaModel):
    constraint_id: StableId
    canonical_stage: NonEmptyStr
    aliases: list[NonEmptyStr] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    presence: ConstraintPresence = ConstraintPresence.REQUIRED
    condition: NonEmptyStr | None = None
    conditional_disposition: ConditionalDisposition | None = None
    coverage_mode: Literal["all", "any"] = "all"
    process_constraint_ids: list[StableId] = Field(
        ..., min_length=1, max_length=MAX_LCI_GOLD_CONSTRAINTS
    )
    applicable_variant_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_GRAPH_VARIANTS
    )
    evidence_ids: list[StableId] = Field(
        ..., min_length=1, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    rationale: NonEmptyStr
    scoring_weight: float = Field(default=1.0, gt=0)

    @field_validator(
        "aliases",
        "process_constraint_ids",
        "applicable_variant_ids",
        "evidence_ids",
    )
    @classmethod
    def _unique_values(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        _validate_conditional_fields(
            self.presence,
            self.condition,
            self.conditional_disposition,
            "lifecycle-stage constraints",
        )
        normalized = {_normalize_match_name(item) for item in self.aliases}
        if _normalize_match_name(self.canonical_stage) in normalized:
            raise ValueError("stage aliases must not repeat canonical_stage")
        return self


class LCIMergeSplitConstraint(LCISchemaModel):
    """Expert-approved aggregate and detailed realizations of one fact set."""

    constraint_id: StableId
    aggregate_constraint_id: StableId
    part_constraint_ids: list[StableId] = Field(
        ..., min_length=2, max_length=MAX_LCI_GOLD_CONSTRAINTS
    )
    presence: ConstraintPresence = ConstraintPresence.OPTIONAL
    condition: NonEmptyStr | None = None
    conditional_disposition: ConditionalDisposition | None = None
    applicable_variant_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_GRAPH_VARIANTS
    )
    evidence_ids: list[StableId] = Field(
        ..., min_length=1, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    rationale: NonEmptyStr

    @field_validator("part_constraint_ids", "applicable_variant_ids", "evidence_ids")
    @classmethod
    def _unique_values(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        _validate_conditional_fields(
            self.presence,
            self.condition,
            self.conditional_disposition,
            "merge/split constraints",
        )
        if self.aggregate_constraint_id in self.part_constraint_ids:
            raise ValueError("aggregate constraint must not also be a split part")
        return self


class LCIStopConstraint(LCISchemaModel):
    constraint_id: StableId
    scope: StopScope
    target_constraint_id: StableId
    acceptable_reasons: list[AcceptableStopReason] = Field(
        ..., min_length=1, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    applicable_variant_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_GRAPH_VARIANTS
    )
    presence: ConstraintPresence = ConstraintPresence.REQUIRED
    condition: NonEmptyStr | None = None
    conditional_disposition: ConditionalDisposition | None = None
    evidence_ids: list[StableId] = Field(
        ..., min_length=1, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    rationale: NonEmptyStr
    scoring_weight: float = Field(default=1.0, gt=0)

    @field_validator("acceptable_reasons", "applicable_variant_ids", "evidence_ids")
    @classmethod
    def _unique_values(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        _validate_conditional_fields(
            self.presence,
            self.condition,
            self.conditional_disposition,
            "stop constraints",
        )
        if (
            self.scope == StopScope.PRODUCT_STRUCTURE
            and AcceptableStopReason.MAPPING_READY_BACKGROUND_ACTIVITY
            in self.acceptable_reasons
        ):
            raise ValueError(
                "mapping_ready_background_activity is only a process-chain stop"
            )
        return self


class LCIProhibitedObjectConstraint(LCISchemaModel):
    constraint_id: StableId
    object_class: GoldObjectClass
    canonical_name: NonEmptyStr
    aliases: list[NonEmptyStr] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    allowed_types: list[NonEmptyStr] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    evidence_ids: list[StableId] = Field(
        ..., min_length=1, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    rationale: NonEmptyStr

    @field_validator("aliases", "allowed_types", "evidence_ids")
    @classmethod
    def _unique_values(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _aliases_do_not_repeat_name(self) -> Self:
        aliases = {_normalize_match_name(item) for item in self.aliases}
        if _normalize_match_name(self.canonical_name) in aliases:
            raise ValueError("prohibited aliases must not repeat canonical_name")
        return self


class LCIIntegrityConstraint(LCISchemaModel):
    constraint_id: StableId
    rule: IntegrityRule
    evidence_ids: list[StableId] = Field(
        ..., min_length=1, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    rationale: NonEmptyStr

    @field_validator("evidence_ids")
    @classmethod
    def _unique_evidence(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "integrity evidence_ids")


class LCIGoldGraphVariant(LCISchemaModel):
    """One acceptable hierarchy/path selection within the wider Gold space."""

    variant_id: StableId
    label: NonEmptyStr
    required_object_constraint_ids: list[StableId] = Field(
        ..., min_length=1, max_length=MAX_LCI_GOLD_CONSTRAINTS
    )
    optional_object_constraint_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_GOLD_CONSTRAINTS
    )
    required_relation_constraint_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_RELATIONS
    )
    optional_relation_constraint_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_RELATIONS
    )
    evidence_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )
    rationale: NonEmptyStr | None = None

    @field_validator(
        "required_object_constraint_ids",
        "optional_object_constraint_ids",
        "required_relation_constraint_ids",
        "optional_relation_constraint_ids",
        "evidence_ids",
    )
    @classmethod
    def _unique_ids(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _required_and_optional_are_disjoint(self) -> Self:
        object_overlap = set(self.required_object_constraint_ids) & set(
            self.optional_object_constraint_ids
        )
        relation_overlap = set(self.required_relation_constraint_ids) & set(
            self.optional_relation_constraint_ids
        )
        if object_overlap or relation_overlap:
            raise ValueError("required and optional constraint IDs must be disjoint")
        return self


class LCIGoldConstraintSpace(LCISchemaModel):
    """Gold is a set of acceptable graph constraints, never a single BOM tree."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    contract_type: Literal["lci_gold_constraint_space"] = "lci_gold_constraint_space"
    case_id: StableId
    gold_id: StableId
    status: GoldStatus = GoldStatus.G0_AI_CANDIDATE
    evidence_references: list[EvidenceReference] = Field(
        default_factory=list, max_length=MAX_LCI_EVIDENCE_RECORDS
    )
    object_constraints: list[LCIObjectConstraint] = Field(
        ..., min_length=1, max_length=MAX_LCI_GOLD_CONSTRAINTS
    )
    lifecycle_stage_constraints: list[LCILifecycleStageConstraint] = Field(
        default_factory=list, max_length=MAX_LCI_GOLD_CONSTRAINTS
    )
    relation_constraints: list[LCIRelationConstraint] = Field(
        default_factory=list, max_length=MAX_LCI_RELATIONS
    )
    acceptable_graph_variants: list[LCIGoldGraphVariant] = Field(
        ..., min_length=1, max_length=MAX_LCI_GRAPH_VARIANTS
    )
    merge_split_constraints: list[LCIMergeSplitConstraint] = Field(
        default_factory=list, max_length=MAX_LCI_GOLD_CONSTRAINTS
    )
    acceptable_stop_constraints: list[LCIStopConstraint] = Field(
        default_factory=list, max_length=MAX_LCI_GOLD_CONSTRAINTS
    )
    prohibited_object_constraints: list[LCIProhibitedObjectConstraint] = Field(
        default_factory=list, max_length=MAX_LCI_GOLD_CONSTRAINTS
    )
    prohibited_relation_constraints: list[LCIRelationConstraint] = Field(
        default_factory=list, max_length=MAX_LCI_RELATIONS
    )
    integrity_constraints: list[LCIIntegrityConstraint] = Field(
        default_factory=list, max_length=MAX_LCI_GOLD_CONSTRAINTS
    )
    scoring_profile: LCIWeightProfile = Field(default_factory=LCIWeightProfile)
    review: GoldReview = Field(default_factory=GoldReview)
    mapping_interface: Literal[MappingInterfaceMode.FUTURE_INTERFACE] = (
        MappingInterfaceMode.FUTURE_INTERFACE
    )
    legacy_bom_gold_promoted: Literal[False] = False

    @model_validator(mode="after")
    def _validate_constraint_space(self) -> Self:
        evidence_ids = [item.evidence_id for item in self.evidence_references]
        object_ids = [item.constraint_id for item in self.object_constraints]
        relation_ids = [item.constraint_id for item in self.relation_constraints]
        prohibited_ids = [
            item.constraint_id for item in self.prohibited_relation_constraints
        ]
        auxiliary_ids = [
            *(item.constraint_id for item in self.lifecycle_stage_constraints),
            *(item.constraint_id for item in self.merge_split_constraints),
            *(item.constraint_id for item in self.acceptable_stop_constraints),
            *(item.constraint_id for item in self.prohibited_object_constraints),
            *(item.constraint_id for item in self.integrity_constraints),
        ]
        validate_unique(evidence_ids, "Gold evidence IDs")
        validate_unique(object_ids, "Gold object constraint IDs")
        validate_unique(relation_ids + prohibited_ids, "Gold relation constraint IDs")
        validate_unique(
            object_ids + relation_ids + prohibited_ids + auxiliary_ids,
            "all Gold constraint IDs",
        )
        validate_unique(
            [item.variant_id for item in self.acceptable_graph_variants],
            "Gold variant IDs",
        )
        self._validate_constraint_references(
            set(evidence_ids), set(object_ids), set(relation_ids)
        )
        self._validate_alias_space()
        if self.status in {
            GoldStatus.G2_EXPERT_VERIFIED,
            GoldStatus.G3_CALIBRATED,
            GoldStatus.G4_SEALED,
        } and (not self.review.reviewer_ids or self.review.reviewed_at is None):
            raise ValueError("G2+ LCI Gold requires reviewer_ids and reviewed_at")
        if self.status in {GoldStatus.G3_CALIBRATED, GoldStatus.G4_SEALED} and (
            self.scoring_profile.status != WeightProfileStatus.CALIBRATED_FROZEN
        ):
            raise ValueError("G3/G4 LCI Gold requires calibrated_frozen weights")
        if self.status in {
            GoldStatus.G2_EXPERT_VERIFIED,
            GoldStatus.G3_CALIBRATED,
            GoldStatus.G4_SEALED,
        }:
            present_rules = {item.rule for item in self.integrity_constraints}
            required_rules = set(IntegrityRule)
            if present_rules != required_rules:
                raise ValueError(
                    "G2+ LCI Gold requires one integrity constraint for each core rule"
                )
            self._validate_expert_reviewable_completeness()
        return self

    def _validate_expert_reviewable_completeness(self) -> None:
        constraints_with_evidence = [
            *self.object_constraints,
            *self.relation_constraints,
            *self.lifecycle_stage_constraints,
            *self.merge_split_constraints,
            *self.acceptable_stop_constraints,
            *self.prohibited_object_constraints,
            *self.prohibited_relation_constraints,
            *self.integrity_constraints,
        ]
        if any(not item.evidence_ids for item in constraints_with_evidence):
            raise ValueError("every G2+ LCI Gold constraint requires evidence_ids")
        if any(
            not item.evidence_ids or not item.rationale
            for item in self.acceptable_graph_variants
        ):
            raise ValueError("every G2+ graph variant requires evidence_ids and rationale")
        if not self.lifecycle_stage_constraints:
            raise ValueError("G2+ LCI Gold requires lifecycle-stage constraints")
        objects_by_id = {
            item.constraint_id: item for item in self.object_constraints
        }
        object_classes = {
            constraint_id: item.object_class
            for constraint_id, item in objects_by_id.items()
        }
        relations_by_id = {
            item.constraint_id: item for item in self.relation_constraints
        }
        required_classes = {
            GoldObjectClass.PRODUCT_STRUCTURE,
            GoldObjectClass.FOREGROUND_PROCESS,
            GoldObjectClass.EXCHANGE,
        }
        for variant in self.acceptable_graph_variants:
            variant_object_ids = {
                *variant.required_object_constraint_ids,
                *variant.optional_object_constraint_ids,
            }
            variant_classes = {
                object_classes[item] for item in variant.required_object_constraint_ids
            }
            if not required_classes <= variant_classes:
                raise ValueError(
                    "each G2+ graph variant requires structure, process, and exchange facts"
                )
            untyped_core_ids = sorted(
                constraint_id
                for constraint_id in variant.required_object_constraint_ids
                if object_classes[constraint_id] in required_classes
                and not objects_by_id[constraint_id].allowed_types
            )
            if untyped_core_ids:
                raise ValueError(
                    "each required G2+ core object requires explicit allowed_types: "
                    f"{untyped_core_ids}"
                )
            if not variant.required_relation_constraint_ids:
                raise ValueError("each G2+ graph variant requires relation constraints")
            required_process_ids = {
                constraint_id
                for constraint_id in variant.required_object_constraint_ids
                if object_classes[constraint_id]
                == GoldObjectClass.FOREGROUND_PROCESS
            }
            connected_process_ids = {
                relation.object_constraint_id
                for relation_id in variant.required_relation_constraint_ids
                for relation in [relations_by_id[relation_id]]
                if relation.relation_type
                in {
                    RelationType.INPUT_TO,
                    RelationType.OUTPUT_OF,
                    RelationType.TRANSPORTED_BY,
                    RelationType.TREATED_BY,
                }
                and relation.subject_constraint_id
                in variant.required_object_constraint_ids
                and relation.object_constraint_id in required_process_ids
            }
            orphan_process_ids = sorted(
                required_process_ids - connected_process_ids
            )
            if orphan_process_ids:
                raise ValueError(
                    "each required G2+ foreground process must connect to a required "
                    f"exchange relation: {orphan_process_ids}"
                )
            applicable_stages = [
                item
                for item in self.lifecycle_stage_constraints
                if not item.applicable_variant_ids
                or variant.variant_id in item.applicable_variant_ids
            ]
            required_stages = [
                item
                for item in applicable_stages
                if item.presence == ConstraintPresence.REQUIRED
                or (
                    item.presence == ConstraintPresence.CONDITIONAL
                    and item.conditional_disposition == ConditionalDisposition.ACTIVE
                )
            ]
            if not required_stages:
                raise ValueError("each G2+ graph variant requires an applicable stage")
            for stage in required_stages:
                variant_stage_scope = (
                    variant_object_ids
                    if stage.coverage_mode == "any"
                    else set(variant.required_object_constraint_ids)
                )
                if not set(stage.process_constraint_ids) & variant_stage_scope:
                    raise ValueError(
                        "each applicable required G2+ lifecycle stage must reference "
                        "a process available in its graph variant"
                    )
            applicable_stops = [
                item
                for item in self.acceptable_stop_constraints
                if not item.applicable_variant_ids
                or variant.variant_id in item.applicable_variant_ids
            ]
            required_stops = [
                item
                for item in applicable_stops
                if item.presence == ConstraintPresence.REQUIRED
                or (
                    item.presence == ConstraintPresence.CONDITIONAL
                    and item.conditional_disposition == ConditionalDisposition.ACTIVE
                )
            ]
            if {item.scope for item in required_stops} != set(StopScope):
                raise ValueError(
                    "each G2+ graph variant requires structure and process-chain stops"
                )
            if any(
                item.target_constraint_id not in variant_object_ids
                for item in required_stops
            ):
                raise ValueError("G2+ stop target must exist in its graph variant")

    def _validate_constraint_references(
        self,
        evidence_ids: set[str],
        object_ids: set[str],
        relation_ids: set[str],
    ) -> None:
        object_by_id = {
            item.constraint_id: item for item in self.object_constraints
        }
        object_classes = {
            constraint_id: item.object_class
            for constraint_id, item in object_by_id.items()
        }
        variant_ids = {item.variant_id for item in self.acceptable_graph_variants}
        for constraint in self.object_constraints:
            if not set(constraint.evidence_ids) <= evidence_ids:
                raise ValueError("object constraint references unknown Gold evidence")
            if constraint.source_exchange_constraint_id is not None:
                source_id = constraint.source_exchange_constraint_id
                if source_id not in object_ids:
                    raise ValueError(
                        "activity descriptor references unknown source exchange constraint"
                    )
                if object_classes[source_id] != GoldObjectClass.EXCHANGE:
                    raise ValueError(
                        "activity descriptor source must reference an exchange constraint"
                    )
                source_constraint = object_by_id[source_id]
                if (
                    source_constraint.boundary_disposition
                    != BoundaryDisposition.BOUNDARY_ENDPOINT
                ):
                    raise ValueError(
                        "activity descriptor source exchange must be a boundary_endpoint"
                    )
            if not set(constraint.affected_object_constraint_ids) <= object_ids:
                raise ValueError(
                    "uncertainty record references unknown affected object constraints"
                )
        auxiliary_dependencies = {
            constraint.constraint_id: {
                *constraint.affected_object_constraint_ids,
                *(
                    [constraint.source_exchange_constraint_id]
                    if constraint.source_exchange_constraint_id is not None
                    else []
                ),
            }
            for constraint in self.object_constraints
        }
        resolved_dependencies: set[str] = set()
        remaining_dependencies = set(auxiliary_dependencies)
        while remaining_dependencies:
            ready = {
                constraint_id
                for constraint_id in remaining_dependencies
                if auxiliary_dependencies[constraint_id] <= resolved_dependencies
            }
            if not ready:
                raise ValueError("auxiliary object linkage must be acyclic")
            resolved_dependencies.update(ready)
            remaining_dependencies.difference_update(ready)
        for relation in [
            *self.relation_constraints,
            *self.prohibited_relation_constraints,
        ]:
            if not {
                relation.subject_constraint_id,
                relation.object_constraint_id,
            } <= object_ids:
                raise ValueError("relation constraint references unknown object constraint")
            if not set(relation.evidence_ids) <= evidence_ids:
                raise ValueError("relation constraint references unknown Gold evidence")
            self._validate_relation_signature(relation, object_by_id)
        allowed_signatures: dict[tuple[str, str, str], str] = {}
        for relation in self.relation_constraints:
            if not _constraint_is_active(
                relation.presence, relation.conditional_disposition
            ):
                continue
            signature = _relation_semantic_signature(relation)
            if signature in allowed_signatures:
                raise ValueError("active allowed relation signatures must be unique")
            allowed_signatures[signature] = relation.constraint_id
        prohibited_signatures: dict[tuple[str, str, str], str] = {}
        for relation in self.prohibited_relation_constraints:
            if not _constraint_is_active(
                relation.presence, relation.conditional_disposition
            ):
                continue
            signature = _relation_semantic_signature(relation)
            if signature in prohibited_signatures:
                raise ValueError("active prohibited relation signatures must be unique")
            if signature in allowed_signatures:
                raise ValueError(
                    "active allowed and prohibited relation signatures must be disjoint"
                )
            prohibited_signatures[signature] = relation.constraint_id
        for stage in self.lifecycle_stage_constraints:
            if not set(stage.process_constraint_ids) <= object_ids:
                raise ValueError("lifecycle stage references unknown object constraints")
            if any(
                object_classes[item] != GoldObjectClass.FOREGROUND_PROCESS
                for item in stage.process_constraint_ids
            ):
                raise ValueError(
                    "lifecycle stage process_constraint_ids must reference processes"
                )
            if not set(stage.evidence_ids) <= evidence_ids:
                raise ValueError("lifecycle stage references unknown Gold evidence")
            if not set(stage.applicable_variant_ids) <= variant_ids:
                raise ValueError("lifecycle stage references unknown graph variants")
        for rule in self.merge_split_constraints:
            referenced = {rule.aggregate_constraint_id, *rule.part_constraint_ids}
            if not referenced <= object_ids:
                raise ValueError("merge/split rule references unknown object constraints")
            referenced_classes = {object_classes[item] for item in referenced}
            if len(referenced_classes) != 1:
                raise ValueError("merge/split realizations must use one object class")
            if not set(rule.applicable_variant_ids) <= variant_ids:
                raise ValueError("merge/split rule references unknown graph variants")
            if not set(rule.evidence_ids) <= evidence_ids:
                raise ValueError("merge/split rule references unknown Gold evidence")
        for stop in self.acceptable_stop_constraints:
            if stop.target_constraint_id not in object_ids:
                raise ValueError("stop constraint references unknown target constraint")
            target_class = object_classes[stop.target_constraint_id]
            expected_class = (
                GoldObjectClass.PRODUCT_STRUCTURE
                if stop.scope == StopScope.PRODUCT_STRUCTURE
                else GoldObjectClass.FOREGROUND_PROCESS
            )
            if target_class != expected_class:
                raise ValueError("stop constraint target has incompatible object class")
            if not set(stop.evidence_ids) <= evidence_ids:
                raise ValueError("stop constraint references unknown Gold evidence")
            if not set(stop.applicable_variant_ids) <= variant_ids:
                raise ValueError("stop constraint references unknown graph variants")
        for prohibited in self.prohibited_object_constraints:
            if not set(prohibited.evidence_ids) <= evidence_ids:
                raise ValueError("prohibited object references unknown Gold evidence")
        for integrity in self.integrity_constraints:
            if not set(integrity.evidence_ids) <= evidence_ids:
                raise ValueError("integrity constraint references unknown Gold evidence")
        validate_unique(
            [item.rule.value for item in self.integrity_constraints],
            "integrity rules",
        )
        relation_by_id = {
            item.constraint_id: item for item in self.relation_constraints
        }
        signatures: set[
            tuple[
                tuple[str, ...],
                tuple[str, ...],
                tuple[str, ...],
                tuple[str, ...],
            ]
        ] = set()
        for variant in self.acceptable_graph_variants:
            object_refs = set(variant.required_object_constraint_ids) | set(
                variant.optional_object_constraint_ids
            )
            relation_refs = set(variant.required_relation_constraint_ids) | set(
                variant.optional_relation_constraint_ids
            )
            if not object_refs <= object_ids or not relation_refs <= relation_ids:
                raise ValueError("Gold variant references unknown constraints")
            relation_by_id = {
                item.constraint_id: item for item in self.relation_constraints
            }
            if any(
                item.presence == ConstraintPresence.CONDITIONAL
                and item.conditional_disposition
                in {
                    ConditionalDisposition.INACTIVE,
                    ConditionalDisposition.UNRESOLVED,
                }
                for item in (
                    object_by_id[constraint_id]
                    for constraint_id in variant.required_object_constraint_ids
                )
            ):
                raise ValueError(
                    "Gold variant required objects cannot be inactive or unresolved"
                )
            if any(
                item.presence == ConstraintPresence.CONDITIONAL
                and item.conditional_disposition
                in {
                    ConditionalDisposition.INACTIVE,
                    ConditionalDisposition.UNRESOLVED,
                }
                for item in (
                    relation_by_id[constraint_id]
                    for constraint_id in variant.required_relation_constraint_ids
                )
            ):
                raise ValueError(
                    "Gold variant required relations cannot be inactive or unresolved"
                )
            if not set(variant.evidence_ids) <= evidence_ids:
                raise ValueError("Gold variant references unknown Gold evidence")
            for constraint_id in object_refs:
                constraint = object_by_id[constraint_id]
                linked_ids = {
                    *constraint.affected_object_constraint_ids,
                    *(
                        [constraint.source_exchange_constraint_id]
                        if constraint.source_exchange_constraint_id is not None
                        else []
                    ),
                }
                if not linked_ids <= object_refs:
                    raise ValueError(
                        "auxiliary Gold links must remain inside their graph variant"
                    )
            for relation_id in relation_refs:
                relation = relation_by_id[relation_id]
                if not {
                    relation.subject_constraint_id,
                    relation.object_constraint_id,
                } <= object_refs:
                    raise ValueError(
                        "Gold variant relation endpoints must be present in the same variant"
                    )
            variant_relations = [relation_by_id[item] for item in relation_refs]
            self._validate_variant_structure_graph(
                variant,
                variant_relations,
                object_by_id,
            )
            for relation in variant_relations:
                subject_constraint = object_by_id[relation.subject_constraint_id]
                if (
                    subject_constraint.object_class != GoldObjectClass.EXCHANGE
                    or subject_constraint.boundary_disposition
                    != BoundaryDisposition.BOUNDARY_ENDPOINT
                ):
                    continue
                roles = set(subject_constraint.allowed_boundary_roles)
                if (
                    roles <= {BoundaryRole.INPUT}
                    and relation.relation_type == RelationType.OUTPUT_OF
                ) or (
                    roles <= {BoundaryRole.OUTPUT}
                    and relation.relation_type
                    in {
                        RelationType.INPUT_TO,
                        RelationType.TRANSPORTED_BY,
                        RelationType.TREATED_BY,
                    }
                ):
                    raise ValueError(
                        "Gold graph variant relation crosses a declared boundary endpoint"
                    )
            generic_input_pairs = {
                (item.subject_constraint_id, item.object_constraint_id)
                for item in variant_relations
                if item.relation_type == RelationType.INPUT_TO
            }
            specialist_input_pairs = {
                (item.subject_constraint_id, item.object_constraint_id)
                for item in variant_relations
                if item.relation_type
                in {RelationType.TRANSPORTED_BY, RelationType.TREATED_BY}
            }
            if generic_input_pairs & specialist_input_pairs:
                raise ValueError(
                    "input_to and transported_by/treated_by are mutually exclusive "
                    "within one Gold graph variant"
                )
            signature = (
                tuple(sorted(variant.required_object_constraint_ids)),
                tuple(sorted(variant.optional_object_constraint_ids)),
                tuple(sorted(variant.required_relation_constraint_ids)),
                tuple(sorted(variant.optional_relation_constraint_ids)),
            )
            if signature in signatures:
                raise ValueError("acceptable graph variants must be structurally distinct")
            signatures.add(signature)
        required_object_ids = {
            item.constraint_id
            for item in self.object_constraints
            if item.presence == ConstraintPresence.REQUIRED
            or (
                item.presence == ConstraintPresence.CONDITIONAL
                and item.conditional_disposition == ConditionalDisposition.ACTIVE
            )
        }
        required_relation_ids = {
            item.constraint_id
            for item in self.relation_constraints
            if item.presence == ConstraintPresence.REQUIRED
            or (
                item.presence == ConstraintPresence.CONDITIONAL
                and item.conditional_disposition == ConditionalDisposition.ACTIVE
            )
        }
        covered_objects = {
            item
            for variant in self.acceptable_graph_variants
            for item in variant.required_object_constraint_ids
        }
        covered_relations = {
            item
            for variant in self.acceptable_graph_variants
            for item in variant.required_relation_constraint_ids
        }
        if not required_object_ids <= covered_objects:
            raise ValueError("required object constraints must appear in a Gold variant")
        if not required_relation_ids <= covered_relations:
            raise ValueError("required relation constraints must appear in a Gold variant")

    def _validate_alias_space(self) -> None:
        """Prevent one explicit name from deterministically matching two facts."""

        seen: dict[tuple[GoldObjectClass, str, tuple[str, ...]], str] = {}
        allowed_names: set[tuple[GoldObjectClass, str]] = set()
        for constraint in self.object_constraints:
            linkage_signature: tuple[str, ...] = ()
            if constraint.object_class == GoldObjectClass.ACTIVITY_DESCRIPTOR:
                assert constraint.source_exchange_constraint_id is not None
                linkage_signature = (
                    "source_exchange",
                    constraint.source_exchange_constraint_id,
                )
            elif constraint.object_class == GoldObjectClass.UNCERTAINTY_RECORD:
                linkage_signature = (
                    "affected_objects",
                    *sorted(constraint.affected_object_constraint_ids),
                )
            for name in [constraint.canonical_name, *constraint.aliases]:
                normalized_name = _normalize_match_name(name)
                key = (
                    constraint.object_class,
                    normalized_name,
                    linkage_signature,
                )
                previous = seen.get(key)
                if previous is not None and previous != constraint.constraint_id:
                    raise ValueError(
                        "object canonical names and aliases must be unambiguous "
                        "within one object class and linkage scope"
                    )
                seen[key] = constraint.constraint_id
                allowed_names.add((constraint.object_class, normalized_name))
        prohibited_seen: dict[tuple[GoldObjectClass, str], str] = {}
        for constraint in self.prohibited_object_constraints:
            for name in [constraint.canonical_name, *constraint.aliases]:
                key = (constraint.object_class, _normalize_match_name(name))
                previous = prohibited_seen.get(key)
                if key in allowed_names or (
                    previous is not None and previous != constraint.constraint_id
                ):
                    raise ValueError(
                        "allowed and prohibited object names must be unambiguous "
                        "within one object class"
                    )
                prohibited_seen[key] = constraint.constraint_id

    @staticmethod
    def _validate_relation_signature(
        relation: LCIRelationConstraint,
        objects: dict[str, LCIObjectConstraint],
    ) -> None:
        subject_constraint = objects[relation.subject_constraint_id]
        object_constraint = objects[relation.object_constraint_id]
        subject = subject_constraint.object_class
        object_class = object_constraint.object_class
        relation_type = relation.relation_type
        if relation_type in {RelationType.COMPONENT_OF, RelationType.MATERIAL_OF}:
            expected = (GoldObjectClass.PRODUCT_STRUCTURE, GoldObjectClass.PRODUCT_STRUCTURE)
        elif relation_type in {
            RelationType.INPUT_TO,
            RelationType.OUTPUT_OF,
            RelationType.TRANSPORTED_BY,
            RelationType.TREATED_BY,
        }:
            expected = (GoldObjectClass.EXCHANGE, GoldObjectClass.FOREGROUND_PROCESS)
        elif relation_type == RelationType.DERIVED_FROM:
            expected = (GoldObjectClass.PRODUCT_STRUCTURE, GoldObjectClass.EXCHANGE)
        else:
            if subject != object_class:
                raise ValueError("equivalent_to Gold constraints require the same object class")
            if subject == GoldObjectClass.UNCERTAINTY_RECORD:
                raise ValueError(
                    "equivalent_to cannot use evidence/uncertainty record constraints"
                )
            if subject != GoldObjectClass.ACTIVITY_DESCRIPTOR:
                compatible_types = LCIGoldConstraintSpace._semantic_type_domain(
                    subject_constraint
                ) & LCIGoldConstraintSpace._semantic_type_domain(object_constraint)
                if not compatible_types:
                    raise ValueError(
                        "equivalent_to Gold endpoints require a compatible semantic type"
                    )
            return
        if (subject, object_class) != expected:
            raise ValueError(
                f"{relation_type.value} Gold constraint has incompatible object classes"
            )
        subject_types = LCIGoldConstraintSpace._semantic_type_domain(subject_constraint)
        object_types = LCIGoldConstraintSpace._semantic_type_domain(object_constraint)
        if relation_type == RelationType.COMPONENT_OF:
            if subject_constraint.allowed_types and (
                not subject_types
                or not subject_types <= {"subsystem", "component"}
            ):
                raise ValueError(
                    "component_of Gold subject must be a subsystem or component"
                )
            if object_constraint.allowed_types and (
                not object_types
                or not object_types <= {"product", "subsystem", "component"}
            ):
                raise ValueError("component_of Gold object must not be material")
        elif relation_type == RelationType.MATERIAL_OF:
            if subject_constraint.allowed_types and subject_types != {"material"}:
                raise ValueError("material_of Gold subject must be material")
            if object_constraint.allowed_types and (
                not object_types
                or not object_types <= {"product", "subsystem", "component"}
            ):
                raise ValueError("material_of Gold object must not be material")
        elif relation_type == RelationType.TRANSPORTED_BY:
            cargo_flows = {
                "material",
                "component",
                "intermediate_product",
                "reference_product",
                "co_product",
                "chemical",
                "auxiliary_material",
                "packaging",
                "waste",
                "wastewater",
            }
            if subject_constraint.allowed_types and (
                not subject_types or not subject_types <= cargo_flows
            ):
                raise ValueError(
                    "transported_by requires cargo exchange and transport process types"
                )
            if object_constraint.allowed_types and object_types != {"transport"}:
                raise ValueError(
                    "transported_by requires cargo exchange and transport process types"
                )
        elif relation_type == RelationType.TREATED_BY:
            if subject_constraint.allowed_types and (
                not subject_types or not subject_types <= {"waste", "wastewater"}
            ):
                raise ValueError(
                    "treated_by requires waste exchange and treatment process types"
                )
            if object_constraint.allowed_types and object_types != {"treatment"}:
                raise ValueError(
                    "treated_by requires waste exchange and treatment process types"
                )
        elif relation_type == RelationType.DERIVED_FROM:
            material_flows = {
                "material",
                "component",
                "intermediate_product",
                "reference_product",
                "co_product",
                "chemical",
                "auxiliary_material",
                "packaging",
            }
            if object_constraint.allowed_types and (
                not object_types or not object_types <= material_flows
            ):
                raise ValueError("derived_from Gold object must allow a material exchange")

    @staticmethod
    def _semantic_type_domain(constraint: LCIObjectConstraint) -> set[str]:
        normalized = {_normalize_match_name(item) for item in constraint.allowed_types}
        if constraint.object_class == GoldObjectClass.PRODUCT_STRUCTURE:
            vocabulary = {"product", "subsystem", "component", "material"}
        elif constraint.object_class == GoldObjectClass.FOREGROUND_PROCESS:
            vocabulary = {
                "manufacturing",
                "assembly",
                "packaging",
                "transport",
                "use",
                "treatment",
                "other",
            }
        elif constraint.object_class == GoldObjectClass.EXCHANGE:
            material_flows = {
                "material",
                "component",
                "intermediate_product",
                "reference_product",
                "co_product",
                "chemical",
                "auxiliary_material",
                "packaging",
            }
            exchange_type_aliases = {
                "material": material_flows,
                "component": {"component"},
                "intermediate product": {"intermediate_product"},
                "intermediate_product": {"intermediate_product"},
                "reference product": {"reference_product"},
                "reference_product": {"reference_product"},
                "co product": {"co_product"},
                "co_product": {"co_product"},
                "chemical": {"chemical"},
                "auxiliary material": {"auxiliary_material"},
                "auxiliary_material": {"auxiliary_material"},
                "packaging": {"packaging"},
                "energy": {"energy"},
                "water": {"water"},
                "transport": {"transport_service"},
                "transport service": {"transport_service"},
                "transport_service": {"transport_service"},
                "waste": {"waste", "wastewater"},
                "wastewater": {"wastewater"},
                "other": {"direct_emission", "other"},
                "direct emission": {"direct_emission"},
                "direct_emission": {"direct_emission"},
            }
            if not normalized:
                return {
                    item
                    for possible_types in exchange_type_aliases.values()
                    for item in possible_types
                }
            return {
                candidate_type
                for label in normalized
                for candidate_type in exchange_type_aliases.get(label, set())
            }
        elif constraint.object_class == GoldObjectClass.ACTIVITY_DESCRIPTOR:
            vocabulary = {"activity descriptor", "activity_descriptor"}
        else:
            vocabulary = {
                "assumption",
                "unknown",
                "conflict",
                "data gap",
                "data_gap",
                "structure stop",
                "structure_stop",
                "process stop",
                "process_stop",
                "boundary decision",
                "boundary_decision",
                "budget interruption",
                "budget_interruption",
            }
        if not normalized:
            return set(vocabulary)
        return normalized & vocabulary

    @staticmethod
    def _validate_variant_structure_graph(
        variant: LCIGoldGraphVariant,
        relations: list[LCIRelationConstraint],
        objects: dict[str, LCIObjectConstraint],
    ) -> None:
        required_structure_ids = {
            constraint_id
            for constraint_id in variant.required_object_constraint_ids
            if objects[constraint_id].object_class == GoldObjectClass.PRODUCT_STRUCTURE
        }
        if not required_structure_ids:
            return
        all_parent_edges = [
            relation
            for relation in relations
            if relation.relation_type
            in {RelationType.COMPONENT_OF, RelationType.MATERIAL_OF}
            and relation.subject_constraint_id in required_structure_ids
            and relation.object_constraint_id in required_structure_ids
        ]
        all_parents: dict[str, str] = {}
        for relation in all_parent_edges:
            previous = all_parents.get(relation.subject_constraint_id)
            if previous is not None and previous != relation.object_constraint_id:
                raise ValueError(
                    "required product-structure Gold objects cannot have two parents"
                )
            all_parents[relation.subject_constraint_id] = relation.object_constraint_id
        for start in all_parents:
            visited: set[str] = set()
            current = start
            while current in all_parents:
                if current in visited:
                    raise ValueError(
                        "component_of/material_of Gold graph contains a cycle"
                )
                visited.add(current)
                current = all_parents[current]
        required_relation_ids = set(variant.required_relation_constraint_ids)
        parents = {
            relation.subject_constraint_id: relation.object_constraint_id
            for relation in all_parent_edges
            if relation.constraint_id in required_relation_ids
        }
        # Empty allowed_types is an intentional wildcard in pre-existing G0/G1
        # drafts.  Their declared edges must still be acyclic and single-parent,
        # but a sparse wildcard draft is completed during expert review.
        if not all(
            objects[constraint_id].allowed_types
            for constraint_id in required_structure_ids
        ):
            return
        root_candidates = required_structure_ids - set(parents)
        root_type_domains = {
            constraint_id: LCIGoldConstraintSpace._semantic_type_domain(
                objects[constraint_id]
            )
            for constraint_id in root_candidates
        }
        mixed_product_roots = {
            constraint_id
            for constraint_id, domain in root_type_domains.items()
            if "product" in domain and domain != {"product"}
        }
        if mixed_product_roots:
            raise ValueError(
                "required product root allowed_types must contain only product: "
                f"{sorted(mixed_product_roots)}"
            )
        product_roots = {
            constraint_id
            for constraint_id, domain in root_type_domains.items()
            if domain == {"product"}
        }
        if len(product_roots) != 1:
            raise ValueError(
                "each Gold graph variant requires exactly one required product root"
            )
        root = next(iter(product_roots))
        disconnected = sorted(root_candidates - {root})
        if disconnected:
            raise ValueError(
                "required product-structure Gold objects must connect to the root: "
                f"{disconnected}"
            )
        for start in required_structure_ids - {root}:
            current = start
            while current != root:
                current = parents.get(current, "")
                if not current:
                    raise ValueError(
                        "required product-structure Gold object is disconnected from root"
                    )


__all__ = [
    "AcceptableStopReason",
    "BoundaryDisposition",
    "ConditionalDisposition",
    "ConstraintPresence",
    "GoldObjectClass",
    "GoldReview",
    "GoldStatus",
    "IntegrityRule",
    "LCIGoldConstraintSpace",
    "LCIGoldGraphVariant",
    "LCIIntegrityConstraint",
    "LCILifecycleStageConstraint",
    "LCIMergeSplitConstraint",
    "LCIObjectConstraint",
    "LCIProhibitedObjectConstraint",
    "LCIRelationConstraint",
    "LCIScoringDimension",
    "LCIScoringWeights",
    "LCIStopConstraint",
    "LCIWeightProfile",
    "StopScope",
    "WeightProfileStatus",
]
