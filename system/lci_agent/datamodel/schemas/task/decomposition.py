"""Constraint-space schemas for the isolated v2 decomposition task."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal, Self

from pydantic import Field, field_validator, model_validator

from datamodel.schemas.task.common import (
    FunctionalUnit,
    NonEmptyStr,
    NumericRange,
    ProductComplexity,
    ProxyGrade,
    ReviewStamp,
    SchemaVersion,
    Sha256Digest,
    SystemBoundary,
    TaskType,
    V2GoldStatus,
    V2SchemaModel,
    YearRange,
    require_review_for_status,
    validate_unique,
)


class ConceptKind(str, Enum):
    """Accounting concept represented in an acceptable BOM."""

    PRODUCT = "product"
    ASSEMBLY = "assembly"
    COMPONENT = "component"
    MATERIAL = "material"
    PROCESS = "process"
    ENERGY = "energy"
    TRANSPORT = "transport"
    WASTE = "waste"


class ConceptPresence(str, Enum):
    """How a Gold concept participates in the acceptable answer space."""

    REQUIRED = "required"
    CONDITIONAL = "conditional"
    OPTIONAL = "optional"


class ConditionalDisposition(str, Enum):
    """Deterministic case-level disposition of a conditional concept."""

    ACTIVE = "active"
    INACTIVE = "inactive"
    UNRESOLVED = "unresolved"


class ConceptCriticality(str, Enum):
    """Importance label reported separately by future scorers."""

    ROOT = "root"
    KEY_COMPONENT = "key_component"
    KEY_MATERIAL = "key_material"
    SUPPORTING = "supporting"


class DecompositionCase(V2SchemaModel):
    """Agent-visible input for product decomposition from frozen evidence."""

    schema_version: SchemaVersion
    task_type: Literal[TaskType.DECOMPOSITION]
    case_id: NonEmptyStr
    task_id: NonEmptyStr
    source_lineage_id: NonEmptyStr
    evidence_manifest_id: NonEmptyStr
    evidence_ids: list[NonEmptyStr] = Field(..., min_length=1)
    product_name: NonEmptyStr
    product_model: str | None = None
    product_family: NonEmptyStr = "unspecified"
    complexity: ProductComplexity = ProductComplexity.MEDIUM
    functional_unit: FunctionalUnit
    geography: NonEmptyStr
    temporal_coverage: YearRange
    system_boundary: SystemBoundary
    boundary_description: str | None = None
    target_granularity: NonEmptyStr
    max_depth: int = Field(..., ge=1, le=20)
    task_prompt: NonEmptyStr
    allowed_assumptions: list[NonEmptyStr] = Field(default_factory=list)
    excluded_lifecycle_stages: list[NonEmptyStr] = Field(default_factory=list)
    output_contract_version: NonEmptyStr = "decomposition-result/2.0"

    @field_validator("evidence_ids")
    @classmethod
    def _unique_evidence_ids(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "evidence_ids")

    @model_validator(mode="after")
    def _custom_boundary_is_described(self) -> Self:
        if self.system_boundary == SystemBoundary.CUSTOM and not self.boundary_description:
            raise ValueError("custom system boundary requires boundary_description")
        return self


class AllowedProxy(V2SchemaModel):
    """An expert-approved proxy with an explicit disclosure grade."""

    proxy_id: NonEmptyStr
    proxy_name: NonEmptyStr
    proxy_kind: ConceptKind | None = None
    grade: ProxyGrade
    quantity_range: NumericRange | None = None
    applicable_when: str | None = None
    evidence_ids: list[NonEmptyStr] = Field(..., min_length=1)
    rationale: NonEmptyStr

    @field_validator("evidence_ids")
    @classmethod
    def _unique_evidence_ids(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "evidence_ids")


class ConceptConstraint(V2SchemaModel):
    """Fields shared by required, conditional, and optional concepts."""

    concept_id: NonEmptyStr
    canonical_name: NonEmptyStr
    kind: ConceptKind
    presence: ConceptPresence
    condition: str | None = None
    criticality: ConceptCriticality = ConceptCriticality.SUPPORTING
    aliases: list[NonEmptyStr] = Field(default_factory=list)
    allowed_proxy_names: list[NonEmptyStr] = Field(default_factory=list)
    allowed_proxies: list[AllowedProxy] = Field(default_factory=list)
    quantity_range: NumericRange | None = None
    allow_unknown: bool = False
    unknown_credit: float = Field(0.5, ge=0, le=1)
    allow_point_estimate: bool = True
    max_significant_digits: int | None = Field(None, ge=1, le=12)
    evidence_ids: list[NonEmptyStr] = Field(..., min_length=1)
    rationale: NonEmptyStr
    scoring_weight: float = Field(1.0, gt=0)

    @field_validator("aliases", "allowed_proxy_names", "evidence_ids")
    @classmethod
    def _unique_lists(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _names_and_proxies_are_unambiguous(self) -> Self:
        normalized_aliases = {item.casefold() for item in self.aliases}
        if self.canonical_name.casefold() in normalized_aliases:
            raise ValueError("aliases must not repeat canonical_name")

        validate_unique([item.proxy_id for item in self.allowed_proxies], "proxy_id")
        proxy_names = [
            *(item.casefold() for item in self.allowed_proxy_names),
            *(item.proxy_name.casefold() for item in self.allowed_proxies),
        ]
        validate_unique(proxy_names, "allowed proxy names")
        if self.max_significant_digits is not None and self.quantity_range is None:
            raise ValueError("max_significant_digits requires quantity_range")
        if not self.allow_point_estimate and self.quantity_range is None:
            raise ValueError("allow_point_estimate=false requires quantity_range")
        return self


class RequiredConcept(ConceptConstraint):
    """A concept that must be represented by every acceptable answer."""

    presence: Literal[ConceptPresence.REQUIRED] = ConceptPresence.REQUIRED
    condition: None = None


class ConditionalConcept(ConceptConstraint):
    """A concept required only when its explicit trigger is satisfied."""

    presence: Literal[ConceptPresence.CONDITIONAL] = ConceptPresence.CONDITIONAL
    condition: NonEmptyStr
    condition_disposition: ConditionalDisposition = ConditionalDisposition.UNRESOLVED


class OptionalConcept(ConceptConstraint):
    """A supported concept whose omission must not reduce required coverage."""

    presence: Literal[ConceptPresence.OPTIONAL] = ConceptPresence.OPTIONAL
    condition: None = None


ConceptConstraintType = Annotated[
    RequiredConcept | ConditionalConcept | OptionalConcept,
    Field(discriminator="presence"),
]


class ConceptRelation(V2SchemaModel):
    """One required relation inside an acceptable structure variant."""

    parent_concept_id: NonEmptyStr
    child_concept_id: NonEmptyStr
    relation: Literal["direct_parent", "ancestor"] = "direct_parent"
    allow_intermediate_nodes: bool = False
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator("evidence_ids")
    @classmethod
    def _unique_evidence_ids(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "evidence_ids")

    @model_validator(mode="after")
    def _relation_is_sane(self) -> Self:
        if self.parent_concept_id == self.child_concept_id:
            raise ValueError("structure relations cannot be self-referential")
        if self.relation == "direct_parent" and self.allow_intermediate_nodes:
            raise ValueError("direct_parent cannot allow intermediate nodes")
        return self


class ProhibitedRelation(V2SchemaModel):
    """A parent/ancestor relation that must not occur in an acceptable answer."""

    parent_concept_id: NonEmptyStr
    child_concept_id: NonEmptyStr
    relation: Literal["direct_parent", "ancestor"] = "direct_parent"
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    rationale: NonEmptyStr

    @field_validator("evidence_ids")
    @classmethod
    def _unique_evidence_ids(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "evidence_ids")

    @model_validator(mode="after")
    def _relation_is_sane(self) -> Self:
        if self.parent_concept_id == self.child_concept_id:
            raise ValueError("prohibited relations cannot be self-referential")
        return self


class SplitMergeOperation(str, Enum):
    """Direction of an allowed structural equivalence."""

    SPLIT = "split"
    MERGE = "merge"


class AllowedSplitMerge(V2SchemaModel):
    """An explicit one-to-many or many-to-one acceptable representation."""

    rule_id: NonEmptyStr
    operation: SplitMergeOperation
    source_concept_ids: list[NonEmptyStr] = Field(..., min_length=1)
    target_concept_ids: list[NonEmptyStr] = Field(..., min_length=1)
    evidence_ids: list[NonEmptyStr] = Field(..., min_length=1)
    rationale: NonEmptyStr

    @field_validator("source_concept_ids", "target_concept_ids", "evidence_ids")
    @classmethod
    def _unique_lists(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _cardinality_matches_operation(self) -> Self:
        overlap = set(self.source_concept_ids) & set(self.target_concept_ids)
        if overlap:
            raise ValueError(f"split/merge source and target concepts overlap: {sorted(overlap)}")
        if self.operation == SplitMergeOperation.SPLIT:
            if len(self.source_concept_ids) != 1 or len(self.target_concept_ids) < 2:
                raise ValueError("split requires exactly one source and at least two targets")
        elif len(self.source_concept_ids) < 2 or len(self.target_concept_ids) != 1:
            raise ValueError("merge requires at least two sources and exactly one target")
        return self


class AllowedStructure(V2SchemaModel):
    """One complete acceptable structural variant for a Gold concept graph."""

    structure_id: NonEmptyStr
    description: NonEmptyStr
    relations: list[ConceptRelation] = Field(..., min_length=1)
    equivalent_concept_groups: list[list[NonEmptyStr]] = Field(default_factory=list)
    split_merge_rules: list[AllowedSplitMerge] = Field(default_factory=list)
    allowed_truncation_concept_ids: list[NonEmptyStr] = Field(default_factory=list)
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator("allowed_truncation_concept_ids", "evidence_ids")
    @classmethod
    def _unique_flat_lists(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _variant_has_no_duplicate_or_cyclic_relations(self) -> Self:
        pairs = [
            (relation.parent_concept_id, relation.child_concept_id)
            for relation in self.relations
        ]
        if len(pairs) != len(set(pairs)):
            raise ValueError("an allowed structure cannot repeat a relation")

        graph: dict[str, set[str]] = {}
        for parent, child in pairs:
            graph.setdefault(parent, set()).add(child)
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node: str) -> None:
            if node in visiting:
                raise ValueError("allowed structure relations must be acyclic")
            if node in visited:
                return
            visiting.add(node)
            for child in graph.get(node, set()):
                visit(child)
            visiting.remove(node)
            visited.add(node)

        for node in graph:
            visit(node)

        equivalent_members: list[str] = []
        for group in self.equivalent_concept_groups:
            if len(group) < 2:
                raise ValueError("equivalent concept groups require at least two concepts")
            validate_unique(group, "equivalent_concept_group")
            equivalent_members.extend(group)
        validate_unique(equivalent_members, "equivalent concept membership")
        validate_unique([item.rule_id for item in self.split_merge_rules], "split/merge rule_id")
        return self


class DecompositionGoldGraph(V2SchemaModel):
    """Hidden acceptable-answer constraint space for decomposition scoring."""

    schema_version: SchemaVersion
    task_type: Literal[TaskType.DECOMPOSITION]
    gold_id: NonEmptyStr
    case_id: NonEmptyStr
    version: NonEmptyStr
    status: V2GoldStatus
    root_concept_id: NonEmptyStr
    concepts: list[ConceptConstraintType] = Field(..., min_length=1)
    allowed_structures: list[AllowedStructure] = Field(..., min_length=1)
    prohibited_concept_names: list[NonEmptyStr] = Field(default_factory=list)
    prohibited_relations: list[ProhibitedRelation] = Field(default_factory=list)
    boundary_exclusions: list[NonEmptyStr] = Field(default_factory=list)
    review: ReviewStamp = Field(default_factory=ReviewStamp)
    sealed_hash: Sha256Digest | None = None

    @model_validator(mode="before")
    @classmethod
    def _migrate_pre_discriminated_concepts(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        migrated: list[Any] = []
        for item in payload.get("concepts", []):
            if isinstance(item, dict):
                concept = dict(item)
                concept.setdefault("presence", ConceptPresence.REQUIRED.value)
                migrated.append(concept)
            else:
                migrated.append(item)
        if "concepts" in payload:
            payload["concepts"] = migrated
        return payload

    @model_validator(mode="after")
    def _references_are_consistent(self) -> Self:
        concept_ids = [concept.concept_id for concept in self.concepts]
        validate_unique(concept_ids, "concept_id")
        concept_id_set = set(concept_ids)
        if self.root_concept_id not in concept_id_set:
            raise ValueError("root_concept_id must reference a declared concept")
        root = next(item for item in self.concepts if item.concept_id == self.root_concept_id)
        if not isinstance(root, RequiredConcept):
            raise ValueError("root concept must be a RequiredConcept")
        if root.criticality != ConceptCriticality.ROOT:
            raise ValueError("root concept must use criticality=root")

        canonical_names = [item.canonical_name.casefold() for item in self.concepts]
        validate_unique(canonical_names, "canonical concept name")
        validate_unique(
            [item.casefold() for item in self.prohibited_concept_names],
            "prohibited_concept_names",
        )
        validate_unique(self.boundary_exclusions, "boundary_exclusions")

        structure_ids = [item.structure_id for item in self.allowed_structures]
        validate_unique(structure_ids, "structure_id")
        for structure in self.allowed_structures:
            references: set[str] = set(structure.allowed_truncation_concept_ids)
            for relation in structure.relations:
                references.add(relation.parent_concept_id)
                references.add(relation.child_concept_id)
            for group in structure.equivalent_concept_groups:
                references.update(group)
            for rule in structure.split_merge_rules:
                references.update(rule.source_concept_ids)
                references.update(rule.target_concept_ids)
            unknown = sorted(references - concept_id_set)
            if unknown:
                raise ValueError(
                    f"allowed structure {structure.structure_id!r} references unknown "
                    f"concepts: {unknown}"
                )
            if self.root_concept_id in structure.allowed_truncation_concept_ids:
                raise ValueError("root concept cannot be an allowed truncation")

        prohibited_relation_keys: list[tuple[str, str, str]] = []
        for relation in self.prohibited_relations:
            references = {relation.parent_concept_id, relation.child_concept_id}
            unknown = sorted(references - concept_id_set)
            if unknown:
                raise ValueError(
                    f"prohibited relation references unknown concepts: {unknown}"
                )
            prohibited_relation_keys.append(
                (relation.parent_concept_id, relation.child_concept_id, relation.relation)
            )
        validate_unique(prohibited_relation_keys, "prohibited relation")
        require_review_for_status(
            self.status,
            self.review,
            sealed_hash=self.sealed_hash,
        )
        return self


__all__ = [
    "AllowedProxy",
    "AllowedSplitMerge",
    "AllowedStructure",
    "ConditionalDisposition",
    "ConceptConstraint",
    "ConceptConstraintType",
    "ConceptCriticality",
    "ConceptKind",
    "ConceptPresence",
    "ConceptRelation",
    "ConditionalConcept",
    "DecompositionCase",
    "DecompositionGoldGraph",
    "OptionalConcept",
    "ProhibitedRelation",
    "RequiredConcept",
    "SplitMergeOperation",
]
