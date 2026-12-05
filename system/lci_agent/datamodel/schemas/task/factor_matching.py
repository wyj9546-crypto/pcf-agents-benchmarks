"""Schemas for independently authored v2 emission-factor matching cases."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Mapping, Self

from pydantic import Field, field_validator, model_validator

from datamodel.schemas.task.common import (
    NonEmptyStr,
    ProxyGrade,
    ReviewStamp,
    SchemaVersion,
    Sha256Digest,
    SystemBoundary,
    TaskType,
    V2GoldStatus,
    V2SchemaModel,
    YearRange,
    reject_non_finite_mapping,
    require_review_for_status,
    validate_unique,
)


class ActivityType(str, Enum):
    """Normalized activity categories accepted by the matching task."""

    MATERIAL = "material"
    MANUFACTURING = "manufacturing"
    ENERGY = "energy"
    TRANSPORT = "transport"
    WASTE = "waste"


class ActivityDataStatus(str, Enum):
    """Origin of the standardized activity data."""

    PRIMARY = "primary"
    SECONDARY = "secondary"
    PROXY = "proxy"


class FactorValueStatus(str, Enum):
    """Whether a factor value can be redistributed in the snapshot."""

    PUBLISHED = "published"
    LICENSED_METADATA_ONLY = "licensed_metadata_only"
    WITHHELD = "withheld"


class FactorVerificationStatus(str, Enum):
    """Source verification state of a factor registry record."""

    VERIFIED = "verified"
    SOURCE_GROUNDED_DRAFT = "source_grounded_draft"
    UNVERIFIED = "unverified"


class FactorScope(str, Enum):
    """Accounting role of a factor; lifecycle boundaries remain separate."""

    LEGACY_UNSPECIFIED = "legacy_unspecified"
    MATERIAL_PRODUCTION = "material_production"
    MANUFACTURING_PROCESS = "manufacturing_process"
    ENERGY_SUPPLY = "energy_supply"
    TRANSPORT_SERVICE = "transport_service"
    WASTE_TREATMENT = "waste_treatment"
    PRODUCT_PCF = "product_pcf"


class SourceLocatorStatus(str, Enum):
    """Whether the published value can be found at the declared locator."""

    RESOLVABLE = "resolvable"
    UNRESOLVED = "unresolved"


class ProxyReasonCode(str, Enum):
    """Machine-checkable reason for using a non-primary factor."""

    NO_TARGET_GEOGRAPHY_DATA = "no_target_geography_data"
    NO_CURRENT_DATA = "no_current_data"
    TECHNOLOGY_SUBSTITUTION = "technology_substitution"
    GENERIC_DATASET_ONLY = "generic_dataset_only"


class NoVerifiedFactorReasonCode(str, Enum):
    """Machine-checkable reason for an honest matching abstention."""

    NO_HARD_COMPATIBLE_FACTOR = "no_hard_compatible_factor"
    NO_VERIFIABLE_SOURCE = "no_verifiable_source"
    ONLY_UNACCEPTABLE_PROXIES = "only_unacceptable_proxies"


_LEGACY_PROXY_REJECTION_REASON = (
    "compatibility migration: preliminary v2 proxy lacks the required "
    "proxy grade or reason code and is not an acceptable scored answer"
)


def _with_legacy_hard_constraint_defaults(
    value: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a non-mutating, fail-closed preliminary-v2 hard-constraint shape."""

    migrated = dict(value)
    raw_gaps = migrated.get("legacy_missing_constraints", [])
    gaps = list(raw_gaps) if isinstance(raw_gaps, list) else raw_gaps
    if not isinstance(gaps, list):
        return migrated
    rendered_gaps = {
        item.value if isinstance(item, Enum) else str(item)
        for item in gaps
    }
    for field_name, gap_name in (
        ("allowed_factor_scopes", "factor_scope"),
        ("allowed_reference_flows", "reference_flow"),
    ):
        if field_name not in migrated:
            migrated[field_name] = []
            if gap_name not in rendered_gaps:
                gaps.append(gap_name)
                rendered_gaps.add(gap_name)
    if gaps or "legacy_missing_constraints" in migrated:
        migrated["legacy_missing_constraints"] = gaps
    return migrated


def _with_legacy_proxy_policy(value: Mapping[str, Any]) -> dict[str, Any]:
    """Demote ungraded preliminary-v2 proxies without inventing classifications."""

    migrated = dict(value)
    hard = migrated.get("hard_constraints")
    if not isinstance(hard, Mapping):
        return migrated
    raw_gaps = hard.get("legacy_missing_constraints", [])
    legacy_hard_shape = (
        "allowed_factor_scopes" not in hard
        or "allowed_reference_flows" not in hard
        or bool(raw_gaps)
    )
    if not legacy_hard_shape:
        return migrated

    proxies = migrated.get("acceptable_proxy_factor_ids", [])
    grades = migrated.get("proxy_grades", {})
    reason_codes = migrated.get("proxy_reason_codes", {})
    if not isinstance(proxies, list):
        return migrated
    if not isinstance(grades, Mapping) or not isinstance(reason_codes, Mapping):
        return migrated
    incomplete = [
        factor_id
        for factor_id in proxies
        if factor_id not in grades or factor_id not in reason_codes
    ]
    if not incomplete:
        return migrated

    migrated["acceptable_proxy_factor_ids"] = [
        factor_id for factor_id in proxies if factor_id not in incomplete
    ]
    raw_legacy_ids = migrated.get("legacy_incomplete_proxy_factor_ids", [])
    legacy_ids = list(raw_legacy_ids) if isinstance(raw_legacy_ids, list) else raw_legacy_ids
    if not isinstance(legacy_ids, list):
        return migrated
    for factor_id in incomplete:
        if factor_id not in legacy_ids:
            legacy_ids.append(factor_id)
    migrated["legacy_incomplete_proxy_factor_ids"] = legacy_ids

    raw_rejected = migrated.get("rejected_factor_ids", {})
    if not isinstance(raw_rejected, Mapping):
        return migrated
    rejected = dict(raw_rejected)
    for factor_id in incomplete:
        rejected.setdefault(factor_id, _LEGACY_PROXY_REJECTION_REASON)
    migrated["rejected_factor_ids"] = rejected
    return migrated


class StandardizedActivity(V2SchemaModel):
    """Benchmark-authored activity independent of the tested decomposition."""

    activity_id: NonEmptyStr
    name: NonEmptyStr
    activity_type: ActivityType
    normalized_category: NonEmptyStr
    quantity: float = Field(..., gt=0)
    unit: NonEmptyStr
    reference_flow: NonEmptyStr
    geography: NonEmptyStr
    temporal_coverage: YearRange
    technology_route: NonEmptyStr
    system_boundary: SystemBoundary
    boundary_description: str | None = None
    gwp_method: NonEmptyStr
    gwp_method_version: str | None = None
    data_status: ActivityDataStatus
    proxy_reason: str | None = None
    source_lineage_ids: list[NonEmptyStr] = Field(..., min_length=1)
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    attributes: dict[str, str | float | int | bool] = Field(default_factory=dict)

    @field_validator("source_lineage_ids", "evidence_ids")
    @classmethod
    def _unique_ids(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @field_validator("attributes")
    @classmethod
    def _finite_attributes(
        cls,
        value: dict[str, str | float | int | bool],
    ) -> dict[str, str | float | int | bool]:
        return reject_non_finite_mapping(value)  # type: ignore[return-value]

    @model_validator(mode="after")
    def _activity_context_is_complete(self) -> Self:
        if self.data_status == ActivityDataStatus.PROXY and not self.proxy_reason:
            raise ValueError("proxy activities require proxy_reason")
        if self.data_status != ActivityDataStatus.PROXY and self.proxy_reason:
            raise ValueError("proxy_reason is only valid for proxy activities")
        if self.system_boundary == SystemBoundary.CUSTOM and not self.boundary_description:
            raise ValueError("custom system boundary requires boundary_description")
        return self


class FactorRecord(V2SchemaModel):
    """Traceable factor record used by the frozen v2 registry snapshot.

    This model is deliberately separate from :mod:`rag.records`, whose legacy
    dataclass supplies permissive runtime defaults.
    """

    schema_version: SchemaVersion
    factor_id: NonEmptyStr
    registry_snapshot_id: NonEmptyStr
    process_name: NonEmptyStr
    # Preliminary v2 snapshots predate these three fields.  Their conservative
    # defaults make those records readable without inventing favorable evidence:
    # the matching hard gates reject an unspecified scope and unresolved source,
    # while zero is the minimum possible data-quality score.
    factor_scope: FactorScope = FactorScope.LEGACY_UNSPECIFIED
    reference_product: NonEmptyStr
    factor_value: float | None = None
    factor_unit: str | None = None
    value_status: FactorValueStatus
    reference_quantity: float = Field(..., gt=0)
    reference_unit: NonEmptyStr
    geography: NonEmptyStr
    temporal_coverage: YearRange
    technology_route: NonEmptyStr
    system_boundary: SystemBoundary
    boundary_description: str | None = None
    gwp_method: NonEmptyStr
    gwp_method_version: str | None = None
    database_name: NonEmptyStr
    database_version: NonEmptyStr
    dataset_id: NonEmptyStr
    source_id: NonEmptyStr
    source_locator: NonEmptyStr
    source_locator_status: SourceLocatorStatus = SourceLocatorStatus.UNRESOLVED
    source_hash: Sha256Digest
    license: NonEmptyStr
    verification_status: FactorVerificationStatus
    data_quality_score: float = Field(default=0.0, ge=0, le=1)
    process_tags: list[NonEmptyStr] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("process_tags")
    @classmethod
    def _unique_tags(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "process_tags")

    @field_validator("metadata")
    @classmethod
    def _finite_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return reject_non_finite_mapping(value)

    @model_validator(mode="after")
    def _value_and_boundary_are_explicit(self) -> Self:
        if self.value_status == FactorValueStatus.PUBLISHED:
            if self.factor_value is None or not self.factor_unit:
                raise ValueError("published factors require factor_value and factor_unit")
        elif self.factor_value is not None or self.factor_unit is not None:
            raise ValueError(
                "metadata-only or withheld factors must omit factor_value and factor_unit"
            )
        if self.system_boundary == SystemBoundary.CUSTOM and not self.boundary_description:
            raise ValueError("custom system boundary requires boundary_description")
        return self


class FactorRegistrySnapshot(V2SchemaModel):
    """Frozen structured candidate set visible to the matching task."""

    schema_version: SchemaVersion
    snapshot_id: NonEmptyStr
    snapshot_version: NonEmptyStr
    snapshot_hash: Sha256Digest
    factors: list[FactorRecord] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _records_belong_to_snapshot(self) -> Self:
        factor_ids = [factor.factor_id for factor in self.factors]
        validate_unique(factor_ids, "factor_id")
        wrong_snapshot = [
            factor.factor_id
            for factor in self.factors
            if factor.registry_snapshot_id != self.snapshot_id
        ]
        if wrong_snapshot:
            raise ValueError(f"factor records reference another snapshot: {wrong_snapshot}")
        return self


class FactorMatchingCase(V2SchemaModel):
    """Agent-visible matching input that cannot contain a decomposition result."""

    schema_version: SchemaVersion
    task_type: Literal[TaskType.FACTOR_MATCHING]
    case_id: NonEmptyStr
    task_id: NonEmptyStr
    source_lineage_id: NonEmptyStr
    evidence_manifest_id: NonEmptyStr
    factor_registry_snapshot_id: NonEmptyStr
    factor_registry_snapshot_hash: Sha256Digest
    independent_from_decomposition: Literal[True]
    activity_authoring_note: NonEmptyStr
    activities: list[StandardizedActivity] = Field(..., min_length=1)
    candidate_factor_ids: list[NonEmptyStr] = Field(..., min_length=1)
    task_prompt: NonEmptyStr
    allow_abstention: bool = True
    allow_proxy: bool = False
    allowed_proxy_geographies: list[NonEmptyStr] = Field(default_factory=list)
    maximum_proxy_year_distance: int | None = Field(default=None, ge=0)
    output_contract_version: NonEmptyStr = "factor-matching-result/2.0"

    @field_validator("candidate_factor_ids", "allowed_proxy_geographies")
    @classmethod
    def _unique_case_lists(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _activity_ids_are_unique(self) -> Self:
        validate_unique([item.activity_id for item in self.activities], "activity_id")
        if self.allow_proxy and not self.allowed_proxy_geographies:
            raise ValueError(
                "proxy-enabled cases require explicit allowed_proxy_geographies"
            )
        if not self.allow_proxy and (
            self.allowed_proxy_geographies
            or self.maximum_proxy_year_distance is not None
        ):
            raise ValueError(
                "proxy geography/year policy is only valid when allow_proxy=true"
            )
        return self


class HardFactorConstraints(V2SchemaModel):
    """Non-negotiable compatibility conditions for one activity."""

    allowed_process_terms: list[NonEmptyStr] = Field(..., min_length=1)
    allowed_factor_scopes: list[FactorScope] = Field(default_factory=list)
    allowed_reference_flows: list[NonEmptyStr] = Field(default_factory=list)
    allowed_reference_units: list[NonEmptyStr] = Field(..., min_length=1)
    allowed_system_boundaries: list[SystemBoundary] = Field(..., min_length=1)
    allowed_technology_routes: list[NonEmptyStr] = Field(..., min_length=1)
    allowed_gwp_methods: list[NonEmptyStr] = Field(..., min_length=1)
    allowed_gwp_method_versions: list[NonEmptyStr] = Field(default_factory=list)
    allowed_verification_statuses: list[FactorVerificationStatus] = Field(
        default_factory=lambda: [
            FactorVerificationStatus.VERIFIED,
            FactorVerificationStatus.SOURCE_GROUNDED_DRAFT,
        ]
    )
    require_resolvable_source: bool = True
    excluded_process_terms: list[NonEmptyStr] = Field(default_factory=list)
    unit_conversion_allowed: bool = False
    legacy_missing_constraints: list[
        Literal["factor_scope", "reference_flow"]
    ] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _load_preliminary_v2_constraints(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        return _with_legacy_hard_constraint_defaults(value)

    @field_validator(
        "allowed_process_terms",
        "allowed_factor_scopes",
        "allowed_reference_flows",
        "allowed_reference_units",
        "allowed_system_boundaries",
        "allowed_technology_routes",
        "allowed_gwp_methods",
        "allowed_gwp_method_versions",
        "allowed_verification_statuses",
        "excluded_process_terms",
        "legacy_missing_constraints",
    )
    @classmethod
    def _unique_constraints(cls, value: list[Any], info) -> list[Any]:
        rendered = [str(item.value if isinstance(item, Enum) else item) for item in value]
        validate_unique(rendered, info.field_name)
        return value

    @model_validator(mode="after")
    def _legacy_gaps_cannot_become_evidence(self) -> Self:
        gaps = set(self.legacy_missing_constraints)
        for gap, values in (
            ("factor_scope", self.allowed_factor_scopes),
            ("reference_flow", self.allowed_reference_flows),
        ):
            if gap in gaps and values:
                raise ValueError(
                    f"legacy gap {gap!r} must retain an empty fail-closed constraint"
                )
            if gap not in gaps and not values:
                raise ValueError(
                    f"empty {gap} constraint requires an explicit legacy gap marker"
                )
        return self


class SoftFactorPreferences(V2SchemaModel):
    """Representativeness preferences used only after hard constraints pass."""

    preferred_geographies: list[NonEmptyStr] = Field(default_factory=list)
    acceptable_geographies: list[NonEmptyStr] = Field(default_factory=list)
    preferred_temporal_coverage: YearRange | None = None
    preferred_technology_routes: list[NonEmptyStr] = Field(default_factory=list)
    maximum_year_distance: int | None = Field(None, ge=0)
    preferred_data_quality_score: float | None = Field(None, ge=0, le=1)
    minimum_data_quality_score: float | None = Field(None, ge=0, le=1)

    @field_validator(
        "preferred_geographies",
        "acceptable_geographies",
        "preferred_technology_routes",
    )
    @classmethod
    def _unique_preferences(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _quality_thresholds_are_ordered(self) -> Self:
        if (
            self.preferred_data_quality_score is not None
            and self.minimum_data_quality_score is not None
            and self.minimum_data_quality_score > self.preferred_data_quality_score
        ):
            raise ValueError(
                "minimum_data_quality_score must be <= preferred_data_quality_score"
            )
        return self


class ActivityAcceptanceRule(V2SchemaModel):
    """Acceptable factor set and abstention/proxy rules for one activity."""

    rule_id: NonEmptyStr
    activity_id: NonEmptyStr
    hard_constraints: HardFactorConstraints
    soft_preferences: SoftFactorPreferences = Field(default_factory=SoftFactorPreferences)
    acceptable_factor_ids: list[NonEmptyStr] = Field(default_factory=list)
    acceptable_proxy_factor_ids: list[NonEmptyStr] = Field(default_factory=list)
    proxy_rationales: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    proxy_grades: dict[NonEmptyStr, ProxyGrade] = Field(default_factory=dict)
    proxy_reason_codes: dict[NonEmptyStr, ProxyReasonCode] = Field(default_factory=dict)
    legacy_incomplete_proxy_factor_ids: list[NonEmptyStr] = Field(default_factory=list)
    rejected_factor_ids: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    allow_no_verified_factor_found: bool = False
    no_verified_factor_reason: str | None = None
    no_verified_factor_reason_code: NoVerifiedFactorReasonCode | None = None
    proxy_requires_disclosure: bool = True
    evidence_ids: list[NonEmptyStr] = Field(..., min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _load_preliminary_v2_proxy_policy(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        return _with_legacy_proxy_policy(value)

    @field_validator(
        "acceptable_factor_ids",
        "acceptable_proxy_factor_ids",
        "legacy_incomplete_proxy_factor_ids",
        "evidence_ids",
    )
    @classmethod
    def _unique_ids(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _answer_spaces_are_disjoint_and_explained(self) -> Self:
        accepted = set(self.acceptable_factor_ids)
        proxies = set(self.acceptable_proxy_factor_ids)
        legacy_proxies = set(self.legacy_incomplete_proxy_factor_ids)
        rejected = set(self.rejected_factor_ids)
        overlap = (accepted & proxies) | (accepted & rejected) | (proxies & rejected)
        if overlap:
            raise ValueError(f"accepted, proxy, and rejected factor IDs overlap: {sorted(overlap)}")
        active_legacy_overlap = legacy_proxies & (accepted | proxies)
        if active_legacy_overlap:
            raise ValueError(
                "legacy incomplete proxies cannot remain acceptable: "
                f"{sorted(active_legacy_overlap)}"
            )
        unrejected_legacy = legacy_proxies - rejected
        if unrejected_legacy:
            raise ValueError(
                "legacy incomplete proxies must be explicitly rejected: "
                f"{sorted(unrejected_legacy)}"
            )
        if proxies:
            if not self.proxy_requires_disclosure:
                raise ValueError("accepted proxies must require disclosure")
            missing_rationales = sorted(proxies - set(self.proxy_rationales))
            if missing_rationales:
                raise ValueError(f"accepted proxies lack rationales: {missing_rationales}")
            missing_grades = sorted(proxies - set(self.proxy_grades))
            if missing_grades:
                raise ValueError(f"accepted proxies lack grades: {missing_grades}")
            missing_reason_codes = sorted(proxies - set(self.proxy_reason_codes))
            if missing_reason_codes:
                raise ValueError(
                    f"accepted proxies lack reason codes: {missing_reason_codes}"
                )
        proxy_metadata_ids = proxies | legacy_proxies
        unknown_rationales = sorted(set(self.proxy_rationales) - proxy_metadata_ids)
        if unknown_rationales:
            raise ValueError(f"proxy rationales reference non-proxy IDs: {unknown_rationales}")
        unknown_grades = sorted(set(self.proxy_grades) - proxy_metadata_ids)
        if unknown_grades:
            raise ValueError(f"proxy grades reference non-proxy IDs: {unknown_grades}")
        unknown_reason_codes = sorted(set(self.proxy_reason_codes) - proxy_metadata_ids)
        if unknown_reason_codes:
            raise ValueError(
                f"proxy reason codes reference non-proxy IDs: {unknown_reason_codes}"
            )
        if not accepted and not proxies:
            if legacy_proxies:
                if (
                    self.allow_no_verified_factor_found
                    or self.no_verified_factor_reason
                    or self.no_verified_factor_reason_code is not None
                ):
                    raise ValueError(
                        "legacy incomplete proxies cannot authorize a scored abstention"
                    )
            elif (
                not self.allow_no_verified_factor_found
                or not self.no_verified_factor_reason
                or self.no_verified_factor_reason_code is None
            ):
                raise ValueError(
                    "empty acceptable set requires allow_no_verified_factor_found, "
                    "a reason, and a reason code"
                )
        elif self.no_verified_factor_reason or self.no_verified_factor_reason_code is not None:
            raise ValueError(
                "no_verified_factor_reason and reason code require an empty acceptable set"
            )
        return self


class FactorAcceptanceConstraints(V2SchemaModel):
    """Hidden acceptable-answer space for every activity in one case."""

    schema_version: SchemaVersion
    task_type: Literal[TaskType.FACTOR_MATCHING]
    constraints_id: NonEmptyStr
    case_id: NonEmptyStr
    version: NonEmptyStr
    status: V2GoldStatus
    factor_registry_snapshot_id: NonEmptyStr
    factor_registry_snapshot_hash: Sha256Digest
    rules: list[ActivityAcceptanceRule] = Field(..., min_length=1)
    review: ReviewStamp = Field(default_factory=ReviewStamp)
    sealed_hash: Sha256Digest | None = None

    @model_validator(mode="after")
    def _rules_are_unique_and_reviewed(self) -> Self:
        validate_unique([rule.rule_id for rule in self.rules], "rule_id")
        validate_unique([rule.activity_id for rule in self.rules], "activity_id")
        require_review_for_status(
            self.status,
            self.review,
            sealed_hash=self.sealed_hash,
        )
        return self


__all__ = [
    "ActivityAcceptanceRule",
    "ActivityDataStatus",
    "ActivityType",
    "FactorAcceptanceConstraints",
    "FactorMatchingCase",
    "FactorRecord",
    "FactorRegistrySnapshot",
    "FactorScope",
    "FactorValueStatus",
    "FactorVerificationStatus",
    "HardFactorConstraints",
    "NoVerifiedFactorReasonCode",
    "ProxyReasonCode",
    "SourceLocatorStatus",
    "SoftFactorPreferences",
    "StandardizedActivity",
]
