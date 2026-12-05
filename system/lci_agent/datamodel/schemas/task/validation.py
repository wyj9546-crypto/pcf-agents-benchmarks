"""Cross-document validation for complete benchmark v2 data packages."""

from __future__ import annotations

from collections.abc import Iterable

from datamodel.schemas.task.decomposition import DecompositionCase, DecompositionGoldGraph
from datamodel.schemas.task.evidence import CaseLineage, VisibleEvidenceManifest
from datamodel.schemas.task.factor_matching import (
    FactorAcceptanceConstraints,
    FactorMatchingCase,
    FactorRegistrySnapshot,
)


class V2PackageValidationError(ValueError):
    """One or more v2 documents disagree at their package boundary."""


def _require_equal(errors: list[str], label: str, *values: str) -> None:
    if len(set(values)) != 1:
        errors.append(f"{label} mismatch: {values!r}")


def _require_subset(
    errors: list[str],
    label: str,
    values: Iterable[str],
    allowed: set[str],
) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        errors.append(f"{label} references unavailable IDs: {unknown}")


def _raise_package_errors(errors: list[str]) -> None:
    if errors:
        details = "\n- ".join(errors)
        raise V2PackageValidationError(f"v2 package validation failed:\n- {details}")


def validate_decomposition_package(
    case: DecompositionCase,
    evidence: VisibleEvidenceManifest,
    lineage: CaseLineage,
    gold: DecompositionGoldGraph,
) -> None:
    """Validate IDs and evidence references across a decomposition package."""

    errors: list[str] = []
    _require_equal(errors, "case_id", case.case_id, evidence.case_id, lineage.case_id, gold.case_id)
    _require_equal(
        errors,
        "source_lineage_id",
        case.source_lineage_id,
        lineage.source_lineage_id,
    )
    _require_equal(
        errors,
        "evidence_manifest_id",
        case.evidence_manifest_id,
        evidence.manifest_id,
    )

    visible_ids = {artifact.evidence_id for artifact in evidence.artifacts}
    _require_subset(errors, "decomposition case evidence", case.evidence_ids, visible_ids)

    gold_evidence_ids: list[str] = []
    for concept in gold.concepts:
        gold_evidence_ids.extend(concept.evidence_ids)
        for proxy in concept.allowed_proxies:
            gold_evidence_ids.extend(proxy.evidence_ids)
    for structure in gold.allowed_structures:
        gold_evidence_ids.extend(structure.evidence_ids)
        for relation in structure.relations:
            gold_evidence_ids.extend(relation.evidence_ids)
        for rule in structure.split_merge_rules:
            gold_evidence_ids.extend(rule.evidence_ids)
    for relation in gold.prohibited_relations:
        gold_evidence_ids.extend(relation.evidence_ids)
    _require_subset(errors, "decomposition Gold evidence", gold_evidence_ids, visible_ids)

    lineage_source_ids = set(lineage.source_ids)
    if lineage_source_ids:
        _require_subset(
            errors,
            "visible artifact source",
            (artifact.source_id for artifact in evidence.artifacts),
            lineage_source_ids,
        )
    _raise_package_errors(errors)


def validate_factor_matching_package(
    case: FactorMatchingCase,
    evidence: VisibleEvidenceManifest,
    lineage: CaseLineage,
    snapshot: FactorRegistrySnapshot,
    constraints: FactorAcceptanceConstraints,
) -> None:
    """Validate independence, registry, rule, and evidence package boundaries."""

    errors: list[str] = []
    _require_equal(
        errors,
        "case_id",
        case.case_id,
        evidence.case_id,
        lineage.case_id,
        constraints.case_id,
    )
    _require_equal(
        errors,
        "source_lineage_id",
        case.source_lineage_id,
        lineage.source_lineage_id,
    )
    _require_equal(
        errors,
        "evidence_manifest_id",
        case.evidence_manifest_id,
        evidence.manifest_id,
    )
    _require_equal(
        errors,
        "factor_registry_snapshot_id",
        case.factor_registry_snapshot_id,
        snapshot.snapshot_id,
        constraints.factor_registry_snapshot_id,
    )
    _require_equal(
        errors,
        "factor_registry_snapshot_hash",
        case.factor_registry_snapshot_hash,
        snapshot.snapshot_hash,
        constraints.factor_registry_snapshot_hash,
    )

    snapshot_factor_ids = {factor.factor_id for factor in snapshot.factors}
    candidate_ids = set(case.candidate_factor_ids)
    _require_subset(errors, "candidate factor", candidate_ids, snapshot_factor_ids)

    activity_ids = {activity.activity_id for activity in case.activities}
    rule_activity_ids = {rule.activity_id for rule in constraints.rules}
    if activity_ids != rule_activity_ids:
        missing = sorted(activity_ids - rule_activity_ids)
        extra = sorted(rule_activity_ids - activity_ids)
        errors.append(
            "acceptance rules do not cover activities exactly: "
            f"missing={missing}, extra={extra}"
        )

    visible_ids = {artifact.evidence_id for artifact in evidence.artifacts}
    for activity in case.activities:
        _require_subset(
            errors,
            f"activity {activity.activity_id!r} evidence",
            activity.evidence_ids,
            visible_ids,
        )
    for rule in constraints.rules:
        _require_subset(
            errors,
            f"rule {rule.rule_id!r} evidence",
            rule.evidence_ids,
            visible_ids,
        )
        referenced_factors = (
            set(rule.acceptable_factor_ids)
            | set(rule.acceptable_proxy_factor_ids)
            | set(rule.rejected_factor_ids)
        )
        _require_subset(
            errors,
            f"rule {rule.rule_id!r} factor",
            referenced_factors,
            candidate_ids,
        )
        if rule.allow_no_verified_factor_found and not case.allow_abstention:
            errors.append(
                f"rule {rule.rule_id!r} permits no_verified_factor_found "
                "but the matching case forbids abstention"
            )
    _raise_package_errors(errors)


__all__ = [
    "V2PackageValidationError",
    "validate_decomposition_package",
    "validate_factor_matching_package",
]
