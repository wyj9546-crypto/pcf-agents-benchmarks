"""Explicit loading and compatibility helpers for benchmark v2 contracts.

Legacy JSON remains owned by its existing Pydantic model. This module only
dispatches v2 documents and offers an opt-in legacy adapter; it never infers or
promotes legacy Gold into the v2 acceptable-answer constraint space.
"""

from __future__ import annotations

import json
from copy import deepcopy
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, TypeVar

from pydantic import BaseModel

from datamodel.schemas.task.common import SCHEMA_VERSION, V2SchemaModel
from datamodel.schemas.task.decomposition import DecompositionCase, DecompositionGoldGraph
from datamodel.schemas.task.decomposition_output import DecompositionResult
from datamodel.schemas.task.evidence import CaseLineage, VisibleEvidenceManifest
from datamodel.schemas.task.factor_matching import (
    FactorAcceptanceConstraints,
    FactorMatchingCase,
    FactorRegistrySnapshot,
    FactorScope,
    SourceLocatorStatus,
    _with_legacy_hard_constraint_defaults,
    _with_legacy_proxy_policy,
)
from datamodel.schemas.task.factor_matching_output import FactorMatchingResult
from datamodel.schemas.task.manifests import EvaluationPolicy, RunManifest


class V2ContractKind(str, Enum):
    """Persisted document kinds supported by the v2 compatibility loader."""

    VISIBLE_EVIDENCE_MANIFEST = "visible_evidence_manifest"
    CASE_LINEAGE = "case_lineage"
    DECOMPOSITION_CASE = "decomposition_case"
    DECOMPOSITION_GOLD_GRAPH = "decomposition_gold_graph"
    DECOMPOSITION_RESULT = "decomposition_result"
    FACTOR_REGISTRY_SNAPSHOT = "factor_registry_snapshot"
    FACTOR_MATCHING_CASE = "factor_matching_case"
    FACTOR_MATCHING_RESULT = "factor_matching_result"
    FACTOR_ACCEPTANCE_CONSTRAINTS = "factor_acceptance_constraints"
    EVALUATION_POLICY = "evaluation_policy"
    RUN_MANIFEST = "run_manifest"


V2Contract = (
    VisibleEvidenceManifest
    | CaseLineage
    | DecompositionCase
    | DecompositionGoldGraph
    | DecompositionResult
    | FactorRegistrySnapshot
    | FactorMatchingCase
    | FactorMatchingResult
    | FactorAcceptanceConstraints
    | EvaluationPolicy
    | RunManifest
)

_V2_MODELS: dict[V2ContractKind, type[V2SchemaModel]] = {
    V2ContractKind.VISIBLE_EVIDENCE_MANIFEST: VisibleEvidenceManifest,
    V2ContractKind.CASE_LINEAGE: CaseLineage,
    V2ContractKind.DECOMPOSITION_CASE: DecompositionCase,
    V2ContractKind.DECOMPOSITION_GOLD_GRAPH: DecompositionGoldGraph,
    V2ContractKind.DECOMPOSITION_RESULT: DecompositionResult,
    V2ContractKind.FACTOR_REGISTRY_SNAPSHOT: FactorRegistrySnapshot,
    V2ContractKind.FACTOR_MATCHING_CASE: FactorMatchingCase,
    V2ContractKind.FACTOR_MATCHING_RESULT: FactorMatchingResult,
    V2ContractKind.FACTOR_ACCEPTANCE_CONSTRAINTS: FactorAcceptanceConstraints,
    V2ContractKind.EVALUATION_POLICY: EvaluationPolicy,
    V2ContractKind.RUN_MANIFEST: RunManifest,
}

LegacyModelT = TypeVar("LegacyModelT", bound=BaseModel)


def infer_v2_contract_kind(payload: Mapping[str, Any]) -> V2ContractKind:
    """Infer a v2 document kind from its identifying fields."""

    if "manifest_id" in payload and "artifacts" in payload:
        return V2ContractKind.VISIBLE_EVIDENCE_MANIFEST
    if "family_id" in payload and "source_lineage_id" in payload:
        return V2ContractKind.CASE_LINEAGE
    if "gold_id" in payload and payload.get("task_type") == "decomposition":
        return V2ContractKind.DECOMPOSITION_GOLD_GRAPH
    if "constraints_id" in payload and payload.get("task_type") == "factor_matching":
        return V2ContractKind.FACTOR_ACCEPTANCE_CONSTRAINTS
    if "snapshot_id" in payload and "factors" in payload:
        return V2ContractKind.FACTOR_REGISTRY_SNAPSHOT
    if "policy_id" in payload and "policy_version" in payload:
        return V2ContractKind.EVALUATION_POLICY
    if "run_id" in payload and "evaluation_policy_id" in payload:
        return V2ContractKind.RUN_MANIFEST
    if "answer_id" in payload and payload.get("task_type") == "decomposition":
        return V2ContractKind.DECOMPOSITION_RESULT
    if "answer_id" in payload and payload.get("task_type") == "factor_matching":
        return V2ContractKind.FACTOR_MATCHING_RESULT
    if "task_id" in payload and payload.get("task_type") == "decomposition":
        return V2ContractKind.DECOMPOSITION_CASE
    if "task_id" in payload and payload.get("task_type") == "factor_matching":
        return V2ContractKind.FACTOR_MATCHING_CASE
    raise ValueError("cannot infer a supported v2 contract kind from payload fields")


def migrate_v2_payload(
    payload: Mapping[str, Any],
    kind: V2ContractKind | str,
) -> dict[str, Any]:
    """Apply lossless migrations between preliminary and current v2 shapes.

    Preliminary decomposition concepts gain the explicit presence=required
    discriminator. Preliminary factor records gain only conservative compatibility
    values for fields that did not yet exist: an unspecified scope, an unresolved
    locator, and the minimum data-quality score. These values keep strict matching
    fail-closed; they never promote a legacy record into a compatible candidate.
    Preliminary factor-acceptance rules record missing scope/reference-flow gates
    as empty legacy gaps. Ungraded proxies are retained in an explicit legacy list
    and rejected for scoring rather than assigned invented grades or reason codes.

    Existing values are preserved verbatim and the caller's mapping is not mutated.
    The migration does not invent evidence, proxy grades, alternative structures,
    or expert review.
    """

    selected_kind = V2ContractKind(kind)
    migrated = deepcopy(dict(payload))
    if migrated.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"v2 loader requires schema_version={SCHEMA_VERSION!r}; "
            f"got {migrated.get('schema_version')!r}"
        )
    if selected_kind == V2ContractKind.DECOMPOSITION_GOLD_GRAPH:
        concepts = migrated.get("concepts")
        if isinstance(concepts, list):
            for concept in concepts:
                if isinstance(concept, dict):
                    concept.setdefault("presence", "required")
    elif selected_kind == V2ContractKind.FACTOR_REGISTRY_SNAPSHOT:
        factors = migrated.get("factors")
        if isinstance(factors, list):
            for factor in factors:
                if isinstance(factor, dict):
                    factor.setdefault(
                        "factor_scope",
                        FactorScope.LEGACY_UNSPECIFIED.value,
                    )
                    factor.setdefault(
                        "source_locator_status",
                        SourceLocatorStatus.UNRESOLVED.value,
                    )
                    factor.setdefault("data_quality_score", 0.0)
    elif selected_kind == V2ContractKind.FACTOR_ACCEPTANCE_CONSTRAINTS:
        rules = migrated.get("rules")
        if isinstance(rules, list):
            for index, rule in enumerate(rules):
                if not isinstance(rule, dict):
                    continue
                hard = rule.get("hard_constraints")
                if isinstance(hard, Mapping):
                    rule["hard_constraints"] = _with_legacy_hard_constraint_defaults(
                        hard
                    )
                rules[index] = _with_legacy_proxy_policy(rule)
    return migrated


def load_v2_contract(
    payload: Mapping[str, Any],
    kind: V2ContractKind | str | None = None,
) -> V2Contract:
    """Validate one mapping as its explicit or inferred v2 contract type."""

    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("payload is not a benchmark v2 document")
    selected_kind = V2ContractKind(kind) if kind is not None else infer_v2_contract_kind(payload)
    model = _V2_MODELS[selected_kind]
    migrated = migrate_v2_payload(payload, selected_kind)
    return model.model_validate(migrated)  # type: ignore[return-value]


def load_v2_contract_json(
    json_text: str | bytes | bytearray,
    kind: V2ContractKind | str | None = None,
) -> V2Contract:
    """Decode and validate one v2 JSON document."""

    payload = json.loads(json_text)
    if not isinstance(payload, dict):
        raise ValueError("benchmark contract JSON must contain an object")
    return load_v2_contract(payload, kind)


def load_v2_contract_file(
    path: str | Path,
    kind: V2ContractKind | str | None = None,
) -> V2Contract:
    """Read a UTF-8 v2 JSON file and dispatch it to the correct model."""

    return load_v2_contract_json(Path(path).read_text(encoding="utf-8"), kind)


def load_compatible_json(
    json_text: str | bytes | bytearray,
    *,
    legacy_model: type[LegacyModelT] | None = None,
    v2_kind: V2ContractKind | str | None = None,
) -> V2Contract | LegacyModelT:
    """Load v2 JSON or delegate old JSON to an explicitly supplied model.

    Requiring legacy_model avoids guessing among the existing capability,
    product-meta, and six-stage product document shapes.
    """

    payload = json.loads(json_text)
    if not isinstance(payload, dict):
        raise ValueError("benchmark contract JSON must contain an object")
    if payload.get("schema_version") == SCHEMA_VERSION:
        return load_v2_contract(payload, v2_kind)
    if legacy_model is None:
        raise ValueError("legacy JSON requires an explicit legacy_model")
    return legacy_model.model_validate(payload)


def load_compatible_file(
    path: str | Path,
    *,
    legacy_model: type[LegacyModelT] | None = None,
    v2_kind: V2ContractKind | str | None = None,
) -> V2Contract | LegacyModelT:
    """Read a UTF-8 JSON file through load_compatible_json."""

    return load_compatible_json(
        Path(path).read_text(encoding="utf-8"),
        legacy_model=legacy_model,
        v2_kind=v2_kind,
    )


__all__ = [
    "V2Contract",
    "V2ContractKind",
    "infer_v2_contract_kind",
    "load_compatible_file",
    "load_compatible_json",
    "load_v2_contract",
    "load_v2_contract_file",
    "load_v2_contract_json",
    "migrate_v2_payload",
]
