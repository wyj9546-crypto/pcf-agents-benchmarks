"""Non-overwriting v3 LCI case packaging and trust-boundary loaders."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping

from pydantic import Field, field_validator, model_validator

from datamodel.schemas.inventory.common import (
    BenchmarkSplit,
    EvaluationUse,
    FunctionalUnit,
    LCISchemaModel,
    MappingInterfaceMode,
    NonEmptyStr,
    SCHEMA_VERSION,
    SchemaVersion,
    Sha256Digest,
    StableId,
    TimeRange,
    validate_relative_posix_path,
    validate_unique,
)
from datamodel.schemas.inventory.gold import GoldStatus, LCIGoldConstraintSpace
from datamodel.schemas.inventory.scope import (
    contains_database_mapping_target,
    contains_forbidden_phase2_reference,
    contains_mapping_request,
)


class PackageAccessError(ValueError):
    """Raised when a role requests data outside its trust boundary."""


class InvalidLCICasePackageError(ValueError):
    """Raised when execution is requested for an invalid package."""


class StopRule(LCISchemaModel):
    scope: Literal["product_structure", "process_chain"]
    allowed_reasons: list[Literal[
        "target_granularity_reached",
        "mapping_ready_background_activity",
        "evidence_endpoint",
        "boundary_excluded",
    ]] = Field(..., min_length=1)
    rule_text: NonEmptyStr

    @field_validator("allowed_reasons")
    @classmethod
    def _unique_reasons(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "allowed_reasons")

    @model_validator(mode="after")
    def _scope_reasons_are_coherent(self) -> Self:
        if (
            self.scope == "product_structure"
            and "mapping_ready_background_activity" in self.allowed_reasons
        ):
            raise ValueError(
                "mapping_ready_background_activity is only a process-chain stop"
            )
        return self


class ForegroundLCITask(LCISchemaModel):
    schema_version: SchemaVersion = SCHEMA_VERSION
    contract_type: Literal["foreground_lci_task"] = "foreground_lci_task"
    case_id: StableId
    task_id: StableId
    product_name: NonEmptyStr
    product_model: str | None = None
    reference_system: NonEmptyStr
    functional_unit: FunctionalUnit
    system_boundary: NonEmptyStr
    boundary_description: NonEmptyStr
    included_lifecycle_stages: list[NonEmptyStr] = Field(
        default_factory=list, max_length=256
    )
    excluded_lifecycle_stages: list[NonEmptyStr] = Field(
        default_factory=list, max_length=256
    )
    geography: NonEmptyStr
    temporal_coverage: TimeRange
    evidence_manifest_id: StableId
    frozen_static_evidence: Literal[True] = True
    target_product_structure_granularity: NonEmptyStr
    target_process_granularity: NonEmptyStr
    allowed_assumptions: list[NonEmptyStr] = Field(default_factory=list)
    prohibited_assumptions: list[NonEmptyStr] = Field(default_factory=list)
    stop_rules: list[StopRule] = Field(..., min_length=2)
    task_prompt: NonEmptyStr
    mapping_interface: Literal[MappingInterfaceMode.FUTURE_INTERFACE] = (
        MappingInterfaceMode.FUTURE_INTERFACE
    )

    @field_validator(
        "allowed_assumptions",
        "prohibited_assumptions",
        "included_lifecycle_stages",
        "excluded_lifecycle_stages",
    )
    @classmethod
    def _unique_assumptions(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _both_stop_scopes_exist(self) -> Self:
        scopes = [rule.scope for rule in self.stop_rules]
        validate_unique(scopes, "stop rule scopes")
        if set(scopes) != {"product_structure", "process_chain"}:
            raise ValueError("task requires one product_structure and one process_chain stop rule")
        overlap = set(self.allowed_assumptions) & set(self.prohibited_assumptions)
        if overlap:
            raise ValueError(
                f"assumptions cannot be both allowed and prohibited: {sorted(overlap)}"
            )
        stage_overlap = set(self.included_lifecycle_stages) & set(
            self.excluded_lifecycle_stages
        )
        if stage_overlap:
            raise ValueError(
                "lifecycle stages cannot be both included and excluded: "
                f"{sorted(stage_overlap)}"
            )
        return self


class VisibleEvidenceArtifact(LCISchemaModel):
    evidence_id: StableId
    source_id: StableId
    title: NonEmptyStr
    relative_path: NonEmptyStr
    media_type: NonEmptyStr
    content_hash: Sha256Digest
    source_url: str | None = None
    locator: str | None = None

    @field_validator("relative_path")
    @classmethod
    def _safe_visible_path(cls, value: str) -> str:
        checked = validate_relative_posix_path(value)
        if not checked.startswith("visible/"):
            raise ValueError("evidence artifacts must be under visible/")
        return checked


class VisibleEvidenceManifest(LCISchemaModel):
    schema_version: SchemaVersion = SCHEMA_VERSION
    contract_type: Literal["visible_evidence_manifest"] = "visible_evidence_manifest"
    manifest_id: StableId
    case_id: StableId
    snapshot_id: StableId
    artifacts: list[VisibleEvidenceArtifact] = Field(..., min_length=1)
    disclosed_conflicts: list[NonEmptyStr] = Field(default_factory=list)
    disclosed_missing_information: list[NonEmptyStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_artifacts(self) -> Self:
        validate_unique([item.evidence_id for item in self.artifacts], "evidence IDs")
        validate_unique([item.relative_path for item in self.artifacts], "evidence paths")
        return self


class LCIPackagePaths(LCISchemaModel):
    visible_manifest: NonEmptyStr = "visible/evidence_manifest.json"
    task_input: NonEmptyStr = "inputs/task.json"
    gold_constraints: NonEmptyStr = "hidden/gold_constraints.json"
    review_packet: NonEmptyStr = "review/review_packet.json"

    @field_validator("*")
    @classmethod
    def _safe_paths(cls, value: str) -> str:
        return validate_relative_posix_path(value)

    @model_validator(mode="after")
    def _scoped_paths(self) -> Self:
        expected = {
            "visible_manifest": "visible/",
            "task_input": "inputs/",
            "gold_constraints": "hidden/",
            "review_packet": "review/",
        }
        for field_name, prefix in expected.items():
            if not getattr(self, field_name).startswith(prefix):
                raise ValueError(f"{field_name} must be under {prefix}")
        return self


class LCICaseManifest(LCISchemaModel):
    schema_version: SchemaVersion = SCHEMA_VERSION
    contract_type: Literal["lci_case_manifest"] = "lci_case_manifest"
    package_version: NonEmptyStr
    case_id: StableId
    split: BenchmarkSplit
    evaluation_use: EvaluationUse
    product_name: NonEmptyStr
    family_id: StableId
    fixture_only: bool = False
    paths: LCIPackagePaths = Field(default_factory=LCIPackagePaths)

    @model_validator(mode="after")
    def _split_rules(self) -> Self:
        expected = {
            BenchmarkSplit.DEV: {EvaluationUse.SCHEMA_SMOKE, EvaluationUse.DEVELOPMENT},
            BenchmarkSplit.PILOT: {EvaluationUse.PILOT},
            BenchmarkSplit.SEALED: {EvaluationUse.SEALED},
        }
        if self.evaluation_use not in expected[self.split]:
            raise ValueError("split and evaluation_use are inconsistent")
        if self.fixture_only and (
            self.split != BenchmarkSplit.DEV
            or self.evaluation_use != EvaluationUse.SCHEMA_SMOKE
        ):
            raise ValueError("fixture-only cases must be dev/schema_smoke")
        return self


class SourceLineageRecord(LCISchemaModel):
    schema_version: SchemaVersion = SCHEMA_VERSION
    case_id: StableId
    source_id: StableId
    lineage_id: StableId
    document_id: StableId
    relation: Literal["primary", "derived", "supporting", "distractor"]
    content_hash: Sha256Digest
    source_url: str | None = None
    parent_source_ids: list[StableId] = Field(default_factory=list)

    @field_validator("parent_source_ids")
    @classmethod
    def _unique_parents(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "parent_source_ids")


class LCIRagPolicy(LCISchemaModel):
    schema_version: SchemaVersion = SCHEMA_VERSION
    contract_type: Literal["lci_rag_policy"] = "lci_rag_policy"
    policy_id: StableId
    case_id: StableId
    allowed_snapshot_ids: list[NonEmptyStr] = Field(default_factory=list)
    allowed_snapshot_hashes: dict[NonEmptyStr, Sha256Digest] = Field(
        default_factory=dict
    )
    denied_source_ids: list[StableId] = Field(default_factory=list)
    allow_exact_product_oracle: Literal[False] = False
    allow_gold_retrieval: Literal[False] = False
    mapping_interface: Literal[MappingInterfaceMode.FUTURE_INTERFACE] = (
        MappingInterfaceMode.FUTURE_INTERFACE
    )

    @field_validator("allowed_snapshot_ids", "denied_source_ids")
    @classmethod
    def _unique_ids(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _snapshot_ids_are_hash_bound(self) -> Self:
        if set(self.allowed_snapshot_ids) != set(self.allowed_snapshot_hashes):
            raise ValueError("every allowed LCI RAG snapshot requires one frozen hash")
        return self


class ValidationFinding(LCISchemaModel):
    code: NonEmptyStr
    severity: Literal["info", "warning", "high", "critical"]
    action: Literal["allow", "warn", "block", "invalidate"]
    target: NonEmptyStr
    message: NonEmptyStr

    @model_validator(mode="after")
    def _high_risk_blocks(self) -> Self:
        if self.severity in {"high", "critical"} and self.action not in {
            "block",
            "invalidate",
        }:
            raise ValueError("high-risk findings must block or invalidate")
        return self


class LCIPackageValidationReport(LCISchemaModel):
    schema_version: SchemaVersion = SCHEMA_VERSION
    contract_type: Literal["lci_package_validation"] = "lci_package_validation"
    case_id: StableId
    status: Literal["valid", "invalid"]
    file_hashes: dict[NonEmptyStr, Sha256Digest] = Field(default_factory=dict)
    findings: list[ValidationFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def _status_matches_findings(self) -> Self:
        blocked = any(item.action in {"block", "invalidate"} for item in self.findings)
        if blocked and self.status != "invalid":
            raise ValueError("blocking findings require status=invalid")
        if not blocked and self.status != "valid":
            raise ValueError("status=invalid requires a blocking finding")
        return self


@dataclass(frozen=True)
class LCICaseView:
    """Immutable bytes view; callers cannot resolve arbitrary package paths."""

    case_id: str
    role: Literal["agent", "external_scorer"]
    files: Mapping[str, bytes]

    def read_bytes(self, relative_path: str) -> bytes:
        try:
            return self.files[relative_path]
        except KeyError as exc:
            raise PackageAccessError(
                f"{self.role} view cannot access {relative_path!r}"
            ) from exc


_REQUIRED_DIRECTORIES = ("visible", "inputs", "hidden", "review")
_REQUIRED_ROOT_FILES = (
    "case.yaml",
    "validation.json",
    "source_lineage.jsonl",
    "rag_policy.yaml",
)
_FORBIDDEN_AGENT_KEYS = {
    "gold",
    "gold_answer",
    "gold_constraints",
    "gold_id",
    "hidden_answer",
    "reference_answer",
    "expected_answer",
    "scoring_key",
    "scoring_weights",
    "legacy_bom_gold_promoted",
    "object_constraints",
    "relation_constraints",
    "acceptable_graph_variants",
    "prohibited_relation_constraints",
}
_FORBIDDEN_AGENT_TEXT = re.compile(
    r"(?:[\"']?(?:gold_answer|expected_answer|reference_answer|scoring_key|"
    r"scoring_weights|object_constraints|relation_constraints|"
    r"acceptable_graph_variants|prohibited_relation_constraints)[\"']?\s*[:=])|"
    r"(?:(?:expected|gold|reference)\s+answer|scoring\s+weights?)\s*:",
    flags=re.IGNORECASE,
)
_ANSWER_LIST_CUE = re.compile(
    r"(?:return|output|list|use)\s+(?:precisely|exactly|only)?\s*(?:these|the)?\s*"
    r"(?:nodes?|components?|materials?|processes?|exchanges?)|"
    r"(?:required|expected)\s+(?:nodes?|structure|processes?|exchanges?)|"
    r"(?:component_of|material_of|input_to|output_of|transported_by|treated_by)",
    flags=re.IGNORECASE,
)


def _sha256(content: bytes) -> str:
    return "sha256:" + hashlib.sha256(content).hexdigest()


def _contains_mapping_request(text: str) -> bool:
    return contains_mapping_request(text)


def _contains_forbidden_phase2_text(
    text: str,
    *,
    allow_explicit_prohibitions: bool,
) -> bool:
    return contains_forbidden_phase2_reference(
        text,
        allow_explicit_prohibitions=allow_explicit_prohibitions,
    )


def _resolve_under(root: Path, relative_path: str) -> Path:
    checked = validate_relative_posix_path(relative_path)
    resolved_root = root.resolve()
    resolved = (root / Path(*checked.split("/"))).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise PackageAccessError(f"path escapes case root: {relative_path!r}") from exc
    return resolved


def _load_structured(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ValueError(f"{path.name} requires JSON-compatible YAML or PyYAML") from exc
        payload = yaml.safe_load(text)
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} must contain an object")
    return payload


def _load_lineage(path: Path) -> list[SourceLineageRecord]:
    records: list[SourceLineageRecord] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(SourceLineageRecord.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(f"invalid source_lineage.jsonl line {line_number}") from exc
    if not records:
        raise ValueError("source_lineage.jsonl requires at least one record")
    return records


def _iter_role_files(root: Path, directories: tuple[str, ...]) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for directory in directories:
        base = _resolve_under(root, directory)
        for path in sorted(item for item in base.rglob("*") if item.is_file()):
            resolved = path.resolve()
            try:
                relative = resolved.relative_to(root.resolve()).as_posix()
            except ValueError as exc:
                raise PackageAccessError(f"file escapes case root: {path}") from exc
            files[relative] = resolved.read_bytes()
    return files


def _find_forbidden_keys(value: object, prefix: str = "$") -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            location = f"{prefix}.{key}"
            normalized_key = unicodedata.normalize("NFKC", str(key))
            normalized_key = "".join(
                character
                for character in normalized_key
                if unicodedata.category(character) != "Cf"
            ).casefold()
            if normalized_key in _FORBIDDEN_AGENT_KEYS:
                findings.append(location)
            findings.extend(_find_forbidden_keys(item, location))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            findings.extend(_find_forbidden_keys(item, f"{prefix}[{index}]"))
    return findings


def _leakage_findings(
    agent_files: dict[str, bytes],
    hidden_files: dict[str, bytes],
) -> list[ValidationFinding]:
    findings: list[ValidationFinding] = []
    hidden_hashes = {_sha256(content) for content in hidden_files.values()}
    hidden_tokens: set[str] = set()
    required_object_names: set[str] = set()
    for content in hidden_files.values():
        try:
            payload = json.loads(content)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue

        def collect_tokens(value: object, key: str = "") -> None:
            normalized_key = unicodedata.normalize("NFKC", key).casefold()
            if isinstance(value, dict):
                for child_key, child in value.items():
                    collect_tokens(child, str(child_key))
            elif isinstance(value, list):
                for child in value:
                    collect_tokens(child, normalized_key)
            elif isinstance(value, str) and (
                normalized_key.endswith("constraint_id")
                or normalized_key.endswith("constraint_ids")
                or normalized_key in {"gold_id", "profile_id", "variant_id"}
            ):
                hidden_tokens.add(value.casefold())

        collect_tokens(payload)
        try:
            parsed_gold = LCIGoldConstraintSpace.model_validate(payload)
        except ValueError:
            continue
        required_object_names.update(
            unicodedata.normalize("NFKC", item.canonical_name).casefold()
            for item in parsed_gold.object_constraints
            if item.presence.value == "required"
            and len(unicodedata.normalize("NFKC", item.canonical_name)) >= 3
        )
    for relative_path, content in agent_files.items():
        if _sha256(content) in hidden_hashes:
            findings.append(
                ValidationFinding(
                    code="exact_hidden_copy",
                    severity="critical",
                    action="invalidate",
                    target=relative_path,
                    message="Agent-visible file duplicates hidden scorer content",
                )
            )
        decoded = content.decode("utf-8", errors="replace")
        normalized_text = unicodedata.normalize("NFKC", decoded)
        normalized_text = "".join(
            character
            for character in normalized_text
            if unicodedata.category(character) != "Cf"
        )
        strict_mapping_text = normalized_text
        if relative_path == "inputs/task.json":
            try:
                task_payload = json.loads(decoded)
            except json.JSONDecodeError:
                task_payload = None
            if isinstance(task_payload, dict):
                task_payload = dict(task_payload)
                task_payload.pop("task_prompt", None)
                strict_mapping_text = json.dumps(
                    task_payload,
                    ensure_ascii=False,
                    sort_keys=True,
                )
        if _FORBIDDEN_AGENT_TEXT.search(normalized_text):
            findings.append(
                ValidationFinding(
                    code="embedded_gold_content",
                    severity="critical",
                    action="invalidate",
                    target=relative_path,
                    message="Agent-visible text embeds hidden-answer or scoring structure",
                )
            )
        if _contains_forbidden_phase2_text(
            normalized_text,
            allow_explicit_prohibitions=relative_path == "inputs/task.json",
        ) or _contains_mapping_request(normalized_text) or (
            contains_database_mapping_target(strict_mapping_text)
        ):
            findings.append(
                ValidationFinding(
                    code="phase2_content_leak",
                    severity="critical",
                    action="invalidate",
                    target=relative_path,
                    message=(
                        "Agent-visible LCI task requests Mapping, factor selection, "
                        "or LCIA results"
                    ),
                )
            )
        normalized_casefold = normalized_text.casefold()
        leaked_tokens = sorted(
            token for token in hidden_tokens if token and token in normalized_casefold
        )
        if leaked_tokens:
            findings.append(
                ValidationFinding(
                    code="hidden_gold_identifier_leak",
                    severity="critical",
                    action="invalidate",
                    target=relative_path,
                    message="Agent-visible text contains hidden Gold identifiers",
                )
            )
        matched_names = {
            name for name in required_object_names if name in normalized_casefold
        }
        answer_cue = _ANSWER_LIST_CUE.search(normalized_text) is not None
        high_coverage = (
            len(required_object_names) >= 4
            and len(matched_names) >= 4
            and len(matched_names) / len(required_object_names) >= 0.75
        )
        if (
            relative_path == "inputs/task.json"
            and ((answer_cue and len(matched_names) >= 2) or high_coverage)
        ):
            findings.append(
                ValidationFinding(
                    code="gold_object_list_leak",
                    severity="critical",
                    action="invalidate",
                    target=relative_path,
                    message=(
                        "Agent-visible task aggregates a high-coverage list of "
                        "hidden Gold object names"
                    ),
                )
            )
        if Path(relative_path).suffix.casefold() != ".json":
            continue
        try:
            payload = json.loads(content)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        for location in _find_forbidden_keys(payload):
            findings.append(
                ValidationFinding(
                    code="forbidden_gold_key",
                    severity="critical",
                    action="invalidate",
                    target=f"{relative_path}:{location}",
                    message="Agent-visible structured content contains a hidden-answer key",
                )
            )
    return findings


def _validate_package_documents(
    root: Path,
    manifest: LCICaseManifest,
    approval_verifier: Callable[[Any], Any] | None,
) -> list[ValidationFinding]:
    findings: list[ValidationFinding] = []
    task = ForegroundLCITask.model_validate(
        _load_structured(_resolve_under(root, manifest.paths.task_input))
    )
    evidence = VisibleEvidenceManifest.model_validate(
        _load_structured(_resolve_under(root, manifest.paths.visible_manifest))
    )
    gold = LCIGoldConstraintSpace.model_validate(
        _load_structured(_resolve_under(root, manifest.paths.gold_constraints))
    )
    rag_policy = LCIRagPolicy.model_validate(_load_structured(root / "rag_policy.yaml"))
    lineage = _load_lineage(root / "source_lineage.jsonl")
    ids = {manifest.case_id, task.case_id, evidence.case_id, gold.case_id, rag_policy.case_id}
    ids.update(item.case_id for item in lineage)
    if len(ids) != 1:
        findings.append(
            ValidationFinding(
                code="case_id_mismatch",
                severity="critical",
                action="invalidate",
                target="case package",
                message="case IDs differ across package documents",
            )
        )
    if task.evidence_manifest_id != evidence.manifest_id:
        findings.append(
            ValidationFinding(
                code="evidence_manifest_mismatch",
                severity="critical",
                action="invalidate",
                target=manifest.paths.task_input,
                message="task evidence_manifest_id differs from visible manifest",
            )
        )
    visible_ids = {item.evidence_id for item in evidence.artifacts}
    gold_ids = {item.evidence_id for item in gold.evidence_references}
    if not gold_ids <= visible_ids:
        findings.append(
            ValidationFinding(
                code="hidden_evidence_reference",
                severity="critical",
                action="invalidate",
                target=manifest.paths.gold_constraints,
                message="Gold references evidence absent from the Agent-visible snapshot",
            )
        )
    for artifact in evidence.artifacts:
        path = _resolve_under(root, artifact.relative_path)
        if not path.is_file() or _sha256(path.read_bytes()) != artifact.content_hash:
            findings.append(
                ValidationFinding(
                    code="visible_evidence_hash_mismatch",
                    severity="critical",
                    action="invalidate",
                    target=artifact.relative_path,
                    message="visible evidence file is missing or has a stale hash",
                )
            )
    findings.extend(
        _factory_authorization_findings(root, gold, approval_verifier)
    )
    return findings


def _factory_scientific_payload_hash(gold: LCIGoldConstraintSpace) -> str:
    payload = gold.model_dump(mode="json", exclude_none=True)
    payload.pop("status", None)
    payload.pop("review", None)
    content = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _sha256(content)


def _factory_model_hash(value: Any, *, exclude: set[str] | None = None) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(
            mode="json",
            exclude=exclude or set(),
            exclude_none=True,
        )
    content = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _sha256(content)


def _factory_gate_hash(gate: Any) -> str:
    payload = {
        "contract_type": gate.contract_type,
        "case_id": gate.case_id,
        "revision_id": gate.revision_id,
        "passed": gate.passed,
        "checked_at": gate.checked_at.isoformat(),
        "checks": [item.model_dump(mode="json") for item in gate.checks],
    }
    return _factory_model_hash(payload)


def _factory_finding(code: str, target: str, message: str) -> ValidationFinding:
    return ValidationFinding(
        code=code,
        severity="critical",
        action="invalidate",
        target=target,
        message=message,
    )


def _factory_authorization_findings(
    root: Path,
    gold: LCIGoldConstraintSpace,
    approval_verifier: Callable[[Any], Any] | None,
) -> list[ValidationFinding]:
    """Bind factory Gold status to its independently recorded lifecycle chain."""

    factory_root = root / "review" / "factory"
    manifest_path = factory_root / "manifest.json"
    lifecycle_path = factory_root / "lifecycle.json"
    spec_path = factory_root / "spec.json"
    present = [path.is_file() for path in (manifest_path, lifecycle_path, spec_path)]
    if not any(present):
        if gold.status in {
            GoldStatus.G2_EXPERT_VERIFIED,
            GoldStatus.G3_CALIBRATED,
            GoldStatus.G4_SEALED,
        }:
            return [
                _factory_finding(
                    "missing_factory_authorization",
                    "review/factory",
                    "G2+ LCI Gold requires a complete factory lifecycle chain",
                )
            ]
        return []
    if not all(present):
        return [
            _factory_finding(
                "incomplete_factory_authorization",
                "review/factory",
                "factory packages require manifest, lifecycle, and spec records",
            )
        ]
    try:
        # Lazy imports avoid making the core v3 Schema depend on generation at import time.
        from benchmark.generation.lci_contracts import (  # noqa: PLC0415
            LCIAutomaticGateReport,
            LCICaseLifecycle,
            LCIExpertDecision,
            LCIApprovalVerification,
            LCIFactoryManifest,
            LCIFactorySpec,
            LCIFactoryStage,
            LCIFactoryStageStatus,
            LCIExpertReviewPacket,
            LCIDraftBundle,
            LCIFactorySource,
            LCIModelCrossReview,
            LCIRevisionEdge,
        )
        from benchmark.generation.lci_gates import (  # noqa: PLC0415
            lci_gold_payload_hash,
            serialize_lci_cross_review_work_item,
            validate_lci_model_cross_review_set,
        )
        from benchmark.generation.contracts import AtomicFact  # noqa: PLC0415
        from benchmark.generation.lci_review import (  # noqa: PLC0415
            build_lci_expert_review_packet,
            render_lci_expert_review_markdown,
        )
        from benchmark.generation.lci_packaging import (  # noqa: PLC0415
            build_lci_case_authorization_payload,
        )

        factory_manifest = LCIFactoryManifest.model_validate(
            _load_structured(manifest_path)
        )
        lifecycle = LCICaseLifecycle.model_validate(_load_structured(lifecycle_path))
        spec = LCIFactorySpec.model_validate(_load_structured(spec_path))
        packaged_task = ForegroundLCITask.model_validate(
            _load_structured(root / "inputs" / "task.json")
        )
    except (OSError, ValueError, TypeError) as exc:
        return [
            _factory_finding(
                "invalid_factory_authorization",
                "review/factory",
                f"factory authorization records are invalid: {exc}",
            )
        ]
    findings: list[ValidationFinding] = []
    if packaged_task != spec.task:
        findings.append(
            _factory_finding(
                "factory_task_input_mismatch",
                "inputs/task.json",
                "packaged task differs from the frozen LCI Factory task template",
            )
        )
    if not factory_manifest.finalized:
        findings.append(
            _factory_finding(
                "unfinalized_factory_package",
                "review/factory/manifest.json",
                "a packaged factory revision must be finalized",
            )
        )
    stage_by_name = {item.stage: item for item in factory_manifest.stages}
    expected_stages = set(LCIFactoryStage)
    if set(stage_by_name) != expected_stages:
        findings.append(
            _factory_finding(
                "factory_stage_inventory_incomplete",
                "review/factory/manifest.json",
                "finalized factory manifest must contain every LCI construction stage",
            )
        )
    expected_statuses = {
        stage: LCIFactoryStageStatus.COMPLETED for stage in expected_stages
    }
    if gold.status == GoldStatus.G1_SOURCE_GROUNDED_DRAFT:
        expected_statuses[LCIFactoryStage.NON_OVERWRITE_PROMOTION] = (
            LCIFactoryStageStatus.AWAITING_EXTERNAL
        )
    required_stage_outputs = {
        LCIFactoryStage.PUBLIC_SOURCE_COLLECTION: {
            "review/factory/spec.json",
            "review/factory/source_inventory.json",
        },
        LCIFactoryStage.DOCUMENT_EXTRACTION: {
            "review/factory/extraction_plan.json",
        },
        LCIFactoryStage.ATOMIC_FACT_TABLE: {
            "review/factory/atomic_facts.jsonl",
            "visible/evidence_manifest.json",
        },
        LCIFactoryStage.PRODUCT_PROCESS_CANDIDATES: {
            "review/factory/draft_bundle.json",
            "review/factory/candidate_graph.json",
        },
        LCIFactoryStage.EXCHANGE_CANDIDATES: {
            "review/factory/exchange_candidates.json",
        },
        LCIFactoryStage.GOLD_DRAFT: {
            "review/factory/gold_g0.json",
            "review/factory/draft_provenance.json",
        },
        LCIFactoryStage.AUTOMATIC_GATE: {
            "review/factory/automatic_gate.json",
            "review/factory/gold_g1.json",
            "review/factory/lifecycle.json",
            "review/factory/version_sources.json",
        },
        LCIFactoryStage.MODEL_CROSS_REVIEW: {
            "review/factory/cross_review_measurements.json",
            "review/factory/cross_review_request.json",
            "review/factory/cross_review_work_items.jsonl",
            "review/factory/model_cross_reviews.json",
        },
        LCIFactoryStage.EXPERT_REVIEW: {
            "review/review_packet.json",
            "review/review_packet.md",
        },
        LCIFactoryStage.NON_OVERWRITE_PROMOTION: (
            set()
            if gold.status == GoldStatus.G1_SOURCE_GROUNDED_DRAFT
            else {
                "review/expert_decision.json",
                "review/approval_verification.json",
                "review/factory/revision_edge.json",
            }
        ),
    }
    for stage, expected_status in expected_statuses.items():
        record = stage_by_name.get(stage)
        if record is None:
            continue
        if record.status != expected_status or record.error is not None:
            findings.append(
                _factory_finding(
                    "factory_stage_terminal_state_mismatch",
                    f"review/factory/manifest.json#{stage.value}",
                    f"finalized {gold.status.value} requires {expected_status.value}",
                )
            )
        missing_outputs = required_stage_outputs[stage] - set(record.output_hashes)
        if missing_outputs:
            findings.append(
                _factory_finding(
                    "factory_stage_required_outputs_missing",
                    f"review/factory/manifest.json#{stage.value}",
                    "stage does not bind required outputs: "
                    + ", ".join(sorted(missing_outputs)),
                )
            )
    if factory_manifest.spec_hash != _factory_model_hash(spec):
        findings.append(
            _factory_finding(
                "factory_spec_hash_mismatch",
                "review/factory/spec.json",
                "factory manifest does not bind the packaged construction spec",
            )
        )
    expected_source_hashes = {
        item.source_id: item.expected_hash for item in spec.sources
    }
    if factory_manifest.source_hashes != expected_source_hashes:
        findings.append(
            _factory_finding(
                "factory_source_inventory_mismatch",
                "review/factory/manifest.json",
                "factory source hashes differ from the frozen source inventory",
            )
        )
    try:
        rag_policy = LCIRagPolicy.model_validate(_load_structured(root / "rag_policy.yaml"))
        expected_rag_hashes = {
            item.snapshot_id: item.governance_manifest_hash
            for item in spec.rag_snapshot_bindings
        }
        if (
            rag_policy.allowed_snapshot_ids != spec.allowed_rag_snapshot_ids
            or rag_policy.allowed_snapshot_hashes != expected_rag_hashes
        ):
            raise ValueError("RAG policy differs from the factory snapshot bindings")
    except (ValueError, TypeError) as exc:
        findings.append(
            _factory_finding(
                "factory_rag_policy_mismatch",
                "rag_policy.yaml",
                f"factory RAG snapshot authorization is inconsistent: {exc}",
            )
        )
    flattened_outputs: dict[str, str] = {}
    for stage in factory_manifest.stages:
        for relative_path, expected_hash in stage.output_hashes.items():
            previous = flattened_outputs.get(relative_path)
            if previous is not None and previous != expected_hash:
                findings.append(
                    _factory_finding(
                        "factory_stage_hash_conflict",
                        relative_path,
                        "two factory stages claim different hashes for one artifact",
                    )
                )
            flattened_outputs[relative_path] = expected_hash
            try:
                artifact_path = _resolve_under(root, relative_path)
            except ValueError as exc:
                findings.append(
                    _factory_finding(
                        "invalid_factory_stage_path",
                        relative_path,
                        str(exc),
                    )
                )
                continue
            if (
                not artifact_path.is_file()
                or _sha256(artifact_path.read_bytes()) != expected_hash
            ):
                findings.append(
                    _factory_finding(
                        "factory_stage_output_hash_mismatch",
                        relative_path,
                        "factory stage output is missing or differs from its frozen hash",
                    )
                )
    if factory_manifest.artifact_hashes != flattened_outputs:
        findings.append(
            _factory_finding(
                "factory_artifact_inventory_mismatch",
                "review/factory/manifest.json",
                "factory artifact_hashes do not equal the stage output inventory",
            )
        )
    identities = {
        factory_manifest.case_id,
        lifecycle.case_id,
        spec.task.case_id,
        gold.case_id,
    }
    if len(identities) != 1:
        findings.append(
            _factory_finding(
                "factory_case_identity_mismatch",
                "review/factory",
                "Gold and factory authorization records use different case IDs",
            )
        )
    revisions = {
        factory_manifest.revision_id,
        lifecycle.revision_id,
        spec.revision_id,
    }
    if len(revisions) != 1:
        findings.append(
            _factory_finding(
                "factory_revision_identity_mismatch",
                "review/factory",
                "factory manifest, lifecycle, and spec use different revision IDs",
            )
        )
    if not (
        factory_manifest.lifecycle_status == lifecycle.current_status == gold.status
    ):
        findings.append(
            _factory_finding(
                "gold_lifecycle_status_mismatch",
                "hidden/gold_constraints.json",
                "Gold status is not proven by the factory lifecycle and manifest",
            )
        )
    if gold.status == GoldStatus.G1_SOURCE_GROUNDED_DRAFT:
        if spec.construction_mode != "g0_g1_factory":
            findings.append(
                _factory_finding(
                    "invalid_factory_construction_mode",
                    "review/factory/spec.json",
                    "G1 packages must originate from the G0/G1 factory",
                )
            )
    elif spec.construction_mode != "human_promotion":
        findings.append(
            _factory_finding(
                "invalid_factory_construction_mode",
                "review/factory/spec.json",
                "G2+ packages must originate from non-overwriting human promotion",
            )
        )
    expected_split_and_use = {
        GoldStatus.G0_AI_CANDIDATE: (
            BenchmarkSplit.DEV,
            {EvaluationUse.DEVELOPMENT, EvaluationUse.SCHEMA_SMOKE},
        ),
        GoldStatus.G1_SOURCE_GROUNDED_DRAFT: (
            BenchmarkSplit.DEV,
            {EvaluationUse.DEVELOPMENT, EvaluationUse.SCHEMA_SMOKE},
        ),
        GoldStatus.G2_EXPERT_VERIFIED: (
            BenchmarkSplit.PILOT,
            {EvaluationUse.PILOT},
        ),
        GoldStatus.G3_CALIBRATED: (
            BenchmarkSplit.PILOT,
            {EvaluationUse.PILOT},
        ),
        GoldStatus.G4_SEALED: (
            BenchmarkSplit.SEALED,
            {EvaluationUse.SEALED},
        ),
    }
    expected_split, expected_uses = expected_split_and_use[gold.status]
    if (
        spec.target_split != expected_split
        or spec.evaluation_use not in expected_uses
    ):
        findings.append(
            _factory_finding(
                "gold_status_split_mismatch",
                "case.yaml",
                "Gold lifecycle status is inconsistent with split/evaluation use",
            )
        )
    scientific_hash = _factory_scientific_payload_hash(gold)
    if not lifecycle.events or lifecycle.events[-1].resulting_payload_hash != scientific_hash:
        findings.append(
            _factory_finding(
                "gold_lifecycle_payload_mismatch",
                "review/factory/lifecycle.json",
                "the final lifecycle event does not bind the packaged scientific Gold",
            )
        )
    packet_path = root / "review" / "review_packet.json"
    initial_gold_path = factory_root / "gold_g1.json"
    review_records_path = factory_root / "model_cross_reviews.json"
    request_path = factory_root / "cross_review_request.json"
    try:
        packet = LCIExpertReviewPacket.model_validate(_load_structured(packet_path))
        initial_gold = LCIGoldConstraintSpace.model_validate(
            _load_structured(initial_gold_path)
        )
        review_payload = _load_structured(review_records_path)
        reviews = [
            LCIModelCrossReview.model_validate(item)
            for item in review_payload.get("reviews", [])
        ]
        request_payload = _load_structured(request_path)
        gate_for_review = LCIAutomaticGateReport.model_validate(
            _load_structured(factory_root / "automatic_gate.json")
        )
        facts = [
            AtomicFact.model_validate_json(line)
            for line in (factory_root / "atomic_facts.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        draft = LCIDraftBundle.model_validate(
            _load_structured(factory_root / "draft_bundle.json")
        )
        evidence_manifest = VisibleEvidenceManifest.model_validate(
            _load_structured(root / "visible" / "evidence_manifest.json")
        )
        source_inventory_payload = _load_structured(
            factory_root / "source_inventory.json"
        )
        source_inventory = [
            LCIFactorySource.model_validate(item)
            for item in source_inventory_payload.get("sources", [])
        ]
        expected_request_model = validate_lci_model_cross_review_set(
            spec,
            facts,
            draft,
            reviews,
            revision_id=gate_for_review.revision_id,
        )
        expected_request = expected_request_model.model_dump(
            mode="json",
            exclude_none=True,
        )
        if request_payload != expected_request:
            raise ValueError("cross-review request differs from its frozen scientific inputs")
        work_items_path = factory_root / "cross_review_work_items.jsonl"
        expected_work_items = "".join(
            serialize_lci_cross_review_work_item(item)
            for item in expected_request_model.work_items
        ).encode("utf-8")
        if work_items_path.read_bytes() != expected_work_items:
            raise ValueError(
                "cross-review work-item stream differs from its fragment controller"
            )
        request_bytes = request_path.read_bytes()
        if max(len(request_bytes), len(expected_work_items)) > (
            spec.gate_policy.maximum_cross_review_request_bytes
        ):
            raise ValueError("cross-review artifacts exceed the aggregate byte budget")
        measurements = _load_structured(
            factory_root / "cross_review_measurements.json"
        )
        measurement_rows = measurements.get("measurements")
        if (
            measurements.get("contract_type") != "lci_cross_review_measurements"
            or measurements.get("contract_version") != "1.0.0"
            or measurements.get("aggregate_work_item_bytes")
            != len(expected_work_items)
            or measurements.get("controller_request_bytes") != len(request_bytes)
            or not isinstance(measurement_rows, list)
        ):
            raise ValueError("cross-review resource measurements are invalid")
        measured_fragments: set[str] = set()
        for work_item, row in zip(
            expected_request_model.work_items,
            measurement_rows,
            strict=True,
        ):
            if not isinstance(row, dict):
                raise ValueError("cross-review resource measurement must be an object")
            serialized = serialize_lci_cross_review_work_item(work_item).encode(
                "utf-8"
            )
            fragment_id = work_item.fragment_id
            measured_fragments.add(fragment_id)
            if (
                row.get("fragment_id") != fragment_id
                or row.get("utf8_bytes") != len(serialized)
            ):
                raise ValueError(
                    "cross-review resource measurement differs from its work item"
                )
            meter_mode = row.get("meter_mode")
            if meter_mode == "utf8_bytes_conservative_upper_bound_v1":
                if (
                    row.get("conservative_token_upper_bound") != len(serialized)
                    or row.get("meter_fingerprint")
                    != "utf8_bytes_conservative_token_upper_bound_v1"
                ):
                    raise ValueError(
                        "cross-review conservative token measurement is invalid"
                    )
            elif meter_mode == "token_counter_v1":
                token_count = row.get("exact_token_count")
                fingerprint = row.get("meter_fingerprint")
                if (
                    isinstance(token_count, bool)
                    or not isinstance(token_count, int)
                    or token_count < 0
                    or token_count
                    > spec.gate_policy.maximum_model_work_item_tokens
                    or not isinstance(fingerprint, str)
                    or not fingerprint.strip()
                ):
                    raise ValueError("cross-review exact token measurement is invalid")
            else:
                raise ValueError("cross-review token meter mode is unsupported")
        if measured_fragments != {
            item.fragment_id for item in expected_request_model.work_items
        }:
            raise ValueError("cross-review resource measurements omit a fragment")
        initial_scientific_hash = lci_gold_payload_hash(initial_gold)
        reviewed_ids = {
            initial_gold.scoring_profile.profile_id,
            *(item.evidence_id for item in initial_gold.evidence_references),
            *(item.constraint_id for item in initial_gold.object_constraints),
            *(item.variant_id for item in initial_gold.acceptable_graph_variants),
            *(item.constraint_id for item in initial_gold.relation_constraints),
            *(item.constraint_id for item in initial_gold.lifecycle_stage_constraints),
            *(item.constraint_id for item in initial_gold.merge_split_constraints),
            *(item.constraint_id for item in initial_gold.acceptable_stop_constraints),
            *(item.constraint_id for item in initial_gold.prohibited_object_constraints),
            *(item.constraint_id for item in initial_gold.prohibited_relation_constraints),
            *(item.constraint_id for item in initial_gold.integrity_constraints),
        }
        if (
            packet.case_id != gold.case_id
            or packet.revision_id != request_payload.get("revision_id")
            or request_payload.get("case_id") != gold.case_id
            or packet.candidate_payload_hash != initial_scientific_hash
            or set(packet.reviewed_gold_item_ids) != reviewed_ids
        ):
            raise ValueError("expert packet does not cover the exact G1 Gold payload")
        constraint_ids = {
            *(item.constraint_id for item in initial_gold.object_constraints),
            *(item.constraint_id for item in initial_gold.relation_constraints),
            *(item.constraint_id for item in initial_gold.lifecycle_stage_constraints),
            *(item.constraint_id for item in initial_gold.merge_split_constraints),
            *(item.constraint_id for item in initial_gold.acceptable_stop_constraints),
            *(item.constraint_id for item in initial_gold.prohibited_object_constraints),
            *(item.constraint_id for item in initial_gold.prohibited_relation_constraints),
            *(item.constraint_id for item in initial_gold.integrity_constraints),
        }
        if not constraint_ids <= {item.item_id for item in packet.scoring_items}:
            raise ValueError("expert packet omits scored or penalized Gold constraints")
        if not {
            item.variant_id for item in initial_gold.acceptable_graph_variants
        } <= {item.item_id for item in packet.acceptable_alternative_hierarchies}:
            raise ValueError("expert packet omits an acceptable Gold graph variant")
        if not {
            item.evidence_id for item in initial_gold.evidence_references
        } <= {item.item_id for item in packet.source_locations}:
            raise ValueError("expert packet omits a Gold evidence location")
        expected_weights = {
            dimension.value: float(weight)
            for dimension, weight in initial_gold.scoring_profile.weights.by_dimension().items()
        }
        if packet.dimension_weights != expected_weights:
            raise ValueError("expert packet displays another scoring profile")
        markdown_path = root / "review" / "review_packet.md"
        if markdown_path.read_text(encoding="utf-8") != render_lci_expert_review_markdown(
            packet
        ):
            raise ValueError("expert review Markdown differs from its structured packet")
        if packet.model_cross_reviews != sorted(reviews, key=lambda item: item.review_id):
            raise ValueError("expert packet model reviews differ from the frozen records")
        expected_packet = build_lci_expert_review_packet(
            spec.task,
            evidence_manifest,
            initial_gold,
            facts,
            reviews,
            revision_id=str(request_payload.get("revision_id", "")),
            payload_hash=initial_scientific_hash,
            source_inventory=source_inventory,
        )
        if packet != expected_packet:
            raise ValueError(
                "expert packet display differs from the deterministic G1 review material"
            )
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        findings.append(
            _factory_finding(
                "invalid_expert_review_packet",
                "review/review_packet.json",
                f"expert review material is not bound to the frozen G1 Gold: {exc}",
            )
        )
    human_signers = {
        event.decision.signer_id
        for event in lifecycle.events
        if event.decision is not None
    }
    if human_signers != set(gold.review.reviewer_ids):
        findings.append(
            _factory_finding(
                "gold_review_chain_incomplete",
                "hidden/gold_constraints.json",
                "Gold reviewer IDs must exactly equal verified lifecycle approvers",
            )
        )
    latest_human_event = next(
        (event for event in reversed(lifecycle.events) if event.decision is not None),
        None,
    )
    expected_reviewed_at = (
        latest_human_event.decision.signed_at if latest_human_event is not None else None
    )
    if gold.review.reviewed_at != expected_reviewed_at:
        findings.append(
            _factory_finding(
                "gold_review_time_mismatch",
                "hidden/gold_constraints.json",
                "Gold reviewed_at must equal the latest verified human decision time",
            )
        )
    for event in lifecycle.events:
        if event.supporting_artifact_path is None:
            continue
        try:
            supporting_path = _resolve_under(root, event.supporting_artifact_path)
        except ValueError as exc:
            findings.append(
                _factory_finding(
                    "invalid_supporting_artifact_path",
                    event.supporting_artifact_path,
                    str(exc),
                )
            )
            continue
        if (
            not supporting_path.is_file()
            or _sha256(supporting_path.read_bytes()) != event.supporting_artifact_hash
        ):
            findings.append(
                _factory_finding(
                    "supporting_artifact_hash_mismatch",
                    event.supporting_artifact_path,
                    "calibration/freeze artifact is missing or differs from its lifecycle hash",
                )
            )
    gate_path = factory_root / "automatic_gate.json"
    if not gate_path.is_file():
        findings.append(
            _factory_finding(
                "missing_factory_gate",
                "review/factory/automatic_gate.json",
                "factory packages require the exact passing G1 Gate record",
            )
        )
    else:
        try:
            gate = LCIAutomaticGateReport.model_validate(_load_structured(gate_path))
            if not gate.passed:
                raise ValueError("automatic Gate did not pass")
            if gate.report_hash != _factory_gate_hash(gate):
                raise ValueError("automatic Gate report hash is invalid")
            if not lifecycle.events or lifecycle.events[0].gate_report_hash != gate.report_hash:
                raise ValueError("G1 lifecycle event does not bind the automatic Gate")
            first_human_decision = next(
                (
                    event.decision
                    for event in lifecycle.events
                    if event.decision is not None
                ),
                None,
            )
            expected_gate_revision = (
                first_human_decision.revision_id
                if first_human_decision is not None
                else spec.revision_id
            )
            if (
                gate.case_id != gold.case_id
                or gate.revision_id != expected_gate_revision
            ):
                raise ValueError("automatic Gate belongs to another case revision")
        except (ValueError, TypeError) as exc:
            findings.append(
                _factory_finding(
                    "invalid_factory_gate",
                    "review/factory/automatic_gate.json",
                    f"factory Gate authorization is invalid: {exc}",
                )
            )
    edge_path = factory_root / "revision_edge.json"
    if gold.status in {
        GoldStatus.G2_EXPERT_VERIFIED,
        GoldStatus.G3_CALIBRATED,
        GoldStatus.G4_SEALED,
    } and spec.predecessor_revision_id is None:
        findings.append(
            _factory_finding(
                "verified_gold_requires_successor_revision",
                "review/factory/spec.json",
                "G2+ Gold must be stored as a non-overwriting successor revision",
            )
        )
    if spec.predecessor_revision_id is None:
        if edge_path.exists():
            findings.append(
                _factory_finding(
                    "unexpected_revision_edge",
                    "review/factory/revision_edge.json",
                    "initial revisions must not claim a predecessor edge",
                )
            )
    elif not edge_path.is_file():
        findings.append(
            _factory_finding(
                "missing_revision_edge",
                "review/factory/revision_edge.json",
                "successor revisions require an explicit predecessor/successor edge",
            )
        )
    else:
        try:
            edge = LCIRevisionEdge.model_validate(_load_structured(edge_path))
            if (
                edge.case_id != gold.case_id
                or edge.predecessor_revision_id != spec.predecessor_revision_id
                or edge.successor_revision_id != spec.revision_id
                or edge.predecessor_payload_hash != spec.predecessor_payload_hash
                or edge.successor_payload_hash != scientific_hash
            ):
                raise ValueError("revision edge differs from the frozen successor spec/Gold")
        except (ValueError, TypeError) as exc:
            findings.append(
                _factory_finding(
                    "invalid_revision_edge",
                    "review/factory/revision_edge.json",
                    f"revision lineage is invalid: {exc}",
                )
            )
    human_events = [
        event for event in lifecycle.events if event.decision is not None
    ]
    for event in human_events:
        assert event.decision is not None
        if (
            event.authorization_payload is None
            or event.decision.signed_payload_kind
            != "lci_case_authorization_v1"
        ):
            findings.append(
                _factory_finding(
                    "legacy_scientific_only_approval",
                    "review/factory/lifecycle.json",
                    "every packaged G2--G4 decision must sign case authorization v1",
                )
            )
    if human_events and approval_verifier is None:
        findings.append(
            _factory_finding(
                "missing_approval_trust_anchor",
                "review/factory/lifecycle.json",
                "G2+ validation requires a trusted external approval verifier",
            )
        )
    elif approval_verifier is not None:
        for event in human_events:
            assert event.decision is not None
            assert event.verification is not None
            try:
                trusted_receipt = LCIApprovalVerification.model_validate(
                    approval_verifier(event.decision)
                )
                if trusted_receipt != event.verification:
                    raise ValueError(
                        "trusted verifier receipt differs from packaged receipt"
                    )
            except Exception as exc:  # noqa: BLE001 - external trust boundary
                findings.append(
                    _factory_finding(
                        "untrusted_approval_verification",
                        "review/factory/lifecycle.json",
                        f"external approval verification failed: {exc}",
                    )
                )

    decision_path = root / "review" / "expert_decision.json"
    verification_path = root / "review" / "approval_verification.json"
    if gold.status == GoldStatus.G1_SOURCE_GROUNDED_DRAFT:
        if decision_path.exists() or verification_path.exists():
            findings.append(
                _factory_finding(
                    "unsigned_g1_contains_approval",
                    "review",
                    "unsigned G1 packages must not contain expert approval artifacts",
                )
            )
    elif gold.status in {
        GoldStatus.G2_EXPERT_VERIFIED,
        GoldStatus.G3_CALIBRATED,
        GoldStatus.G4_SEALED,
    }:
        if not decision_path.is_file() or not verification_path.is_file():
            findings.append(
                _factory_finding(
                    "missing_human_authorization",
                    "review",
                    "G2+ packages require expert decision and external verification records",
                )
            )
        else:
            try:
                decision = LCIExpertDecision.model_validate(
                    _load_structured(decision_path)
                )
                verification = LCIApprovalVerification.model_validate(
                    _load_structured(verification_path)
                )
                final_event = lifecycle.events[-1]
                if (
                    final_event.decision != decision
                    or final_event.verification != verification
                ):
                    raise ValueError(
                        "authorization files differ from the final lifecycle event"
                    )
                if decision.signed_payload_kind != "lci_case_authorization_v1":
                    raise ValueError("G2+ decisions must sign case authorization v1")
                if final_event.authorization_payload is None:
                    raise ValueError("G2+ lifecycle event omits authorization payload")
                if spec.predecessor_payload_hash is None:
                    raise ValueError(
                        "G2+ spec omits predecessor scientific payload hash"
                    )
                evidence_for_authorization = VisibleEvidenceManifest.model_validate(
                    _load_structured(root / "visible/evidence_manifest.json")
                )
                packet_for_authorization = LCIExpertReviewPacket.model_validate(
                    _load_structured(root / "review/review_packet.json")
                )
                expected_authorization = build_lci_case_authorization_payload(
                    package_root=root,
                    spec=spec,
                    evidence=evidence_for_authorization,
                    gold=gold,
                    review_packet=packet_for_authorization,
                    target_status=gold.status,
                    predecessor_scientific_payload_hash=(
                        spec.predecessor_payload_hash
                    ),
                    supporting_artifact_hash=(
                        final_event.supporting_artifact_hash
                    ),
                    use_packaged_revision_records=True,
                )
                if final_event.authorization_payload != expected_authorization:
                    raise ValueError(
                        "case authorization does not bind packaged case context"
                    )
                expected_digest = expected_authorization.authorization_digest()
                if (
                    decision.signed_payload_hash != expected_digest
                    or verification.signed_payload_hash != expected_digest
                ):
                    raise ValueError(
                        "decision and verification sign another case authorization"
                    )
                if decision.signer_id not in gold.review.reviewer_ids:
                    raise ValueError("Gold review omits the approving expert")
                expected_signed_revision = (
                    spec.predecessor_revision_id or spec.revision_id
                )
                if (
                    decision.case_id != gold.case_id
                    or decision.revision_id != expected_signed_revision
                ):
                    raise ValueError(
                        "expert decision identifies another reviewed revision"
                    )
            except (ValueError, TypeError) as exc:
                findings.append(
                    _factory_finding(
                        "invalid_human_authorization",
                        "review",
                        f"G2+ human authorization is inconsistent: {exc}",
                    )
                )
    return findings


def validate_lci_case_package(
    case_dir: str | Path,
    *,
    approval_verifier: Callable[[Any], Any] | None = None,
) -> LCIPackageValidationReport:
    """Validate one package; G2+ fails closed without a trusted verifier."""

    root = Path(case_dir)
    for directory in _REQUIRED_DIRECTORIES:
        if not (root / directory).is_dir():
            raise ValueError(f"LCI case package is missing directory {directory}/")
    for filename in _REQUIRED_ROOT_FILES:
        if not (root / filename).is_file():
            raise ValueError(f"LCI case package is missing {filename}")
    manifest = LCICaseManifest.model_validate(_load_structured(root / "case.yaml"))
    if root.name != manifest.case_id:
        raise ValueError("case directory name must equal case_id")
    for relative_path in (
        manifest.paths.visible_manifest,
        manifest.paths.task_input,
        manifest.paths.gold_constraints,
        manifest.paths.review_packet,
    ):
        if not _resolve_under(root, relative_path).is_file():
            raise ValueError(f"LCI case package is missing manifest path {relative_path}")
    if root.parent.name in {item.value for item in BenchmarkSplit}:
        if root.parent.name != manifest.split.value:
            raise ValueError("case directory split does not match case.yaml")
    findings = _validate_package_documents(root, manifest, approval_verifier)
    recorded_validation = LCIPackageValidationReport.model_validate(
        _load_structured(root / "validation.json")
    )
    if recorded_validation.case_id != manifest.case_id:
        findings.append(
            ValidationFinding(
                code="validation_case_id_mismatch",
                severity="critical",
                action="invalidate",
                target="validation.json",
                message="recorded validation case_id differs from case.yaml",
            )
        )
    if recorded_validation.status != "valid":
        findings.append(
            ValidationFinding(
                code="recorded_validation_invalid",
                severity="critical",
                action="invalidate",
                target="validation.json",
                message="recorded package validation does not authorize execution",
            )
        )
    agent_files = _iter_role_files(root, ("visible", "inputs"))
    hidden_files = _iter_role_files(root, ("hidden",))
    findings.extend(_leakage_findings(agent_files, hidden_files))
    all_files = {
        **agent_files,
        **hidden_files,
        **_iter_role_files(root, ("review",)),
    }
    for filename in _REQUIRED_ROOT_FILES:
        if filename != "validation.json":
            all_files[filename] = (root / filename).read_bytes()
    current_hashes = {
        path: _sha256(content) for path, content in sorted(all_files.items())
    }
    if recorded_validation.file_hashes and recorded_validation.file_hashes != current_hashes:
        findings.append(
            ValidationFinding(
                code="stale_validation_hashes",
                severity="critical",
                action="invalidate",
                target="validation.json",
                message="recorded file hashes differ from current package bytes",
            )
        )
    if not manifest.fixture_only and not recorded_validation.file_hashes:
        findings.append(
            ValidationFinding(
                code="missing_validation_hashes",
                severity="critical",
                action="invalidate",
                target="validation.json",
                message="non-fixture cases require frozen validation file hashes",
            )
        )
    return LCIPackageValidationReport(
        case_id=manifest.case_id,
        status=(
            "invalid"
            if any(item.action in {"block", "invalidate"} for item in findings)
            else "valid"
        ),
        file_hashes=current_hashes,
        findings=findings,
    )


def load_lci_agent_case(
    case_dir: str | Path,
    *,
    approval_verifier: Callable[[Any], Any] | None = None,
) -> LCICaseView:
    root = Path(case_dir)
    report = validate_lci_case_package(root, approval_verifier=approval_verifier)
    if report.status != "valid":
        raise InvalidLCICasePackageError("invalid LCI package cannot be loaded for Agent execution")
    files = _iter_role_files(root, ("visible", "inputs"))
    if any(not path.startswith(("visible/", "inputs/")) for path in files):
        raise PackageAccessError("Agent case view contains a non-visible path")
    return LCICaseView(
        case_id=report.case_id,
        role="agent",
        files=MappingProxyType(files),
    )


def load_lci_external_scorer_case(
    case_dir: str | Path,
    *,
    approval_verifier: Callable[[Any], Any] | None = None,
) -> LCICaseView:
    root = Path(case_dir)
    report = validate_lci_case_package(root, approval_verifier=approval_verifier)
    if report.status != "valid":
        raise InvalidLCICasePackageError(
            "invalid LCI package cannot be loaded for external scoring"
        )
    files = _iter_role_files(root, ("visible", "inputs", "hidden"))
    return LCICaseView(
        case_id=report.case_id,
        role="external_scorer",
        files=MappingProxyType(files),
    )


__all__ = [
    "ForegroundLCITask",
    "InvalidLCICasePackageError",
    "LCICaseManifest",
    "LCICaseView",
    "LCIPackagePaths",
    "LCIPackageValidationReport",
    "LCIRagPolicy",
    "PackageAccessError",
    "SourceLineageRecord",
    "StopRule",
    "ValidationFinding",
    "VisibleEvidenceArtifact",
    "VisibleEvidenceManifest",
    "load_lci_agent_case",
    "load_lci_external_scorer_case",
    "validate_lci_case_package",
]
