"""Pure, deterministic validation for Foreground LCI service candidates."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from decimal import Decimal
from typing import Any

from pydantic import ValidationError

from agents.foreground_lci.contracts import (
    FrozenLCIEvidenceBundle,
    LCIValidationFinding,
    LCIValidationSeverity,
)
from datamodel.schemas.inventory import (
    ActivityDescriptor,
    AssumptionOrUnknown,
    BoundaryRole,
    EnergyExchange,
    EvidenceAndUncertainty,
    FlowCategory,
    ForegroundLCIAnswer,
    ForegroundLCITask,
    ForegroundProcessNode,
    InventoryExchange,
    LCIRelation,
    MaterialExchange,
    ProcessRole,
    ProductStructureKind,
    ProductStructureNode,
    QuantityStatus,
    RelationType,
    TransportExchange,
    UncertaintyRecordType,
    UncertaintyScope,
    WasteExchange,
    WaterExchange,
    make_relation_id,
)


_FORBIDDEN_OUTPUT_KEYS = {
    "candidate_ranking",
    "database_id",
    "database_record",
    "database_record_id",
    "emission_factor",
    "emission_factor_id",
    "factor_id",
    "factor_ids",
    "gwp",
    "impact_result",
    "lcia",
    "lcia_method",
    "lcia_result",
    "process_uuid",
    "selected_candidate",
    "selected_factor",
}
_COUNT_UNITS = {
    "unit",
    "units",
    "piece",
    "pieces",
    "item",
    "items",
    "pcs",
    "can",
    "cans",
}
_MAX_RAW_NESTING_DEPTH = 256
_MAX_SUPPORTED_DECIMAL_EXPONENT = 100_000
_MAX_FINDING_MESSAGE_CHARACTERS = 16_384
_TRANSPORT_UNIT = re.compile(
    r"^(?:kg|t|tonne)[*._-]?(?:km|kilometre|kilometer)$|^(?:tkm|kgkm)$"
)
_UNIT_TO_BASE: dict[str, tuple[str, Decimal]] = {
    "kg": ("mass", Decimal("1")),
    "g": ("mass", Decimal("0.001")),
    "mg": ("mass", Decimal("0.000001")),
    "t": ("mass", Decimal("1000")),
    "tonne": ("mass", Decimal("1000")),
    "lb": ("mass", Decimal("0.45359237")),
    "j": ("energy", Decimal("0.000001")),
    "kj": ("energy", Decimal("0.001")),
    "mj": ("energy", Decimal("1")),
    "gj": ("energy", Decimal("1000")),
    "wh": ("energy", Decimal("0.0036")),
    "kwh": ("energy", Decimal("3.6")),
    "mwh": ("energy", Decimal("3600")),
    "ml": ("volume", Decimal("0.000001")),
    "l": ("volume", Decimal("0.001")),
    "litre": ("volume", Decimal("0.001")),
    "liter": ("volume", Decimal("0.001")),
    "m3": ("volume", Decimal("1")),
    "m^3": ("volume", Decimal("1")),
    "m": ("length", Decimal("1")),
    "metre": ("length", Decimal("1")),
    "meter": ("length", Decimal("1")),
    "cm": ("length", Decimal("0.01")),
    "mm": ("length", Decimal("0.001")),
    "m2": ("area", Decimal("1")),
    "m^2": ("area", Decimal("1")),
    "cm2": ("area", Decimal("0.0001")),
    "cm^2": ("area", Decimal("0.0001")),
    "mm2": ("area", Decimal("0.000001")),
    "mm^2": ("area", Decimal("0.000001")),
    **{unit: ("count", Decimal("1")) for unit in _COUNT_UNITS},
}
_DATABASE_DESCRIPTOR_TERMS = {
    "agribalyse",
    "ecoinvent",
    "elcd",
    "exiobase",
    "gabi database",
    "openlca process",
    "uslci record",
    "database uuid",
    "factor id",
}
_FORBIDDEN_OUTPUT_TEXT_PATTERNS = (
    re.compile(r"\bemission[\s_-]+factors?\b", re.IGNORECASE),
    re.compile(r"\bfactor[\s_-]+(?:id|uuid)\b", re.IGNORECASE),
    re.compile(r"\blcia\b", re.IGNORECASE),
    re.compile(r"\bgwp(?:\s*100)?\b", re.IGNORECASE),
    re.compile(r"\bimpact[\s_-]+results?\b", re.IGNORECASE),
    re.compile(r"\bselected[\s_-]+(?:factor|candidate)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:database|dataset)[\s_-]+(?:record|entry|id|uuid|candidate)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:record|process|dataset)[\s_-]+(?:id|uuid)\b", re.IGNORECASE),
    re.compile(r"\b(?:ecoinvent|gabi|uslci|openlca)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:kg|g|t|tonne)\s*(?:co2e|co2-eq|co2eq)\s*(?:/|per)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:kg|g|t|tonne)\s*co2[\s_-]*(?:e|eq|equivalent)\s*(?:/|per)\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?:排放因子|生命周期影响评价|影响评价结果)"),
    re.compile(r"(?:千克|克|吨)\s*(?:二氧化碳当量|二氧化碳等效)"),
    re.compile(r"(?:数据库|数据集).{0,24}(?:记录|条目|编号|标识|uuid)", re.IGNORECASE),
    re.compile(
        r"(?:已选择|选定|选择结果|匹配结果).{0,32}"
        r"(?:数据库过程|数据库记录|排放因子|候选因子|因子)"
    ),
    re.compile(
        r"(?:数据库(?:过程|记录)?|排放因子|候选因子|因子).{0,32}"
        r"(?:选择|匹配)结果"
    ),
)
_SOURCE_SPECIFIC_DESCRIPTOR_ID = re.compile(
    r"\b(?:db|dataset|record|process)[-_:]?[0-9][A-Za-z0-9_.:-]{1,}\b",
    re.IGNORECASE,
)
_CATALOG_IDENTIFIER = re.compile(
    r"\b[A-Za-z0-9]*(?:database|dataset|registry|catalog(?:ue)?)[A-Za-z0-9]*"
    r"[-_:]"
    r"(?=[A-Za-z0-9_.:-]{1,64}\b)(?=[A-Za-z0-9_.:-]*\d)"
    r"[A-Za-z0-9_.:-]{1,64}\b",
    re.IGNORECASE,
)
_DATABASE_CONTEXT = re.compile(
    r"\b(?:database|dataset|registry|catalog(?:ue)?)\b"
    r"[\s\S]{0,96}\b(?:record|entry|candidate|id|uuid)\b",
    re.IGNORECASE,
)
_LCIA_RESULT_METRIC = re.compile(
    r"(?:\b(?:climate[\s_-]+(?:change[\s_-]+potential|"
    r"(?:change[\s_-]+)?impact(?:[\s_-]+score)?)|"
    r"global[\s_-]+warming[\s_-]+potential|carbon[\s_-]+footprint)\b|"
    r"(?:碳足迹|气候变化(?:影响|潜势)|全球变暖潜势|"
    r"温室气体排放(?:结果|影响)?))",
    re.IGNORECASE,
)
_LCIA_CATEGORY_RESULT = re.compile(
    r"(?:\b(?:acidification|eutrophication|ozone[\s_-]+depletion|"
    r"photochemical(?:[\s_-]+ozone)?|smog|resource[\s_-]+depletion|"
    r"water[\s_-]+scarcity|ecotoxicity|human[\s_-]+toxicity|"
    r"particulate[\s_-]+matter|ionising[\s_-]+radiation|"
    r"ionizing[\s_-]+radiation)\b"
    r"[\s,:;_/-]+(?:potential|impact|indicator|score|result|equivalent)\b|"
    r"(?:酸化|富营养化|臭氧消耗|光化学烟雾|资源消耗|水资源稀缺|"
    r"生态毒性|人体毒性|颗粒物|电离辐射)(?:影响|潜势|指标|结果))",
    re.IGNORECASE,
)
_LCIA_EQUIVALENT_UNIT = re.compile(
    r"(?:\b(?:kg|kilograms?|g|grams?|t|tonnes?)?\s*"
    r"(?:co2[\s_-]*(?:e|eq|equivalent)|carbon[\s_-]+dioxide[\s_-]+equivalent)\b|"
    r"(?:千克|公斤|克|吨)?\s*(?:二氧化碳当量|二氧化碳等效))",
    re.IGNORECASE,
)
_NUMERIC_TEXT = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)?(?:e[-+]?\d+)?", re.IGNORECASE)
_UUID = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_QUANTITY_FIELD = re.compile(
    r"(?:^|[._\s])(?:quantity|amount|mass|weight|volume)(?:$|[._\s])|"
    r"(?:数量|质量|重量)"
)
_QUANTITY_GAP_STATEMENT = re.compile(
    r"(?:\b(?:quantity|amount|mass(?!\s+production)|weight|volume)\b"
    r".{0,48}\b(?:unknown|missing|unavailable|undisclosed|unreported|"
    r"not\s+(?:reported|disclosed|available|provided))\b)|"
    r"(?:\b(?:no|unknown|missing|unavailable|undisclosed|unreported)\b"
    r".{0,32}\b(?:quantity|amount|mass(?!\s+production)|weight|volume)\b)|"
    r"(?:(?:数量|质量|重量).{0,24}(?:未知|未报告|未披露|缺失|不可用))|"
    r"(?:(?:未知|未报告|未披露|缺失|不可用).{0,24}(?:数量|质量|重量))",
    re.IGNORECASE,
)


def _finding(
    code: str,
    message: str,
    *targets: str,
    severity: LCIValidationSeverity = LCIValidationSeverity.ERROR,
) -> LCIValidationFinding:
    if len(message) > _MAX_FINDING_MESSAGE_CHARACTERS:
        digest = hashlib.sha256(message.encode("utf-8")).hexdigest()
        suffix = f" ... [truncated; sha256:{digest}]"
        message = message[: _MAX_FINDING_MESSAGE_CHARACTERS - len(suffix)] + suffix
    return LCIValidationFinding(
        code=code,
        severity=severity,
        target_ids=sorted(set(targets)),
        message=message,
    )


def _normal_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    return re.sub(r"\s+", " ", normalized)


def _unit_dimension(unit: str | None) -> str | None:
    if not unit:
        return None
    normalized = _normal_text(unit).replace(" ", "")
    conversion = _UNIT_TO_BASE.get(normalized)
    if conversion is not None:
        return conversion[0]
    if _TRANSPORT_UNIT.fullmatch(normalized.replace("·", "*")):
        return "transport"
    return "unknown"


def _unit_conversion(unit: str | None) -> tuple[str, Decimal] | None:
    if not unit:
        return None
    normalized = _normal_text(unit).replace(" ", "")
    conversion = _UNIT_TO_BASE.get(normalized)
    if conversion is not None:
        return conversion
    transport = normalized.replace("·", "*")
    if _TRANSPORT_UNIT.fullmatch(transport):
        scale = Decimal("1000") if transport.startswith(("t", "tonne")) else Decimal("1")
        return "transport", scale
    return None


def _decimal_is_supported(value: Decimal) -> bool:
    return value.is_finite() and (
        value.is_zero() or abs(value.adjusted()) <= _MAX_SUPPORTED_DECIMAL_EXPONENT
    )


def _contains_lcia_result_text(value: str) -> bool:
    return bool(
        _NUMERIC_TEXT.search(value)
        and (
            _LCIA_RESULT_METRIC.search(value)
            or _LCIA_EQUIVALENT_UNIT.search(value)
            or _LCIA_CATEGORY_RESULT.search(value)
        )
    )


def _mapping_contains_lcia_result(value: Mapping[str, Any]) -> bool:
    """Detect an impact result split across exchange text and quantity fields."""

    quantity = value.get("quantity")
    if not isinstance(quantity, Mapping):
        return False
    numeric_values = (
        quantity.get("value"),
        quantity.get("minimum"),
        quantity.get("maximum"),
    )
    if not any(item is not None for item in numeric_values):
        return False
    text = " ".join(
        str(value.get(field) or "")
        for field in ("name", "description")
    )
    unit = str(quantity.get("unit") or "")
    return bool(
        _LCIA_RESULT_METRIC.search(text)
        or _LCIA_EQUIVALENT_UNIT.search(text)
        or _LCIA_EQUIVALENT_UNIT.search(unit)
        or _LCIA_CATEGORY_RESULT.search(text)
    )


def scan_raw_contract_violations(payload: Any) -> list[LCIValidationFinding]:
    """Find forbidden Mapping payloads and numeric unknown sentinels before parsing."""

    findings: list[LCIValidationFinding] = []
    pending: list[tuple[Any, str, int]] = [(payload, "$", 0)]
    while pending:
        value, path, depth = pending.pop()
        if depth > _MAX_RAW_NESTING_DEPTH:
            findings.append(
                _finding(
                    "raw_payload_too_deep",
                    "provider JSON exceeds the maximum supported nesting depth",
                )
            )
            continue
        if isinstance(value, Mapping):
            normalized_keys = {_normal_text(str(key)): key for key in value}
            for normalized, original in normalized_keys.items():
                if normalized in _FORBIDDEN_OUTPUT_KEYS:
                    findings.append(
                        _finding(
                            "mapping_field_forbidden",
                            f"Phase 1 output contains forbidden field {original!r} at {path}",
                        )
                    )
            state = value.get("state")
            if state == "unknown":
                numeric_fields = {
                    key: value.get(key) for key in ("value", "minimum", "maximum")
                }
                if any(item is not None for item in numeric_fields.values()):
                    findings.append(
                        _finding(
                            "unknown_has_numeric_value",
                            f"unknown quantity carries a numeric value at {path}",
                        )
                    )
            if (
                "/exchanges/" in path
                and "exchange_id" in value
                and _mapping_contains_lcia_result(value)
            ):
                findings.append(
                    _finding(
                        "phase2_or_lcia_content_forbidden",
                        "Phase 1 exchange encodes a numeric LCIA result across "
                        f"structured fields at {path}",
                    )
                )
            if (
                "/exchanges/" in path
                and value.get("flow_category") == FlowCategory.DIRECT_EMISSION.value
                and value.get("system_boundary_role") != BoundaryRole.OUTPUT.value
            ):
                findings.append(
                    _finding(
                        "direct_emission_direction_invalid",
                        "direct_emission must be an output-boundary exchange",
                        str(value.get("exchange_id") or ""),
                    )
                )
            pending.extend(
                (child, f"{path}/{key}", depth + 1)
                for key, child in reversed(list(value.items()))
            )
        elif isinstance(value, list):
            pending.extend(
                (child, f"{path}/{index}", depth + 1)
                for index, child in reversed(list(enumerate(value)))
            )
        elif isinstance(value, str):
            normalized_value = unicodedata.normalize("NFKC", value)
            descriptor_field = path.rsplit("/", maxsplit=1)[-1]
            if "/activity_descriptors/" in path and descriptor_field in {
                "activity",
                "reference_flow",
                "geography",
                "temporal_scope",
                "technology",
                "boundary",
            } and (
                _UUID.search(normalized_value)
                or _SOURCE_SPECIFIC_DESCRIPTOR_ID.search(normalized_value)
                or _CATALOG_IDENTIFIER.search(normalized_value)
                or _DATABASE_CONTEXT.search(normalized_value)
                or any(
                    term in _normal_text(normalized_value)
                    for term in _DATABASE_DESCRIPTOR_TERMS
                )
                or any(
                    pattern.search(normalized_value)
                    for pattern in _FORBIDDEN_OUTPUT_TEXT_PATTERNS
                )
                or _contains_lcia_result_text(normalized_value)
            ):
                findings.append(
                    _finding(
                        "activity_descriptor_not_source_neutral",
                        f"activity descriptor contains a database-specific record at {path}",
                    )
                )
            if any(
                pattern.search(normalized_value)
                for pattern in _FORBIDDEN_OUTPUT_TEXT_PATTERNS
            ) or _contains_lcia_result_text(normalized_value):
                findings.append(
                    _finding(
                        "phase2_or_lcia_content_forbidden",
                        f"Phase 1 output contains Mapping, factor, or LCIA content at {path}",
                    )
                )

    return _deduplicate(findings)


def validate_foreground_lci_candidate(
    *,
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    answer_id: str,
    product_structure: list[ProductStructureNode],
    foreground_processes: list[ForegroundProcessNode],
    exchanges: list[InventoryExchange],
    relations: list[LCIRelation],
    evidence_and_uncertainty: EvidenceAndUncertainty,
    activity_descriptors: list[ActivityDescriptor],
    initial_findings: Iterable[LCIValidationFinding] = (),
) -> tuple[list[LCIValidationFinding], ForegroundLCIAnswer | None]:
    """Validate a complete candidate without consulting Gold or factor registries."""

    findings = list(initial_findings)
    if task.case_id != evidence.case_id:
        findings.append(
            _finding(
                "evidence_case_mismatch",
                "frozen evidence case_id does not match the task",
                task.case_id,
                evidence.case_id,
            )
        )

    groups = _object_groups(
        product_structure, foreground_processes, exchanges, activity_descriptors
    )
    findings.extend(_duplicate_id_findings(groups, relations))
    findings.extend(_relation_findings(groups, relations))
    findings.extend(_product_graph_findings(product_structure, relations))
    findings.extend(
        _process_graph_findings(
            foreground_processes,
            exchanges,
            relations,
            evidence_and_uncertainty,
        )
    )
    findings.extend(
        _orphan_findings(
            groups,
            relations,
            product_structure,
            foreground_processes,
            exchanges,
        )
    )
    findings.extend(_semantic_duplicate_findings(groups, relations))
    findings.extend(_unit_findings(exchanges))
    findings.extend(
        _functional_unit_findings(task, foreground_processes, exchanges, relations)
    )
    findings.extend(
        _functional_system_connectivity_findings(
            product_structure,
            foreground_processes,
            exchanges,
            relations,
        )
    )
    findings.extend(_boundary_findings(groups, relations, activity_descriptors))
    findings.extend(_task_boundary_stage_findings(task, foreground_processes))
    findings.extend(_descriptor_source_neutrality_findings(activity_descriptors))
    findings.extend(
        _task_policy_findings(
            task,
            groups,
            evidence_and_uncertainty,
            activity_descriptors,
        )
    )
    findings.extend(
        _terminal_stop_findings(
            product_structure,
            foreground_processes,
            exchanges,
            relations,
            evidence_and_uncertainty,
        )
    )
    findings.extend(
        _evidence_findings(
            task,
            groups,
            relations,
            evidence,
            evidence_and_uncertainty,
        )
    )
    findings.extend(
        _disclosed_evidence_findings(
            evidence,
            foreground_processes,
            exchanges,
            evidence_and_uncertainty,
        )
    )
    findings.extend(
        _pointer_findings(
            product_structure,
            foreground_processes,
            exchanges,
            activity_descriptors,
            relations,
        )
    )
    findings = _deduplicate(findings)

    if any(item.severity == LCIValidationSeverity.ERROR for item in findings):
        return findings, None

    try:
        answer = ForegroundLCIAnswer(
            case_id=task.case_id,
            answer_id=answer_id,
            product_structure=product_structure,
            foreground_processes=foreground_processes,
            exchanges=exchanges,
            relations=relations,
            evidence_and_uncertainty=evidence_and_uncertainty,
            activity_descriptors=activity_descriptors,
        )
    except ValidationError as exc:
        findings.append(
            _finding(
                "aggregate_contract_violation",
                "candidate fails the canonical ForegroundLCIAnswer contract: "
                + _compact_validation_error(exc),
            )
        )
        return _deduplicate(findings), None
    return findings, answer


def _object_groups(
    product_structure: list[ProductStructureNode],
    foreground_processes: list[ForegroundProcessNode],
    exchanges: list[InventoryExchange],
    activity_descriptors: list[ActivityDescriptor],
) -> dict[str, list[tuple[str, Any]]]:
    return {
        "product_structure": [(item.node_id, item) for item in product_structure],
        "foreground_process": [(item.node_id, item) for item in foreground_processes],
        "exchange": [(item.exchange_id, item) for item in exchanges],
        "activity_descriptor": [
            (item.descriptor_id, item) for item in activity_descriptors
        ],
    }


def _first_index(groups: dict[str, list[tuple[str, Any]]]) -> dict[str, tuple[str, Any]]:
    index: dict[str, tuple[str, Any]] = {}
    for class_name, items in groups.items():
        for identifier, item in items:
            index.setdefault(identifier, (class_name, item))
    return index


def _duplicate_id_findings(
    groups: dict[str, list[tuple[str, Any]]], relations: list[LCIRelation]
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    identifiers = [identifier for items in groups.values() for identifier, _ in items]
    for identifier, count in Counter(identifiers).items():
        if count > 1:
            findings.append(
                _finding(
                    "duplicate_node_id",
                    f"A/B/C/F object ID occurs {count} times",
                    identifier,
                )
            )
    for relation_id, count in Counter(item.relation_id for item in relations).items():
        if count > 1:
            findings.append(
                _finding(
                    "duplicate_relation_id",
                    f"relation ID occurs {count} times",
                    relation_id,
                )
            )
    relation_keys = Counter(
        (item.relation_type, item.subject_id, item.object_id) for item in relations
    )
    for (relation_type, subject_id, object_id), count in relation_keys.items():
        if count > 1:
            findings.append(
                _finding(
                    "duplicate_relation",
                    f"{relation_type.value} edge occurs {count} times",
                    subject_id,
                    object_id,
                )
            )
    return findings


def _relation_findings(
    groups: dict[str, list[tuple[str, Any]]], relations: list[LCIRelation]
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    index = _first_index(groups)
    input_pairs: set[tuple[str, str]] = set()
    specialist_pairs: set[tuple[str, str]] = set()
    for relation in relations:
        if relation.relation_id != make_relation_id(
            relation.relation_type.value, relation.subject_id, relation.object_id
        ):
            findings.append(
                _finding(
                    "unstable_relation_id",
                    "relation_id is not the deterministic ID for its endpoints",
                    relation.relation_id,
                )
            )
        subject = index.get(relation.subject_id)
        target = index.get(relation.object_id)
        if subject is None or target is None:
            findings.append(
                _finding(
                    "illegal_relation_endpoint",
                    "relation references an unknown endpoint",
                    relation.subject_id,
                    relation.object_id,
                )
            )
            continue
        subject_class, subject_obj = subject
        target_class, target_obj = target
        relation_type = relation.relation_type
        valid = False
        if relation_type == RelationType.COMPONENT_OF:
            valid = (
                subject_class == target_class == "product_structure"
                and subject_obj.node_type
                in {ProductStructureKind.SUBSYSTEM, ProductStructureKind.COMPONENT}
                and target_obj.node_type != ProductStructureKind.MATERIAL
            )
        elif relation_type == RelationType.MATERIAL_OF:
            valid = (
                subject_class == target_class == "product_structure"
                and subject_obj.node_type == ProductStructureKind.MATERIAL
                and target_obj.node_type != ProductStructureKind.MATERIAL
            )
        elif relation_type in {RelationType.INPUT_TO, RelationType.OUTPUT_OF}:
            valid = subject_class == "exchange" and target_class == "foreground_process"
            if relation_type == RelationType.INPUT_TO:
                input_pairs.add((relation.subject_id, relation.object_id))
        elif relation_type == RelationType.TRANSPORTED_BY:
            valid = (
                subject_class == "exchange"
                and target_class == "foreground_process"
                and not isinstance(subject_obj, TransportExchange)
                and target_obj.role == ProcessRole.TRANSPORT
            )
            specialist_pairs.add((relation.subject_id, relation.object_id))
        elif relation_type == RelationType.TREATED_BY:
            valid = (
                subject_class == "exchange"
                and target_class == "foreground_process"
                and isinstance(subject_obj, WasteExchange)
                and target_obj.role == ProcessRole.TREATMENT
            )
            specialist_pairs.add((relation.subject_id, relation.object_id))
        elif relation_type == RelationType.DERIVED_FROM:
            valid = (
                subject_class == "product_structure"
                and target_class == "exchange"
                and isinstance(target_obj, MaterialExchange)
            )
        elif relation_type == RelationType.EQUIVALENT_TO:
            valid = subject_class == target_class and _equivalent_objects_compatible(
                subject_obj, target_obj
            )
        if not valid:
            findings.append(
                _finding(
                    "illegal_relation",
                    f"{relation_type.value} has incompatible endpoint types",
                    relation.subject_id,
                    relation.object_id,
                )
            )
    for exchange_id, process_id in sorted(input_pairs & specialist_pairs):
        findings.append(
            _finding(
                "mutually_exclusive_relations",
                "input_to cannot duplicate transported_by or treated_by for one pair",
                exchange_id,
                process_id,
            )
        )
    return findings


def _equivalent_objects_compatible(subject: Any, target: Any) -> bool:
    if isinstance(subject, ProductStructureNode) and isinstance(
        target, ProductStructureNode
    ):
        return subject.node_type == target.node_type
    if isinstance(subject, ForegroundProcessNode) and isinstance(
        target, ForegroundProcessNode
    ):
        return subject.role == target.role
    if isinstance(subject, InventoryExchange) and isinstance(
        target, InventoryExchange
    ):
        if (
            subject.exchange_type != target.exchange_type
            or subject.flow_category != target.flow_category
        ):
            return False
        subject_dimension = _unit_dimension(subject.quantity.unit)
        target_dimension = _unit_dimension(target.quantity.unit)
        if subject_dimension is None or target_dimension is None:
            return subject_dimension == target_dimension
        if "unknown" in {subject_dimension, target_dimension}:
            return _normal_text(subject.quantity.unit or "") == _normal_text(
                target.quantity.unit or ""
            )
        return subject_dimension == target_dimension
    return isinstance(subject, ActivityDescriptor) and isinstance(
        target, ActivityDescriptor
    )


def _product_graph_findings(
    nodes: list[ProductStructureNode], relations: list[LCIRelation]
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    node_ids = {item.node_id for item in nodes}
    roots = {
        item.node_id
        for item in nodes
        if item.node_type == ProductStructureKind.PRODUCT
    }
    if not roots:
        findings.append(_finding("missing_product_root", "product_structure has no product root"))
    elif len(roots) > 1:
        findings.append(
            _finding(
                "multiple_product_roots",
                "product_structure must contain exactly one product root",
                *sorted(roots),
            )
        )
    parents: dict[str, set[str]] = defaultdict(set)
    for relation in relations:
        if (
            relation.relation_type in {RelationType.COMPONENT_OF, RelationType.MATERIAL_OF}
            and relation.subject_id in node_ids
            and relation.object_id in node_ids
        ):
            parents[relation.subject_id].add(relation.object_id)

    for cycle in _directed_cycles(node_ids, parents):
        findings.append(
            _finding(
                "product_structure_cycle",
                "physical product hierarchy contains a cycle",
                *sorted(cycle),
            )
        )
    for node in nodes:
        if node.node_id not in roots and not _reaches_any_root(node.node_id, parents, roots):
            findings.append(
                _finding(
                    "orphan_product_structure_node",
                    "non-root structure node is not connected to a product root",
                    node.node_id,
                )
            )
    return findings


def _reaches_any_root(
    start: str, parents: dict[str, set[str]], roots: set[str]
) -> bool:
    pending = [start]
    seen: set[str] = set()
    while pending:
        node_id = pending.pop()
        if node_id in roots:
            return True
        if node_id in seen:
            continue
        seen.add(node_id)
        pending.extend(parents.get(node_id, set()))
    return False


def _process_graph_findings(
    processes: list[ForegroundProcessNode],
    exchanges: list[InventoryExchange],
    relations: list[LCIRelation],
    evidence_and_uncertainty: EvidenceAndUncertainty,
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    process_ids = {item.node_id for item in processes}
    exchange_ids = {item.exchange_id for item in exchanges}
    producers: dict[str, set[str]] = defaultdict(set)
    consumers: dict[str, set[str]] = defaultdict(set)
    for relation in relations:
        if relation.subject_id not in exchange_ids or relation.object_id not in process_ids:
            continue
        if relation.relation_type == RelationType.OUTPUT_OF:
            producers[relation.subject_id].add(relation.object_id)
        elif relation.relation_type in {
            RelationType.INPUT_TO,
            RelationType.TRANSPORTED_BY,
            RelationType.TREATED_BY,
        }:
            consumers[relation.subject_id].add(relation.object_id)
    graph: dict[str, set[str]] = defaultdict(set)
    for exchange_id in exchange_ids:
        for producer in producers.get(exchange_id, set()):
            graph[producer].update(consumers.get(exchange_id, set()))

    cycles = _directed_cycles(process_ids, graph)
    boundary_records = [
        item
        for item in evidence_and_uncertainty.assumptions_or_unknowns
        if item.record_type == UncertaintyRecordType.BOUNDARY_DECISION
    ]
    for cycle in cycles:
        documented = any(set(record.affected_object_ids) & cycle for record in boundary_records)
        finding = _finding(
            "documented_process_cycle" if documented else "undocumented_process_cycle",
            (
                "foreground process cycle is documented by a boundary decision"
                if documented
                else "foreground process cycle requires an explicit boundary decision"
            ),
            *sorted(cycle),
            severity=(
                LCIValidationSeverity.WARNING
                if documented
                else LCIValidationSeverity.ERROR
            ),
        )
        findings.append(finding)
    return findings


def _directed_cycles(nodes: set[str], graph: dict[str, set[str]]) -> list[set[str]]:
    color: dict[str, int] = {node: 0 for node in nodes}
    parent: dict[str, str | None] = {}
    cycles: set[frozenset[str]] = set()
    for start in sorted(nodes):
        if color[start] != 0:
            continue
        color[start] = 1
        parent[start] = None
        stack: list[tuple[str, Any]] = [
            (start, iter(sorted(graph.get(start, set()) & nodes)))
        ]
        while stack:
            node, children = stack[-1]
            try:
                child = next(children)
            except StopIteration:
                color[node] = 2
                stack.pop()
                continue
            if color[child] == 0:
                color[child] = 1
                parent[child] = node
                stack.append((child, iter(sorted(graph.get(child, set()) & nodes))))
                continue
            if color[child] != 1:
                continue
            cycle = {child, node}
            cursor = node
            while cursor != child:
                parent_id = parent.get(cursor)
                if parent_id is None:
                    break
                cursor = parent_id
                cycle.add(cursor)
            cycles.add(frozenset(cycle))
    return [set(cycle) for cycle in sorted(cycles, key=lambda item: tuple(sorted(item)))]


def _orphan_findings(
    groups: dict[str, list[tuple[str, Any]]],
    relations: list[LCIRelation],
    product_structure: list[ProductStructureNode],
    processes: list[ForegroundProcessNode],
    exchanges: list[InventoryExchange],
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    relation_endpoints = {
        endpoint
        for relation in relations
        for endpoint in (relation.subject_id, relation.object_id)
    }
    retained_ids = {
        item.retained_exchange_id
        for item in product_structure
        if item.retained_exchange_id is not None
    }
    for process in processes:
        if process.node_id not in relation_endpoints:
            findings.append(
                _finding(
                    "orphan_foreground_process",
                    "foreground process has no inventory relation",
                    process.node_id,
                )
            )
    for exchange in exchanges:
        if (
            exchange.exchange_id not in relation_endpoints
            and exchange.exchange_id not in retained_ids
            and exchange.future_activity_descriptor_id is None
        ):
            findings.append(
                _finding(
                    "orphan_exchange",
                    "inventory exchange has no process, structure, or boundary-descriptor link",
                    exchange.exchange_id,
                )
            )
    exchange_ids = {item.exchange_id for item in exchanges}
    for descriptor_id, descriptor in groups["activity_descriptor"]:
        if descriptor.source_exchange_id not in exchange_ids:
            findings.append(
                _finding(
                    "orphan_activity_descriptor",
                    "activity descriptor source exchange does not exist",
                    descriptor_id,
                )
            )
    return findings


def _semantic_duplicate_findings(
    groups: dict[str, list[tuple[str, Any]]], relations: list[LCIRelation]
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    equivalent_pairs = {
        frozenset((item.subject_id, item.object_id))
        for item in relations
        if item.relation_type == RelationType.EQUIVALENT_TO
    }
    relation_context: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for relation in relations:
        relation_context[relation.subject_id].append(
            (relation.relation_type.value, relation.object_id)
        )
        relation_context[relation.object_id].append(
            (f"reverse:{relation.relation_type.value}", relation.subject_id)
        )

    signatures: dict[tuple[Any, ...], list[str]] = defaultdict(list)
    for identifier, node in groups["product_structure"]:
        parents = sorted(
            target
            for relation_type, target in relation_context[identifier]
            if relation_type in {"component_of", "material_of"}
        )
        signatures[
            ("A", node.node_type.value, _normal_text(node.name), tuple(parents))
        ].append(identifier)
    for identifier, process in groups["foreground_process"]:
        endpoints = sorted(
            edge
            for edge in relation_context[identifier]
            if "equivalent_to" not in edge[0]
        )
        signatures[
            (
                "B",
                process.role.value,
                _normal_text(process.stage),
                _normal_text(process.name),
                _normal_text(process.geography or ""),
                _normal_text(process.technology or ""),
                tuple(endpoints),
            )
        ].append(identifier)
    for identifier, exchange in groups["exchange"]:
        endpoints = sorted(relation_context[identifier])
        signatures[
            (
                "C",
                exchange.exchange_type,
                exchange.flow_category.value,
                _normal_text(exchange.name),
                exchange.system_boundary_role.value,
                exchange.quantity.state.value,
                _normal_text(exchange.quantity.unit or ""),
                tuple(endpoints),
            )
        ].append(identifier)
    for signature, identifiers in signatures.items():
        if len(identifiers) < 2:
            continue
        if all(
            frozenset((left, right)) in equivalent_pairs
            for index, left in enumerate(identifiers)
            for right in identifiers[index + 1 :]
        ):
            continue
        findings.append(
            _finding(
                "duplicate_semantic_node",
                f"multiple {signature[0]} objects share one accounting identity",
                *identifiers,
            )
        )
    return findings


def _unit_findings(exchanges: list[InventoryExchange]) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    for exchange in exchanges:
        if exchange.quantity.state not in {QuantityStatus.POINT, QuantityStatus.RANGE}:
            continue
        numeric_values = (
            exchange.quantity.value,
            exchange.quantity.minimum,
            exchange.quantity.maximum,
        )
        if any(
            value is not None and not _decimal_is_supported(value)
            for value in numeric_values
        ):
            findings.append(
                _finding(
                    "quantity_out_of_supported_range",
                    "exchange quantity exceeds the deterministic numeric range",
                    exchange.exchange_id,
                )
            )
            continue
        dimension = _unit_dimension(exchange.quantity.unit)
        allowed: set[str]
        if isinstance(exchange, EnergyExchange):
            allowed = {"energy"}
        elif isinstance(exchange, WaterExchange):
            allowed = {"mass", "volume"}
        elif isinstance(exchange, TransportExchange):
            allowed = {"transport"}
        elif isinstance(exchange, (MaterialExchange, WasteExchange)):
            allowed = {"mass", "volume", "length", "area", "count"}
        else:
            allowed = {"mass", "volume", "length", "area", "count"}
        if dimension not in allowed:
            findings.append(
                _finding(
                    "incompatible_exchange_unit",
                    f"{exchange.exchange_type} exchange uses incompatible unit "
                    f"{exchange.quantity.unit!r}",
                    exchange.exchange_id,
                )
            )
    return findings


def _functional_unit_findings(
    task: ForegroundLCITask,
    processes: list[ForegroundProcessNode],
    exchanges: list[InventoryExchange],
    relations: list[LCIRelation],
) -> list[LCIValidationFinding]:
    """Require one produced boundary reference product normalized to the task FU."""

    # Product-structure stage validation intentionally has no inventory yet.
    if not processes and not exchanges:
        return []

    findings: list[LCIValidationFinding] = []
    reference_products = [
        exchange
        for exchange in exchanges
        if isinstance(exchange, MaterialExchange)
        and exchange.flow_category == FlowCategory.REFERENCE_PRODUCT
        and exchange.system_boundary_role == BoundaryRole.OUTPUT
    ]
    if not reference_products:
        return [
            _finding(
                "missing_reference_product_output",
                "foreground LCI requires one output-boundary reference product "
                "normalized to the functional unit",
            )
        ]
    if len(reference_products) > 1:
        findings.append(
            _finding(
                "multiple_reference_product_outputs",
                "foreground LCI must identify exactly one functional-unit reference "
                "product; other valuable outputs are co-products",
                *(exchange.exchange_id for exchange in reference_products),
            )
        )

    output_pairs = {
        (relation.subject_id, relation.object_id)
        for relation in relations
        if relation.relation_type == RelationType.OUTPUT_OF
    }
    process_index = {process.node_id: process for process in processes}
    for exchange in reference_products:
        producers = sorted(
            process_id
            for exchange_id, process_id in output_pairs
            if exchange_id == exchange.exchange_id and process_id in process_index
        )
        if len(producers) != 1:
            findings.append(
                _finding(
                    "reference_product_producer_mismatch",
                    "reference product requires exactly one foreground output_of producer",
                    exchange.exchange_id,
                    *producers,
                )
            )
        elif (
            process_index[producers[0]].reference_output_exchange_id
            != exchange.exchange_id
        ):
            findings.append(
                _finding(
                    "reference_output_pointer_missing",
                    "the producing foreground process must identify the functional-unit "
                    "reference output",
                    exchange.exchange_id,
                    producers[0],
                )
            )

        quantity = exchange.quantity
        if quantity.state != QuantityStatus.POINT or quantity.value is None:
            findings.append(
                _finding(
                    "functional_unit_quantity_mismatch",
                    "the functional-unit reference product requires an exact point quantity",
                    exchange.exchange_id,
                )
            )
            continue
        if not _decimal_is_supported(quantity.value):
            continue

        expected_value = Decimal(str(task.functional_unit.amount))
        if not _decimal_is_supported(expected_value):
            findings.append(
                _finding(
                    "functional_unit_quantity_mismatch",
                    "task functional-unit amount exceeds the deterministic numeric range",
                    exchange.exchange_id,
                )
            )
            continue

        expected_conversion = _unit_conversion(task.functional_unit.unit)
        actual_conversion = _unit_conversion(quantity.unit)
        if expected_conversion is None or actual_conversion is None:
            units_match = _normal_text(task.functional_unit.unit).replace(
                " ", ""
            ) == _normal_text(quantity.unit or "").replace(" ", "")
            if not units_match:
                findings.append(
                    _finding(
                        "functional_unit_unit_mismatch",
                        "reference-product unit is not compatible with the task functional unit",
                        exchange.exchange_id,
                    )
                )
                continue
            expected_amount = expected_value
            actual_amount = quantity.value
        else:
            expected_dimension, expected_scale = expected_conversion
            actual_dimension, actual_scale = actual_conversion
            if expected_dimension != actual_dimension:
                findings.append(
                    _finding(
                        "functional_unit_unit_mismatch",
                        "reference-product unit dimension differs from the task functional unit",
                        exchange.exchange_id,
                    )
                )
                continue
            expected_amount = expected_value * expected_scale
            actual_amount = quantity.value * actual_scale

        tolerance = max(Decimal("1e-12"), abs(expected_amount) * Decimal("1e-9"))
        if abs(actual_amount - expected_amount) > tolerance:
            findings.append(
                _finding(
                    "functional_unit_quantity_mismatch",
                    "reference-product quantity is not normalized to the task functional unit",
                    exchange.exchange_id,
                )
            )
    return findings


def _functional_system_connectivity_findings(
    product_structure: list[ProductStructureNode],
    processes: list[ForegroundProcessNode],
    exchanges: list[InventoryExchange],
    relations: list[LCIRelation],
) -> list[LCIValidationFinding]:
    """Require A and the complete B/C graph to serve the one reference output."""

    if not processes and not exchanges:
        return []
    reference_ids = {
        exchange.exchange_id
        for exchange in exchanges
        if isinstance(exchange, MaterialExchange)
        and exchange.flow_category == FlowCategory.REFERENCE_PRODUCT
        and exchange.system_boundary_role == BoundaryRole.OUTPUT
    }
    roots = {
        node.node_id
        for node in product_structure
        if node.node_type == ProductStructureKind.PRODUCT
    }
    if len(reference_ids) != 1 or len(roots) != 1:
        return []

    reference_id = next(iter(reference_ids))
    root_id = next(iter(roots))
    has_bridge = any(
        relation.relation_type == RelationType.DERIVED_FROM
        and relation.subject_id == root_id
        and relation.object_id == reference_id
        for relation in relations
    )
    findings: list[LCIValidationFinding] = []
    if not has_bridge:
        findings.append(
            _finding(
                "missing_product_inventory_bridge",
                "the product root must be linked by derived_from to the "
                "functional-unit reference-product exchange",
                root_id,
                reference_id,
            )
        )

    process_ids = {item.node_id for item in processes}
    exchange_ids = {item.exchange_id for item in exchanges}
    graph_nodes = process_ids | exchange_ids
    graph: dict[str, set[str]] = defaultdict(set)
    for relation in relations:
        subject_id = relation.subject_id
        object_id = relation.object_id
        if subject_id not in graph_nodes or object_id not in graph_nodes:
            continue
        if relation.relation_type not in {
            RelationType.INPUT_TO,
            RelationType.OUTPUT_OF,
            RelationType.TRANSPORTED_BY,
            RelationType.TREATED_BY,
            RelationType.EQUIVALENT_TO,
        }:
            continue
        graph[subject_id].add(object_id)
        graph[object_id].add(subject_id)

    reachable: set[str] = set()
    pending = [reference_id]
    while pending:
        node_id = pending.pop()
        if node_id in reachable:
            continue
        reachable.add(node_id)
        pending.extend(graph.get(node_id, set()) - reachable)

    disconnected_processes = sorted(process_ids - reachable)
    if disconnected_processes:
        findings.append(
            _finding(
                "disconnected_foreground_process_subgraph",
                "foreground processes must belong to the functional-unit product system",
                *disconnected_processes,
            )
        )
    disconnected_exchanges = sorted(exchange_ids - reachable)
    if disconnected_exchanges:
        findings.append(
            _finding(
                "disconnected_inventory_exchange_subgraph",
                "inventory exchanges must belong to the functional-unit product system",
                *disconnected_exchanges,
            )
        )
    return findings


def _boundary_findings(
    groups: dict[str, list[tuple[str, Any]]],
    relations: list[LCIRelation],
    descriptors: list[ActivityDescriptor],
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    exchanges = {identifier: item for identifier, item in groups["exchange"]}
    descriptor_index = {item.descriptor_id: item for item in descriptors}
    producers: Counter[str] = Counter()
    consumers: Counter[str] = Counter()
    for relation in relations:
        exchange = exchanges.get(relation.subject_id)
        if exchange is None:
            continue
        if relation.relation_type == RelationType.OUTPUT_OF:
            producers[exchange.exchange_id] += 1
        elif relation.relation_type in {
            RelationType.INPUT_TO,
            RelationType.TRANSPORTED_BY,
            RelationType.TREATED_BY,
        }:
            consumers[exchange.exchange_id] += 1
        if (
            exchange.system_boundary_role == BoundaryRole.INPUT
            and relation.relation_type == RelationType.OUTPUT_OF
        ):
            findings.append(
                _finding(
                    "boundary_conflict",
                    "input boundary exchange cannot be produced by a foreground process",
                    exchange.exchange_id,
                    relation.object_id,
                )
            )
        if (
            exchange.system_boundary_role == BoundaryRole.OUTPUT
            and relation.relation_type
            in {RelationType.INPUT_TO, RelationType.TRANSPORTED_BY, RelationType.TREATED_BY}
        ):
            findings.append(
                _finding(
                    "boundary_conflict",
                    "output boundary exchange cannot feed a downstream foreground process",
                    exchange.exchange_id,
                    relation.object_id,
                )
            )
    for exchange in exchanges.values():
        if exchange.system_boundary_role == BoundaryRole.NOT_APPLICABLE:
            findings.append(
                _finding(
                    "exchange_boundary_role_not_applicable",
                    "inventory exchanges must declare input, output, or internal "
                    "boundary direction",
                    exchange.exchange_id,
                )
            )
        if (
            exchange.flow_category == FlowCategory.DIRECT_EMISSION
            and exchange.system_boundary_role != BoundaryRole.OUTPUT
        ):
            findings.append(
                _finding(
                    "direct_emission_direction_invalid",
                    "direct_emission must be an output-boundary exchange",
                    exchange.exchange_id,
                )
            )
        if producers[exchange.exchange_id] > 1:
            findings.append(
                _finding(
                    "multiple_exchange_producers",
                    "one exchange ledger entry cannot be output by multiple foreground processes",
                    exchange.exchange_id,
                )
            )
        if consumers[exchange.exchange_id] > 1:
            findings.append(
                _finding(
                    "multiple_exchange_consumers",
                    "one exchange ledger entry cannot feed multiple foreground processes",
                    exchange.exchange_id,
                )
            )
        if (
            exchange.system_boundary_role == BoundaryRole.INPUT
            and consumers[exchange.exchange_id] == 0
        ):
            findings.append(
                _finding(
                    "boundary_exchange_endpoint_missing",
                    "input boundary exchange does not feed a foreground process",
                    exchange.exchange_id,
                )
            )
        if (
            exchange.system_boundary_role == BoundaryRole.OUTPUT
            and producers[exchange.exchange_id] == 0
        ):
            findings.append(
                _finding(
                    "boundary_exchange_endpoint_missing",
                    "output boundary exchange is not produced by a foreground process",
                    exchange.exchange_id,
                )
            )
        if exchange.system_boundary_role == BoundaryRole.INTERNAL and (
            producers[exchange.exchange_id] == 0 or consumers[exchange.exchange_id] == 0
        ):
            findings.append(
                _finding(
                    "internal_exchange_endpoint_missing",
                    "internal exchange requires both a foreground producer and consumer",
                    exchange.exchange_id,
                )
            )
        descriptor_id = exchange.future_activity_descriptor_id
        if descriptor_id is None:
            continue
        descriptor = descriptor_index.get(descriptor_id)
        if exchange.system_boundary_role not in {BoundaryRole.INPUT, BoundaryRole.OUTPUT}:
            findings.append(
                _finding(
                    "boundary_descriptor_conflict",
                    "only boundary-crossing exchanges may reference activity descriptors",
                    exchange.exchange_id,
                )
            )
        if descriptor is None or descriptor.source_exchange_id != exchange.exchange_id:
            findings.append(
                _finding(
                    "boundary_descriptor_conflict",
                    "exchange and activity descriptor pointers are not reciprocal",
                    exchange.exchange_id,
                    descriptor_id,
                )
            )
    return findings


def _task_boundary_stage_findings(
    task: ForegroundLCITask,
    processes: list[ForegroundProcessNode],
) -> list[LCIValidationFinding]:
    """Enforce explicit stage scope and the well-defined cradle-to-gate end."""

    boundary_text = _normal_text(task.system_boundary)
    boundary_words = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", boundary_text)
    cradle_to_gate = bool(
        re.search(
            r"\bcradle\s+to\s+(?:the\s+)?(?:(?:factory|plant)\s+)?gate\b",
            boundary_words,
        )
        or re.search(r"(?:从)?摇篮.*?(?:工厂)?大门", boundary_text)
    )
    gate_to_gate = bool(
        re.search(
            r"\b(?:(?:factory|plant)\s+)?gate\s+to\s+(?:the\s+)?"
            r"(?:(?:factory|plant)\s+)?gate\b",
            boundary_words,
        )
        or "门到门" in boundary_text
        or bool(re.search(r"(?:工厂)?大门.*?(?:工厂)?大门", boundary_text))
    )
    if not (cradle_to_gate or gate_to_gate):
        return []

    findings: list[LCIValidationFinding] = []
    use_stage = re.compile(
        r"\b(?:consumer[\s_-]+use|use[\s_-]+phase|product[\s_-]+use|operation[\s_-]+phase)\b|使用阶段",
        re.IGNORECASE,
    )
    post_gate_stage = re.compile(
        r"\b(?:end[\s_-]*(?:of[\s_-]*)?life|eol|grave|post[\s_-]*consumer|"
        r"consumer[\s_-]+(?:disposal|recycling|collection)|"
        r"product[\s_-]+(?:disposal|recycling|distribution)|"
        r"finished[\s_-]+product[\s_-]+(?:distribution|delivery)|"
        r"(?:downstream|post[\s_-]*gate|retail|customer)[\s_-]+"
        r"(?:distribution|delivery|transport|sale)|decommissioning)\b|"
        r"(?:产品使用|报废|寿命终止|消费后|下游分销|零售配送)",
        re.IGNORECASE,
    )
    included_stages = {_normal_text(item) for item in task.included_lifecycle_stages}
    excluded_stages = {_normal_text(item) for item in task.excluded_lifecycle_stages}

    def matches_declared_stage(stage: str, declared: set[str]) -> bool:
        return _normal_text(stage) in declared

    for process in processes:
        stage_text = f"{process.name} {process.stage}"
        is_explicitly_included = matches_declared_stage(
            process.stage, included_stages
        )
        outside_downstream = (
            cradle_to_gate
            and (
                process.role == ProcessRole.USE
                or use_stage.search(stage_text)
                or post_gate_stage.search(stage_text)
            )
        )
        outside_declared_scope = matches_declared_stage(
            process.stage, excluded_stages
        ) or (
            bool(included_stages)
            and not is_explicitly_included
        )
        if outside_downstream or outside_declared_scope:
            findings.append(
                _finding(
                    "process_outside_task_boundary",
                    "foreground process is outside the declared gate-bounded task",
                    process.node_id,
                )
            )
    return findings


def _descriptor_source_neutrality_findings(
    descriptors: list[ActivityDescriptor],
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    for descriptor in descriptors:
        text = " ".join(
            filter(
                None,
                (
                    descriptor.activity,
                    descriptor.reference_flow,
                    descriptor.geography,
                    descriptor.temporal_scope,
                    descriptor.technology,
                    descriptor.boundary,
                ),
            )
        )
        normalized = _normal_text(text)
        if (
            _UUID.search(text)
            or _SOURCE_SPECIFIC_DESCRIPTOR_ID.search(text)
            or _CATALOG_IDENTIFIER.search(text)
            or _DATABASE_CONTEXT.search(text)
            or any(pattern.search(text) for pattern in _FORBIDDEN_OUTPUT_TEXT_PATTERNS)
            or _contains_lcia_result_text(text)
            or any(term in normalized for term in _DATABASE_DESCRIPTOR_TERMS)
        ):
            findings.append(
                _finding(
                    "activity_descriptor_not_source_neutral",
                    "activity descriptor contains a database-specific record or identifier",
                    descriptor.descriptor_id,
                )
            )
    return findings


def _terminal_stop_findings(
    product_structure: list[ProductStructureNode],
    processes: list[ForegroundProcessNode],
    exchanges: list[InventoryExchange],
    relations: list[LCIRelation],
    evidence_and_uncertainty: EvidenceAndUncertainty,
) -> list[LCIValidationFinding]:
    """Require every terminal physical and foreground-process branch to explain its stop."""

    findings: list[LCIValidationFinding] = []
    records = {
        record.record_id: record
        for record in evidence_and_uncertainty.assumptions_or_unknowns
    }
    budget_targets = {
        target_id
        for record in records.values()
        if record.record_type == UncertaintyRecordType.BUDGET_INTERRUPTION
        for target_id in record.affected_object_ids
    }
    structure_parents_with_children = {
        relation.object_id
        for relation in relations
        if relation.relation_type
        in {RelationType.COMPONENT_OF, RelationType.MATERIAL_OF}
    }
    for node in product_structure:
        if node.node_id in structure_parents_with_children:
            continue
        valid_stop = any(
            stop_id in records
            and records[stop_id].record_type == UncertaintyRecordType.STRUCTURE_STOP
            and node.node_id in records[stop_id].affected_object_ids
            for stop_id in node.stop_decision_ids
        )
        if not valid_stop:
            findings.append(
                _finding(
                    (
                        "structure_stop_interrupted_by_budget"
                        if node.node_id in budget_targets
                        else "missing_structure_stop"
                    ),
                    (
                        "terminal product-structure branch was interrupted by the declared budget"
                        if node.node_id in budget_targets
                        else "terminal product-structure branch requires a linked "
                        "structure-stop record"
                    ),
                    node.node_id,
                    severity=(
                        LCIValidationSeverity.WARNING
                        if node.node_id in budget_targets
                        else LCIValidationSeverity.ERROR
                    ),
                )
            )

    process_ids = {process.node_id for process in processes}
    exchange_ids = {exchange.exchange_id for exchange in exchanges}
    producers: dict[str, set[str]] = defaultdict(set)
    consumers: dict[str, set[str]] = defaultdict(set)
    for relation in relations:
        if relation.subject_id not in exchange_ids or relation.object_id not in process_ids:
            continue
        if relation.relation_type == RelationType.OUTPUT_OF:
            producers[relation.subject_id].add(relation.object_id)
        elif relation.relation_type in {
            RelationType.INPUT_TO,
            RelationType.TRANSPORTED_BY,
            RelationType.TREATED_BY,
        }:
            consumers[relation.subject_id].add(relation.object_id)
    downstream_processes: dict[str, set[str]] = defaultdict(set)
    for exchange_id in exchange_ids:
        for producer_id in producers.get(exchange_id, set()):
            downstream_processes[producer_id].update(
                consumer_id
                for consumer_id in consumers.get(exchange_id, set())
                if consumer_id != producer_id
            )
    for process in processes:
        if downstream_processes.get(process.node_id):
            continue
        valid_stop = any(
            stop_id in records
            and records[stop_id].record_type == UncertaintyRecordType.PROCESS_STOP
            and process.node_id in records[stop_id].affected_object_ids
            for stop_id in process.stop_decision_ids
        )
        if not valid_stop:
            findings.append(
                _finding(
                    (
                        "process_stop_interrupted_by_budget"
                        if process.node_id in budget_targets
                        else "missing_process_stop"
                    ),
                    (
                        "terminal foreground-process branch was interrupted by the declared budget"
                        if process.node_id in budget_targets
                        else "terminal foreground-process branch requires a linked "
                        "process-stop record"
                    ),
                    process.node_id,
                    severity=(
                        LCIValidationSeverity.WARNING
                        if process.node_id in budget_targets
                        else LCIValidationSeverity.ERROR
                    ),
                )
            )
    return findings


def _task_policy_findings(
    task: ForegroundLCITask,
    groups: dict[str, list[tuple[str, Any]]],
    evidence_and_uncertainty: EvidenceAndUncertainty,
    descriptors: list[ActivityDescriptor],
) -> list[LCIValidationFinding]:
    """Enforce task-authored assumption and stop permissions without semantics guessing."""

    findings: list[LCIValidationFinding] = []
    allowed_assumptions = {_normal_text(item) for item in task.allowed_assumptions}
    prohibited_assumptions = {_normal_text(item) for item in task.prohibited_assumptions}
    stop_rules = {rule.scope: set(rule.allowed_reasons) for rule in task.stop_rules}
    object_classes = {
        identifier: class_name
        for class_name, items in groups.items()
        for identifier, _ in items
    }

    for record in evidence_and_uncertainty.assumptions_or_unknowns:
        if record.record_type == UncertaintyRecordType.ASSUMPTION:
            statement = _normal_text(record.statement)
            if statement in prohibited_assumptions:
                findings.append(
                    _finding(
                        "prohibited_assumption",
                        "assumption is explicitly prohibited by the frozen task",
                        record.record_id,
                    )
                )
            elif statement not in allowed_assumptions:
                findings.append(
                    _finding(
                        "assumption_not_allowed",
                        "assumption does not exactly match a frozen allowed_assumptions entry",
                        record.record_id,
                    )
                )

        stop_scope: str | None = None
        expected_class: str | None = None
        if record.record_type == UncertaintyRecordType.STRUCTURE_STOP:
            stop_scope = "product_structure"
            expected_class = "product_structure"
        elif record.record_type == UncertaintyRecordType.PROCESS_STOP:
            stop_scope = "process_chain"
            expected_class = "foreground_process"
        if stop_scope is None:
            continue
        if record.stop_reason not in stop_rules.get(stop_scope, set()):
            findings.append(
                _finding(
                    "stop_reason_not_allowed",
                    f"{stop_scope} stop reason is not allowed by the frozen task",
                    record.record_id,
                )
            )
        wrong_targets = sorted(
            target_id
            for target_id in record.affected_object_ids
            if object_classes.get(target_id) != expected_class
        )
        if wrong_targets:
            findings.append(
                _finding(
                    "stop_scope_mismatch",
                    f"{stop_scope} stop is bound to an incompatible object class",
                    record.record_id,
                    *wrong_targets,
                )
            )

    process_stop_reasons = stop_rules.get("process_chain", set())
    if (
        descriptors
        and "mapping_ready_background_activity" not in process_stop_reasons
    ):
        findings.append(
            _finding(
                "activity_descriptor_stop_not_allowed",
                "future activity descriptors require an allowed mapping-ready process stop",
                *(item.descriptor_id for item in descriptors),
            )
        )
    return findings


def _evidence_findings(
    task: ForegroundLCITask,
    groups: dict[str, list[tuple[str, Any]]],
    relations: list[LCIRelation],
    evidence: FrozenLCIEvidenceBundle,
    evidence_and_uncertainty: EvidenceAndUncertainty,
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    allowed_evidence = {item.evidence_id for item in evidence.artifacts}
    declared_evidence = {
        item.evidence_id for item in evidence_and_uncertainty.evidence_references
    }
    if declared_evidence != allowed_evidence:
        findings.append(
            _finding(
                "evidence_manifest_mismatch",
                "E evidence references must exactly match the frozen visible evidence bundle",
            )
        )
    records = {
        item.record_id: item
        for item in evidence_and_uncertainty.assumptions_or_unknowns
    }
    object_index = _first_index(groups)
    object_index.update(
        {relation.relation_id: ("relation", relation) for relation in relations}
    )
    object_ids = set(object_index)
    evidence_bound = [
        *(item for items in groups.values() for _, item in items),
        *relations,
    ]
    referenced_uncertainty_ids: set[str] = set()
    for item in evidence_bound:
        identifier = _bound_identifier(item)
        referenced_uncertainty_ids.update(item.uncertainty_ids)
        stop_ids = set(getattr(item, "stop_decision_ids", []) or [])
        referenced_uncertainty_ids.update(stop_ids)
        if not item.evidence_ids and not item.uncertainty_ids and not stop_ids:
            findings.append(
                _finding(
                    "unbound_assertion",
                    "scientific object or relation must bind visible evidence or an E record",
                    *([identifier] if identifier else []),
                )
            )
        invisible = sorted(set(item.evidence_ids) - allowed_evidence)
        if invisible:
            findings.append(
                _finding(
                    "invisible_evidence_reference",
                    f"object cites evidence not present in visible frozen bundle: {invisible}",
                    *([identifier] if identifier else []),
                )
            )
        unknown_records = sorted(set(item.uncertainty_ids) - set(records))
        if unknown_records:
            findings.append(
                _finding(
                    "unknown_uncertainty_reference",
                    f"object cites missing E records: {unknown_records}",
                    *([identifier] if identifier else []),
                )
            )
    for record in records.values():
        invisible = sorted(set(record.evidence_ids) - allowed_evidence)
        if invisible:
            findings.append(
                _finding(
                    "invisible_evidence_reference",
                    f"E record cites evidence not present in visible frozen bundle: {invisible}",
                    record.record_id,
                )
            )
        nested_missing = sorted(set(record.uncertainty_ids) - set(records))
        if nested_missing:
            findings.append(
                _finding(
                    "unknown_uncertainty_reference",
                    f"E record cites missing E records: {nested_missing}",
                    record.record_id,
                )
            )
        missing = sorted(set(record.affected_object_ids) - object_ids)
        if missing:
            findings.append(
                _finding(
                    "unknown_uncertainty_target",
                    f"E record affects unknown objects: {missing}",
                    record.record_id,
                )
            )
        for target_id in sorted(set(record.affected_object_ids) - set(missing)):
            target_entry = object_index.get(target_id)
            target = target_entry[1] if target_entry else None
            backlinks = set(getattr(target, "uncertainty_ids", []) or []) | set(
                getattr(target, "stop_decision_ids", []) or []
            )
            if record.record_id not in backlinks:
                findings.append(
                    _finding(
                        "uncertainty_backlink_missing",
                        "E record is not referenced by its affected object or relation",
                        record.record_id,
                        target_id,
                    )
                )
        if (
            record.scope == UncertaintyScope.OBJECT
            and record.record_id not in referenced_uncertainty_ids
        ):
            findings.append(
                _finding(
                    "unbound_uncertainty_record",
                    "E record is not linked from any scientific object or relation",
                    record.record_id,
                )
            )
        if record.record_type in {
            UncertaintyRecordType.STRUCTURE_STOP,
            UncertaintyRecordType.PROCESS_STOP,
        }:
            for target_id in record.affected_object_ids:
                target_entry = object_index.get(target_id)
                target = target_entry[1] if target_entry else None
                expected_ids = set(getattr(target, "stop_decision_ids", []) or [])
                if record.record_id not in expected_ids:
                    findings.append(
                        _finding(
                            "stop_backlink_missing",
                            "stop record is not referenced by the affected structure/process node",
                            record.record_id,
                            target_id,
                        )
                    )
    quantity_objects = [
        (node.node_id, node.retained_quantity, node.uncertainty_ids, False)
        for _, node in groups["product_structure"]
        if node.retained_quantity is not None
    ]
    quantity_objects.extend(
        (
            exchange.exchange_id,
            exchange.quantity,
            exchange.uncertainty_ids,
            exchange.flow_category == FlowCategory.REFERENCE_PRODUCT,
        )
        for _, exchange in groups["exchange"]
    )
    for object_id, quantity, uncertainty_ids, is_reference_product in quantity_objects:
        derivation_id = quantity.derivation_evidence_id
        if derivation_id is not None and derivation_id not in allowed_evidence:
            findings.append(
                _finding(
                    "invisible_quantity_evidence",
                    "quantity derivation cites evidence outside the frozen bundle",
                    object_id,
                )
            )
        linked_records = [
            records[record_id]
            for record_id in uncertainty_ids
            if record_id in records
            and object_id in records[record_id].affected_object_ids
        ]
        quantity_gap = any(
            record.record_type in {
                UncertaintyRecordType.UNKNOWN,
                UncertaintyRecordType.DATA_GAP,
            }
            and (
                any(
                    _QUANTITY_FIELD.search(_normal_text(field))
                    for field in record.unresolved_fields
                )
                or _QUANTITY_GAP_STATEMENT.search(
                    _normal_text(record.statement)
                )
                is not None
            )
            for record in linked_records
        )
        if quantity.state in {QuantityStatus.POINT, QuantityStatus.RANGE}:
            if quantity_gap:
                findings.append(
                    _finding(
                        "numeric_quantity_conflicts_with_unknown",
                        "point/range quantity conflicts with a linked quantity unknown/data gap",
                        object_id,
                    )
                )
            allowed_numeric_assumption = any(
                _numeric_assumption_supports(task, quantity, record)
                for record in linked_records
            )
            if (
                not is_reference_product
                and derivation_id not in allowed_evidence
                and not allowed_numeric_assumption
            ):
                findings.append(
                    _finding(
                        "unsupported_numeric_quantity",
                        "point/range quantity requires visible derivation evidence or an "
                        "explicitly allowed numeric assumption",
                        object_id,
                    )
                )
        if quantity.state == QuantityStatus.UNKNOWN:
            matching = [
                records[record_id]
                for record_id in uncertainty_ids
                if record_id in records
                and records[record_id].record_type
                in {UncertaintyRecordType.UNKNOWN, UncertaintyRecordType.DATA_GAP}
                and object_id in records[record_id].affected_object_ids
            ]
            if not matching:
                findings.append(
                    _finding(
                        "unbound_unknown_quantity",
                        "unknown quantity requires a linked unknown/data-gap record",
                        object_id,
                    )
                )
    return findings


def _numeric_assumption_supports(
    task: ForegroundLCITask,
    quantity: Any,
    record: AssumptionOrUnknown,
) -> bool:
    if (
        record.record_type != UncertaintyRecordType.ASSUMPTION
        or record.statement not in task.allowed_assumptions
        or not any(
            _QUANTITY_FIELD.search(_normal_text(field))
            for field in record.unresolved_fields
        )
        or not quantity.unit
    ):
        return False
    target_conversion = _unit_conversion(quantity.unit)
    if target_conversion is None:
        return False
    target_dimension, target_scale = target_conversion
    stated_values: set[Decimal] = set()
    for raw_value, raw_unit in re.findall(
        r"(?<![\d.])(\d+(?:\.\d+)?)\s*([A-Za-z][A-Za-z0-9/*·._-]*)",
        record.statement,
    ):
        stated_conversion = _unit_conversion(raw_unit.rstrip(".,;:"))
        if stated_conversion is None or stated_conversion[0] != target_dimension:
            continue
        try:
            stated_values.add(Decimal(raw_value) * stated_conversion[1])
        except Exception:  # pragma: no cover - regex emits decimal literals only
            continue
    required = (
        {quantity.value * target_scale}
        if quantity.state == QuantityStatus.POINT
        else {
            quantity.minimum * target_scale,
            quantity.maximum * target_scale,
        }
    )
    return None not in required and required <= stated_values


def _bound_identifier(item: Any) -> str | None:
    for field_name in ("node_id", "exchange_id", "descriptor_id", "relation_id", "record_id"):
        value = getattr(item, field_name, None)
        if value:
            return str(value)
    return None


def _disclosed_evidence_findings(
    evidence: FrozenLCIEvidenceBundle,
    processes: list[ForegroundProcessNode],
    exchanges: list[InventoryExchange],
    evidence_and_uncertainty: EvidenceAndUncertainty,
) -> list[LCIValidationFinding]:
    """Require every frozen conflict/gap disclosure to survive into E."""

    if not processes and not exchanges:
        return []
    records = evidence_and_uncertainty.assumptions_or_unknowns
    findings: list[LCIValidationFinding] = []
    expected = (
        (
            evidence.disclosed_conflicts,
            {UncertaintyRecordType.CONFLICT},
            "disclosed_conflict_unrepresented",
        ),
        (
            evidence.disclosed_missing_information,
            {UncertaintyRecordType.DATA_GAP, UncertaintyRecordType.UNKNOWN},
            "disclosed_missing_information_unrepresented",
        ),
    )
    for disclosures, allowed_types, code in expected:
        for disclosure in disclosures:
            matching = [
                record
                for record in records
                if record.record_type in allowed_types
                and _normal_text(record.statement) == _normal_text(disclosure)
                and (
                    bool(record.affected_object_ids)
                    or (
                        record.scope == UncertaintyScope.TASK_GLOBAL
                        and not record.affected_object_ids
                    )
                )
                and (
                    code != "disclosed_missing_information_unrepresented"
                    or record.unresolved_fields
                )
            ]
            if not matching:
                findings.append(
                    _finding(
                        code,
                        "frozen evidence disclosure requires an exact, object-bound E record: "
                        f"{disclosure}",
                    )
                )
    return findings


def _pointer_findings(
    product_structure: list[ProductStructureNode],
    processes: list[ForegroundProcessNode],
    exchanges: list[InventoryExchange],
    descriptors: list[ActivityDescriptor],
    relations: list[LCIRelation],
) -> list[LCIValidationFinding]:
    findings: list[LCIValidationFinding] = []
    exchange_index = {item.exchange_id: item for item in exchanges}
    descriptor_index = {item.descriptor_id: item for item in descriptors}
    output_pairs = {
        (item.subject_id, item.object_id)
        for item in relations
        if item.relation_type == RelationType.OUTPUT_OF
    }
    for process in processes:
        output_id = process.reference_output_exchange_id
        if output_id is not None and (output_id, process.node_id) not in output_pairs:
            findings.append(
                _finding(
                    "reference_output_mismatch",
                    "process reference output lacks its output_of relation",
                    process.node_id,
                    output_id,
                )
            )
    for node in product_structure:
        if node.retained_exchange_id is not None and not isinstance(
            exchange_index.get(node.retained_exchange_id), MaterialExchange
        ):
            findings.append(
                _finding(
                    "retained_exchange_mismatch",
                    "retained_exchange_id must point to a material exchange",
                    node.node_id,
                    node.retained_exchange_id,
                )
            )
    for descriptor in descriptors:
        source = exchange_index.get(descriptor.source_exchange_id)
        if source is None:
            findings.append(
                _finding(
                    "orphan_activity_descriptor",
                    "activity descriptor source exchange does not exist",
                    descriptor.descriptor_id,
                )
            )
        elif source.future_activity_descriptor_id != descriptor.descriptor_id:
            findings.append(
                _finding(
                    "activity_descriptor_pointer_mismatch",
                    "source exchange does not point back to its descriptor",
                    descriptor.descriptor_id,
                    source.exchange_id,
                )
            )
    for exchange in exchanges:
        descriptor_id = exchange.future_activity_descriptor_id
        if descriptor_id is not None and descriptor_id not in descriptor_index:
            findings.append(
                _finding(
                    "missing_activity_descriptor",
                    "exchange references an activity descriptor that is absent",
                    exchange.exchange_id,
                    descriptor_id,
                )
            )
    return findings


def _compact_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors(include_url=False)[:8]:
        location = ".".join(str(item) for item in error.get("loc", ())) or "$"
        parts.append(f"{location}: {error.get('msg', 'invalid value')}")
    return "; ".join(parts)


def _deduplicate(findings: Iterable[LCIValidationFinding]) -> list[LCIValidationFinding]:
    unique: dict[tuple[str, str, tuple[str, ...], str], LCIValidationFinding] = {}
    for finding in findings:
        key = (
            finding.code,
            finding.severity.value,
            tuple(finding.target_ids),
            finding.message,
        )
        unique[key] = finding
    return [unique[key] for key in sorted(unique)]


__all__ = ["scan_raw_contract_violations", "validate_foreground_lci_candidate"]
