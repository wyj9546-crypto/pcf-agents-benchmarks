"""Simple RAG leakage scanning utilities.

The first implementation is deliberately conservative and deterministic:
it catches exact numeric gold values in RAG chunks, unit-normalized numeric
variants, source-overlap risks, and existing chunk-level leakage flags.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Iterable

from datamodel.schemas.gold import GoldField, LeakageClass, ProvenanceRecord, RagChunkRecord


NUMERIC_RE = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?![\w.])")
CO2E_UNIT_MULTIPLIERS = {
    "g": Decimal("0.001"),
    "gram": Decimal("0.001"),
    "grams": Decimal("0.001"),
    "kg": Decimal("1"),
    "kilogram": Decimal("1"),
    "kilograms": Decimal("1"),
    "t": Decimal("1000"),
    "tonne": Decimal("1000"),
    "tonnes": Decimal("1000"),
    "mt": Decimal("1000"),
}


@dataclass(frozen=True)
class GoldFingerprint:
    gold_field_id: str
    question_id: str
    product_id: str
    value_text: str
    value_decimal: Decimal
    unit: str | None = None


@dataclass
class LeakageFinding:
    chunk_id: str
    source_id: str
    gold_field_id: str | None
    question_id: str | None
    product_id: str | None
    leakage_class: LeakageClass
    reason: str
    hit_type: str = "preclassified"
    risk_level: str = "high"
    matched_value: str | None = None
    suggested_allowed_conditions: list[str] = field(default_factory=list)
    suggested_denied_conditions: list[str] = field(default_factory=list)


@dataclass
class LeakageScanResult:
    findings: list[LeakageFinding] = field(default_factory=list)

    @property
    def has_findings(self) -> bool:
        return bool(self.findings)

    def denylist_by_question(self) -> dict[str, list[str]]:
        denylist: dict[str, set[str]] = {}
        for finding in self.findings:
            if not finding.question_id:
                continue
            denylist.setdefault(finding.question_id, set()).add(finding.source_id)
        return {
            question_id: sorted(source_ids)
            for question_id, source_ids in sorted(denylist.items())
        }


def _canonical_decimal(value: object) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        try:
            return Decimal(str(value)).normalize()
        except InvalidOperation:
            return None
    return None


def _decimal_from_text(text: str) -> Decimal | None:
    cleaned = text.replace(",", "")
    try:
        return Decimal(cleaned).normalize()
    except InvalidOperation:
        return None


def _co2e_unit_multiplier(unit_text: str | None) -> Decimal | None:
    if not unit_text:
        return None
    lowered = unit_text.lower().replace("co2-eq", "co2e").replace("co2 eq", "co2e")
    if "co2" not in lowered:
        return None
    match = re.search(r"\b(g|gram|grams|kg|kilogram|kilograms|t|tonne|tonnes|mt)\b", lowered)
    if not match:
        return None
    return CO2E_UNIT_MULTIPLIERS.get(match.group(1))


def _candidate_numbers_with_context(text: str) -> list[tuple[str, Decimal, str]]:
    candidates: list[tuple[str, Decimal, str]] = []
    for match in NUMERIC_RE.finditer(text):
        value = _decimal_from_text(match.group(0))
        if value is None:
            continue
        suffix = text[match.end() : match.end() + 48]
        candidates.append((match.group(0), value, suffix))
    return candidates


def build_gold_fingerprints(gold_fields: Iterable[GoldField]) -> list[GoldFingerprint]:
    """Build exact numeric fingerprints from gold fields."""
    fingerprints: list[GoldFingerprint] = []
    for field_item in gold_fields:
        value_decimal = _canonical_decimal(field_item.answer_value)
        if value_decimal is None:
            continue
        fingerprints.append(
            GoldFingerprint(
                gold_field_id=field_item.gold_field_id,
                question_id=field_item.question_id,
                product_id=field_item.product_id,
                value_text=str(field_item.answer_value),
                value_decimal=value_decimal,
                unit=field_item.unit,
            )
        )
    return fingerprints


def _source_ids_by_gold(
    gold_fields: Iterable[GoldField],
    provenance_records: Iterable[ProvenanceRecord] | None,
) -> dict[str, set[str]]:
    if provenance_records is None:
        return {}
    provenance_by_id = {
        provenance.provenance_id: provenance.source_id
        for provenance in provenance_records
    }
    out: dict[str, set[str]] = {}
    for field_item in gold_fields:
        for provenance_id in field_item.provenance_ids:
            source_id = provenance_by_id.get(provenance_id)
            if source_id:
                out.setdefault(field_item.gold_field_id, set()).add(source_id)
    return out


def scan_rag_chunks_for_leakage(
    chunks: Iterable[RagChunkRecord],
    gold_fields: Iterable[GoldField],
    provenance_records: Iterable[ProvenanceRecord] | None = None,
) -> LeakageScanResult:
    """Scan chunks for numeric, source-overlap, and pre-labeled leakage hits."""
    gold_field_list = list(gold_fields)
    fingerprints = build_gold_fingerprints(gold_field_list)
    gold_by_id = {field_item.gold_field_id: field_item for field_item in gold_field_list}
    provenance_source_ids = _source_ids_by_gold(gold_field_list, provenance_records)
    result = LeakageScanResult()
    seen: set[tuple[str, str | None, str]] = set()

    def add_finding(finding: LeakageFinding) -> None:
        key = (finding.chunk_id, finding.gold_field_id, finding.hit_type)
        if key in seen:
            return
        seen.add(key)
        result.findings.append(finding)

    for chunk in chunks:
        if chunk.contains_gold_answer or chunk.leakage_class in {
            LeakageClass.GOLD_BEARING,
            LeakageClass.MIXED,
        }:
            for gold_field_id in chunk.gold_field_ids or [None]:
                gold = gold_by_id.get(gold_field_id or "")
                add_finding(
                    LeakageFinding(
                        chunk_id=chunk.chunk_id,
                        source_id=chunk.source_id,
                        gold_field_id=gold_field_id,
                        question_id=gold.question_id if gold else None,
                        product_id=gold.product_id if gold else (
                            chunk.product_ids[0] if chunk.product_ids else None
                        ),
                        leakage_class=chunk.leakage_class,
                        reason="chunk already marked as gold-bearing",
                        hit_type="preclassified_gold_bearing",
                        risk_level="high",
                        suggested_allowed_conditions=["product_report_rag", "bom_rag"],
                        suggested_denied_conditions=["full_agent"],
                    )
                )

        candidate_numbers = _candidate_numbers_with_context(chunk.text)
        numbers_in_text = {value for _, value, _ in candidate_numbers}

        for fingerprint in fingerprints:
            product_matches = (
                not chunk.product_ids or fingerprint.product_id in chunk.product_ids
            )
            if product_matches and fingerprint.value_decimal in numbers_in_text:
                add_finding(
                    LeakageFinding(
                        chunk_id=chunk.chunk_id,
                        source_id=chunk.source_id,
                        gold_field_id=fingerprint.gold_field_id,
                        question_id=fingerprint.question_id,
                        product_id=fingerprint.product_id,
                        leakage_class=LeakageClass.GOLD_BEARING,
                        reason="exact numeric gold value appears in chunk text",
                        hit_type="exact_numeric",
                        risk_level="critical",
                        matched_value=fingerprint.value_text,
                        suggested_allowed_conditions=[
                            "product_report_rag",
                            "bom_rag",
                        ],
                        suggested_denied_conditions=["full_agent"],
                    )
                )
            gold_multiplier = _co2e_unit_multiplier(fingerprint.unit)
            if gold_multiplier is None:
                continue
            normalized_gold = fingerprint.value_decimal * gold_multiplier
            for raw_value, candidate_value, suffix in candidate_numbers:
                candidate_multiplier = _co2e_unit_multiplier(suffix)
                if candidate_multiplier is None:
                    continue
                if candidate_value * candidate_multiplier != normalized_gold:
                    continue
                if candidate_value == fingerprint.value_decimal:
                    continue
                add_finding(
                    LeakageFinding(
                        chunk_id=chunk.chunk_id,
                        source_id=chunk.source_id,
                        gold_field_id=fingerprint.gold_field_id,
                        question_id=fingerprint.question_id,
                        product_id=fingerprint.product_id,
                        leakage_class=LeakageClass.GOLD_BEARING,
                        reason="unit-normalized numeric gold value appears in chunk text",
                        hit_type="unit_normalized_numeric",
                        risk_level="critical",
                        matched_value=raw_value,
                        suggested_allowed_conditions=[
                            "product_report_rag",
                            "bom_rag",
                        ],
                        suggested_denied_conditions=["full_agent"],
                    )
                )

        for gold_field_id, source_ids in provenance_source_ids.items():
            if chunk.source_id not in source_ids:
                continue
            gold = gold_by_id.get(gold_field_id)
            if gold is None or gold.answer_value is None:
                continue
            if chunk.product_ids and gold.product_id not in chunk.product_ids:
                continue
            add_finding(
                LeakageFinding(
                    chunk_id=chunk.chunk_id,
                    source_id=chunk.source_id,
                    gold_field_id=gold.gold_field_id,
                    question_id=gold.question_id,
                    product_id=gold.product_id,
                    leakage_class=chunk.leakage_class,
                    reason="chunk source overlaps with gold-field provenance source",
                    hit_type="source_overlap",
                    risk_level="medium",
                    suggested_allowed_conditions=["product_report_rag", "bom_rag"],
                    suggested_denied_conditions=["full_agent"],
                )
            )

    return result


__all__ = [
    "GoldFingerprint",
    "LeakageFinding",
    "LeakageScanResult",
    "build_gold_fingerprints",
    "scan_rag_chunks_for_leakage",
]
