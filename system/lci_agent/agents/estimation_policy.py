"""Opt-in estimation contract. No retrieval or model calls at import time."""
from __future__ import annotations

import json
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROFILE = "estimation_v2"
ESTIMATION_PROTOCOL = """Missing quantities require estimation in order T1→T2→T3→T4→T5.
T1: task or visible evidence directly reports the quantity.
T2: permitted database metadata, EPD, teardown, literature or rag/product_templates.py.
T3: engineering derivation such as volume*density, power*time or mass allocation.
T4: analogous product/proxy scaled by mass or dimensions, with applicability disclosed.
T5: model prior; interval ONLY, value=null. Do not choose a midpoint as a measured value.
Try each higher tier first; record attempted_tiers and why each unavailable tier failed.
Every estimate must record object_id, basis_tier, method, derivation or source,
value, range{lower,upper,unit}, confidence, assumption_id. Confidence describes
judgment, not a calibrated probability. T5 must have nonzero interval width.
Use explicit assumptions rather than leaving missing quantities unanswered.
Never encode an unknown as 0. Never fabricate evidence IDs, citations or literature.
Source IDs must be in the actually delivered allowed evidence; an assumption_id is
not an evidence ID. Record source=null for a model prior and explain its derivation.
Respect prohibited assumptions and physical/system boundaries. Known total mass
must close across mutually exclusive children; for intervals check feasible closure
without invented loss/emission flows. High-share T5 estimates require further
permitted retrieval or QA. Report incomplete decomposition at resource limits.
Online retrieval must use configs/rag_denylist_by_question.yaml and rag/leakage.py;
cache and archive permitted results. Never read hidden answers, Gold or test labels.
Decomposition node encoding: status=estimated, serialize the complete estimate as
JSON in uncertainty_note; emit quantity_range only (unit inside it), keeping any
T1–T4 point value in the estimate record. T5 has no point quantity.
"""

MAPPING_PROTOCOL = """Use actual supplied/permitted records. First seek an exact
applicable record, then select an acceptable proxy and disclose assumptions,
identity, reference direction, unit, technology, boundary, geography and time.
Do not choose by lowest carbon or name alone. Placeholder permission is unrelated
to whether a real proxy is acceptable. Never invent a UUID, factor value or source.
Record gap_type: 检索未找到 / 库中确无 / 需求不明确 / 存在可接受代理.
检索未找到 means continue bounded retrieval, not proof that the catalogue is empty.
需求不明确 means clarify or state a defensible assumption and reassess candidates.
存在可接受代理 means select it with disclosure, not abstain.
Only confirmed 库中确无 permits defer; record the search coverage and rejected records.
Resource/tool failures are incomplete execution, not confirmed catalogue absence.
Keep the supplied Mapping LCI unchanged. Adapter support and scientific suitability
are separate; do not replace a scientifically suitable record with an unsuitable one.
"""


class EstimateRange(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    lower: float = Field(ge=0)
    upper: float = Field(ge=0)
    unit: str = Field(min_length=1)


class Estimate(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    object_id: str = Field(min_length=1)
    basis_tier: Literal["T1", "T2", "T3", "T4", "T5"]
    method: str = Field(min_length=1)
    derivation: str | None = None
    source: list[str] | None = None
    value: float | None = Field(ge=0)
    range: EstimateRange
    confidence: Literal["low", "medium", "high"]
    assumption_id: str = Field(min_length=1)
    attempted_tiers: dict[str, str]

    @model_validator(mode="after")
    def coherent(self):
        if not (self.derivation and self.derivation.strip()) and not self.source:
            raise ValueError("derivation or source is required")
        if self.range.upper < self.range.lower:
            raise ValueError("reversed estimate interval")
        if self.value is not None and not self.range.lower <= self.value <= self.range.upper:
            raise ValueError("point must lie inside interval")
        if self.basis_tier == "T5" and (self.value is not None or self.range.upper == self.range.lower or self.source):
            raise ValueError("T5 requires a non-degenerate interval, no point and no source claim")
        if self.basis_tier in {"T1", "T2"} and not self.source:
            raise ValueError("T1/T2 require delivered sources")
        for tier in range(1, int(self.basis_tier[1]) + 1):
            if not self.attempted_tiers.get(f"T{tier}", "").strip():
                raise ValueError("document ordered tier attempts")
        return self


def validate_estimate(raw, allowed_source_ids):
    estimate = Estimate.model_validate(raw)
    if set(estimate.source or []) - set(allowed_source_ids):
        raise ValueError("estimate cites undelivered source IDs")
    return estimate


def validate_node_estimate(data, evidence_ids):
    """Preserve estimation provenance through the existing node schema."""
    if set(data.get("evidence_ids") or []) - set(evidence_ids):
        raise ValueError("node cites undelivered evidence")
    if data.get("status") not in {"estimated", "proxy"}:
        return
    estimate = validate_estimate(json.loads(data.get("uncertainty_note") or "{}"), evidence_ids)
    if estimate.object_id != data.get("node_id"):
        raise ValueError("estimate must bind the actual node")
    if data.get("quantity_value") is not None:
        raise ValueError("V2 node uses interval; point lives in estimate metadata")
    if data.get("quantity_range") != estimate.range.model_dump():
        raise ValueError("node range must match its estimate record")


def mapping_decision(*, candidates, selected_id=None, proxy=False, reason,
                     demand_clear=True, catalogue_absence_confirmed=False):
    """Finalize an assessed decision; never fabricate a candidate on retrieval miss.

    Each candidate must carry applicable=True from a source-bound assessment.
    This function does not infer scientific applicability from textual similarity.
    """
    if not reason.strip():
        raise ValueError("decision requires disclosed basis/search coverage")
    acceptable = [c for c in candidates if c.get("applicable") is True]
    if selected_id is not None:
        selected = next((c for c in acceptable if c.get("record_id") == selected_id), None)
        if selected is None:
            raise ValueError("selected record must be a real acceptable candidate")
        return {"action": "select", "record_id": selected_id, "proxy": proxy,
                "gap_type": "存在可接受代理" if proxy else None, "reason": reason}
    if acceptable:
        return {"action": "select_required", "gap_type": "存在可接受代理", "reason": reason}
    if not demand_clear:
        return {"action": "clarify", "gap_type": "需求不明确", "reason": reason}
    return {"action": "defer" if catalogue_absence_confirmed else "retrieve",
            "gap_type": "库中确无" if catalogue_absence_confirmed else "检索未找到", "reason": reason}
