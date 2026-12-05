"""Shared, opt-in quantity estimation; no model or network client is constructed.

Resolvers consume already available inputs. A caller that generates inputs with a
model must do so through its own metered executor. The BOM bridge is local/sync.
"""
from __future__ import annotations

import hashlib
import json
import math
from statistics import median
from typing import Any, Callable, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TIERS = ("T1", "T2", "T3", "T4", "T5")
BasisTier = Literal["T1", "T2", "T3", "T4", "T5"]
Confidence = Literal["low", "medium", "high"]
PROTOCOL_VERSION = "quantity-estimation/1"


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")).hexdigest()


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class QuantityRange(Contract):
    lower: float = Field(ge=0)
    upper: float = Field(ge=0)
    unit: str = Field(min_length=1)

    @field_validator("lower", "upper", mode="before")
    @classmethod
    def no_boolean(cls, value):
        if isinstance(value, bool):
            raise ValueError("a boolean is not a quantity")
        return value

    @model_validator(mode="after")
    def ordered(self):
        if self.lower > self.upper:
            raise ValueError("range lower exceeds upper")
        return self


class QuantityEstimate(Contract):
    value: float | None = Field(default=None, ge=0)
    unit: str = Field(min_length=1)
    range: QuantityRange | None = None
    basis_tier: BasisTier
    method: str = Field(min_length=1)
    derivation_or_source: str = Field(min_length=1)
    confidence: Confidence
    assumption_id: str = Field(min_length=1)
    source_ids: list[str] = Field(default_factory=list)

    @field_validator("value", mode="before")
    @classmethod
    def no_boolean(cls, value):
        if isinstance(value, bool):
            raise ValueError("a boolean is not a quantity")
        return value

    @field_validator("source_ids")
    @classmethod
    def source_identifiers(cls, values):
        if any(not value.strip() for value in values) or len(set(values)) != len(values):
            raise ValueError("source IDs must be nonempty and unique")
        return values

    @model_validator(mode="after")
    def coherent(self):
        if self.value is None and self.range is None:
            raise ValueError("an estimate needs a point or a bounded interval; unknown is not zero")
        if self.range is not None:
            if self.range.unit != self.unit:
                raise ValueError("estimate and interval units differ")
            if self.value is not None and not self.range.lower <= self.value <= self.range.upper:
                raise ValueError("point must be inside its interval")
        if self.basis_tier in {"T1", "T2"} and not self.source_ids:
            raise ValueError("T1/T2 require actual delivered sources")
        if self.basis_tier == "T5":
            if self.range is None or self.value is not None or self.range.lower == self.range.upper:
                raise ValueError("T5 requires a non-degenerate interval and value=None")
            if self.source_ids:
                raise ValueError("a model prior cannot claim a factual source")
        return self

    def interval(self) -> QuantityRange:
        if self.range is not None:
            return self.range.model_copy(deep=True)
        return QuantityRange(lower=self.value, upper=self.value, unit=self.unit)


class SourceDocument(Contract):
    source_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    locator: str = Field(min_length=1)
    kind: Literal["evidence", "template", "catalog", "web"] = "evidence"


class EstimationContext(Contract):
    question_id: str = Field(min_length=1)
    object_id: str = Field(min_length=1)
    quantity_name: str = Field(default="mass", min_length=1)
    unit: str = Field(default="kg", min_length=1)
    query: str = Field(min_length=1)
    functional_unit: str = Field(min_length=1)
    evidence: list[SourceDocument] = Field(default_factory=list)
    share_upper: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def unique_sources(self):
        if len({s.source_id for s in self.evidence}) != len(self.evidence):
            raise ValueError("duplicate source IDs in estimation context")
        return self


class EstimationPolicy(Contract):
    version: Literal["quantity-estimation/1"] = PROTOCOL_VERSION
    local_retrieval: bool = True
    online_retrieval: bool = False
    self_consistency: bool = False
    max_saved_samples: int = Field(default=20, ge=2, le=100)
    high_share_threshold: float = Field(default=0.1, ge=0, le=1)
    mass_relative_tolerance: float = Field(default=0.02, ge=0, le=1)
    mass_absolute_tolerance_kg: float = Field(default=1e-6, ge=0)
    threshold_status: Literal["待开发集诊断确定"] = "待开发集诊断确定"


class TierAttempt(Contract):
    tier: BasisTier
    status: Literal["accepted", "unavailable", "rejected", "deferred"]
    reason: str = Field(min_length=1)


class EstimationOutcome(Contract):
    estimate: QuantityEstimate | None = None
    attempts: list[TierAttempt] = Field(default_factory=list)
    sources: list[SourceDocument] = Field(default_factory=list)
    retrieval_events: list[dict[str, Any]] = Field(default_factory=list)
    needs_recheck: bool = False
    recheck_reason: str | None = None


class TierProposal(Contract):
    estimate: QuantityEstimate | None = None
    samples: list[QuantityEstimate] = Field(default_factory=list)
    reason: str = Field(default="no applicable quantity in the supplied inputs", min_length=1)


class RetrievalResult(Contract):
    sources: list[SourceDocument] = Field(default_factory=list)
    events: list[dict[str, Any]] = Field(default_factory=list)


class QuantityRetriever(Protocol):
    def identity(self) -> dict[str, Any]: ...

    def retrieve(self, context: EstimationContext, *, local: bool, online: bool) -> RetrievalResult: ...


TierResolver = Callable[[EstimationContext, list[SourceDocument]], QuantityEstimate | TierProposal | None]

# Factors convert to the canonical unit for that dimension. No unit guessing.
_UNITS = {
    "kg": ("mass", 1.), "g": ("mass", .001), "mg": ("mass", .000001),
    "t": ("mass", 1000.), "tonne": ("mass", 1000.),
    "m3": ("volume", 1.), "m^3": ("volume", 1.), "m³": ("volume", 1.),
    "cm3": ("volume", 1e-6), "cm^3": ("volume", 1e-6), "cm³": ("volume", 1e-6),
    "L": ("volume", .001), "mL": ("volume", 1e-6),
    "kg/m3": ("density", 1.), "kg/m^3": ("density", 1.),
    "g/cm3": ("density", 1000.), "g/cm^3": ("density", 1000.),
    "kg/L": ("density", 1000.),
    "kW": ("power", 1.), "W": ("power", .001), "MW": ("power", 1000.),
    "h": ("time", 1.), "min": ("time", 1/60), "s": ("time", 1/3600),
    "kWh": ("energy", 1.), "Wh": ("energy", .001), "MJ": ("energy", 1/3.6),
    "m": ("length", 1.), "cm": ("length", .01), "mm": ("length", .001),
    "1": ("ratio", 1.), "fraction": ("ratio", 1.), "%": ("ratio", .01),
}


def convert_estimate(estimate: QuantityEstimate, unit: str) -> QuantityEstimate:
    estimate = QuantityEstimate.model_validate(estimate.model_dump())
    if estimate.unit == unit:
        return estimate
    origin, target = _UNITS.get(estimate.unit), _UNITS.get(unit)
    if origin is None or target is None or origin[0] != target[0]:
        raise ValueError(f"unsupported or incompatible conversion: {estimate.unit} -> {unit}")
    factor = origin[1] / target[1]
    interval = estimate.interval()
    return QuantityEstimate(**{
        **estimate.model_dump(), "unit": unit,
        "value": None if estimate.value is None else estimate.value * factor,
        "range": {"lower": interval.lower * factor, "upper": interval.upper * factor, "unit": unit},
        "derivation_or_source": f"{estimate.derivation_or_source}; {estimate.unit} -> {unit}, factor={factor:g}",
    })


def _derived(inputs, tier, method, derivation, unit, low, high, value, assumption_id):
    # Arithmetic cannot turn a model prior into stronger evidence.
    tier = max([tier, *(e.basis_tier for e in inputs)], key=TIERS.index)
    confidence = min((e.confidence for e in inputs), key=("low", "medium", "high").index)
    return QuantityEstimate(
        value=None if tier == "T5" else value, unit=unit,
        range=QuantityRange(lower=low, upper=high, unit=unit), basis_tier=tier,
        method=method, derivation_or_source=derivation, confidence=confidence,
        assumption_id=assumption_id,
        source_ids=[] if tier == "T5" else sorted({s for e in inputs for s in e.source_ids}),
    )


def volume_times_density(volume: QuantityEstimate, density: QuantityEstimate, *, assumption_id: str):
    v, d = convert_estimate(volume, "m3"), convert_estimate(density, "kg/m3")
    a, b = v.interval(), d.interval()
    return _derived([v, d], "T3", "volume_times_density",
                    f"mass=volume*density; volume={a.model_dump()}; density={b.model_dump()}",
                    "kg", a.lower*b.lower, a.upper*b.upper,
                    v.value*d.value if v.value is not None and d.value is not None else None, assumption_id)


def power_times_duration(power: QuantityEstimate, duration: QuantityEstimate, *, assumption_id: str):
    p, t = convert_estimate(power, "kW"), convert_estimate(duration, "h")
    a, b = p.interval(), t.interval()
    return _derived([p, t], "T3", "power_times_duration",
                    f"energy=power*time; power={a.model_dump()}; time={b.model_dump()}",
                    "kWh", a.lower*b.lower, a.upper*b.upper,
                    p.value*t.value if p.value is not None and t.value is not None else None, assumption_id)


def allocate_by_proportions(total: QuantityEstimate, weights: dict[str, QuantityEstimate], *,
                            assumption_id: str, rationale: str) -> dict[str, QuantityEstimate]:
    if not weights or not rationale.strip() or any(not key.strip() for key in weights):
        raise ValueError("allocation needs named, mutually exclusive parts and a rationale")
    weights = {key: convert_estimate(item, "1") for key, item in weights.items()}
    spans = {key: item.interval() for key, item in weights.items()}
    sum_low = math.fsum(r.lower for r in spans.values())
    if sum_low <= 0:
        raise ValueError("allocation denominator may be zero")
    points = [item.value for item in weights.values()]
    point_sum = math.fsum(points) if all(p is not None for p in points) else None
    span, result = total.interval(), {}
    for key, weight in weights.items():
        bounds = spans[key]
        low = bounds.lower / (bounds.lower + math.fsum(v.upper for k, v in spans.items() if k != key))
        high = bounds.upper / (bounds.upper + math.fsum(v.lower for k, v in spans.items() if k != key))
        result[key] = _derived(
            [total, *weights.values()], "T3", "proportional_allocation",
            f"{rationale}; {key}: total*weight/sum(weights); weights="
            + json.dumps({k: v.model_dump() for k, v in spans.items()}, sort_keys=True),
            total.unit, span.lower*low, span.upper*high,
            total.value*weight.value/point_sum if total.value is not None and point_sum is not None else None,
            f"{assumption_id}:{key}",
        )
    return result


def analogous_scale(reference: QuantityEstimate, target_size: QuantityEstimate,
                    reference_size: QuantityEstimate, *, assumption_id: str,
                    applicability: str, exponent: float = 1) -> QuantityEstimate:
    if not applicability.strip() or isinstance(exponent, bool) or not math.isfinite(exponent) or exponent <= 0:
        raise ValueError("analogy requires applicability and a positive finite exponent")
    target = convert_estimate(target_size, reference_size.unit)
    base, a, b = reference.interval(), target.interval(), reference_size.interval()
    if b.lower <= 0:
        raise ValueError("analogy reference size must be strictly positive")
    value = (reference.value * (target.value/reference_size.value)**exponent
             if all(e.value is not None for e in (reference, target, reference_size)) else None)
    return _derived([reference, target, reference_size], "T4", "analogous_scaling",
                    f"{applicability}; reference * (target_size/reference_size)^{exponent:g}; "
                    f"reference={base.model_dump()}, target={a.model_dump()}, reference_size={b.model_dump()}",
                    reference.unit, base.lower*(a.lower/b.upper)**exponent,
                    base.upper*(a.upper/b.lower)**exponent, value, assumption_id)


def aggregate_samples(samples: list[QuantityEstimate], *, assumption_id: str) -> QuantityEstimate:
    """Aggregate comparable, already paid/recorded samples. Envelope is not a CI."""
    if len(samples) < 2:
        raise ValueError("self-consistency requires at least two comparable samples")
    samples = [convert_estimate(e, samples[0].unit) for e in samples]
    values = [e.value for e in samples]
    value = median(values) if all(v is not None for v in values) else None
    return _derived(samples, "T3", "self_consistency_median",
                    "Saved comparable samples; point median when all points exist, "
                    "interval is the envelope of sample intervals; not a calibrated confidence interval. "
                    + json.dumps([e.model_dump() for e in samples], sort_keys=True),
                    samples[0].unit, min(e.interval().lower for e in samples),
                    max(e.interval().upper for e in samples), value, assumption_id)


def read_structured_quantity(context: EstimationContext, sources: list[SourceDocument],
                             tier: BasisTier) -> QuantityEstimate | None:
    """Read explicit public quantity rows, not an LCI reference-product unit.

    Free-text interpretation is an injected resolver; the default never guesses a
    number from a filename, a catalogue unit or a template's mass_fraction.
    """
    candidates = []
    for source in sources:
        try:
            payload = json.loads(source.text)
        except (ValueError, TypeError):
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("quantities"), list):
            continue
        for row in payload["quantities"]:
            if not isinstance(row, dict) or (row.get("object_id"), row.get("quantity_name")) != (
                context.object_id, context.quantity_name,
            ):
                continue
            estimate = QuantityEstimate(
                value=row.get("value"), unit=row["unit"], range=row.get("range"), basis_tier=tier,
                method="direct_evidence" if tier == "T1" else "retrieved_quantity",
                derivation_or_source=f"Explicit quantity row read from {source.source_id}",
                confidence=row.get("confidence", "medium"),
                assumption_id="assumption:reported:" + fingerprint([context.question_id, context.object_id, source.model_dump(), row])[:20],
                source_ids=[source.source_id],
            )
            candidates.append(convert_estimate(estimate, context.unit))
    if not candidates:
        return None
    if any((e.value, e.interval()) != (candidates[0].value, candidates[0].interval()) for e in candidates[1:]):
        raise ValueError("conflicting reported quantities require an explicit applicability decision")
    return candidates[0]


class EstimationProtocol:
    """Try tiers in order. Resolvers are local readers/calculations/saved priors."""

    def __init__(self, *, policy: EstimationPolicy | None = None,
                 resolvers: dict[BasisTier, TierResolver] | None = None,
                 retriever: QuantityRetriever | None = None, resolver_version: str = "structured-reader/1"):
        self.policy = EstimationPolicy.model_validate((policy or EstimationPolicy()).model_dump())
        self.resolvers, self.retriever = dict(resolvers or {}), retriever
        if set(self.resolvers) - set(TIERS) or not resolver_version.strip():
            raise ValueError("unknown tier or empty resolver version")
        self.resolver_version = resolver_version

    def identity(self) -> dict[str, Any]:
        return {"protocol": PROTOCOL_VERSION, "policy": self.policy.model_dump(),
                "resolver_version": self.resolver_version, "resolver_tiers": sorted(self.resolvers),
                "retriever": self.retriever.identity() if self.retriever else None}

    def estimate(self, context: EstimationContext) -> EstimationOutcome:
        context = EstimationContext.model_validate(context.model_dump())
        context.evidence = [s for s in context.evidence if s.kind == "evidence"
            or (s.kind in {"template", "catalog"} and self.policy.local_retrieval)
            or (s.kind == "web" and self.policy.online_retrieval)]
        outcome = EstimationOutcome(sources=[s.model_copy(deep=True) for s in context.evidence])
        deferred = {}
        for tier in TIERS:
            try:
                if tier == "T2" and not (self.policy.local_retrieval or self.policy.online_retrieval):
                    outcome.attempts.append(TierAttempt(tier=tier, status="unavailable",
                                                       reason="retrieval disabled by experimental condition"))
                    continue
                if tier == "T2" and self.retriever and (self.policy.local_retrieval or self.policy.online_retrieval):
                    retrieved = self.retriever.retrieve(context, local=self.policy.local_retrieval,
                                                        online=self.policy.online_retrieval)
                    outcome.retrieval_events.extend(retrieved.events)
                    sources = {s.source_id: s for s in outcome.sources}
                    for source in retrieved.sources:
                        if source.source_id in sources and sources[source.source_id] != source:
                            raise ValueError("retrieval changed content behind an existing source ID")
                        sources[source.source_id] = source
                    outcome.sources = list(sources.values())
                resolver = self.resolvers.get(tier)
                if resolver is not None:
                    raw = resolver(context.model_copy(deep=True), [s.model_copy(deep=True) for s in outcome.sources])
                elif tier in {"T1", "T2"}:
                    docs = [s for s in outcome.sources if (s.kind == "evidence") == (tier == "T1")]
                    raw = read_structured_quantity(context, docs, tier)
                else:
                    raw = None
                proposal = raw if isinstance(raw, TierProposal) else TierProposal(estimate=raw)
                if raw is None and resolver is None:
                    proposal.reason = (
                        "retrieval port not configured; no search performed" if tier == "T2" and self.retriever is None
                        else "no bound numeric quantity in the delivered sources" if tier in {"T1", "T2"}
                        else "engineering inputs/resolver not configured" if tier == "T3"
                        else "analogy inputs/resolver not configured" if tier == "T4"
                        else "model-prior interval not supplied; no model call performed"
                    )
                candidate = proposal.estimate
                if proposal.samples:
                    if candidate is not None or not self.policy.self_consistency:
                        raise ValueError("sample aggregation is an explicit, exclusive experimental condition")
                    if len(proposal.samples) > self.policy.max_saved_samples:
                        raise ValueError("saved sample limit exceeded")
                    for sample in proposal.samples:
                        self._check_sources(sample, outcome.sources)
                    candidate = aggregate_samples(proposal.samples,
                        assumption_id="assumption:samples:" + fingerprint([context.model_dump(), [e.model_dump() for e in proposal.samples]])[:20])
                candidate = candidate or deferred.get(tier)
                if candidate is None:
                    outcome.attempts.append(TierAttempt(tier=tier, status="unavailable", reason=proposal.reason))
                    continue
                candidate = convert_estimate(candidate, context.unit)
                self._check_sources(candidate, outcome.sources)
                kinds = {s.kind for s in outcome.sources if s.source_id in candidate.source_ids}
                if candidate.basis_tier == "T1" and kinds != {"evidence"}:
                    raise ValueError("retrieved quantities retain T2; delivery does not upgrade them to T1")
                if candidate.basis_tier == "T2" and not kinds - {"evidence"}:
                    raise ValueError("T2 requires an actual retrieved source")
                if candidate.basis_tier != tier:
                    if tier in {"T3", "T4"} and TIERS.index(candidate.basis_tier) > TIERS.index(tier):
                        deferred[candidate.basis_tier] = candidate
                        outcome.attempts.append(TierAttempt(tier=tier, status="deferred", reason="arithmetic retains the weakest input tier; try intervening tiers first"))
                        continue
                    raise ValueError("resolver returned the wrong evidence tier")
                outcome.estimate = candidate
                outcome.attempts.append(TierAttempt(tier=tier, status="accepted", reason=candidate.method))
                outcome.needs_recheck = tier == "T5" and (
                    context.share_upper is None or context.share_upper >= self.policy.high_share_threshold)
                if outcome.needs_recheck:
                    outcome.recheck_reason = "high or unknown share has only a model-prior interval: retrieve again or route to QA"
                return outcome
            except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
                outcome.attempts.append(TierAttempt(tier=tier, status="rejected",
                    reason=f"{type(exc).__name__}: {str(exc)[:500]}"))
        return outcome

    @staticmethod
    def _check_sources(estimate, sources):
        if set(estimate.source_ids) - {source.source_id for source in sources}:
            raise ValueError("estimate cites sources not actually delivered")


def to_a1_estimate(outcome: EstimationOutcome, *, object_id: str) -> dict[str, Any]:
    """Exact A1 prompt shape, validated by the existing opt-in A1 contract."""
    from agents.estimation_policy import validate_estimate
    if outcome.estimate is None:
        raise ValueError("there is no completed estimate to serialize")
    estimate = outcome.estimate
    payload = {
        "object_id": object_id, "basis_tier": estimate.basis_tier, "method": estimate.method,
        "derivation": estimate.derivation_or_source, "source": estimate.source_ids or None,
        "value": estimate.value, "range": estimate.interval().model_dump(),
        "confidence": estimate.confidence, "assumption_id": estimate.assumption_id,
        "attempted_tiers": {item.tier: item.reason for item in outcome.attempts},
    }
    return validate_estimate(payload, [s.source_id for s in outcome.sources]).model_dump()


def from_a1_estimate(raw: dict, *, allowed_source_ids: list[str]) -> QuantityEstimate:
    from agents.estimation_policy import validate_estimate
    old = validate_estimate(raw, allowed_source_ids)
    return QuantityEstimate(value=old.value, unit=old.range.unit, range=old.range.model_dump(),
        basis_tier=old.basis_tier, method=old.method,
        derivation_or_source=old.derivation or "Read from " + ", ".join(old.source or []),
        confidence=old.confidence, assumption_id=old.assumption_id, source_ids=old.source or [])


def aggregate_inventory_samples(runs: list[dict], *, object_id: str, functional_unit: str,
                                allowed_source_ids: list[str], assumption_id: str) -> QuantityEstimate:
    """Optional adapter for saved self_consistent_inventory per-run A1 sidecars.

    Runs carry functional_unit and estimates. Legacy zero-mass consensus leaves
    are not quantity observations and are deliberately never imported here.
    """
    samples = []
    for run in runs:
        if run.get("functional_unit") != functional_unit:
            raise ValueError("self-consistency samples have different/unspecified functional units")
        matches = [row for row in run.get("estimates", []) if row.get("object_id") == object_id]
        if len(matches) != 1:
            raise ValueError("every saved run needs exactly one bound quantity sample; no silent dropping")
        samples.append(from_a1_estimate(matches[0], allowed_source_ids=allowed_source_ids))
    return aggregate_samples(samples, assumption_id=assumption_id)


class ClosureCheck(Contract):
    status: Literal["closed", "feasible_interval", "violation", "not_evaluated"]
    parent_range_kg: QuantityRange | None = None
    child_sum_range_kg: QuantityRange | None = None
    known_child_sum_range_kg: QuantityRange | None = None
    point_difference_kg: float | None = None
    tolerance_kg: float | None = None
    needs_recheck: bool = False
    suggestions: list[str] = Field(default_factory=list)
    missing_children: list[str] = Field(default_factory=list)


def check_mass_closure(parent: QuantityEstimate | None,
                       children: dict[str, QuantityEstimate | None], *,
                       policy: EstimationPolicy | None = None) -> ClosureCheck:
    policy = policy or EstimationPolicy()
    missing = [key for key, child in children.items() if child is None]
    if parent is None or not children or all(child is None for child in children.values()):
        return ClosureCheck(status="not_evaluated", missing_children=missing,
            needs_recheck=True, suggestions=["Estimate missing quantities first; never replace missing children with zero."])
    try:
        p = convert_estimate(parent, "kg")
        items = [convert_estimate(child, "kg") for child in children.values() if child is not None]
    except ValueError:
        return ClosureCheck(status="not_evaluated", needs_recheck=True,
            suggestions=["Confirm mass units and mutually exclusive sibling scope; energy/count flows cannot be added to mass."])
    parent_range = p.interval()
    total = QuantityRange(lower=math.fsum(e.interval().lower for e in items),
                          upper=math.fsum(e.interval().upper for e in items), unit="kg")
    tolerance = max(policy.mass_absolute_tolerance_kg,
                    policy.mass_relative_tolerance * max(abs(parent_range.lower), abs(parent_range.upper)))
    if missing:
        excess = total.lower > parent_range.upper+tolerance
        return ClosureCheck(status="violation" if excess else "not_evaluated",
            parent_range_kg=parent_range, known_child_sum_range_kg=total,
            tolerance_kg=tolerance, needs_recheck=True, missing_children=missing,
            suggestions=["Known children already exceed parent mass; check units and duplicate scope."
                         if excess else "Estimate missing children before claiming closure.",
                         "Missing quantities remain unknown; do not insert zero or fictitious loss flows."])
    difference = (math.fsum(e.value for e in items) - p.value
                  if p.value is not None and all(e.value is not None for e in items) else None)
    def beyond(left, right):
        return left > right and not math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)
    violation = beyond(total.lower, parent_range.upper+tolerance) or beyond(parent_range.lower-tolerance, total.upper)
    point_mismatch = difference is not None and beyond(abs(difference), tolerance)
    point_ranges = all(e.interval().lower == e.interval().upper for e in [p, *items])
    status = "violation" if violation else "closed" if point_ranges and not point_mismatch else "feasible_interval"
    return ClosureCheck(status=status, parent_range_kg=parent_range, child_sum_range_kg=total,
        point_difference_kg=difference, tolerance_kg=tolerance,
        needs_recheck=violation or point_mismatch,
        suggestions=(["Check unit conversions, sibling duplication and omitted components.",
                      "Recompute uncertain allocations or obtain better evidence; retain observed quantities.",
                      "Do not invent losses/emissions or silently normalize children to force closure."]
                     if violation or point_mismatch else []))
