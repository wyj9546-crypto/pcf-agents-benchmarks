"""Pure screening, revocable cutoff, and dispatch rules for BOM v2."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from math import isfinite

from agents.decomposition.bom_contracts import BOMPolicyV2, NodeObservation, PublicBOMRequest
from agents.decomposition.contracts import EvidenceBundle
from datamodel.schemas.task.decomposition_output import DecompositionNode

_MASS_TO_KG = {"kg": 1, "g": 1e-3, "mg": 1e-6, "t": 1e3, "tonne": 1e3}


def screening_upper(
    node: DecompositionNode, observation: NodeObservation, request: PublicBOMRequest,
) -> float | None:
    bounds = []
    if observation.screening_share is not None:
        bounds.append(observation.screening_share.upper)
    if request.total_mass_kg is not None:
        quantity = node.quantity_value
        unit = node.quantity_unit
        if node.quantity_range is not None:
            quantity, unit = node.quantity_range.upper, node.quantity_range.unit
            if quantity is None and (unit or "").casefold() in _MASS_TO_KG:
                # A known lower bound is not an upper bound. Re-estimation must
                # first resolve this open interval before a cutoff is justified.
                return None
        multiplier = _MASS_TO_KG.get((unit or "").casefold())
        if quantity is not None and multiplier is not None:
            bounds.append(min(1.0, quantity * multiplier / request.total_mass_kg))
    # A screening estimate cannot hide a larger directly supported mass bound.
    return max(bounds) if bounds else None


def high_impact(node: DecompositionNode, observation: NodeObservation, policy: BOMPolicyV2) -> bool:
    text = f"{node.name} {observation.category or ''}".casefold()
    return any(term.casefold() in text for term in policy.high_impact_terms)


def dispatch_reasons(
    node: DecompositionNode, observation: NodeObservation,
    upper: float | None, evidence: EvidenceBundle, policy: BOMPolicyV2,
) -> list[str]:
    reasons = []
    # Unknown shares are conservatively important, never silently zero.
    if upper is None or upper >= policy.x:
        reasons.append("importance")
    if (
        (observation.estimated_children is not None and observation.estimated_children > policy.n)
        or observation.multi_material or observation.multi_process
    ):
        reasons.append("complexity")
    cited = set(node.evidence_ids)
    conflict = observation.evidence_conflict or any(
        item.conflict_ids and (item.evidence_id in cited or node.node_id in item.node_hints)
        for item in evidence.artifacts
    )
    if conflict or (
        observation.confidence is not None and observation.confidence < policy.low_confidence
    ):
        reasons.append("risk")
    return reasons


@dataclass
class CutoffLedger:
    active: set[str] = field(default_factory=set)
    upper_total: float = 0

    def reconcile(
        self, upper_bounds: dict[str, float | None], exempt: set[str], policy: BOMPolicyV2,
    ) -> tuple[set[str], set[str]]:
        """Rebuild an antichain frontier's cutoff set; never accumulate stale cuts."""
        if any(
            isinstance(upper, bool) or not isfinite(upper) or not 0 <= upper <= 1
            for upper in upper_bounds.values() if upper is not None
        ):
            raise ValueError("cutoff requires finite whole-product share bounds in [0, 1]")
        previous = set(self.active)
        total = Decimal("0")
        chosen = set()
        threshold = Decimal(str(policy.c))
        cap = Decimal(str(policy.max_truncated_upper))
        eligible = sorted(
            (upper, node_id) for node_id, upper in upper_bounds.items()
            if upper is not None and node_id not in exempt
        )
        for upper, node_id in eligible:
            bound = Decimal(str(upper))
            if bound < threshold and total + bound <= cap:
                total += bound
                chosen.add(node_id)
        self.active, self.upper_total = chosen, float(total)
        return chosen - previous, previous - chosen
