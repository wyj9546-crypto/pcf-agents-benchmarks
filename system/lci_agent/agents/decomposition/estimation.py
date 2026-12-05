"""Local A4 bridge for the opt-in A3 BOM coordinator; old modes are untouched."""
from __future__ import annotations

import json

from agents.decomposition.bom_contracts import ScreeningShare
from agents.decomposition.merge import child_index, graph_index
from agents.estimation_protocol import (
    EstimationContext, EstimationOutcome, EstimationProtocol, QuantityEstimate,
    SourceDocument, check_mass_closure, convert_estimate, fingerprint,
    from_a1_estimate, to_a1_estimate,
)

# Ordinal compatibility with A3, not calibrated probabilities.
CONFIDENCE_ORDINAL = {"low": 0.25, "medium": 0.6, "high": 0.9}
_MASS_KINDS = {"product", "assembly", "component", "material", "waste"}


class BOMEstimationBridge:
    def __init__(self, protocol: EstimationProtocol, *, question_id: str | None = None):
        if protocol.policy.online_retrieval and not question_id:
            raise ValueError("online BOM estimation requires the authoritative denylist question_id")
        self.protocol, self.question_id = protocol, question_id

    def identity(self):
        return {"bridge": "bom-estimation/1", "question_id": self.question_id,
                "protocol": self.protocol.identity()}

    def context(self, request, tree, node, evidence, share_upper):
        if self.protocol.policy.online_retrieval and not self.question_id:
            raise ValueError("online BOM estimation requires the authoritative denylist question_id")
        unit = node.quantity_unit or (node.quantity_range.unit if node.quantity_range else None)
        if unit is None and node.kind.value in _MASS_KINDS:
            unit = "kg"
        if unit is None:
            raise ValueError("quantity dimension is unspecified; supply an explicit unit before estimation")
        sources = []
        for artifact in evidence.artifacts:
            kinds = [tag.removeprefix("a4:source_kind:") for tag in artifact.relevance_tags
                     if tag.startswith("a4:source_kind:")]
            if len(kinds) > 1:
                raise ValueError("ambiguous estimation source kind")
            sources.append(SourceDocument(source_id=artifact.evidence_id, title=artifact.title,
                text=artifact.content, locator=artifact.source_locator, kind=kinds[0] if kinds else "evidence"))
        if request.total_mass_kg is not None:
            # This ID identifies an actual public task field, never a made-up paper.
            payload = {"quantities": [{"object_id": tree.root_node_id, "quantity_name": "mass",
                        "value": request.total_mass_kg, "unit": "kg", "confidence": "high"}]}
            sources.append(SourceDocument(source_id="task:mass:" + fingerprint([request.case_id, payload])[:20],
                title="Total mass in the public task", text=json.dumps(payload, sort_keys=True),
                locator="task:" + request.case_id))
        distinct = {}
        for source in sources:
            if source.source_id in distinct and distinct[source.source_id] != source:
                raise ValueError("public task field collides with an existing source identity")
            distinct[source.source_id] = source
        sources = list(distinct.values())
        mass_units = {"kg", "g", "mg", "t", "tonne"}
        return EstimationContext(question_id=self.question_id or request.case_id,
            object_id=node.node_id, quantity_name="mass" if unit in mass_units else "quantity",
            unit=unit, query=f"{request.product_name} {node.name}", functional_unit=request.functional_unit,
            evidence=sources, share_upper=share_upper)

    def estimate(self, context):
        return self.protocol.estimate(context)

    def node_update(self, node, observation, outcome: EstimationOutcome, request):
        encoded = to_a1_estimate(outcome, object_id=node.node_id)
        estimate = outcome.estimate
        data = node.model_dump(mode="json")
        data.update(status="estimated", quantity_value=None, quantity_unit=None,
                    quantity_range=encoded["range"], uncertainty_note=json.dumps(encoded, ensure_ascii=False),
                    evidence_ids=sorted(set(node.evidence_ids) | set(estimate.source_ids)))
        node = type(node).model_validate(data)
        obs = observation.model_copy(deep=True)
        obs.basis_tier, obs.method = estimate.basis_tier, estimate.method
        obs.derivation, obs.source_ids = estimate.derivation_or_source, list(estimate.source_ids)
        obs.assumption_id, obs.confidence = estimate.assumption_id, CONFIDENCE_ORDINAL[estimate.confidence]
        try:
            mass = convert_estimate(estimate, "kg").interval()
        except ValueError:
            mass = None
        if mass is not None and request.total_mass_kg:
            lower, upper = mass.lower / request.total_mass_kg, mass.upper / request.total_mass_kg
            obs.screening_share = ScreeningShare(lower=min(1., lower), upper=min(1., upper),
                basis_tier=estimate.basis_tier, derivation="Estimated mass interval / public whole-product total mass",
                source_ids=list(estimate.source_ids), assumption_id=estimate.assumption_id)
            if estimate.basis_tier == "T5":
                outcome.needs_recheck = upper >= self.protocol.policy.high_share_threshold
                outcome.recheck_reason = ("estimated high-share T5 quantity needs retrieval or QA"
                                          if outcome.needs_recheck else None)
        return node, obs

    def closure_checks(self, request, tree, observations, completed):
        nodes, children = graph_index(tree), child_index(tree)
        def quantity(node_id):
            if node_id in completed:
                return completed[node_id].estimate
            node = nodes[node_id]
            value, interval = node.quantity_value, node.quantity_range
            unit = node.quantity_unit or (interval.unit if interval else None)
            if node_id == tree.root_node_id and request.total_mass_kg is not None:
                value, unit, interval = request.total_mass_kg, "kg", None
            if unit is None or (value is None and interval is None):
                return None
            try:
                return QuantityEstimate(value=value, unit=unit,
                    range=interval.model_dump() if interval else None, basis_tier="T3",
                    method="arithmetic_check_input", confidence="low",
                    derivation_or_source="Quantity from the current tree; this check does not certify its evidence.",
                    assumption_id=f"assumption:closure:{node_id}")
            except ValueError:
                return None
        return {parent: check_mass_closure(quantity(parent),
                    {child.node_id: quantity(child.node_id) for child in group}, policy=self.protocol.policy)
                for parent, group in children.items() if parent in nodes and group
                and nodes[parent].kind.value in _MASS_KINDS}

    def parent_source_check(self, request, tree):
        """A correct child sum cannot hide a root total conflicting with the task."""
        if request.total_mass_kg is None:
            return None
        root = graph_index(tree)[tree.root_node_id]
        unit = root.quantity_unit or (root.quantity_range.unit if root.quantity_range else None)
        if unit is None:
            return None
        reference = QuantityEstimate(value=request.total_mass_kg, unit="kg", basis_tier="T3",
            method="public_task_mass_check", derivation_or_source="Public total mass is the comparison baseline.",
            confidence="high", assumption_id="assumption:public-mass-check")
        candidate = QuantityEstimate(value=root.quantity_value, unit=unit,
            range=root.quantity_range.model_dump() if root.quantity_range else None, basis_tier="T3",
            method="tree_parent_mass_check", derivation_or_source="Root quantity from current model output.",
            confidence="low", assumption_id="assumption:tree-parent-check")
        return check_mass_closure(reference, {root.node_id: candidate}, policy=self.protocol.policy)


def saved_prior_resolver(a1_estimates: dict[str, dict]):
    """Reuse already metered A1 T5 outputs; this helper never samples a model."""
    def resolve(context, sources):
        raw = a1_estimates.get(context.object_id)
        if raw is None:
            return None
        if raw.get("object_id") != context.object_id:
            raise ValueError("saved prior belongs to another object")
        estimate = from_a1_estimate(raw, allowed_source_ids=[s.source_id for s in sources])
        if estimate.basis_tier != "T5":
            raise ValueError("the saved-prior resolver accepts only T5; factual tiers need their original inputs")
        return estimate
    return resolve
