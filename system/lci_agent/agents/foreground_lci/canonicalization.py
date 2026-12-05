"""Provider-ID-independent canonicalization for Foreground LCI graphs.

The generation model is allowed to choose temporary identifiers and array
order.  Neither is scientific content, so this module replaces generated
identifiers with IDs derived from typed object semantics and graph position,
remaps every internal reference, and sorts semantically unordered collections.

Canonicalization is deliberately fail-closed.  If typed graph refinement
cannot distinguish two generated objects in the same namespace, choosing an
order would reintroduce provider array order as hidden state.  Such a graph is
therefore rejected instead of receiving arbitrary suffixes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence, TypeVar

from pydantic import BaseModel

from datamodel.schemas.inventory import (
    ActivityDescriptor,
    AssumptionOrUnknown,
    EvidenceAndUncertainty,
    ForegroundLCIAnswer,
    ForegroundProcessNode,
    InventoryExchange,
    LCIRelation,
    ProductStructureNode,
    RelationType,
    make_relation_id,
    make_stable_id,
)


# Refinement can require a number of rounds proportional to graph diameter.  A
# fixed round cap incorrectly rejects long but fully distinguishable chains.
# Instead, permit the theoretical monotonic-partition bound while capping the
# total amount of record/edge scanning.  One work unit is one graph record or
# one directed adjacency entry visited in one refinement round.
_MAX_REFINEMENT_WORK_UNITS = 64_000_000
_ModelT = TypeVar("_ModelT", bound=BaseModel)
_GraphKey = tuple[str, str]


class LCICanonicalizationError(ValueError):
    """A deterministic, machine-classifiable canonicalization failure."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        identifiers: Iterable[str] = (),
    ) -> None:
        self.code = code
        self.identifiers = tuple(sorted(set(identifiers)))
        detail = message
        if self.identifiers:
            detail += f"; identifiers={list(self.identifiers)!r}"
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class CanonicalLCIGraph:
    """Canonical A-F content plus the old-to-canonical identifier map."""

    product_structure: list[ProductStructureNode]
    foreground_processes: list[ForegroundProcessNode]
    exchanges: list[InventoryExchange]
    relations: list[LCIRelation]
    evidence_and_uncertainty: EvidenceAndUncertainty
    activity_descriptors: list[ActivityDescriptor]
    identifier_map: dict[str, str]

    def scientific_content(self) -> dict[str, Any]:
        """Return A-F content in its canonical persisted representation."""

        return {
            "product_structure": [
                item.model_dump(mode="json") for item in self.product_structure
            ],
            "foreground_processes": [
                item.model_dump(mode="json") for item in self.foreground_processes
            ],
            "exchanges": [item.model_dump(mode="json") for item in self.exchanges],
            "relations": [item.model_dump(mode="json") for item in self.relations],
            "evidence_and_uncertainty": (
                self.evidence_and_uncertainty.model_dump(mode="json")
            ),
            "activity_descriptors": [
                item.model_dump(mode="json") for item in self.activity_descriptors
            ],
        }


@dataclass(frozen=True, slots=True)
class _ObjectRecord:
    key: _GraphKey
    model: BaseModel
    base_label: str


def canonicalize_lci_graph(
    *,
    scope_id: str,
    product_structure: Sequence[ProductStructureNode],
    foreground_processes: Sequence[ForegroundProcessNode],
    exchanges: Sequence[InventoryExchange],
    relations: Sequence[LCIRelation],
    evidence_and_uncertainty: EvidenceAndUncertainty,
    activity_descriptors: Sequence[ActivityDescriptor],
) -> CanonicalLCIGraph:
    """Canonicalize a parsed A-F graph without using provider IDs or order.

    ``scope_id`` must itself be stable for the request (normally ``answer_id``).
    It prevents otherwise identical objects from different answers sharing an
    identifier, while preserving repeatability across provider samples for the
    same request.
    """

    if not scope_id.strip():
        raise LCICanonicalizationError(
            "canonicalization_scope_missing",
            "canonicalization requires a non-empty stable scope_id",
        )

    uncertainty_records = evidence_and_uncertainty.assumptions_or_unknowns
    object_records, relation_records = _collect_records(
        product_structure=product_structure,
        foreground_processes=foreground_processes,
        exchanges=exchanges,
        relations=relations,
        uncertainty_records=uncertainty_records,
        activity_descriptors=activity_descriptors,
    )
    all_records = [*object_records, *relation_records]
    records_by_key = {item.key: item for item in all_records}
    _require_unique_provider_identifiers(all_records)

    object_key_by_id = {
        old_id: key
        for key in (item.key for item in object_records)
        if key[0] in {"A", "B", "C", "F"}
        for old_id in [key[1]]
    }
    uncertainty_key_by_id = {
        item.key[1]: item.key for item in object_records if item.key[0] == "E"
    }
    relation_key_by_id = {item.key[1]: item.key for item in relation_records}
    adjacency: dict[_GraphKey, list[tuple[str, _GraphKey]]] = {
        key: [] for key in records_by_key
    }

    def require_key(
        identifier: str,
        lookup: Mapping[str, _GraphKey],
        *,
        field_name: str,
    ) -> _GraphKey:
        key = lookup.get(identifier)
        if key is None:
            raise LCICanonicalizationError(
                "canonicalization_reference_error",
                f"{field_name} references an unknown generated object",
                identifiers=[identifier],
            )
        return key

    def connect(left: _GraphKey, label: str, right: _GraphKey) -> None:
        adjacency[left].append((f"out:{label}", right))
        adjacency[right].append((f"in:{label}", left))

    # Explicit D relations are represented as typed relation nodes.  This also
    # lets E records target a relation without depending on its temporary ID.
    for relation in relations:
        relation_key = ("R", relation.relation_id)
        subject_key = require_key(
            relation.subject_id, object_key_by_id, field_name="relation.subject_id"
        )
        object_key = require_key(
            relation.object_id, object_key_by_id, field_name="relation.object_id"
        )
        if relation.relation_type == RelationType.EQUIVALENT_TO:
            connect(relation_key, "equivalent_endpoint", subject_key)
            connect(relation_key, "equivalent_endpoint", object_key)
        else:
            connect(relation_key, "subject", subject_key)
            connect(relation_key, "object", object_key)

    for node in product_structure:
        key = ("A", node.node_id)
        if node.retained_exchange_id is not None:
            connect(
                key,
                "retained_exchange",
                require_key(
                    node.retained_exchange_id,
                    object_key_by_id,
                    field_name="retained_exchange_id",
                ),
            )
        _connect_uncertainty_references(
            key,
            node.uncertainty_ids,
            "uncertainty",
            uncertainty_key_by_id,
            connect,
        )
        _connect_uncertainty_references(
            key,
            node.stop_decision_ids,
            "structure_stop",
            uncertainty_key_by_id,
            connect,
        )

    for process in foreground_processes:
        key = ("B", process.node_id)
        if process.reference_output_exchange_id is not None:
            connect(
                key,
                "reference_output",
                require_key(
                    process.reference_output_exchange_id,
                    object_key_by_id,
                    field_name="reference_output_exchange_id",
                ),
            )
        _connect_uncertainty_references(
            key,
            process.uncertainty_ids,
            "uncertainty",
            uncertainty_key_by_id,
            connect,
        )
        _connect_uncertainty_references(
            key,
            process.stop_decision_ids,
            "process_stop",
            uncertainty_key_by_id,
            connect,
        )

    for exchange in exchanges:
        key = ("C", exchange.exchange_id)
        if exchange.future_activity_descriptor_id is not None:
            connect(
                key,
                "future_activity_descriptor",
                require_key(
                    exchange.future_activity_descriptor_id,
                    object_key_by_id,
                    field_name="future_activity_descriptor_id",
                ),
            )
        _connect_uncertainty_references(
            key,
            exchange.uncertainty_ids,
            "uncertainty",
            uncertainty_key_by_id,
            connect,
        )

    for descriptor in activity_descriptors:
        key = ("F", descriptor.descriptor_id)
        connect(
            key,
            "source_exchange",
            require_key(
                descriptor.source_exchange_id,
                object_key_by_id,
                field_name="activity_descriptor.source_exchange_id",
            ),
        )
        _connect_uncertainty_references(
            key,
            descriptor.uncertainty_ids,
            "uncertainty",
            uncertainty_key_by_id,
            connect,
        )

    for relation in relations:
        _connect_uncertainty_references(
            ("R", relation.relation_id),
            relation.uncertainty_ids,
            "uncertainty",
            uncertainty_key_by_id,
            connect,
        )

    affected_lookup = {**object_key_by_id, **relation_key_by_id}
    for record in uncertainty_records:
        key = ("E", record.record_id)
        for affected_id in record.affected_object_ids:
            connect(
                key,
                "affected_object",
                require_key(
                    affected_id,
                    affected_lookup,
                    field_name="affected_object_ids",
                ),
            )
        _connect_uncertainty_references(
            key,
            record.uncertainty_ids,
            "uncertainty",
            uncertainty_key_by_id,
            connect,
        )

    certificates = _refine_semantic_certificates(records_by_key, adjacency)
    namespace_prefix = {
        "A": "psn",
        "B": "prc",
        "C": "exc",
        "E": "unc",
        "F": "act",
    }
    object_identifier_map: dict[str, str] = {}
    ids_by_namespace: dict[str, dict[str, list[str]]] = {}
    for record in object_records:
        namespace = record.key[0]
        certificate = certificates[record.key]
        canonical_id = make_stable_id(
            namespace_prefix[namespace], scope_id, namespace, certificate
        )
        ids_by_namespace.setdefault(namespace, {}).setdefault(canonical_id, []).append(
            record.key[1]
        )
        object_identifier_map[record.key[1]] = canonical_id

    collisions = {
        canonical_id: old_ids
        for namespace_ids in ids_by_namespace.values()
        for canonical_id, old_ids in namespace_ids.items()
        if len(old_ids) > 1
    }
    if collisions:
        ambiguous = [item for values in collisions.values() for item in values]
        raise LCICanonicalizationError(
            "canonicalization_ambiguous_objects",
            "semantic graph refinement cannot distinguish generated objects; "
            "arbitrary provider order must not determine canonical IDs",
            identifiers=ambiguous,
        )

    relation_identifier_map: dict[str, str] = {}
    relation_keys_seen: dict[tuple[str, str, str], str] = {}
    for relation in relations:
        subject_id = object_identifier_map[relation.subject_id]
        object_id = object_identifier_map[relation.object_id]
        if relation.relation_type == RelationType.EQUIVALENT_TO:
            subject_id, object_id = sorted((subject_id, object_id))
        semantic_key = (relation.relation_type.value, subject_id, object_id)
        previous = relation_keys_seen.get(semantic_key)
        if previous is not None:
            raise LCICanonicalizationError(
                "canonicalization_duplicate_relation",
                "multiple provider relations collapse to one canonical relation",
                identifiers=[previous, relation.relation_id],
            )
        relation_keys_seen[semantic_key] = relation.relation_id
        relation_identifier_map[relation.relation_id] = make_relation_id(*semantic_key)

    identifier_map = {**object_identifier_map, **relation_identifier_map}
    canonical_uncertainty_ids = {
        old_id: object_identifier_map[old_id]
        for old_id in uncertainty_key_by_id
    }

    canonical_product_structure = sorted(
        (
            _rebuild(
                node,
                node_id=object_identifier_map[node.node_id],
                retained_exchange_id=_optional_remap(
                    node.retained_exchange_id, object_identifier_map
                ),
                stop_decision_ids=_remap_sorted(
                    node.stop_decision_ids, canonical_uncertainty_ids
                ),
                evidence_ids=sorted(node.evidence_ids),
                uncertainty_ids=_remap_sorted(
                    node.uncertainty_ids, canonical_uncertainty_ids
                ),
            )
            for node in product_structure
        ),
        key=lambda item: item.node_id,
    )
    canonical_processes = sorted(
        (
            _rebuild(
                process,
                node_id=object_identifier_map[process.node_id],
                reference_output_exchange_id=_optional_remap(
                    process.reference_output_exchange_id, object_identifier_map
                ),
                stop_decision_ids=_remap_sorted(
                    process.stop_decision_ids, canonical_uncertainty_ids
                ),
                evidence_ids=sorted(process.evidence_ids),
                uncertainty_ids=_remap_sorted(
                    process.uncertainty_ids, canonical_uncertainty_ids
                ),
            )
            for process in foreground_processes
        ),
        key=lambda item: item.node_id,
    )
    canonical_exchanges = sorted(
        (
            _rebuild(
                exchange,
                exchange_id=object_identifier_map[exchange.exchange_id],
                future_activity_descriptor_id=_optional_remap(
                    exchange.future_activity_descriptor_id, object_identifier_map
                ),
                evidence_ids=sorted(exchange.evidence_ids),
                uncertainty_ids=_remap_sorted(
                    exchange.uncertainty_ids, canonical_uncertainty_ids
                ),
            )
            for exchange in exchanges
        ),
        key=lambda item: item.exchange_id,
    )
    canonical_descriptors = sorted(
        (
            _rebuild(
                descriptor,
                descriptor_id=object_identifier_map[descriptor.descriptor_id],
                source_exchange_id=object_identifier_map[descriptor.source_exchange_id],
                evidence_ids=sorted(descriptor.evidence_ids),
                uncertainty_ids=_remap_sorted(
                    descriptor.uncertainty_ids, canonical_uncertainty_ids
                ),
            )
            for descriptor in activity_descriptors
        ),
        key=lambda item: item.descriptor_id,
    )
    canonical_relations = sorted(
        (
            _canonical_relation(
                relation,
                object_identifier_map=object_identifier_map,
                relation_identifier_map=relation_identifier_map,
                uncertainty_identifier_map=canonical_uncertainty_ids,
            )
            for relation in relations
        ),
        key=lambda item: item.relation_id,
    )
    canonical_records = sorted(
        (
            _rebuild(
                record,
                record_id=canonical_uncertainty_ids[record.record_id],
                affected_object_ids=_remap_sorted(
                    record.affected_object_ids, identifier_map
                ),
                evidence_ids=sorted(record.evidence_ids),
                uncertainty_ids=_remap_sorted(
                    record.uncertainty_ids, canonical_uncertainty_ids
                ),
                unresolved_fields=sorted(record.unresolved_fields),
            )
            for record in uncertainty_records
        ),
        key=lambda item: item.record_id,
    )
    canonical_evidence = EvidenceAndUncertainty(
        evidence_references=sorted(
            evidence_and_uncertainty.evidence_references,
            key=lambda item: (item.evidence_id, _canonical_json(item.model_dump(mode="json"))),
        ),
        assumptions_or_unknowns=canonical_records,
    )

    return CanonicalLCIGraph(
        product_structure=canonical_product_structure,
        foreground_processes=canonical_processes,
        exchanges=canonical_exchanges,
        relations=canonical_relations,
        evidence_and_uncertainty=canonical_evidence,
        activity_descriptors=canonical_descriptors,
        identifier_map=identifier_map,
    )


def canonicalize_foreground_lci_answer(
    answer: ForegroundLCIAnswer,
    *,
    scope_id: str | None = None,
) -> ForegroundLCIAnswer:
    """Canonicalize and revalidate one complete ``ForegroundLCIAnswer``."""

    graph = canonicalize_lci_graph(
        scope_id=scope_id or answer.answer_id,
        product_structure=answer.product_structure,
        foreground_processes=answer.foreground_processes,
        exchanges=answer.exchanges,
        relations=answer.relations,
        evidence_and_uncertainty=answer.evidence_and_uncertainty,
        activity_descriptors=answer.activity_descriptors,
    )
    return ForegroundLCIAnswer(
        schema_version=answer.schema_version,
        contract_type=answer.contract_type,
        case_id=answer.case_id,
        answer_id=answer.answer_id,
        product_structure=graph.product_structure,
        foreground_processes=graph.foreground_processes,
        exchanges=graph.exchanges,
        relations=graph.relations,
        evidence_and_uncertainty=graph.evidence_and_uncertainty,
        activity_descriptors=graph.activity_descriptors,
        mapping_interface=answer.mapping_interface,
    )


def canonicalize_validation_findings(
    findings: Sequence[_ModelT],
    identifier_map: Mapping[str, str],
) -> list[_ModelT]:
    """Remap and deterministically order finding targets and finding rows."""

    canonical: list[_ModelT] = []
    for finding in findings:
        if "target_ids" not in type(finding).model_fields:
            raise TypeError("validation finding model must define target_ids")
        target_ids = [identifier_map.get(item, item) for item in finding.target_ids]
        canonical.append(_rebuild(finding, target_ids=sorted(set(target_ids))))
    return sorted(canonical, key=lambda item: _canonical_json(item.model_dump(mode="json")))


def canonical_scientific_hash(
    *,
    case_id: str,
    task_id: str,
    answer_id: str,
    status: str | Enum,
    graph: CanonicalLCIGraph,
    validation_findings: Sequence[BaseModel] = (),
) -> str:
    """Hash canonical scientific content, excluding volatile runtime audit data."""

    status_value = status.value if isinstance(status, Enum) else status
    findings = canonicalize_validation_findings(
        validation_findings, graph.identifier_map
    )
    payload = {
        "case_id": case_id,
        "task_id": task_id,
        "answer_id": answer_id,
        "status": status_value,
        **graph.scientific_content(),
        "validation_findings": [item.model_dump(mode="json") for item in findings],
    }
    encoded = _canonical_json(payload).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _collect_records(
    *,
    product_structure: Sequence[ProductStructureNode],
    foreground_processes: Sequence[ForegroundProcessNode],
    exchanges: Sequence[InventoryExchange],
    relations: Sequence[LCIRelation],
    uncertainty_records: Sequence[AssumptionOrUnknown],
    activity_descriptors: Sequence[ActivityDescriptor],
) -> tuple[list[_ObjectRecord], list[_ObjectRecord]]:
    objects = [
        *(
            _ObjectRecord(("A", item.node_id), item, _base_label("A", item))
            for item in product_structure
        ),
        *(
            _ObjectRecord(("B", item.node_id), item, _base_label("B", item))
            for item in foreground_processes
        ),
        *(
            _ObjectRecord(("C", item.exchange_id), item, _base_label("C", item))
            for item in exchanges
        ),
        *(
            _ObjectRecord(("E", item.record_id), item, _base_label("E", item))
            for item in uncertainty_records
        ),
        *(
            _ObjectRecord(("F", item.descriptor_id), item, _base_label("F", item))
            for item in activity_descriptors
        ),
    ]
    relation_records = [
        _ObjectRecord(("R", item.relation_id), item, _base_label("R", item))
        for item in relations
    ]
    return objects, relation_records


def _base_label(namespace: str, item: BaseModel) -> str:
    payload = item.model_dump(mode="json", exclude_none=True)
    id_and_link_fields = {
        "A": {"node_id", "retained_exchange_id", "stop_decision_ids"},
        "B": {"node_id", "reference_output_exchange_id", "stop_decision_ids"},
        "C": {"exchange_id", "future_activity_descriptor_id"},
        "E": {"record_id", "affected_object_ids"},
        "F": {"descriptor_id", "source_exchange_id"},
        "R": {"relation_id", "subject_id", "object_id"},
    }[namespace]
    for field_name in id_and_link_fields | {"uncertainty_ids"}:
        payload.pop(field_name, None)
    # Quantities are mutable scientific attributes, not object identity. Their
    # values must change the final scientific hash without renaming the product
    # or exchange that carries them.
    if namespace == "A":
        payload.pop("retained_quantity", None)
    elif namespace == "C":
        payload.pop("quantity", None)
    for field_name in ("evidence_ids", "unresolved_fields"):
        if field_name in payload:
            payload[field_name] = sorted(payload[field_name])
    return _canonical_json({"namespace": namespace, "semantic": payload})


def _require_unique_provider_identifiers(records: Sequence[_ObjectRecord]) -> None:
    owners: dict[str, list[str]] = {}
    for record in records:
        owners.setdefault(record.key[1], []).append(record.key[0])
    duplicates = {
        identifier: namespaces
        for identifier, namespaces in owners.items()
        if len(namespaces) > 1
    }
    if duplicates:
        raise LCICanonicalizationError(
            "canonicalization_identifier_collision",
            "provider identifiers must be globally unambiguous before remapping",
            identifiers=duplicates,
        )


def _connect_uncertainty_references(
    owner_key: _GraphKey,
    record_ids: Sequence[str],
    label: str,
    uncertainty_key_by_id: Mapping[str, _GraphKey],
    connect,
) -> None:
    for record_id in record_ids:
        record_key = uncertainty_key_by_id.get(record_id)
        if record_key is None:
            raise LCICanonicalizationError(
                "canonicalization_reference_error",
                f"{label} references an unknown uncertainty record",
                identifiers=[record_id],
            )
        connect(owner_key, label, record_key)


def _refine_semantic_certificates(
    records_by_key: Mapping[_GraphKey, _ObjectRecord],
    adjacency: Mapping[_GraphKey, Sequence[tuple[str, _GraphKey]]],
) -> dict[_GraphKey, str]:
    ordered_keys = sorted(records_by_key, key=lambda key: (key[0], records_by_key[key].base_label))
    initial_labels = {key: records_by_key[key].base_label for key in ordered_keys}
    ranks = _rank_signatures(initial_labels)

    # Each non-stable round must split at least one existing class because the
    # signature includes self_class.  Therefore n + 1 rounds are a strict
    # convergence bound for n records (including the final no-split check).
    theoretical_round_limit = max(1, len(ordered_keys) + 1)
    work_per_round = max(
        1,
        len(ordered_keys) + sum(len(neighbors) for neighbors in adjacency.values()),
    )
    budget_round_limit = _MAX_REFINEMENT_WORK_UNITS // work_per_round
    if budget_round_limit < 1:
        raise LCICanonicalizationError(
            "canonicalization_refinement_budget_exceeded",
            "typed graph refinement exceeds the deterministic work budget "
            "before its first round",
        )
    round_limit = min(theoretical_round_limit, budget_round_limit)

    for _round in range(round_limit):
        signatures = {
            key: _canonical_json(
                {
                    "self_class": ranks[key],
                    "neighbors": sorted(
                        (label, ranks[neighbor])
                        for label, neighbor in adjacency[key]
                    ),
                }
            )
            for key in ordered_keys
        }
        refined = _rank_signatures(signatures)
        # Including self_class makes refinement monotonic: unchanged class
        # count means the partition can no longer split.
        if len(set(refined.values())) == len(set(ranks.values())):
            ranks = refined
            break
        ranks = refined
    else:
        if round_limit < theoretical_round_limit:
            raise LCICanonicalizationError(
                "canonicalization_refinement_budget_exceeded",
                "typed graph refinement did not stabilize within the "
                f"{_MAX_REFINEMENT_WORK_UNITS:,}-unit deterministic work budget",
            )
        raise LCICanonicalizationError(
            "canonicalization_refinement_limit",
            "typed graph refinement violated its monotonic convergence bound",
        )

    return {
        key: _canonical_json(
            {
                "base": records_by_key[key].base_label,
                "class": ranks[key],
                "neighbors": sorted(
                    (label, ranks[neighbor]) for label, neighbor in adjacency[key]
                ),
            }
        )
        for key in ordered_keys
    }


def _rank_signatures(signatures: Mapping[_GraphKey, str]) -> dict[_GraphKey, int]:
    rank_by_signature = {
        signature: rank
        for rank, signature in enumerate(sorted(set(signatures.values())))
    }
    return {key: rank_by_signature[signature] for key, signature in signatures.items()}


def _canonical_relation(
    relation: LCIRelation,
    *,
    object_identifier_map: Mapping[str, str],
    relation_identifier_map: Mapping[str, str],
    uncertainty_identifier_map: Mapping[str, str],
) -> LCIRelation:
    subject_id = object_identifier_map[relation.subject_id]
    object_id = object_identifier_map[relation.object_id]
    if relation.relation_type == RelationType.EQUIVALENT_TO:
        subject_id, object_id = sorted((subject_id, object_id))
    return _rebuild(
        relation,
        relation_id=relation_identifier_map[relation.relation_id],
        subject_id=subject_id,
        object_id=object_id,
        evidence_ids=sorted(relation.evidence_ids),
        uncertainty_ids=_remap_sorted(
            relation.uncertainty_ids, uncertainty_identifier_map
        ),
    )


def _optional_remap(
    identifier: str | None,
    identifier_map: Mapping[str, str],
) -> str | None:
    return None if identifier is None else identifier_map[identifier]


def _remap_sorted(
    identifiers: Sequence[str],
    identifier_map: Mapping[str, str],
) -> list[str]:
    return sorted(identifier_map[item] for item in identifiers)


def _rebuild(item: _ModelT, **updates: Any) -> _ModelT:
    payload = item.model_dump(mode="python", round_trip=True)
    payload.update(updates)
    return type(item).model_validate(payload)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


__all__ = [
    "CanonicalLCIGraph",
    "LCICanonicalizationError",
    "canonical_scientific_hash",
    "canonicalize_foreground_lci_answer",
    "canonicalize_lci_graph",
    "canonicalize_validation_findings",
]
