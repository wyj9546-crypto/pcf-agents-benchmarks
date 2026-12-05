"""Deterministically derive graph backlinks from authoritative E records."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from pydantic import BaseModel

from datamodel.schemas.inventory import (
    ActivityDescriptor,
    AssumptionOrUnknown,
    ForegroundProcessNode,
    LCIRelation,
    ProductStructureNode,
    UncertaintyRecordType,
    UncertaintyScope,
)
from datamodel.schemas.inventory.graph import Exchange


_ModelT = TypeVar("_ModelT", bound=BaseModel)
_STOP_TYPES = {
    UncertaintyRecordType.STRUCTURE_STOP,
    UncertaintyRecordType.PROCESS_STOP,
}


def bind_uncertainty_backlinks(
    *,
    records: Sequence[AssumptionOrUnknown],
    product_structure: Sequence[ProductStructureNode] = (),
    foreground_processes: Sequence[ForegroundProcessNode] = (),
    exchanges: Sequence[Exchange] = (),
    relations: Sequence[LCIRelation] = (),
    activity_descriptors: Sequence[ActivityDescriptor] = (),
) -> tuple[
    list[ProductStructureNode],
    list[ForegroundProcessNode],
    list[Exchange],
    list[LCIRelation],
    list[ActivityDescriptor],
]:
    """Treat E ``affected_object_ids`` as the sole backlink authority.

    Provider-supplied object-side uncertainty and stop references are replaced,
    not merged. Explicit task/global records deliberately create no backlinks.
    Unknown targets remain in E and are rejected later by graph validation.
    """

    uncertainty_by_target: dict[str, list[str]] = {}
    structure_stops_by_target: dict[str, list[str]] = {}
    process_stops_by_target: dict[str, list[str]] = {}
    for record in records:
        if record.scope != UncertaintyScope.OBJECT:
            continue
        target = uncertainty_by_target
        if record.record_type == UncertaintyRecordType.STRUCTURE_STOP:
            target = structure_stops_by_target
        elif record.record_type == UncertaintyRecordType.PROCESS_STOP:
            target = process_stops_by_target
        for object_id in record.affected_object_ids:
            target.setdefault(object_id, []).append(record.record_id)

    def uncertainty_ids(identifier: str) -> list[str]:
        return sorted(set(uncertainty_by_target.get(identifier, ())))

    def rebuild(item: _ModelT, identifier: str, **updates: object) -> _ModelT:
        payload = item.model_dump(mode="python")
        payload.update(updates)
        payload["uncertainty_ids"] = uncertainty_ids(identifier)
        return type(item).model_validate(payload)

    bound_structure = [
        rebuild(
            node,
            node.node_id,
            stop_decision_ids=sorted(
                set(structure_stops_by_target.get(node.node_id, ()))
            ),
        )
        for node in product_structure
    ]
    bound_processes = [
        rebuild(
            process,
            process.node_id,
            stop_decision_ids=sorted(
                set(process_stops_by_target.get(process.node_id, ()))
            ),
        )
        for process in foreground_processes
    ]
    bound_exchanges = [
        rebuild(exchange, exchange.exchange_id) for exchange in exchanges
    ]
    bound_relations = [
        rebuild(relation, relation.relation_id) for relation in relations
    ]
    bound_descriptors = [
        rebuild(descriptor, descriptor.descriptor_id)
        for descriptor in activity_descriptors
    ]
    return (
        bound_structure,
        bound_processes,
        bound_exchanges,
        bound_relations,
        bound_descriptors,
    )


__all__ = ["bind_uncertainty_backlinks"]
