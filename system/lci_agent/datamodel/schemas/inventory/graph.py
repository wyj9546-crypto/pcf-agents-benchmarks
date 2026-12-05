"""Foreground LCI graph objects and aggregate invariants."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from datamodel.schemas.inventory.common import (
    EvidenceBoundModel,
    LCISchemaModel,
    MAX_LCI_EVIDENCE_RECORDS,
    MAX_LCI_OBJECTS,
    MAX_LCI_REFERENCES_PER_ITEM,
    MAX_LCI_RELATIONS,
    MappingInterfaceMode,
    NonEmptyStr,
    SCHEMA_VERSION,
    SchemaVersion,
    Sha256Digest,
    StableId,
    make_relation_id,
    validate_unique,
)
from datamodel.schemas.inventory.quantity import QuantityState, QuantityStatus


class ProductStructureKind(str, Enum):
    PRODUCT = "product"
    SUBSYSTEM = "subsystem"
    COMPONENT = "component"
    MATERIAL = "material"


class ProcessRole(str, Enum):
    MANUFACTURING = "manufacturing"
    ASSEMBLY = "assembly"
    PACKAGING = "packaging"
    TRANSPORT = "transport"
    USE = "use"
    TREATMENT = "treatment"
    OTHER = "other"


class BoundaryRole(str, Enum):
    INPUT = "input"
    OUTPUT = "output"
    INTERNAL = "internal"
    NOT_APPLICABLE = "not_applicable"


class FlowCategory(str, Enum):
    MATERIAL = "material"
    COMPONENT = "component"
    INTERMEDIATE_PRODUCT = "intermediate_product"
    REFERENCE_PRODUCT = "reference_product"
    CO_PRODUCT = "co_product"
    CHEMICAL = "chemical"
    AUXILIARY_MATERIAL = "auxiliary_material"
    PACKAGING = "packaging"
    ENERGY = "energy"
    WATER = "water"
    TRANSPORT_SERVICE = "transport_service"
    WASTE = "waste"
    WASTEWATER = "wastewater"
    DIRECT_EMISSION = "direct_emission"
    OTHER = "other"


class RelationType(str, Enum):
    COMPONENT_OF = "component_of"
    MATERIAL_OF = "material_of"
    INPUT_TO = "input_to"
    OUTPUT_OF = "output_of"
    TRANSPORTED_BY = "transported_by"
    TREATED_BY = "treated_by"
    DERIVED_FROM = "derived_from"
    EQUIVALENT_TO = "equivalent_to"


class UncertaintyRecordType(str, Enum):
    ASSUMPTION = "assumption"
    UNKNOWN = "unknown"
    CONFLICT = "conflict"
    DATA_GAP = "data_gap"
    STRUCTURE_STOP = "structure_stop"
    PROCESS_STOP = "process_stop"
    BOUNDARY_DECISION = "boundary_decision"
    BUDGET_INTERRUPTION = "budget_interruption"


class UncertaintyScope(str, Enum):
    """Authority scope for an E uncertainty record."""

    OBJECT = "object"
    TASK_GLOBAL = "task_global"


class ProductStructureNode(EvidenceBoundModel):
    node_id: StableId
    name: NonEmptyStr
    node_type: ProductStructureKind
    description: str | None = None
    retained_quantity: QuantityState | None = None
    retained_exchange_id: StableId | None = None
    stop_decision_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )

    @field_validator("stop_decision_ids")
    @classmethod
    def _unique_stops(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "stop_decision_ids")

    @model_validator(mode="after")
    def _quantity_has_one_authority(self) -> Self:
        if self.retained_quantity is not None and self.retained_exchange_id is not None:
            raise ValueError(
                "retained quantity must be stored locally or reference an exchange, not both"
            )
        return self


class ForegroundProcessNode(EvidenceBoundModel):
    node_id: StableId
    name: NonEmptyStr
    stage: NonEmptyStr
    role: ProcessRole
    geography: str | None = None
    temporal_scope: str | None = None
    technology: str | None = None
    granularity: NonEmptyStr
    reference_output_exchange_id: StableId | None = None
    stop_decision_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )

    @field_validator("stop_decision_ids")
    @classmethod
    def _unique_stops(cls, value: list[str]) -> list[str]:
        return validate_unique(value, "stop_decision_ids")


class InventoryExchange(EvidenceBoundModel):
    """Generic exchange; specialized subclasses use the same quantity ledger."""

    exchange_type: Literal["other"] = "other"
    exchange_id: StableId
    name: NonEmptyStr
    flow_category: Literal[FlowCategory.DIRECT_EMISSION, FlowCategory.OTHER]
    quantity: QuantityState
    system_boundary_role: BoundaryRole
    future_activity_descriptor_id: StableId | None = None
    description: str | None = None

    @model_validator(mode="after")
    def _direct_emission_leaves_system(self) -> Self:
        if (
            self.flow_category == FlowCategory.DIRECT_EMISSION
            and self.system_boundary_role != BoundaryRole.OUTPUT
        ):
            raise ValueError("direct_emission must be an output-boundary exchange")
        return self


class MaterialExchange(InventoryExchange):
    exchange_type: Literal["material"] = "material"
    flow_category: Literal[
        FlowCategory.MATERIAL,
        FlowCategory.COMPONENT,
        FlowCategory.INTERMEDIATE_PRODUCT,
        FlowCategory.REFERENCE_PRODUCT,
        FlowCategory.CO_PRODUCT,
        FlowCategory.CHEMICAL,
        FlowCategory.AUXILIARY_MATERIAL,
        FlowCategory.PACKAGING,
    ]


class EnergyExchange(InventoryExchange):
    exchange_type: Literal["energy"] = "energy"
    flow_category: Literal[FlowCategory.ENERGY] = FlowCategory.ENERGY


class WaterExchange(InventoryExchange):
    exchange_type: Literal["water"] = "water"
    flow_category: Literal[FlowCategory.WATER] = FlowCategory.WATER


class TransportExchange(InventoryExchange):
    exchange_type: Literal["transport"] = "transport"
    flow_category: Literal[FlowCategory.TRANSPORT_SERVICE] = FlowCategory.TRANSPORT_SERVICE


class WasteExchange(InventoryExchange):
    exchange_type: Literal["waste"] = "waste"
    flow_category: Literal[FlowCategory.WASTE, FlowCategory.WASTEWATER]


Exchange = Annotated[
    InventoryExchange
    | MaterialExchange
    | EnergyExchange
    | WaterExchange
    | TransportExchange
    | WasteExchange,
    Field(discriminator="exchange_type"),
]


class EvidenceReference(LCISchemaModel):
    evidence_id: StableId
    source_id: StableId
    title: NonEmptyStr
    locator: NonEmptyStr
    claim: NonEmptyStr
    content_hash: Sha256Digest | None = None
    source_url: str | None = None


class AssumptionOrUnknown(EvidenceBoundModel):
    record_id: StableId
    record_type: UncertaintyRecordType
    scope: UncertaintyScope = UncertaintyScope.OBJECT
    statement: NonEmptyStr
    affected_object_ids: list[StableId] = Field(
        default_factory=list, max_length=MAX_LCI_OBJECTS
    )
    stop_reason: str | None = None
    unresolved_fields: list[NonEmptyStr] = Field(
        default_factory=list, max_length=MAX_LCI_REFERENCES_PER_ITEM
    )

    @field_validator("affected_object_ids", "unresolved_fields")
    @classmethod
    def _unique_values(cls, value: list[str], info) -> list[str]:
        return validate_unique(value, info.field_name)

    @model_validator(mode="after")
    def _stop_has_reason(self) -> Self:
        stop_types = {
            UncertaintyRecordType.STRUCTURE_STOP,
            UncertaintyRecordType.PROCESS_STOP,
            UncertaintyRecordType.BUDGET_INTERRUPTION,
        }
        if self.record_type in stop_types and not self.stop_reason:
            raise ValueError("stop and interruption records require stop_reason")
        if self.record_type in stop_types and not self.affected_object_ids:
            raise ValueError("stop and interruption records require affected_object_ids")
        if self.scope == UncertaintyScope.TASK_GLOBAL and self.affected_object_ids:
            raise ValueError("task_global E records must not declare affected_object_ids")
        if self.scope == UncertaintyScope.TASK_GLOBAL and self.record_type in stop_types:
            raise ValueError("stop and interruption records must use object scope")
        if self.record_type in {
            UncertaintyRecordType.UNKNOWN,
            UncertaintyRecordType.DATA_GAP,
        } and not self.unresolved_fields:
            raise ValueError("unknown and data_gap records require unresolved_fields")
        return self


class EvidenceAndUncertainty(LCISchemaModel):
    evidence_references: list[EvidenceReference] = Field(
        default_factory=list, max_length=MAX_LCI_EVIDENCE_RECORDS
    )
    assumptions_or_unknowns: list[AssumptionOrUnknown] = Field(
        default_factory=list, max_length=MAX_LCI_EVIDENCE_RECORDS
    )

    @model_validator(mode="after")
    def _identifiers_are_unique(self) -> Self:
        validate_unique(
            [item.evidence_id for item in self.evidence_references], "evidence IDs"
        )
        validate_unique(
            [item.record_id for item in self.assumptions_or_unknowns],
            "uncertainty record IDs",
        )
        return self


class ActivityDescriptor(EvidenceBoundModel):
    """Source-agnostic Phase 2 hand-off; never a factor-selection result."""

    descriptor_id: StableId
    interface_type: Literal[MappingInterfaceMode.FUTURE_INTERFACE] = (
        MappingInterfaceMode.FUTURE_INTERFACE
    )
    source_exchange_id: StableId
    activity: NonEmptyStr
    reference_flow: NonEmptyStr
    geography: str | None = None
    temporal_scope: str | None = None
    technology: str | None = None
    boundary: NonEmptyStr
    stop_reason: Literal["mapping_ready_background_activity"] = (
        "mapping_ready_background_activity"
    )


class LCIRelation(EvidenceBoundModel):
    relation_id: StableId
    relation_type: RelationType
    subject_id: StableId
    object_id: StableId
    rationale: str | None = None

    @model_validator(mode="after")
    def _stable_and_canonical(self) -> Self:
        if self.subject_id == self.object_id:
            raise ValueError("relations must not be self-referential")
        if self.relation_type == RelationType.EQUIVALENT_TO:
            if self.subject_id > self.object_id:
                raise ValueError("equivalent_to endpoints must use lexical canonical order")
        expected = make_relation_id(
            self.relation_type.value, self.subject_id, self.object_id
        )
        if self.relation_id != expected:
            raise ValueError(f"relation_id must be deterministic: expected {expected}")
        return self


class ForegroundLCIAnswer(LCISchemaModel):
    """Canonical A-F Phase 1 response and invariant boundary."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    contract_type: Literal["foreground_lci_answer"] = "foreground_lci_answer"
    case_id: StableId
    answer_id: StableId
    product_structure: list[ProductStructureNode] = Field(
        ..., min_length=1, max_length=MAX_LCI_OBJECTS
    )
    foreground_processes: list[ForegroundProcessNode] = Field(
        default_factory=list, max_length=MAX_LCI_OBJECTS
    )
    exchanges: list[Exchange] = Field(
        default_factory=list, max_length=MAX_LCI_OBJECTS
    )
    relations: list[LCIRelation] = Field(
        default_factory=list, max_length=MAX_LCI_RELATIONS
    )
    evidence_and_uncertainty: EvidenceAndUncertainty = Field(
        default_factory=EvidenceAndUncertainty
    )
    activity_descriptors: list[ActivityDescriptor] = Field(
        default_factory=list, max_length=MAX_LCI_OBJECTS
    )
    mapping_interface: Literal[MappingInterfaceMode.FUTURE_INTERFACE] = (
        MappingInterfaceMode.FUTURE_INTERFACE
    )

    @model_validator(mode="after")
    def _validate_graph(self) -> Self:
        object_groups = self._object_groups()
        self._validate_unique_identifiers()
        self._validate_references(object_groups)
        self._validate_relations(object_groups)
        self._validate_process_and_descriptor_pointers(object_groups)
        self._validate_component_graph()
        return self

    def _object_groups(self) -> dict[str, dict[str, object]]:
        return {
            "product": {item.node_id: item for item in self.product_structure},
            "process": {item.node_id: item for item in self.foreground_processes},
            "exchange": {item.exchange_id: item for item in self.exchanges},
            "descriptor": {item.descriptor_id: item for item in self.activity_descriptors},
        }

    def _validate_unique_identifiers(self) -> None:
        all_ids = [
            *(item.node_id for item in self.product_structure),
            *(item.node_id for item in self.foreground_processes),
            *(item.exchange_id for item in self.exchanges),
            *(item.descriptor_id for item in self.activity_descriptors),
        ]
        validate_unique(all_ids, "A/B/C/F object IDs")
        validate_unique([item.relation_id for item in self.relations], "relation IDs")
        relation_keys = [
            f"{item.relation_type.value}\x1f{item.subject_id}\x1f{item.object_id}"
            for item in self.relations
        ]
        validate_unique(relation_keys, "normalized relations")
        roots = [
            item
            for item in self.product_structure
            if item.node_type == ProductStructureKind.PRODUCT
        ]
        if not roots:
            raise ValueError("product_structure requires at least one product node")

    def _validate_references(self, object_groups: dict[str, dict[str, object]]) -> None:
        evidence_ids = {
            item.evidence_id
            for item in self.evidence_and_uncertainty.evidence_references
        }
        uncertainty_ids = {
            item.record_id
            for item in self.evidence_and_uncertainty.assumptions_or_unknowns
        }
        uncertainty_records = {
            item.record_id: item
            for item in self.evidence_and_uncertainty.assumptions_or_unknowns
        }
        evidence_bound: list[EvidenceBoundModel] = [
            *self.product_structure,
            *self.foreground_processes,
            *self.exchanges,
            *self.relations,
            *self.activity_descriptors,
            *self.evidence_and_uncertainty.assumptions_or_unknowns,
        ]
        for item in evidence_bound:
            missing_evidence = set(item.evidence_ids) - evidence_ids
            missing_uncertainty = set(item.uncertainty_ids) - uncertainty_ids
            if missing_evidence or missing_uncertainty:
                raise ValueError(
                    "graph object references unknown evidence or uncertainty IDs: "
                    f"evidence={sorted(missing_evidence)}, "
                    f"uncertainty={sorted(missing_uncertainty)}"
                )
        all_object_ids = {
            identifier
            for group in object_groups.values()
            for identifier in group
        } | {relation.relation_id for relation in self.relations}
        for record in self.evidence_and_uncertainty.assumptions_or_unknowns:
            missing = set(record.affected_object_ids) - all_object_ids
            if missing:
                raise ValueError(
                    f"uncertainty record references unknown objects: {sorted(missing)}"
                )
        for exchange in self.exchanges:
            evidence_id = exchange.quantity.derivation_evidence_id
            if evidence_id is not None and evidence_id not in evidence_ids:
                raise ValueError("quantity derivation_evidence_id must reference E evidence")
            self._require_unknown_record(
                exchange.exchange_id,
                exchange.quantity,
                exchange.uncertainty_ids,
                uncertainty_records,
            )
        for node in self.product_structure:
            if node.retained_quantity is not None:
                self._require_unknown_record(
                    node.node_id,
                    node.retained_quantity,
                    node.uncertainty_ids,
                    uncertainty_records,
                )
            self._require_stop_records(
                node.node_id,
                node.stop_decision_ids,
                UncertaintyRecordType.STRUCTURE_STOP,
                uncertainty_records,
            )
        for process in self.foreground_processes:
            self._require_stop_records(
                process.node_id,
                process.stop_decision_ids,
                UncertaintyRecordType.PROCESS_STOP,
                uncertainty_records,
            )

    @staticmethod
    def _require_unknown_record(
        object_id: str,
        quantity: QuantityState,
        uncertainty_ids: list[str],
        records: dict[str, AssumptionOrUnknown],
    ) -> None:
        if quantity.state != QuantityStatus.UNKNOWN:
            return
        allowed = {UncertaintyRecordType.UNKNOWN, UncertaintyRecordType.DATA_GAP}
        matching = [
            records[record_id]
            for record_id in uncertainty_ids
            if records[record_id].record_type in allowed
            and object_id in records[record_id].affected_object_ids
        ]
        if not matching:
            raise ValueError("unknown quantity requires a linked E unknown or data_gap record")

    @staticmethod
    def _require_stop_records(
        object_id: str,
        stop_ids: list[str],
        expected_type: UncertaintyRecordType,
        records: dict[str, AssumptionOrUnknown],
    ) -> None:
        for stop_id in stop_ids:
            record = records.get(stop_id)
            if (
                record is None
                or record.record_type != expected_type
                or object_id not in record.affected_object_ids
            ):
                raise ValueError(
                    "stop_decision_ids must reference matching E "
                    f"{expected_type.value} records"
                )

    def _validate_relations(self, object_groups: dict[str, dict[str, object]]) -> None:
        product = object_groups["product"]
        process = object_groups["process"]
        exchange = object_groups["exchange"]
        descriptor = object_groups["descriptor"]
        buckets = (product, process, exchange, descriptor)
        specialist_pairs: set[tuple[str, str]] = set()
        input_pairs: set[tuple[str, str]] = set()
        for relation in self.relations:
            subject = relation.subject_id
            object_id = relation.object_id
            relation_type = relation.relation_type
            if relation_type == RelationType.COMPONENT_OF:
                self._check_component_of(relation, product)
            elif relation_type == RelationType.MATERIAL_OF:
                self._check_material_of(relation, product)
            elif relation_type in {RelationType.INPUT_TO, RelationType.OUTPUT_OF}:
                self._require_endpoint(subject, exchange, relation_type.value, "exchange subject")
                self._require_endpoint(object_id, process, relation_type.value, "process object")
                if relation_type == RelationType.INPUT_TO:
                    input_pairs.add((subject, object_id))
            elif relation_type == RelationType.TRANSPORTED_BY:
                self._check_transported_by(relation, exchange, process)
                specialist_pairs.add((subject, object_id))
            elif relation_type == RelationType.TREATED_BY:
                self._check_treated_by(relation, exchange, process)
                specialist_pairs.add((subject, object_id))
            elif relation_type == RelationType.DERIVED_FROM:
                self._require_endpoint(subject, product, relation_type.value, "structure subject")
                self._require_endpoint(object_id, exchange, relation_type.value, "exchange object")
                if not isinstance(exchange[object_id], MaterialExchange):
                    raise ValueError("derived_from object must be a material exchange")
            else:
                matching_bucket = next(
                    (
                        group
                        for group in buckets
                        if subject in group and object_id in group
                    ),
                    None,
                )
                if matching_bucket is None:
                    raise ValueError(
                        "equivalent_to endpoints must belong to the same A/B/C/F class"
                    )
                if not self._equivalent_endpoints_compatible(
                    matching_bucket[subject], matching_bucket[object_id]
                ):
                    raise ValueError(
                        "equivalent_to endpoints must have compatible semantic types"
                    )
        overlap = specialist_pairs & input_pairs
        if overlap:
            raise ValueError(
                "transported_by/treated_by and input_to are mutually exclusive for the same pair"
            )

    @staticmethod
    def _require_endpoint(
        identifier: str, group: dict[str, object], relation: str, expected: str
    ) -> None:
        if identifier not in group:
            raise ValueError(f"{relation} requires {expected}")

    @staticmethod
    def _equivalent_endpoints_compatible(subject: object, target: object) -> bool:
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
            return (
                subject.exchange_type == target.exchange_type
                and subject.flow_category == target.flow_category
            )
        return isinstance(subject, ActivityDescriptor) and isinstance(
            target, ActivityDescriptor
        )

    @staticmethod
    def _check_component_of(
        relation: LCIRelation, product: dict[str, object]
    ) -> None:
        subject = product.get(relation.subject_id)
        target = product.get(relation.object_id)
        if not isinstance(subject, ProductStructureNode) or not isinstance(
            target, ProductStructureNode
        ):
            raise ValueError("component_of endpoints must be product_structure nodes")
        if subject.node_type not in {
            ProductStructureKind.SUBSYSTEM,
            ProductStructureKind.COMPONENT,
        }:
            raise ValueError("component_of subject must be subsystem or component")
        if target.node_type == ProductStructureKind.MATERIAL:
            raise ValueError("component_of target must not be material")

    @staticmethod
    def _check_material_of(
        relation: LCIRelation, product: dict[str, object]
    ) -> None:
        subject = product.get(relation.subject_id)
        target = product.get(relation.object_id)
        if not isinstance(subject, ProductStructureNode) or not isinstance(
            target, ProductStructureNode
        ):
            raise ValueError("material_of endpoints must be product_structure nodes")
        if subject.node_type != ProductStructureKind.MATERIAL:
            raise ValueError("material_of subject must be material")
        if target.node_type == ProductStructureKind.MATERIAL:
            raise ValueError("material_of target must not be material")

    @staticmethod
    def _check_transported_by(
        relation: LCIRelation,
        exchange: dict[str, object],
        process: dict[str, object],
    ) -> None:
        cargo = exchange.get(relation.subject_id)
        transport = process.get(relation.object_id)
        if not isinstance(cargo, InventoryExchange) or not isinstance(
            transport, ForegroundProcessNode
        ):
            raise ValueError("transported_by requires exchange -> foreground process")
        if not isinstance(cargo, MaterialExchange | WasteExchange):
            raise ValueError(
                "transported_by subject must be a material or waste cargo exchange"
            )
        if transport.role != ProcessRole.TRANSPORT:
            raise ValueError("transported_by object must be a transport process")

    @staticmethod
    def _check_treated_by(
        relation: LCIRelation,
        exchange: dict[str, object],
        process: dict[str, object],
    ) -> None:
        waste = exchange.get(relation.subject_id)
        treatment = process.get(relation.object_id)
        if not isinstance(waste, WasteExchange) or not isinstance(
            treatment, ForegroundProcessNode
        ):
            raise ValueError("treated_by requires waste exchange -> foreground process")
        if treatment.role != ProcessRole.TREATMENT:
            raise ValueError("treated_by object must be a treatment process")

    def _validate_process_and_descriptor_pointers(
        self, object_groups: dict[str, dict[str, object]]
    ) -> None:
        exchanges = object_groups["exchange"]
        descriptors = object_groups["descriptor"]
        output_pairs = {
            (relation.subject_id, relation.object_id)
            for relation in self.relations
            if relation.relation_type == RelationType.OUTPUT_OF
        }
        for process in self.foreground_processes:
            exchange_id = process.reference_output_exchange_id
            if exchange_id is not None and (exchange_id, process.node_id) not in output_pairs:
                raise ValueError(
                    "reference_output_exchange_id requires a matching unique output_of relation"
                )
        for node in self.product_structure:
            if node.retained_exchange_id is not None:
                retained = exchanges.get(node.retained_exchange_id)
                if not isinstance(retained, MaterialExchange):
                    raise ValueError("retained_exchange_id must reference a material exchange")
        for descriptor in self.activity_descriptors:
            source = exchanges.get(descriptor.source_exchange_id)
            if not isinstance(source, InventoryExchange):
                raise ValueError("activity descriptor must reference a source exchange")
            if source.system_boundary_role not in {BoundaryRole.INPUT, BoundaryRole.OUTPUT}:
                raise ValueError("activity descriptor source must cross the system boundary")
            if source.future_activity_descriptor_id != descriptor.descriptor_id:
                raise ValueError("exchange and activity descriptor must reference each other")
        for exchange in self.exchanges:
            descriptor_id = exchange.future_activity_descriptor_id
            if descriptor_id is not None and descriptor_id not in descriptors:
                raise ValueError("exchange references an unknown future activity descriptor")

    def _validate_component_graph(self) -> None:
        parents: dict[str, set[str]] = {}
        for relation in self.relations:
            if relation.relation_type == RelationType.COMPONENT_OF:
                parents.setdefault(relation.subject_id, set()).add(relation.object_id)
        nodes = set(parents)
        nodes.update(parent_id for values in parents.values() for parent_id in values)
        color = {node_id: 0 for node_id in nodes}
        for start in sorted(nodes):
            if color[start] != 0:
                continue
            color[start] = 1
            stack = [(start, iter(sorted(parents.get(start, set()))))]
            while stack:
                node_id, parent_ids = stack[-1]
                try:
                    parent_id = next(parent_ids)
                except StopIteration:
                    color[node_id] = 2
                    stack.pop()
                    continue
                if color[parent_id] == 1:
                    raise ValueError("component_of relations must not form a cycle")
                if color[parent_id] == 0:
                    color[parent_id] = 1
                    stack.append(
                        (parent_id, iter(sorted(parents.get(parent_id, set()))))
                    )


__all__ = [
    "ActivityDescriptor",
    "AssumptionOrUnknown",
    "BoundaryRole",
    "EnergyExchange",
    "EvidenceAndUncertainty",
    "EvidenceReference",
    "Exchange",
    "FlowCategory",
    "ForegroundLCIAnswer",
    "ForegroundProcessNode",
    "InventoryExchange",
    "LCIRelation",
    "MaterialExchange",
    "ProcessRole",
    "ProductStructureKind",
    "ProductStructureNode",
    "QuantityState",
    "QuantityStatus",
    "RelationType",
    "TransportExchange",
    "UncertaintyRecordType",
    "UncertaintyScope",
    "WasteExchange",
    "WaterExchange",
]
