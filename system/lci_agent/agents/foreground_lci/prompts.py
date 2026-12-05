"""Generic, evidence-bounded prompts for the two Foreground LCI build stages."""

from __future__ import annotations

import json

from agents.foreground_lci.contracts import (
    FinalGraphLocalQA,
    FrozenLCIEvidenceBundle,
    InventoryFlowShardPayload,
    InventoryFlowShardUncertaintyQA,
    InventoryFlowStagePayload,
    InventoryInterfaceLocalQA,
    InventoryProcessStagePayload,
    InventoryStagePayload,
    LCIPromptContext,
    ProductStructureStagePayload,
    ProductStructureRelationQA,
    ProductStructureQuantityQA,
    ProductStructureStopQA,
)
from datamodel.schemas.inventory import EvidenceAndUncertainty, ForegroundLCITask
from datamodel.schemas.inventory.graph import Exchange
from datamodel.schemas.inventory import ForegroundProcessNode, LCIRelation, ProductStructureNode


_COMMON_SYSTEM = """You are a Phase 1 Foreground LCI Construction service.
Return one strict JSON object and nothing else. Use only the task and frozen visible
evidence supplied in the user message. Never use benchmark Gold, hidden files,
product-specific memorized answer tables, a factor registry, database records, factor
IDs, emission factors, candidate rankings, LCIA methods, GWP values, or impact results.

Keep three object classes separate: physical product structure, foreground lifecycle
processes, and inventory exchanges. Energy, water, transport services, waste,
wastewater, and direct emissions are exchanges, not physical BOM nodes. A background
activity endpoint is an activity_descriptor, not a foreground process and not a
database selection. Quantities absent from evidence must use state=unknown with no
numeric fields, and must bind a matching unknown/data_gap E record. Never encode unknown
as zero. The final reference-product output is the exception: normalize its point
quantity and unit to the functional unit supplied by the task, which is authoritative
task input rather than a guessed source fact. Every other point/range quantity must
set derivation_evidence_id to a visible evidence item, or bind an explicitly allowed
numeric assumption. Every assertion must cite an allowed
evidence_id or bind an explicit assumption/unknown/conflict/stop record. Use stable,
descriptive ASCII IDs and reuse them consistently inside the response. Do not emit
relation_id; the service computes it.
If an assumption is necessary, its statement must exactly reuse one entry from the
task's allowed_assumptions list. Never introduce or paraphrase a prohibited assumption.
E records are the only authority for uncertainty links. For each E record, declare only
record_id, record_type, scope, affected_object_ids, statement, unresolved_fields,
stop_reason, and visible evidence_ids as applicable. Do not populate uncertainty_ids or
stop_decision_ids on scientific objects or relations; the service derives those reverse
links deterministically. Use scope=object with real affected_object_ids for object-level
records. Use scope=task_global with no affected_object_ids only for a genuine task- or
evidence-bundle-level statement that has no natural object target. Never use task_global
to hide an object-level orphan.
Every unknown/data_gap E record must name at least one precise unresolved field. Frozen
bundle-level disclosed_conflict and disclosed_missing_information statements are owned
by the bounded final-graph QA stage. Do not copy them into structure, process-skeleton,
or flow-shard responses. Emit only records local to objects created by the current
stage; final QA copies each frozen disclosure exactly once.
"""


def declared_process_slot_limit(task: ForegroundLCITask) -> int:
    """Return a conservative cap derived from declared lifecycle-stage slots."""

    return max(
        1,
        sum(
            1 + stage.count(",")
            for stage in task.included_lifecycle_stages
        ),
    )


def build_product_structure_prompts(
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    *,
    prompt_context: LCIPromptContext | None = None,
) -> tuple[str, str]:
    instruction = """Build only the physical product structure first.

Return exactly these keys:
- product_structure: product/subsystem/component/material nodes only;
- relations: component_of, material_of, or same-class equivalent_to only;
- assumptions_or_unknowns: evidence-bounded assumptions, unknowns, conflicts,
  structure stops, boundary decisions, or data gaps.

Do not return processes, exchanges, energy, water, transport, waste, activity
descriptors, audit data, or Mapping results. A material node is retained physical
composition, not a material supply flow. Stop each branch at the requested granularity
or reliable evidence endpoint. Emit a matching object-scoped structure_stop E record for
every terminal structure node; the service fills stop_decision_ids. Low mass or low value
alone is not a stop reason.
"""
    return _COMMON_SYSTEM, _user_payload(
        instruction=instruction,
        task=task,
        evidence=evidence,
        response_schema=ProductStructureStagePayload.model_json_schema(),
        prompt_context=prompt_context,
    )


def build_inventory_prompts(
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    structure: ProductStructureStagePayload,
    *,
    prompt_context: LCIPromptContext | None = None,
) -> tuple[str, str]:
    instruction = """The product structure below is already accepted for this run.
Do not rewrite it. Refer to its objects only by the exact IDs shown below; no earlier
provider-local aliases exist. Now build lifecycle processes and inventory exchanges.

Return exactly these keys:
- foreground_processes;
- exchanges;
- relations: input_to, output_of, transported_by, treated_by, derived_from, or
  same-class equivalent_to only;
- assumptions_or_unknowns;
- activity_descriptors.

Build processes and exchanges only inside the declared system boundary. Use exchanges
as the sole quantitative ledger. Use transported_by only for an explicitly modeled
foreground transport process; purchased freight is a transport exchange plus input_to.
When included_lifecycle_stages is non-empty, every foreground process stage must copy
one listed value exactly; never infer inclusion from a process name. Values listed in
excluded_lifecycle_stages are forbidden.
Waste is an output exchange; use treated_by only when treatment is explicitly inside
the foreground boundary. At a source-neutral, future-mappable background endpoint,
stop at a boundary exchange and a reciprocal future_interface activity_descriptor.
Do not expand database background internals. Evidence insufficiency requires an
explicit unknown/data gap and stop, never a guessed exact value.
Return exactly one output-boundary reference_product exchange, normalized to the task
functional unit, and link it by output_of plus the producing process's
reference_output_exchange_id. Also link the accepted product root to that exchange
with derived_from so the physical structure and inventory are one auditable system.
Label any other valuable outputs as co_product.
Emit a matching object-scoped process_stop E record for every terminal foreground
process; the service fills stop_decision_ids. If a runtime budget interrupts
construction, emit a linked budget_interruption record; the service will return
incomplete rather than completed.
"""
    return _COMMON_SYSTEM, _user_payload(
        instruction=instruction,
        task=task,
        evidence=evidence,
        response_schema=InventoryStagePayload.model_json_schema(),
        accepted_structure=structure.model_dump(mode="json", exclude_none=True),
        prompt_context=prompt_context,
    )


def build_structure_relation_qa_prompts(
    task: ForegroundLCITask,
    structure: ProductStructureStagePayload,
    invalid_relations: list[dict[str, str]],
) -> tuple[str, str]:
    system = """You are a bounded, Gold-blind Foreground LCI relation QA worker.
Return one strict JSON object and nothing else. Review only the listed invalid
component_of/material_of relations. Endpoints, nodes, evidence, quantities, and all
unlisted relations are immutable. Do not select factors, databases, or LCIA results.
component_of requires a subsystem/component subject and a non-material structure
parent. material_of requires a material subject and a non-material structure parent.
Never guess a new endpoint or rewrite the full graph.
"""
    payload = {
        "instruction": (
            "Return exactly one rewrite for every listed invalid relation. Preserve "
            "subject_id and object_id; change only relation type when warranted."
        ),
        "task_boundary": {
            "system_boundary": task.system_boundary,
            "target_product_structure_granularity": (
                task.target_product_structure_granularity
            ),
        },
        "product_structure": [
            {
                "node_id": item.node_id,
                "name": item.name,
                "node_type": item.node_type.value,
            }
            for item in structure.product_structure
        ],
        "invalid_relations": invalid_relations,
        "response_schema": ProductStructureRelationQA.model_json_schema(),
    }
    return system, json.dumps(payload, ensure_ascii=False, sort_keys=True)


def build_structure_quantity_qa_prompts(
    task: ForegroundLCITask,
    structure: ProductStructureStagePayload,
    targets: list[dict[str, object]],
) -> tuple[str, str]:
    system = """You are a bounded, Gold-blind Foreground LCI quantity-consistency
QA worker. Return one strict JSON object and nothing else. Review only the listed
product-structure quantity targets. For issue=numeric_conflict, choose exactly one
authority: keep_numeric only when its visible derivation evidence supports that exact
quantity and the E record concerns another field; otherwise keep_unknown. For
issue=unbound_unknown_quantity, keep the UNKNOWN quantity and declare exactly one new
object-scoped unknown/data_gap E record with the listed object as its only affected
object and a quantity-like unresolved field. Do not change IDs, names, relations,
evidence citations, or any unlisted object. Never invent a value, convert unknown to
zero, select a factor/database, or rewrite the full graph.
"""
    payload = {
        "instruction": (
            "Return exactly one rewrite for every numeric_conflict target and one "
            "unknown_binding for every unbound_unknown_quantity target. Repeat the "
            "listed conflicting_record_ids exactly. The service supplies reverse "
            "object backlinks and visible evidence IDs deterministically."
        ),
        "task_boundary": {
            "functional_unit": task.functional_unit.model_dump(
                mode="json", exclude_none=True
            ),
            "system_boundary": task.system_boundary,
        },
        "targets": targets,
        "response_schema": ProductStructureQuantityQA.model_json_schema(),
    }
    return system, json.dumps(payload, ensure_ascii=False, sort_keys=True)


def build_structure_stop_qa_prompts(
    task: ForegroundLCITask,
    targets: list[dict[str, object]],
) -> tuple[str, str]:
    system = """You are a bounded, Gold-blind Foreground LCI structure-stop QA
worker. Return one strict JSON object and nothing else. Add exactly one stop decision
for each listed terminal product-structure object. You may use only
boundary_excluded, evidence_endpoint, or target_granularity_reached. Do not change
nodes, relations, quantities, evidence citations, or uncertainty records. Do not
invent a quantity, source, component, factor, database record, or LCIA result.
"""
    payload = {
        "instruction": (
            "Return exactly one stop for every listed target. The service creates "
            "stable E-record IDs and deterministic object backlinks."
        ),
        "task_stop_rules": [
            item.model_dump(mode="json", exclude_none=True)
            for item in task.stop_rules
            if item.scope == "product_structure"
        ],
        "target_granularity": task.target_product_structure_granularity,
        "targets": targets,
        "response_schema": ProductStructureStopQA.model_json_schema(),
    }
    return system, json.dumps(payload, ensure_ascii=False, sort_keys=True)


def build_inventory_interface_qa_prompts(
    task: ForegroundLCITask,
    *,
    product_structure: list[ProductStructureNode],
    foreground_processes: list[ForegroundProcessNode],
    exchanges: list[Exchange],
    relations: list[LCIRelation],
    findings: list[dict[str, object]],
) -> tuple[str, str]:
    system = """You are a bounded, Gold-blind Foreground LCI process-flow interface
QA worker. Return one strict JSON object and nothing else. Repair only relation
endpoints implicated by the listed findings. You may remove an existing relation and
add input_to or output_of relations between existing exchange/process objects. The
only permitted derived_from relation is the functional-unit bridge from an existing
product root to an existing reference-product exchange; never use derived_from to
connect two exchanges or two processes. Do not
create, delete, rename, or replace any A/B/C object. Do not change quantities, units,
boundary roles, evidence, uncertainty, activity text, factors, database records, or
LCIA. An exchange ledger entry may have at most one producer and one consumer. The
functional-unit bridge is product-root derived_from reference-product exchange. To
connect an existing internal output to a downstream process, keep its sole output_of
producer relation and add one input_to consumer relation. Never remove the sole
producer merely because the same exchange also needs a downstream consumer.
"""
    payload = {
        "instruction": (
            "Return the smallest relation-only patch. Every removed relation_id must "
            "exist, every added endpoint must exist, and endpoints must share visible "
            "evidence."
        ),
        "task_boundary": {
            "functional_unit": task.functional_unit.model_dump(
                mode="json", exclude_none=True
            ),
            "system_boundary": task.system_boundary,
        },
        "product_structure": [
            item.model_dump(mode="json", exclude_none=True)
            for item in product_structure
        ],
        "foreground_processes": [
            item.model_dump(mode="json", exclude_none=True)
            for item in foreground_processes
        ],
        "exchanges": [
            item.model_dump(mode="json", exclude_none=True) for item in exchanges
        ],
        "relations": [
            item.model_dump(mode="json", exclude_none=True) for item in relations
        ],
        "validation_findings": findings,
        "response_schema": InventoryInterfaceLocalQA.model_json_schema(),
    }
    return system, json.dumps(payload, ensure_ascii=False, sort_keys=True)


def build_final_graph_qa_prompts(
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    *,
    product_structure: list[ProductStructureNode],
    foreground_processes: list[ForegroundProcessNode],
    exchanges: list[Exchange],
    relations: list[LCIRelation],
    evidence_and_uncertainty: EvidenceAndUncertainty,
    findings: list[dict[str, object]],
) -> tuple[str, str]:
    system = """You are a bounded, Gold-blind Foreground LCI final-graph QA worker.
Return one strict JSON object and nothing else. You may repair only the listed
boundary roles/endpoints, orphan or disconnected exchanges, ambiguous or duplicate quantity
authority, safe unit aliases, and exact frozen conflict/missing-information
disclosures. Use only existing product/process/exchange IDs. Do not create, delete,
rename, or replace scientific nodes. Do not change numeric values, infer a missing
quantity, replace evidence, select a database/factor, emit LCIA, or rewrite the graph.
For an ambiguous or duplicate quantity authority, explicitly select exactly one
existing exchange as the authoritative ledger for that product node. The service will
remove only the competing derived_from bridges and any duplicate retained quantity;
you must not edit a number or invent a new exchange. A relation addition must connect an existing exchange
to an existing process and must be supported by evidence shared by both endpoints.
Disclosure statements must be copied exactly from frozen_disclosures. For every
frozen conflict, return one disclosure_bindings item with the exact statement and
affected object IDs. For every frozen missing-information statement, return one item
with the exact statement, identifiable affected object IDs, and a non-empty
unresolved_fields list naming the missing fields (for example ["quantity"] or
["supplier"]). A missing-information binding without unresolved_fields is invalid;
do not leave those fields implicit. Disclosure bindings may be object-scoped or
task-global. For an object-scoped binding, list every affected existing object. For a
task-global binding, set ``scope`` to ``task_global`` and leave
``affected_object_ids`` empty; do not attach a case-wide disclosure to an arbitrary
node. The service will create the E record and all reverse object backlinks
deterministically.
For every unbound_unknown_quantity finding, return one uncertainty_bindings item.
Select an existing unknown/data_gap E record whose statement and evidence describe the
same missing exchange category, then add only the targeted existing exchange ID and a
quantity-like unresolved field. Do not create an E record, alter its statement/type,
or bind an unrelated process-level gap merely to make validation pass.
For a numeric_quantity_conflicts_with_unknown finding, never alter the numeric
quantity. If the number has visible derivation evidence and the linked E record is an
exact frozen disclosure about a different missing field or object, use the matching
disclosure binding to move that statement to its truthful object or task-global scope.
Otherwise return no unsafe repair and let the run remain invalid.
For a multiple-consumer or multiple-producer finding, you may remove only an existing
input_to/output_of edge that contains the targeted exchange; never remove product
structure or derived_from relations in this stage.
"""
    payload = {
        "instruction": (
            "Return the smallest complete patch for the listed findings. Leave every "
            "field not represented by the response schema unchanged."
        ),
        "task_boundary": {
            "functional_unit": task.functional_unit.model_dump(
                mode="json", exclude_none=True
            ),
            "system_boundary": task.system_boundary,
            "included_lifecycle_stages": task.included_lifecycle_stages,
            "excluded_lifecycle_stages": task.excluded_lifecycle_stages,
        },
        "frozen_disclosures": {
            "conflicts": evidence.disclosed_conflicts,
            "missing_information": evidence.disclosed_missing_information,
        },
        "product_structure": [
            item.model_dump(mode="json", exclude_none=True)
            for item in product_structure
        ],
        "foreground_processes": [
            item.model_dump(mode="json", exclude_none=True)
            for item in foreground_processes
        ],
        "exchanges": [
            item.model_dump(mode="json", exclude_none=True) for item in exchanges
        ],
        "relations": [
            item.model_dump(mode="json", exclude_none=True) for item in relations
        ],
        "e_records": [
            item.model_dump(mode="json", exclude_none=True)
            for item in evidence_and_uncertainty.assumptions_or_unknowns
        ],
        "validation_findings": findings,
        "response_schema": FinalGraphLocalQA.model_json_schema(),
    }
    return system, json.dumps(payload, ensure_ascii=False, sort_keys=True)


def build_inventory_process_prompts(
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    structure: ProductStructureStagePayload,
    *,
    prompt_context: LCIPromptContext | None = None,
) -> tuple[str, str]:
    instruction = """Build only the foreground lifecycle process skeleton for the
accepted product structure. Return foreground_processes and their process-level E
records. Do not return exchanges, relations, activity descriptors, Mapping, factors,
or LCIA. Emit object-scoped process_stop E records; the service derives backlinks.
Predeclare exactly one stable reference_output_exchange_id on the process that produces
the functional-unit product at the declared foreground gate. Use the last included
foreground stage when later packing or freight remains inside the boundary; do not
assign the reference output to an earlier assembly stage. All other processes must
leave that field null. A physical component does not automatically justify a separate
foreground process: group work at the aggregate stages explicitly named by the task and
visible evidence, and do not expand the skeleton merely to mirror product-structure
nodes. Do not exceed maximum_foreground_processes from the request payload.
The reference-output process stage must exactly equal
required_reference_output_stage. Treat an inbound freight service as an exchange, not
a standalone foreground process, unless visible evidence describes a foreground
transport operation controlled by the studied system. Emit one valid process_stop E
record for every accepted process; the service derives all reverse stop backlinks.
Do not copy frozen bundle-level conflict or missing-information statements here; the
bounded final-graph QA stage owns their single exact representation. Emit only local
process records, and give every local unknown/data_gap a non-empty unresolved_fields
list.
Every stage must obey the declared included/excluded lifecycle stages.
"""
    user_payload = json.loads(
        _user_payload(
            instruction=instruction,
            task=task,
            evidence=evidence,
            response_schema=InventoryProcessStagePayload.model_json_schema(),
            accepted_structure=structure.model_dump(mode="json", exclude_none=True),
            prompt_context=prompt_context,
        )
    )
    user_payload["maximum_foreground_processes"] = declared_process_slot_limit(task)
    user_payload["required_reference_output_stage"] = (
        task.included_lifecycle_stages[-1]
        if task.included_lifecycle_stages
        else None
    )
    return _COMMON_SYSTEM, json.dumps(
        user_payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def build_inventory_flow_prompts(
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    structure: ProductStructureStagePayload,
    processes: InventoryProcessStagePayload,
    *,
    prompt_context: LCIPromptContext | None = None,
) -> tuple[str, str]:
    instruction = """Complete the bounded inventory for the accepted structure and
foreground process skeleton. Return exchanges, typed relations, exchange/relation E
records, and activity_descriptors only. Do not add or rewrite product nodes or
foreground processes. Unknown quantities contain no numeric value; their explanation
lives in an object-scoped unknown/data_gap E record, so a duplicate quantity note is
optional. Produce exactly one functional-unit reference output and the required
derived_from bridge. Do not emit Mapping, factor, database, or LCIA content.
"""
    system, user = _COMMON_SYSTEM, _user_payload(
        instruction=instruction,
        task=task,
        evidence=evidence,
        response_schema=InventoryFlowStagePayload.model_json_schema(),
        accepted_structure=structure.model_dump(mode="json", exclude_none=True),
        prompt_context=prompt_context,
    )
    payload = json.loads(user)
    payload["accepted_foreground_processes"] = processes.model_dump(
        mode="json", exclude_none=True
    )
    return system, json.dumps(payload, ensure_ascii=False, sort_keys=True)


def build_inventory_flow_shard_prompts(
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    structure: ProductStructureStagePayload,
    processes: InventoryProcessStagePayload,
    target_process: ForegroundProcessNode,
    existing_exchanges: list[Exchange],
    existing_relations: list[LCIRelation],
    *,
    prompt_context: LCIPromptContext | None = None,
) -> tuple[str, str]:
    """Build a process-scoped inventory prompt.

    A shard is deliberately narrower than the legacy flow prompt: it may add
    exchanges and relations for one process only, while the service owns the
    deterministic merge and all reverse E-record backlinks.
    """

    instruction = """Complete only the inventory exchange patch for the target
foreground process. Return one InventoryFlowShardPayload with process_id equal to
target_process.node_id. Also return required_reference_output_exchange_id exactly equal
to target_process.reference_output_exchange_id, including null. Add only material,
energy, water, transport, packaging, waste,
wastewater, or direct-emission exchanges whose existence is visibly supported for this
process. Every exchange introduced by this shard must include an input_to, output_of,
transported_by, or treated_by relation from that exchange to the target process. A
derived_from bridge does not replace this process endpoint. Do not add or
rewrite product nodes, any foreground process, or another process's exchanges. Do not
repeat an exchange already present in existing_inventory_ledger; reference existing
IDs when a local relation needs them. Every relation endpoint must be the target
process or an exchange introduced in this shard or listed in the existing ledger.

Every accepted process must return at least one evidence-supported exchange. For a
component-manufacturing process, an evidence-supported component may be emitted as an
intermediate-product output with UNKNOWN quantity and an object E record when its
amount is undisclosed. A product-structure node may have exactly one authoritative
derived_from exchange across the complete inventory. Add the exact bridge direction
relation_type=derived_from, subject_id=<matching accepted structure node ID>,
object_id=<output exchange ID> only when the output represents that one accepted
structure node and that node has no bridge in
existing_inventory_ledger. If a bridge already exists, reuse its exchange ID in the
later process relation and do not emit another derived_from bridge or duplicate output.
An aggregate intermediate output that combines several components may remain a
process-ledger object without a derived_from bridge. Downstream shards must reuse its
exchange ID and must not pretend the aggregate is one component's quantity ledger.
An exact visible missing-information
statement naming energy, water, freight, packaging, waste, or a material flow supports
an UNKNOWN exchange of that named category; it never supports a guessed number.

Return only local assumptions/unknowns/conflicts/data gaps and activity descriptors
for this process. Unknown quantities contain no numeric value and require an E record
with scope=object, the exact exchange_id in affected_object_ids, and non-empty
unresolved_fields that names the missing quantity field. Do not repeat a process-level
E or process_stop already present in accepted_foreground_processes; return only new
exchange-level E records here. Do not create a placeholder exchange merely because a
generic category might exist or its amount is unknown. When
the visible evidence does not establish that a flow exists, keep the gap on the target
process E record instead. A numeric
quantity requires a visible derivation_evidence_id or an explicitly allowed numeric
assumption. Never invent a zero. The service will add reverse uncertainty backlinks,
check units and boundary roles, and validate the single functional-unit reference
output after all shards are merged. If this process is the one that produces the
functional-unit reference output, emit the product-root ``derived_from`` relation to
that exchange; otherwise do not invent a product bridge. Do not emit Mapping, factor,
database, or LCIA content. Do not repeat task-global disclosures in every shard; the
bounded final-graph QA stage owns the one case-wide copy. Do not use task_global to
avoid binding a local unknown exchange or process gap.

When required_reference_output_exchange_id is non-null, this shard must emit exactly
that exchange as flow_category=reference_product, normalized to the task functional
unit, with system_boundary_role=output, output_of the target process, and a
product-root derived_from bridge. The functional unit is authoritative task input, not
a guessed product quantity. The bridge direction is exact: relation_type=derived_from,
subject_id=<accepted product root ID>, object_id=<reference exchange ID>. When the field
is null, do not emit a reference product.
"""
    system, user = _COMMON_SYSTEM, _user_payload(
        instruction=instruction,
        task=task,
        evidence=evidence,
        response_schema=InventoryFlowShardPayload.model_json_schema(),
        accepted_structure=structure.model_dump(mode="json", exclude_none=True),
        prompt_context=prompt_context,
    )
    payload = json.loads(user)
    payload["accepted_foreground_processes"] = processes.model_dump(
        mode="json", exclude_none=True
    )
    payload["target_process"] = target_process.model_dump(
        mode="json", exclude_none=True
    )
    payload["required_reference_output"] = {
        "exchange_id": target_process.reference_output_exchange_id,
        "functional_unit": task.functional_unit.model_dump(
            mode="json", exclude_none=True
        ),
    }
    payload["existing_inventory_ledger"] = {
        "exchanges": [
            item.model_dump(mode="json", exclude_none=True)
            for item in existing_exchanges
        ],
        "relations": [
            item.model_dump(mode="json", exclude_none=True)
            for item in existing_relations
        ],
    }
    return system, json.dumps(payload, ensure_ascii=False, sort_keys=True)


def build_inventory_flow_shard_qa_prompts(
    task: ForegroundLCITask,
    shard: InventoryFlowShardPayload,
    targets: list[dict[str, object]],
) -> tuple[str, str]:
    """Build a quantity-authority-only QA prompt for one parsed flow shard."""

    system = """You are a bounded, Gold-blind Foreground LCI shard uncertainty QA
worker. Return one strict JSON object and nothing else. Repair only the listed unknown
exchange-to-E-record bindings. You may select only an existing unknown/data_gap record
from candidate_records and add the listed existing exchange ID plus quantity-like
unresolved fields. Do not create or delete any exchange, process, relation, E record,
quantity, source, or evidence citation. Do not change a statement, record type, scope,
numeric value, unit, boundary role, factor/database content, or LCIA content. If no
candidate record truthfully explains the unknown quantity, the patch cannot be made.
"""
    payload = {
        "instruction": (
            "Return exactly one rewrite for every target, using only IDs and fields "
            "listed for that target. The service applies the binding deterministically."
        ),
        "task_boundary": {
            "functional_unit": task.functional_unit.model_dump(
                mode="json", exclude_none=True
            ),
            "system_boundary": task.system_boundary,
        },
        "process_id": shard.process_id,
        "targets": targets,
        "response_schema": InventoryFlowShardUncertaintyQA.model_json_schema(),
    }
    return system, json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _user_payload(
    *,
    instruction: str,
    task: ForegroundLCITask,
    evidence: FrozenLCIEvidenceBundle,
    response_schema: dict,
    accepted_structure: dict | None = None,
    prompt_context: LCIPromptContext | None = None,
) -> str:
    artifacts = [
        {
            "evidence_id": item.evidence_id,
            "source_id": item.source_id,
            "title": item.title,
            "locator": item.locator,
            "claim": item.claim,
            "content_hash": item.content_hash,
            "content": item.content,
        }
        for item in evidence.artifacts
    ]
    payload = {
        "instruction": instruction,
        "task": task.model_dump(mode="json", exclude_none=True),
        "frozen_evidence": {
            "bundle_id": evidence.bundle_id,
            "snapshot_id": evidence.snapshot_id,
            "artifacts": artifacts,
            "disclosed_conflicts": evidence.disclosed_conflicts,
            "disclosed_missing_information": evidence.disclosed_missing_information,
        },
        "accepted_product_structure": accepted_structure,
        "required_response_schema": response_schema,
    }
    if prompt_context is not None:
        payload["frozen_procedural_context"] = {
            "instruction": (
                "Apply these reusable procedures where relevant. They do not prove "
                "case-specific facts or quantities; frozen_evidence remains authoritative."
            ),
            "context_bundle_id": prompt_context.context_bundle_id,
            "context_hash": prompt_context.canonical_hash(),
            "blocks": [
                item.model_dump(mode="json", exclude_none=True)
                for item in prompt_context.blocks
            ],
        }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


__all__ = [
    "build_inventory_prompts",
    "build_inventory_flow_shard_prompts",
    "build_inventory_flow_shard_qa_prompts",
    "build_product_structure_prompts",
    "declared_process_slot_limit",
]
