"""Read-before-judge catalogue boundary, with no final Mapping selection."""

from __future__ import annotations

from agents.decomposition.bom_contracts import (
    BOMPolicyV2, DatabaseContext, DatabaseDecision, PublicBOMRequest,
)
from datamodel.schemas.task.decomposition_output import DecompositionNode
from rag.catalog_provider import CatalogProvider


class CatalogDatabaseJudge:
    def __init__(self, provider: CatalogProvider) -> None:
        self.provider = provider
        self.audit: list[dict] = []

    def prepare(
        self, node: DecompositionNode, request: PublicBOMRequest, policy: BOMPolicyV2,
        *, at_hard_limit: bool, max_output_tokens: int,
    ) -> DatabaseContext:
        records, errors = [], []
        read_ids = set()
        try:
            hits = self.provider.search(node.name, limit=policy.catalog_limit)
        except Exception as exc:
            hits = []
            errors.append(f"catalog_search_unavailable:{type(exc).__name__}")
        for hit in hits:
            record_id = hit.get("record_id")
            if not isinstance(record_id, str) or record_id in read_ids:
                continue
            read_ids.add(record_id)
            try:
                record = self.provider.get_record(record_id)
            except Exception as exc:
                record = None
                errors.append(f"catalog_record_unavailable:{type(exc).__name__}")
            if (
                record is None or record.get("record_id") != record_id
                or record.get("record_kind") != "process_inventory"
                or record.get("calculation_ready") is not False
            ):
                errors.append("catalog_record_not_read_or_invalid")
                continue
            records.append(dict(record))
        self.audit.append({
            "event": "catalog_read", "node_id": node.node_id,
            "search_hits": len(hits), "read_ids": [row["record_id"] for row in records],
            "errors": errors, "at_hard_limit": at_hard_limit,
        })
        return DatabaseContext(
            node=node.model_copy(deep=True), target_granularity=request.target_granularity,
            functional_unit=request.functional_unit, system_boundary=request.system_boundary,
            geography=request.geography, records=records, at_hard_limit=at_hard_limit,
            catalog_errors=errors, max_output_tokens=max_output_tokens,
        )

    @staticmethod
    def validate(decision: DatabaseDecision, context: DatabaseContext) -> None:
        read_ids = {row["record_id"] for row in context.records}
        if set(decision.candidate_ids) - read_ids:
            raise ValueError("database judgment cites a record not actually read")
        if len(decision.candidate_ids) != len(set(decision.candidate_ids)):
            raise ValueError("database judgment repeats candidate IDs")
        if decision.action == "continue":
            return
        if not decision.candidate_ids:
            raise ValueError("stop/proxy requires at least one read candidate")
        required = {"identity", "unit", "geography", "technology", "boundary"}
        if any(decision.compatibility.get(key) is not True for key in required):
            raise ValueError("stop/proxy lacks explicit compatibility checks")
        if decision.action == "stop" and not decision.granularity_met:
            raise ValueError("stop requires the requested granularity")
        if decision.action == "proxy" and not decision.proxy_disclosure:
            raise ValueError("proxy requires an assumption/limitation disclosure")
