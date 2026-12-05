"""Read-only local sources and an opt-in, archived web-search port for A4.

No HTTP implementation or paid search client is bundled. The caller must supply
one explicitly; disabling online retrieval also disables online-cache delivery.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Any, Callable, Literal, Protocol
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import yaml
from pydantic import Field

from agents.estimation_protocol import (
    EstimationContext, RetrievalResult, SourceDocument, fingerprint,
)
from datamodel.schemas.gold import LeakageClass, RagChunkRecord
from rag.catalog_provider import CatalogProvider
from rag.leakage import scan_rag_chunks_for_leakage
from rag.product_templates import _CATALOG_PATH, search_product_templates

_DEFAULT_DENYLIST = Path(__file__).absolute().parents[1] / "configs/rag_denylist_by_question.yaml"


class WebDocument(SourceDocument):
    kind: Literal["web"] = "web"
    final_url: str | None = None
    source_aliases: list[str] = Field(default_factory=list)
    leakage_class: LeakageClass = LeakageClass.UNCLASSIFIED
    contains_gold_answer: bool = False
    contains_bom_answer: bool = False
    contains_mapping_answer: bool = False


class OnlineSearch(Protocol):
    """Return fetched text and canonical source identities, including redirects.

    Implementations must resolve known source aliases instead of inventing an ID
    to evade a denylist. Actual client costs remain the caller's responsibility.
    """

    def search(self, query: str, *, question_id: str, limit: int) -> list[WebDocument]: ...


class RetrievalFailure(ValueError):
    def __init__(self, event: dict):
        self.event = event
        super().__init__(f"online retrieval failed ({event['error_type']}); snapshot={event.get('snapshot')}")


def _normal(value: str) -> str:
    return unquote(value).strip().casefold().rstrip("/")


class GuardedOnlineSearch:
    def __init__(self, *, client: OnlineSearch | None = None, client_version: str = "unconfigured",
                 archive_dir: Path | None = None, denylist_path: Path = _DEFAULT_DENYLIST,
                 cache: bool = True, limit: int = 10):
        if isinstance(limit, bool) or not 1 <= limit <= 50 or not client_version.strip():
            raise ValueError("invalid search limit or client version")
        self.client, self.client_version = client, client_version
        self.archive_dir = Path(archive_dir) if archive_dir is not None else None
        self.denylist_path, self.cache, self.limit = Path(denylist_path), cache, limit

    def _policy(self) -> tuple[dict[str, list[str]], str]:
        raw = self.denylist_path.read_bytes()  # Missing/malformed policy fails closed.
        data = yaml.safe_load(raw.decode("utf-8"))
        if not isinstance(data, dict) or any(
            not isinstance(key, str) or not isinstance(values, list)
            or any(not isinstance(item, str) or not item.strip() for item in values)
            for key, values in data.items()
        ):
            raise ValueError("denylist must map question IDs to nonempty source ID strings")
        return data, hashlib.sha256(raw).hexdigest()

    def identity(self) -> dict[str, Any]:
        return {"guard": "estimation-web/1", "client_version": self.client_version,
                "denylist_sha256": hashlib.sha256(self.denylist_path.read_bytes()).hexdigest()
                if self.denylist_path.is_file() else None,
                "cache": self.cache, "limit": self.limit}

    def _screen(self, document: WebDocument, denied: set[str]) -> list[str]:
        identities = {document.source_id, document.locator, *(document.source_aliases)}
        if document.final_url:
            identities.add(document.final_url)
        reasons = []
        if {_normal(s) for s in identities} & denied:
            reasons.append("question_source_denylist")
        if any(urlsplit(url).scheme not in {"http", "https"}
               for url in (document.locator, document.final_url or document.locator)):
            reasons.append("non_web_locator")
        # Scan without GoldField/provenance inputs: hidden answers never enter the
        # estimation process. This covers declared leakage, not unseen numeric Gold.
        chunk = RagChunkRecord(chunk_id=fingerprint(document.model_dump(mode="json")),
            source_id=document.source_id, text=document.text,
            text_hash=hashlib.sha256(document.text.encode("utf-8")).hexdigest(),
            leakage_class=document.leakage_class, contains_gold_answer=document.contains_gold_answer,
            contains_bom_answer=document.contains_bom_answer,
            contains_mapping_answer=document.contains_mapping_answer)
        findings = scan_rag_chunks_for_leakage([chunk], gold_fields=[], provenance_records=[]).findings
        reasons.extend("leakage:" + finding.hit_type for finding in findings)
        if document.contains_bom_answer or document.contains_mapping_answer:
            reasons.append("declared_answer_content")
        if document.leakage_class == LeakageClass.UNCLASSIFIED:
            reasons.append("source_classification_missing")
        return sorted(set(reasons))

    def retrieve(self, context: EstimationContext, *, enabled: bool = False) -> RetrievalResult:
        if not enabled:
            return RetrievalResult(events=[{"action": "online_disabled", "requests": 0}])
        if self.archive_dir is None:
            raise ValueError("online retrieval requires an archive directory")
        denylist, policy_hash = self._policy()
        denied = {_normal(s) for s in [*denylist.get("*", []), *denylist.get(context.question_id, [])]}
        identity = {**self.identity(), "denylist_sha256": policy_hash,
                    "question_id": context.question_id, "query": context.query,
                    "object_id": context.object_id, "unit": context.unit,
                    "functional_unit": context.functional_unit}
        key = fingerprint(identity)
        snapshot = self.archive_dir / f"{key}.json"
        cache_hit = self.cache and snapshot.is_file()
        if cache_hit:
            saved = json.loads(snapshot.read_text(encoding="utf-8"))
            payload = saved["payload"]
            if saved.get("sha256") != fingerprint(payload) or payload.get("identity") != identity:
                raise ValueError("online snapshot integrity or identity mismatch")
            if payload["status"] != "ok":
                raise RetrievalFailure({"action": "online_failed", "error_type": payload.get("error_type", "cached_failure"),
                    "snapshot": str(snapshot), "requests": 0, "cache_hit": True, "cost_usd": None})
            documents = [WebDocument.model_validate(raw) for raw in payload["documents"]]
        else:
            if self.client is None:
                raise ValueError("online search port is not configured")
            self.archive_dir.mkdir(parents=True, exist_ok=True)
            payload = {"identity": identity, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                       "status": "ok", "documents": [], "decisions": []}
            started = monotonic()
            try:
                raw = self.client.search(context.query, question_id=context.question_id, limit=self.limit)
                payload["documents"] = [item.model_dump(mode="json") if isinstance(item, WebDocument) else item
                                        for item in raw]
                documents = [WebDocument.model_validate(item.model_dump() if isinstance(item, WebDocument) else item)
                             for item in raw]
                if len(documents) > self.limit:
                    raise ValueError("search client exceeded result limit")
                payload["documents"] = [document.model_dump(mode="json") for document in documents]
                payload["decisions"] = [{"source_id": d.source_id, "blocked_by": self._screen(d, denied)}
                                         for d in documents]
            except Exception as exc:
                payload["status"], payload["error_type"] = "failed", type(exc).__name__
                payload["elapsed_seconds"] = monotonic() - started
                snapshot = self._archive(snapshot, payload)
                raise RetrievalFailure({"action": "online_failed", "error_type": type(exc).__name__,
                    "snapshot": str(snapshot), "requests": 1,
                    "elapsed_seconds": payload["elapsed_seconds"], "cost_usd": None}) from exc
            payload["elapsed_seconds"] = monotonic() - started
            snapshot = self._archive(snapshot, payload)
        sources, decisions = [], []
        for document in documents:
            reasons = self._screen(document, denied)  # Also recheck cache reads.
            decisions.append({"source_id": document.source_id, "blocked_by": reasons})
            if not reasons:
                sources.append(SourceDocument(**document.model_dump(include=set(SourceDocument.model_fields))))
        return RetrievalResult(sources=sources, events=[{
            "action": "online_snapshot", "snapshot": str(snapshot), "snapshot_key": key,
            "cache_hit": cache_hit, "requests": 0 if cache_hit else 1,
            "retrieval_elapsed_seconds": payload.get("elapsed_seconds"), "cost_usd": None,
            "decisions": decisions, "returned_sources": [s.source_id for s in sources],
        }])

    def _archive(self, path: Path, payload: dict) -> Path:
        data = json.dumps({"payload": payload, "sha256": fingerprint(payload)}, ensure_ascii=False,
                          indent=2, allow_nan=False) + "\n"
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(data)
        except FileExistsError:
            # Preserve both observations in a race or explicit cache-disabled run.
            path = path.with_name(f"{path.stem}.{uuid4().hex}.json")
            with path.open("x", encoding="utf-8") as stream:
                stream.write(data)
        return path


class LocalQuantityRetriever:
    def __init__(self, *, catalog: CatalogProvider | None = None,
                 template_search: Callable = search_product_templates,
                 online: GuardedOnlineSearch | None = None, limit: int = 10,
                 source_version: str = "local-catalogs-and-templates/1"):
        if isinstance(limit, bool) or not 1 <= limit <= 50 or not source_version.strip():
            raise ValueError("invalid retrieval limit or source version")
        self.catalog, self.template_search, self.online = catalog, template_search, online
        self.limit, self.source_version = limit, source_version

    def identity(self):
        return {"source_version": self.source_version, "catalog_enabled": self.catalog is not None,
                "catalogs": self.catalog.list_catalogs() if self.catalog else [],
                "templates_sha256": hashlib.sha256(_CATALOG_PATH.read_bytes()).hexdigest()
                if self.template_search is search_product_templates and _CATALOG_PATH.is_file() else None,
                "limit": self.limit, "online": self.online.identity() if self.online else None}

    def retrieve(self, context: EstimationContext, *, local: bool = True, online: bool = False):
        result = RetrievalResult()
        if local:
            try:
                templates = self.template_search(context.query, top_k=self.limit)
            except (ValueError, OSError, TypeError) as exc:
                templates = []
                result.events.append({"action": "templates_unavailable", "error_type": type(exc).__name__})
            for row in templates:
                if not isinstance(row, dict) or not row.get("template_id"):
                    continue
                template_id = str(row["template_id"])
                result.sources.append(SourceDocument(source_id="template:" + template_id,
                    title=str(row.get("product_name") or template_id),
                    text=json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False),
                    locator="product_templates:" + template_id, kind="template"))
            if self.catalog is not None:
                try:
                    hits = self.catalog.search(context.query, limit=self.limit)
                except (ValueError, OSError, TypeError) as exc:
                    hits = []
                    result.events.append({"action": "catalog_unavailable", "error_type": type(exc).__name__})
                for hit in hits:
                    record_id = hit.get("record_id")
                    if not isinstance(record_id, str) or not record_id:
                        continue
                    try:
                        record = self.catalog.get_record(record_id)
                    except (ValueError, OSError, TypeError) as exc:
                        record = None
                        result.events.append({"action": "catalog_read_failed", "record_id": record_id,
                                              "error_type": type(exc).__name__})
                    if (not record or record.get("record_id") != record_id
                            or record.get("calculation_ready") is not False):
                        result.events.append({"action": "catalog_record_unreadable", "record_id": record_id})
                        continue
                    result.sources.append(SourceDocument(source_id=record_id,
                        title=str(record.get("reference_product") or record_id),
                        text=json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False),
                        locator="catalog:" + record_id, kind="catalog"))
            result.events.append({"action": "local_read", "source_ids": [s.source_id for s in result.sources]})
        if online:
            if self.online is None:
                raise ValueError("online experimental condition has no guarded search port")
            try:
                remote = self.online.retrieve(context, enabled=True)
                result.sources.extend(remote.sources)
                result.events.extend(remote.events)
            except RetrievalFailure as exc:
                result.events.append(exc.event)
        else:
            result.events.append({"action": "online_disabled", "requests": 0})
        return result
