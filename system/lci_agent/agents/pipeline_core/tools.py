"""Bounded, auditable read-only catalogue access, with explicit source selection."""
from __future__ import annotations

from uuid import uuid4


class ToolLimits:
    def __init__(self, limit, archive):
        self.limit, self.archive, self.operations = limit, archive, 0

    def invoke(self, name, payload, fn):
        if self.operations >= self.limit:
            self.archive("tools/"+uuid4().hex+".json", {"tool": name, "request": payload, "status": "budget_refused"})
            raise ValueError("local tool operation budget exhausted")
        self.operations += 1
        try:
            result = fn()
        except Exception as exc:
            self.archive("tools/"+uuid4().hex+".json", {"tool": name, "request": payload,
                "status": "failed", "error_type": type(exc).__name__})
            raise
        self.archive("tools/"+uuid4().hex+".json", {"tool": name, "request": payload,
            "status": "available_to_controller", "result": result,
            "delivery": "only a corresponding model request proves delivery"})
        return result


class AuditedCatalog:
    def __init__(self, inner, limits): self.inner, self.limits = inner, limits
    def list_catalogs(self): return self.inner.list_catalogs()
    def search(self, query, geography=None, unit=None, limit=10):
        return self.limits.invoke("catalog.search", dict(query=query, geography=geography, unit=unit, limit=limit),
            lambda: self.inner.search(query, geography=geography, unit=unit, limit=limit))
    def get_record(self, record_id):
        return self.limits.invoke("catalog.get_record", {"record_id": record_id}, lambda: self.inner.get_record(record_id))


class SelectedCatalog:
    def __init__(self, inner, ids):
        self.inner, self.ids = inner, set(ids)
        self.registry = [r for r in inner.list_catalogs() if r["catalog_id"] in self.ids]
        self.readable = set()
    def list_catalogs(self): return self.registry
    def search(self, query, geography=None, unit=None, limit=10):
        # Registry filtering alone is insufficient: restrict every hit and read.
        rows = self.inner.search(query, geography=geography, unit=unit, limit=limit)
        rows = [r for r in rows if r.get("source_database") in self.ids or r.get("catalog_id") in self.ids]
        self.readable.update(r["record_id"] for r in rows)
        return rows
    def get_record(self, record_id):
        return self.inner.get_record(record_id) if record_id in self.readable else None
