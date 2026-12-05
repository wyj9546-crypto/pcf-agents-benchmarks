"""Read-only, metadata-only catalogues for foreground decomposition.

Catalogue discovery is opt-in: importing this module does not open databases or
change the Mapping runtime. A search hit is a candidate, not an applicability
decision or a numerical emission factor.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import sqlite3
import sys
from contextlib import closing
from itertools import zip_longest
from pathlib import Path
from threading import Lock
from types import ModuleType
from typing import Any, Protocol, runtime_checkable
from urllib.parse import quote

from rag.background_catalog import catalog_directory

Metadata = dict[str, Any]
_WORKSPACE = Path(__file__).absolute().parents[1]
_EI37_DEFAULT = Path(os.environ.get("PCF_DATA_DIR") or _WORKSPACE.parents[1] / "data") / "ecoinvent37" / "mapping_index.sqlite"
_IMPORT_LOCK = Lock()


@runtime_checkable
class CatalogProvider(Protocol):
    """Metadata lookup only; unknown record IDs return None."""

    def list_catalogs(self) -> list[Metadata]: ...

    def search(
        self, query: str, geography: str | None = None,
        unit: str | None = None, limit: int = 10,
    ) -> list[Metadata]: ...

    def get_record(self, record_id: str) -> Metadata | None: ...


class CatalogError(ValueError):
    """An existing catalogue failed schema or snapshot integrity checks."""


def _validate_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
        raise ValueError("limit must be an integer between 1 and 50")


def _text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _version(row: Metadata, database: str) -> tuple[str | None, str]:
    explicit = _text(row.get("version")) or _text(row.get("release"))
    if explicit:
        return explicit, "record_metadata"
    # Preserve the database label separately; these are label-derived versions,
    # not verified release metadata or evidence of licensing.
    match = re.search(r"\b(20\d{2})\s+Version\s+(\S+)", database, re.IGNORECASE)
    if match:
        return f"{match[1]} Version {match[2]}", "database_label"
    match = re.search(r"\b(?:V|Version\s+)(\d+(?:\.\d+)*)(?=\s|$)", database, re.IGNORECASE)
    return (match[1], "database_label") if match else (None, "not_declared")


def _project_record(row: Metadata, catalog: Metadata, record_id: str, native_id: str) -> Metadata:
    """Allowlist fields: never forward LCIA values, provenance paths or raw XML."""
    return {
        "record_id": record_id,
        "native_record_id": native_id,
        "catalog_id": catalog["catalog_id"],
        "source_database": catalog["database"],
        "version": catalog["version"],
        "system_model": catalog["system_model"],
        "license_type": catalog["license_type"],
        "name": _text(row.get("name")) or _text(row.get("process")),
        "name_zh": _text(row.get("name_zh")),
        "reference_product": _text(row.get("reference_product")) or _text(row.get("product")),
        "unit": _text(row.get("unit")),
        "geography": _text(row.get("geography")),
        "technology": _text(row.get("technology")),
        "system_description": (
            _text(row.get("system_description")) or _text(row.get("general_comment"))
        ),
        "classification": _text(row.get("classification")),
        "included_activities_start": _text(row.get("included_activities_start")),
        "included_activities_end": _text(row.get("included_activities_end")),
        "record_kind": "process_inventory",
        "calculation_ready": False,
        "applicability": "not_assessed",
    }


class JsonlCatalog:
    """Wrap background_catalog's JSONL format and configured directory.

    Geography/unit filters are exact matches and applied before truncation.
    Missing metadata stays None/unknown; an activity name is not silently used
    as its reference product. Files are read, never rewritten.
    """

    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(directory) if directory is not None else catalog_directory()
        self._catalogs: dict[str, Metadata] = {}
        self._records: dict[str, Metadata] = {}
        if not self.directory.exists():
            return
        if not self.directory.is_dir():
            raise CatalogError("JSONL catalogue location is not a directory")
        for path in sorted(self.directory.glob("*.jsonl")):
            with path.open(encoding="utf-8-sig") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise CatalogError(f"Invalid JSONL in {path.name}:{line_number}") from exc
                    if not isinstance(row, dict):
                        raise CatalogError(f"Non-object JSONL in {path.name}:{line_number}")
                    database = _text(row.get("database"))
                    native_id = _text(row.get("process_uuid"))
                    if not database or not native_id:
                        raise CatalogError(
                            f"Missing database/process_uuid in {path.name}:{line_number}"
                        )
                    version, version_basis = _version(row, database)
                    system_model = _text(row.get("system_model"))
                    license_type = (
                        _text(row.get("license_type")) or _text(row.get("license")) or "unknown"
                    )
                    catalog_id = "jsonl:" + ":".join(
                        quote(part or "", safe="")
                        for part in (path.stem, database, version, system_model)
                    )
                    catalog = self._catalogs.setdefault(catalog_id, {
                        "catalog_id": catalog_id, "name": path.stem, "database": database,
                        "version": version, "version_basis": version_basis,
                        "system_model": system_model, "license_type": license_type,
                        "record_count": 0, "record_kind": "catalog_metadata",
                        "calculation_ready": False,
                    })
                    if catalog["license_type"] != license_type:
                        raise CatalogError(f"Conflicting license metadata in {path.name}")
                    record_id = catalog_id + ":" + quote(native_id, safe="")
                    if record_id in self._records:
                        raise CatalogError(
                            f"Duplicate record identity in {path.name}:{line_number}"
                        )
                    self._records[record_id] = _project_record(row, catalog, record_id, native_id)
                    catalog["record_count"] += 1

    def list_catalogs(self) -> list[Metadata]:
        return [dict(row) for row in self._catalogs.values()]

    def search(
        self, query: str, geography: str | None = None,
        unit: str | None = None, limit: int = 10,
    ) -> list[Metadata]:
        _validate_limit(limit)
        tokens = re.findall(r"[\w]+", query.casefold())
        if not tokens:
            return []
        matches = []
        for row in self._records.values():
            if geography is not None and row["geography"] != geography:
                continue
            if unit is not None and row["unit"] != unit:
                continue
            text = " ".join(row[field] or "" for field in (
                "name", "name_zh", "reference_product", "geography",
            )).casefold()
            score = sum(token in text for token in tokens)
            if score:
                matches.append((score, row))
        matches.sort(key=lambda item: (-item[0], item[1]["record_id"]))
        return [dict(row) for _, row in matches[:limit]]

    def get_record(self, record_id: str) -> Metadata | None:
        row = self._records.get(record_id)
        return dict(row) if row else None


def _ei37_tools() -> ModuleType:
    """Import the legacy script without editing its frozen absolute import.

    Only search/get_record with condition F are used. Its CLI, connect(), impact
    and benchmark public_input functions are not exposed by this interface.
    """
    with _IMPORT_LOCK:
        scripts_path = str(_WORKSPACE / "scripts")
        added = scripts_path not in sys.path
        if added:
            sys.path.append(scripts_path)
        try:
            return importlib.import_module("scripts.ecoinvent_tools")
        finally:
            if added:
                sys.path.remove(scripts_path)


def _fingerprint(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


class Ecoinvent37Catalog:
    """Adapt ei37 F-condition tools using a separate read-only connection.

    An explicit path overrides discovery, including when absent. If a sibling
    snapshot_manifest.json exists, its release, system model, size and SHA256
    are verified. Unmanifested user-built indexes get schema-only status.
    """

    def __init__(self, index_path: str | Path) -> None:
        self.index_path = Path(index_path).absolute()
        if not self.index_path.is_file():
            raise FileNotFoundError("ecoinvent 3.7 index is unavailable")
        self._index_fingerprint = _fingerprint(self.index_path)
        self._manifest_path = self.index_path.parent / "snapshot_manifest.json"
        self._manifest_fingerprint: tuple[int, int] | None = None
        integrity = "schema_only"
        if self._manifest_path.exists():
            try:
                manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
                if manifest["release"] != "3.7" or manifest["system_model"] != "cutoff":
                    raise CatalogError("Expected an ecoinvent 3.7 cutoff snapshot")
                index = manifest["index"]
                if index["bytes"] != self._index_fingerprint[0]:
                    raise CatalogError("ecoinvent snapshot size mismatch")
                with self.index_path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != index["sha256"]:
                    raise CatalogError("ecoinvent snapshot SHA256 mismatch")
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise CatalogError("Invalid ecoinvent snapshot manifest") from exc
            self._manifest_fingerprint = _fingerprint(self._manifest_path)
            integrity = "sha256_verified"
        with closing(self._connect()) as connection:
            # Validate the F-condition scope before reusing legacy search, which
            # filters database_name but does not independently validate release.
            invalid = connection.execute(
                "SELECT 1 FROM records WHERE database_name='ecoinvent' AND ("
                "COALESCE(json_extract(payload,'$.release'),'') != '3.7' OR "
                "COALESCE(json_extract(payload,'$.system_model'),'') != 'cutoff' OR "
                "COALESCE(json_extract(payload,'$.database'),'') != 'ecoinvent' OR "
                "COALESCE(json_extract(payload,'$.key'),'') != key OR "
                "key NOT LIKE 'ei37:cutoff:%') LIMIT 1"
            ).fetchone()
            if invalid:
                raise CatalogError("Index contains non-3.7/cutoff ecoinvent records")
            count = connection.execute(
                "SELECT count(*) FROM records WHERE database_name='ecoinvent'"
            ).fetchone()[0]
            if not count:
                raise CatalogError("Index contains no ecoinvent 3.7 records")
            # Check the search schema, without reading other snapshot artifacts.
            connection.execute(
                "SELECT key,name,product,geography,documentation FROM search_fts LIMIT 0"
            )
        self._catalog = {
            "catalog_id": "ecoinvent:3.7:cutoff", "name": "ei37", "database": "ecoinvent",
            "version": "3.7", "version_basis": "record_metadata",
            "system_model": "cutoff", "license_type": "proprietary",
            "record_count": count, "snapshot_integrity": integrity,
            "record_kind": "catalog_metadata", "calculation_ready": False,
        }

    def _assert_unchanged(self) -> None:
        if _fingerprint(self.index_path) != self._index_fingerprint:
            raise CatalogError("ecoinvent index changed; recreate the provider")
        current_manifest = (
            _fingerprint(self._manifest_path) if self._manifest_path.exists() else None
        )
        if current_manifest != self._manifest_fingerprint:
            raise CatalogError("ecoinvent manifest changed; recreate the provider")

    def _connect(self) -> sqlite3.Connection:
        self._assert_unchanged()
        connection = sqlite3.connect(self.index_path.as_uri() + "?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        return connection

    def list_catalogs(self) -> list[Metadata]:
        self._assert_unchanged()
        return [dict(self._catalog)]

    def search(
        self, query: str, geography: str | None = None,
        unit: str | None = None, limit: int = 10,
    ) -> list[Metadata]:
        _validate_limit(limit)
        if not re.findall(r"[^\W_]+", query, flags=re.UNICODE):
            return []
        tools = _ei37_tools()
        with closing(self._connect()) as connection:
            result = tools.search(
                connection, query, condition="F", limit=limit, geo=geography, unit=unit,
            )
            records = []
            for match in result["records"]:
                row = tools.get_record(connection, match["key"], condition="F")
                records.append(_project_record(row, self._catalog, match["key"], match["key"]))
        self._assert_unchanged()
        return records

    def get_record(self, record_id: str) -> Metadata | None:
        if not record_id.startswith("ei37:cutoff:"):
            return None
        with closing(self._connect()) as connection:
            exists = connection.execute(
                "SELECT 1 FROM records WHERE key=? AND database_name='ecoinvent'", (record_id,),
            ).fetchone()
            if not exists:
                return None
            row = _ei37_tools().get_record(connection, record_id, condition="F")
        self._assert_unchanged()
        return _project_record(row, self._catalog, record_id, record_id)


class RelaxedSearchCatalog:
    """Search wrapper: exact words first, then shorter forms, so long names still reach the catalogue."""

    SKIP = {"assembly", "assemblies", "module", "modules", "unit", "units", "system", "group", "main",
            "other", "and", "for", "with", "the", "of", "raw", "material", "materials", "mixed", "generic"}

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def list_catalogs(self):
        return self.inner.list_catalogs()

    def get_record(self, record_id: str):
        return self.inner.get_record(record_id)

    def search(self, query: str, geography=None, unit=None, limit: int = 10):
        text = re.sub(r"\([^)]*\)", " ", query)
        for old, new in (("aluminum", "aluminium"), ("Aluminum", "aluminium"), ("circuit board", "wiring board"),
                         ("Circuit Board", "wiring board"), ("PCB", "printed wiring board")):
            text = text.replace(old, new)
        words = [w for w in re.findall(r"[A-Za-z0-9-]{3,}", text) if w.casefold() not in self.SKIP]
        # The leading word is usually the material; later single words mostly match unrelated records.
        tries = [query, text, " ".join(words)] + [" ".join(words[i:i + 2]) for i in range(len(words) - 1)] + words[:1]
        for q in dict.fromkeys(t.strip() for t in tries if t.strip()):
            try:
                rows = self.inner.search(q, geography, unit, limit)
            except CatalogError:
                continue
            if rows:
                return rows
        return []


class LocalCatalogProvider:
    """Federate available catalogues without comparing incompatible rank scores."""

    def __init__(
        self, providers: list[CatalogProvider], unavailable: list[Metadata] | None = None,
    ) -> None:
        self.providers = tuple(providers)
        self.unavailable = tuple(unavailable or [])

    def list_catalogs(self) -> list[Metadata]:
        return [catalog for provider in self.providers for catalog in provider.list_catalogs()]

    def search(
        self, query: str, geography: str | None = None,
        unit: str | None = None, limit: int = 10,
    ) -> list[Metadata]:
        _validate_limit(limit)
        groups = [provider.search(query, geography, unit, limit) for provider in self.providers]
        # Alternate providers, retaining each provider's own ranking. A JSONL
        # lexical score and SQLite BM25 are not scientific suitability scores.
        return [row for group in zip_longest(*groups) for row in group if row is not None][:limit]

    def get_record(self, record_id: str) -> Metadata | None:
        for provider in self.providers:
            record = provider.get_record(record_id)
            if record is not None:
                return record
        return None


def discover_catalogs(
    jsonl_directory: str | Path | None = None,
    ei37_index_path: str | Path | None = None,
) -> LocalCatalogProvider:
    """Discover local sources; absence/failure is explicit, never a fallback DB."""
    providers: list[CatalogProvider] = []
    unavailable: list[Metadata] = []
    directory = Path(jsonl_directory) if jsonl_directory is not None else catalog_directory()
    index = Path(ei37_index_path) if ei37_index_path is not None else Path(
        os.environ.get("ECOINVENT37_INDEX_PATH", str(_EI37_DEFAULT))
    )
    for name, factory in (
        ("jsonl", lambda: JsonlCatalog(directory)),
        ("ei37", lambda: Ecoinvent37Catalog(index)),
    ):
        try:
            provider = factory()
            if provider.list_catalogs():
                providers.append(provider)
            else:
                unavailable.append({"name": name, "reason": "not_found_or_empty"})
        except FileNotFoundError:
            unavailable.append({"name": name, "reason": "not_found"})
        except (CatalogError, OSError, UnicodeError, sqlite3.DatabaseError) as exc:
            # Do not include SQL, raw records or source paths in agent responses.
            unavailable.append({
                "name": name, "reason": "invalid_or_inaccessible",
                "error_type": type(exc).__name__,
            })
    return LocalCatalogProvider(providers, unavailable)


if __name__ == "__main__":
    if sys.argv[1:] != ["list"]:
        raise SystemExit("Usage: python -m rag.catalog_provider list")
    provider = discover_catalogs()
    print(json.dumps(
        {"catalogs": provider.list_catalogs(), "unavailable": provider.unavailable},
        ensure_ascii=False, indent=2,
    ))
