"""Local process discovery, deliberately separate from numeric factor retrieval.

Snapshots contain process metadata only. A hit never constitutes a calculated
emission factor or proves that all upstream providers can be resolved.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path


DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / ".cache" / "background_processes"


def catalog_directory() -> Path:
    return Path(os.environ.get("LCA_BACKGROUND_PROCESS_DIR", str(DEFAULT_DIRECTORY)))


def search_processes(query: str, *, top_k: int = 5, directory: Path | None = None) -> list[dict]:
    tokens = re.findall(r"[\w]+", query.casefold())
    if not tokens:
        return []
    matches = []
    for path in sorted((directory or catalog_directory()).glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                text = " ".join(str(row.get(k, "")) for k in ("process", "name_zh", "geography")).casefold()
                score = sum(token in text for token in tokens)
                if score:
                    matches.append((score, {k: row.get(k, "") for k in
                        ("database", "process_uuid", "process", "name_zh", "geography", "unit")}))
    matches.sort(key=lambda item: (-item[0], item[1]["database"], item[1]["process_uuid"]))
    return [dict(row, record_kind="process_inventory", calculation_ready=False)
            for _, row in matches[:max(0, min(top_k, 20))]]
