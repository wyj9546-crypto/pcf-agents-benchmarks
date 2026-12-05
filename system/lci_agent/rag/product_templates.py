"""Product-template catalogue used before a closed DB is connected."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parent.parent
_CATALOG_PATH = _ROOT / "data" / "product_templates" / "catalog.json"


def load_product_templates() -> List[Dict[str, Any]]:
    if not _CATALOG_PATH.exists():
        return []
    try:
        data = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []
    return data if isinstance(data, list) else []


def search_product_templates(query: str, *, top_k: int = 8) -> List[Dict[str, Any]]:
    q = (query or "").strip().lower()
    templates = load_product_templates()
    if not q:
        return templates[:top_k]

    scored: List[tuple[int, Dict[str, Any]]] = []
    tokens = [t for t in q.replace("-", " ").split() if t]
    for template in templates:
        haystack = " ".join(
            [
                str(template.get("product_name") or ""),
                str(template.get("product_category") or ""),
                " ".join(str(k) for k in template.get("keywords") or []),
                " ".join(str(c.get("name") or "") for c in template.get("components") or [] if isinstance(c, dict)),
            ]
        ).lower()
        score = sum(2 for t in tokens if t in haystack)
        if q in haystack:
            score += 4
        if score > 0:
            scored.append((score, template))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [template for _, template in scored[:top_k]]
