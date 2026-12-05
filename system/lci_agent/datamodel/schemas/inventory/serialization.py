"""Canonical JSON serialization helpers for frozen LCI artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from datamodel.schemas.inventory.common import LCISchemaModel
from datamodel.schemas.inventory.gold import LCIGoldConstraintSpace
from datamodel.schemas.inventory.graph import ForegroundLCIAnswer
from datamodel.schemas.inventory.run import LCIRunLog


def canonical_json_bytes(model: LCISchemaModel) -> bytes:
    payload = model.model_dump(mode="json", exclude_none=False)
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def model_sha256(model: LCISchemaModel) -> str:
    return "sha256:" + hashlib.sha256(canonical_json_bytes(model)).hexdigest()


def write_canonical_json(path: str | Path, model: LCISchemaModel) -> Path:
    destination = Path(path)
    destination.write_bytes(canonical_json_bytes(model) + b"\n")
    return destination


def load_lci_answer(value: str | bytes | bytearray) -> ForegroundLCIAnswer:
    return ForegroundLCIAnswer.model_validate_json(value)


def load_lci_gold(value: str | bytes | bytearray) -> LCIGoldConstraintSpace:
    return LCIGoldConstraintSpace.model_validate_json(value)


def load_lci_run_log(value: str | bytes | bytearray) -> LCIRunLog:
    return LCIRunLog.model_validate_json(value)


__all__ = [
    "canonical_json_bytes",
    "load_lci_answer",
    "load_lci_gold",
    "load_lci_run_log",
    "model_sha256",
    "write_canonical_json",
]
