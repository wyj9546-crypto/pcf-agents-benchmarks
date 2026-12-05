"""Structured logging + per-request ``run_id`` propagation.

Why:
    The multi-agent pipeline fans out into many concurrent LLM calls
    (mapping does N parallel candidates, inventory does batched children).
    When something goes wrong, ``print()`` traces are useless because
    every line is interleaved across requests.

What this gives you:

- ``run_id`` ``contextvars`` that auto-propagates through ``asyncio.gather``,
  so every log line in a request can be filtered by ID without manual plumbing.
- ``get_logger(__name__)`` returns a logger that emits **JSON lines** with
  ``run_id``, ``stage``, and an arbitrary key=value payload baked in. Each
  line is one fully-parseable JSON object — ``jq`` / log aggregators love it.
- Zero external dependencies; reuses stdlib ``logging``.

Usage:

    from agents.observability import bind_run_id, get_logger

    logger = get_logger(__name__)
    with bind_run_id("req-abc123"):
        logger.info("inventory.start", extra={"product": "paper cup"})
        # ...all subsequent logs in this task / its child tasks
        # automatically carry run_id="req-abc123".

A web front end can generate a fresh run_id per request and bind it the same way.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator, Optional


# ---------------------------------------------------------------------------
# Context variable for run_id propagation
# ---------------------------------------------------------------------------

_RUN_ID: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "lca_run_id", default=None,
)
_STAGE: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "lca_stage", default=None,
)


def get_run_id() -> Optional[str]:
    return _RUN_ID.get()


def get_stage() -> Optional[str]:
    return _STAGE.get()


def new_run_id() -> str:
    """Generate a short, sortable, mostly-unique run_id."""
    return f"r-{uuid.uuid4().hex[:12]}"


@contextmanager
def bind_run_id(run_id: Optional[str] = None) -> Iterator[str]:
    """Bind a run_id for the duration of the ``with`` block.

    Returns the bound id so callers can echo it back to the user::

        with bind_run_id() as rid:
            logger.info("start", extra={"x": 1})
            # ... rid available for headers, return payloads, etc.
    """
    rid = run_id or new_run_id()
    token = _RUN_ID.set(rid)
    try:
        yield rid
    finally:
        _RUN_ID.reset(token)


@contextmanager
def bind_stage(stage: str) -> Iterator[str]:
    """Bind a pipeline stage label inside the current run_id context."""
    token = _STAGE.set(stage)
    try:
        yield stage
    finally:
        _STAGE.reset(token)


# ---------------------------------------------------------------------------
# JSON formatter
# ---------------------------------------------------------------------------


class _JsonFormatter(logging.Formatter):
    """Minimal JSON-lines formatter.

    Each record becomes a single line with: timestamp / level / logger /
    run_id / stage / message / any ``extra`` keys.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        rid = get_run_id()
        if rid:
            payload["run_id"] = rid
        stage = get_stage()
        if stage:
            payload["stage"] = stage
        # Surface ``extra=`` keys (anything not already on the LogRecord).
        for key, value in record.__dict__.items():
            if key in payload or key in _LOGRECORD_RESERVED:
                continue
            try:
                json.dumps(value)
                payload[key] = value
            except TypeError:
                payload[key] = repr(value)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


_LOGRECORD_RESERVED = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "message", "asctime", "taskName",
}


_CONFIGURED = False


def configure_logging(level: str = "INFO") -> None:
    """Install the JSON formatter on the root logger (idempotent).

    Subsequent calls are no-ops, so it's safe to invoke from tests, the
    FastAPI startup hook, and the CLI entry — wherever happens to come
    first wins. Honours ``LCA_LOG_LEVEL`` env var if present.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    import os
    effective = os.environ.get("LCA_LOG_LEVEL", level).upper()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    root = logging.getLogger()
    # Replace existing handlers so test runners don't see double-emitted lines.
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(effective)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger configured with the JSON formatter."""
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(name)


__all__ = [
    "bind_run_id",
    "bind_stage",
    "get_run_id",
    "get_stage",
    "new_run_id",
    "configure_logging",
    "get_logger",
]
