"""Shared dispatch, metering and durable records for the LCI runners."""
import asyncio
import contextlib
import contextvars
import hashlib
import json
import math
import os
import threading
from pathlib import Path
from uuid import uuid4

import httpx

from agents.llm_endpoints import reservation_rates, cost, endpoint_for, http_status, permanent_channel_error, retry_delay
from agents.pipeline_core.budget import CampaignLedger

CHANNEL_LIMITS = {"llm": 8}  # concurrent requests per endpoint (Endpoint.name)
_CHANNELS = {name: threading.BoundedSemaphore(limit) for name, limit in CHANNEL_LIMITS.items()}
METER = contextvars.ContextVar("lci_meter", default=None)


def channel_slot(endpoint):
    return _CHANNELS[endpoint.name]


@contextlib.asynccontextmanager
async def async_slot(endpoint):
    slot = channel_slot(endpoint)
    while not slot.acquire(blocking=False):
        await asyncio.sleep(0.05)
    try:
        yield
    finally:
        slot.release()


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def completed(folder):
    try:
        doc = read_json(folder / "final_document.json")
        manifest = read_json(folder / "manifest.json", {})
        if manifest.get("status") == "completed" and "outcome" not in manifest and (folder / "budget.jsonl").exists():
            # Older pipelines could mark a rejected channel as completed.
            with (folder / "budget.jsonl").open(encoding="utf-8") as journal:
                if any(permanent_channel_error(row.get("detail", "")) for row in map(json.loads, journal)
                       if row.get("event") == "call_failed"):
                    return False
        return (isinstance(doc, dict) and isinstance((doc.get("bom") or {}).get("nodes"), list)
                and manifest.get("status") == "completed")
    except (ValueError, AttributeError, OSError):
        return False


def model_rates(root, model, input_bound):
    return reservation_rates(endpoint_for(model), input_bound)


def prepare(root, out, model, variant, requested, config=None, change=None):
    configured = os.environ.get("LCI_CASES")
    if config and configured and (root / config).resolve() != (root / configured).resolve():
        raise ValueError("--config conflicts with LCI_CASES")
    path = (root / (config or configured or "configs/lci_dev_cases.json")).resolve()
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    selected = list(cases) if requested is None else list(requested)
    if not isinstance(cases, dict) or not selected or len(set(selected)) != len(selected) or set(selected) - cases.keys():
        raise ValueError("empty, unknown or duplicate case selection")
    model_rates(root, model, 0)
    relative = os.path.relpath(path, root).replace("\\", "/")
    marker = {"model": model, "variant": variant, "cases_config": relative,
              "cases_config_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if change is not None:
        marker["change"] = change
    target = out / "variant.json"
    with BatchLedger(target).file_lock():
        if target.exists():
            old = read_json(target)
            if (any(old.get(k) != marker[k] for k in ("model", "variant"))
                    or not old.get("cases_config") or (root / old["cases_config"]).resolve() != path
                    or any(old[k] != marker.get(k) for k in ("change", "cases_config_sha256") if k in old)):
                raise ValueError("variant.json conflicts with the requested run")
        else:
            write_json(target, marker)
    os.environ["LCI_CASES"] = relative
    print(f"cases={path} selected={len(selected)}/{len(cases)} variant={variant} model={model} channel={endpoint_for(model).name}", flush=True)
    return selected


class BatchLedger(CampaignLedger):
    """One row per HTTP attempt, including replies rejected by a parser. Locks also span processes."""
    def __init__(self, path, budget=None):
        if budget is not None and (not math.isfinite(budget) or budget <= 0):
            raise ValueError("budget must be finite and positive")
        self.path, self.budget = Path(path), budget
        self.offset, self.known_usd, self.warned = 0, 0., False
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def bind_budget(self):
        with self.locked() as stream:
            rows = self.rows(stream)
            limits = {r["budget_usd"] for r in rows if r.get("event") == "batch_budget"}
            if limits:
                if len(limits) != 1 or (self.budget is not None and self.budget not in limits):
                    raise ValueError("budget conflicts with shared batch ledger")
                self.budget = limits.pop()
            elif self.budget is not None:
                self.append(stream, {"event": "batch_budget", "budget_usd": self.budget})
        return self

    def exhausted(self):
        with self.locked() as stream:
            self.refresh(stream)
            return self.budget is not None and self.known_usd >= self.budget

    def refresh(self, stream):
        # Consume only rows appended since the last check, including other processes' calls.
        stream.seek(self.offset)
        for line in stream:
            row = json.loads(line)
            if row["event"] == "batch_budget":
                self.budget = row["budget_usd"]
            if row["event"] in ("call", "record") and row.get("cost_usd") is not None:
                self.known_usd += row["cost_usd"]
            if row["event"] == "warning_85" and row.get("budget_usd") == self.budget:
                self.warned = True
        self.offset = stream.tell()

    def begin(self, row):
        with self.locked() as stream:
            self.append(stream, {"event": "call_started", "cost_usd": None, "billing_status": "pending", **row})

    def add(self, row):
        with self.locked() as stream:
            self.append(stream, {"event": "call", **row})
            if self.budget is not None:
                self.refresh(stream)
                spent = self.known_usd
                if spent >= .85 * self.budget and not self.warned:
                    self.append(stream, {"event": "warning_85", "budget_usd": self.budget, "spent_usd": spent})
                    print(f"LCI batch reached 85% of budget (USD {spent:.5f}/{self.budget})", flush=True)


def ledger_args(parser):
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--budget-usd", type=float)


def batch_for(out, path, budget):
    return BatchLedger(path or out / "batch_ledger.jsonl", budget).bind_budget() if path or budget is not None else None


class Meter:
    def __init__(self, ledger, pid, variant):
        self.ledger, self.pid, self.variant = ledger, pid, variant
        self.usage_complete = True
        self._lock = threading.Lock()
        self.known_usd = 0.
        self.http_attempts = 0

    def begin(self, model, step, **extra):
        request_id = uuid4().hex
        if self.ledger:
            self.ledger.begin({"pid": self.pid, "variant": self.variant, "model": model, "step": step,
                               "request_id": request_id, "endpoint": endpoint_for(model).name, **extra})
        return request_id

    def record(self, model, step, response=None, error=None, **extra):
        response = response or {}
        usage = response.get("usage") or {}
        endpoint = endpoint_for(model)
        native, currency, usd = cost(endpoint, usage)
        row = {"pid": self.pid, "variant": self.variant, "model": model, "step": step, "endpoint": endpoint.name,
               "response_model": response.get("model"), "provider": response.get("provider") or endpoint.name, "usage": usage, "cost_usd": usd, "currency": currency,
               "cost_native": native, "billing_status": "pending" if usd is None else "priced",
               "error": type(error).__name__ if error else None, "http_status": http_status(error) if error else None, **extra}
        with self._lock:
            self.http_attempts += 1
            if usd is None:
                self.usage_complete = False
            else:
                self.known_usd += usd
        if self.ledger:
            self.ledger.add(row)
        return row


async def metered_send(send, model, step, *args, attempt=1, retries=0, history=None, folder=None):
    endpoint = endpoint_for(model)
    meter = METER.get() or Meter(None, folder.name if folder else None, None)
    for retry in range(retries + 1):
        response = error = request_id = None
        try:
            async with async_slot(endpoint):
                request_id = meter.begin(model, step, attempt=attempt, transport_attempt=retry + 1)
                response = await asyncio.wait_for(send(*args), 900)
            return response
        except Exception as exc:
            error = exc
            status = http_status(exc)
            transient = (status in (408, 429) or status is not None and 500 <= status < 600
                         or isinstance(exc, (httpx.TransportError, ConnectionError, TimeoutError)))
            if permanent_channel_error(exc) or not transient or retry == retries:
                raise
        finally:
            if request_id is not None:
                row = meter.record(model, step, response, error, request_id=request_id, attempt=attempt, transport_attempt=retry + 1)
            if history is not None and request_id is not None:
                if response is not None:
                    raw_file = f"raw_{step}_{attempt}_{retry + 1}_{uuid4().hex}.json"
                    write_json(folder / raw_file, response)
                    row["raw_response"] = raw_file
                history.append(row)
                with (folder / "attempts.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        await asyncio.sleep(retry_delay(error, 5 * (retry + 1)))
