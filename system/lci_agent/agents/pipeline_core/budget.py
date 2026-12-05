"""Run-wide preflight, durable reservations, and explicit paid authorization."""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

from agents.pipeline_core.config import digest


class BudgetRefused(RuntimeError):
    call_attempted = False
    attempted = False


def quote(config):
    b = config.budget
    # Conservative upper bound, including every failed request, QA and estimation.
    possible = min(b.max_total_tokens, b.max_calls * (
        b.max_input_tokens_per_call + b.max_output_tokens_per_call))
    cost = possible * max(b.input_usd_per_million, b.output_usd_per_million) / 1e6
    return {"method": "token-envelope times maximum frozen unit price",
            "worst_case_tokens": possible, "worst_case_cost_usd": cost,
            "cap_usd": b.max_cost_usd, "within_cap": cost <= b.max_cost_usd + 1e-12,
            "external_paid_tools": "not_supported; supply a separately metered port first"}


def authorize(config, identity, approval):
    estimate = quote(config)
    if not estimate["within_cap"]:
        raise BudgetRefused("preflight worst-case cost exceeds allocation")
    if config.execution == "paid":
        if not isinstance(approval, dict) or approval.get("approved") is not True:
            raise BudgetRefused("explicit paid approval marker required")
        if approval.get("run_identity") != identity or not approval.get("approval_id"):
            raise BudgetRefused("approval must bind this exact run identity")
        if approval.get("cap_usd") != config.budget.max_cost_usd:
            raise BudgetRefused("approval cap differs from allocation")
    return estimate


class Journal:
    def __init__(self, path):
        self.path = Path(path)
        # Exclusive creation prevents inadvertent resume/reuse of old runs.
        self.stream = self.path.open("x", encoding="utf-8")
        self.rows = []

    def append(self, **row):
        self.rows.append(row)
        self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.stream.flush()

    def close(self):
        self.stream.close()


class BudgetGate:
    def __init__(self, config, journal, campaign_ledger=None):
        self.config, self.b = config, config.budget
        self.journal, self.campaign = journal, campaign_ledger
        self.calls = 0
        self.input_tokens = self.output_tokens = 0
        self.unknown_usage = False
        self.cost = 0.
        self.reservations = {}
        self.blocked = False
        if config.execution == "paid" and campaign_ledger is None:
            raise BudgetRefused("paid runs require an atomic shared campaign spend ledger")

    def reserve(self, call_id, prompt, output_cap):
        # UTF-8 bytes plus protocol overhead bound input conservatively; do not
        # use the memory manager's approximate token count for money enforcement.
        inp = len(prompt.encode("utf-8")) + 1024
        out = min(output_cap, self.b.max_output_tokens_per_call)
        rates = (self.b.input_usd_per_million, self.b.output_usd_per_million)
        if hasattr(self, "reservation_rates"):
            rates = self.reservation_rates(inp)
        cost = (inp * rates[0] + out * rates[1]) / 1e6
        if (self.blocked or (self.reservations and not getattr(self, "concurrent", False))
                or self.calls >= self.b.max_calls
                or inp > self.b.max_input_tokens_per_call
                or self.input_tokens + self.output_tokens + inp + out > self.b.max_total_tokens
                or self.cost + cost > self.b.max_cost_usd * self.b.dispatch_fraction + 1e-12):
            self.journal.append(event="request_refused", call_id=call_id,
                reason_code="global_budget_limit", input_bound=inp, output_bound=out)
            raise BudgetRefused("global token/cost/call limit or unsettled request")
        if self.campaign is not None and not self.campaign.reserve(
                call_id=call_id, model_slug=self.config.model_id, max_cost_usd=cost):
            raise BudgetRefused("shared campaign ledger refused reservation")
        self.calls += 1
        self.reservations[call_id] = {"input_tokens": inp, "output_tokens": out, "cost_usd": cost}
        self.journal.append(event="reserved", call_id=call_id, **self.reservations[call_id])
        return out

    def settle(self, call_id, receipt=None):
        reserved = self.reservations[call_id]
        if receipt is None:
            self.unknown_usage = True
            if getattr(self, "tolerate_unknown", False):
                # No spending limit in force: one lost call costs only its own step.
                del self.reservations[call_id]
            else:
                self.blocked = True
            self.journal.append(event="usage_unknown", call_id=call_id, reservation_retained=reserved)
            if self.campaign:
                self.campaign.record(call_id=call_id, cost_usd=None, input_tokens=None, output_tokens=None)
            return
        self.input_tokens += receipt.input_tokens
        self.output_tokens += receipt.output_tokens
        self.cost += receipt.cost_usd
        del self.reservations[call_id]
        exceeded = (receipt.input_tokens > reserved["input_tokens"] or
                    receipt.output_tokens > reserved["output_tokens"] or
                    receipt.cost_usd > reserved["cost_usd"] + 1e-10)
        if getattr(self, "tolerate_unknown", False):
            exceeded = False  # no spending limit in force: a price estimate that ran low stops nothing
        self.blocked |= exceeded
        self.journal.append(event="settled", call_id=call_id, receipt=receipt.model_dump(mode="json"),
                            reservation_exceeded=exceeded,
                            warning=self.cost >= self.b.max_cost_usd * self.b.warning_fraction > 0)
        if self.campaign:
            self.campaign.record(call_id=call_id, cost_usd=receipt.cost_usd,
                input_tokens=receipt.input_tokens, output_tokens=receipt.output_tokens)
        if exceeded:
            raise BudgetRefused("provider exceeded reserved envelope; further calls disabled")

    def summary(self):
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "total_tokens": self.input_tokens + self.output_tokens,
                "cost_usd": self.cost, "unknown_reservations": self.reservations,
                "usage_complete": not self.unknown_usage and not bool(self.reservations), "blocked": self.blocked}


class CampaignLedger:
    """Cross-process, append-only shared USD ledger; unknown reservations persist.

    Uses the platform file lock, no extra dependency or lock-file deletion. Never
    resets an existing ledger or changes its approved ceiling.
    """
    def __init__(self, path, *, cap_usd, approval_id):
        if cap_usd <= 0 or not approval_id:
            raise BudgetRefused("campaign requires an explicit positive cap and approval ID")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.header = {"event": "approval", "cap_usd": cap_usd, "approval_id": approval_id}
        with self.locked() as stream:
            rows = self.rows(stream)
            if not rows:
                self.append(stream, self.header)
            elif rows[0] != self.header:
                raise BudgetRefused("existing campaign allocation cannot be reset or changed")

    @contextmanager
    def file_lock(self):
        # A fixed lock byte in a companion file permits an empty JSONL ledger.
        with self.path.with_suffix(self.path.suffix + ".lock").open("a+b") as lock:
            lock.seek(0, 2)
            if lock.tell() == 0:
                lock.write(b"0"); lock.flush()
            lock.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                lock.seek(0)
                if os.name == "nt": msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else: fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def locked(self):
        with self.file_lock(), self.path.open("a+", encoding="utf-8") as stream:
            yield stream

    @staticmethod
    def rows(stream):
        stream.seek(0)
        return [json.loads(line) for line in stream if line.strip()]

    @staticmethod
    def append(stream, row):
        stream.seek(0, 2)
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())

    def reserve(self, *, call_id, model_slug, max_cost_usd):
        with self.locked() as stream:
            rows = self.rows(stream)
            reservations = {r["call_id"]: r["max_cost_usd"] for r in rows if r["event"] == "reserve"}
            settled = {r["call_id"]: r["cost_usd"] for r in rows
                       if r["event"] == "record" and r["cost_usd"] is not None}
            if call_id in reservations:
                raise BudgetRefused("duplicate request ID; automatic retries forbidden")
            if any(r["event"] == "record" and r["cost_usd"] is None for r in rows):
                return False
            committed = sum(settled.get(k, v) for k, v in reservations.items())
            if committed + max_cost_usd > self.header["cap_usd"] + 1e-12:
                return False
            self.append(stream, {"event": "reserve", "call_id": call_id,
                                 "model_slug": model_slug, "max_cost_usd": max_cost_usd})
            return True

    def record(self, *, call_id, cost_usd, input_tokens, output_tokens):
        with self.locked() as stream:
            rows = self.rows(stream)
            if sum(r.get("call_id") == call_id for r in rows) != 1:
                raise BudgetRefused("settlement requires exactly one reservation")
            self.append(stream, {"event": "record", "call_id": call_id, "cost_usd": cost_usd,
                                 "input_tokens": input_tokens, "output_tokens": output_tokens})
