"""Shared append-only SpendLedger port, with durable reservations and hard caps."""
from __future__ import annotations

import math
import warnings

from agents.pipeline_core.budget import BudgetRefused, CampaignLedger


class SpendLedger(CampaignLedger):
    """Reuse the existing cross-process lock; never reset an existing allocation."""

    def __init__(self, path, *, cap_usd, approval_id):
        if isinstance(cap_usd, bool) or not math.isfinite(cap_usd):
            raise ValueError("finite positive cap required")
        super().__init__(path, cap_usd=cap_usd, approval_id=approval_id)

    @staticmethod
    def _state(rows):
        reserved = {r["call_id"]: r["max_cost_usd"] for r in rows if r["event"] == "reserve"}
        settled = {r["call_id"]: r["cost_usd"] for r in rows if r["event"] == "record"}
        unknown = any(v is None for v in settled.values())
        committed = sum(settled[k] if k in settled and settled[k] is not None else v
                        for k, v in reserved.items())
        return reserved, settled, committed, unknown

    def reserve(self, *, call_id, model_slug, max_cost_usd):
        if (not call_id or not model_slug or isinstance(max_cost_usd, bool)
                or not math.isfinite(max_cost_usd) or max_cost_usd < 0):
            raise ValueError("invalid reservation")
        with self.locked() as stream:
            rows = self.rows(stream)
            reserved, _, committed, unknown = self._state(rows)
            if call_id in reserved:
                raise BudgetRefused("duplicate request ID; no automatic retry")
            cap = self.header["cap_usd"]
            if (unknown and not getattr(self, "tolerate_unknown", False)) or committed >= cap or committed + max_cost_usd > cap:
                self.append(stream, {"event": "refused", "call_id": call_id, "committed_usd": committed})
                return False
            self.append(stream, {"event": "reserve", "call_id": call_id,
                                 "model_slug": model_slug, "max_cost_usd": max_cost_usd})
            return True

    def record(self, *, call_id, cost_usd, input_tokens, output_tokens):
        if cost_usd is not None and (isinstance(cost_usd, bool) or not math.isfinite(cost_usd) or cost_usd < 0):
            raise ValueError("invalid actual cost")
        if any(t is not None and (type(t) is not int or t < 0) for t in (input_tokens, output_tokens)):
            raise ValueError("invalid token usage")
        with self.locked() as stream:
            rows = self.rows(stream)
            reserved, settled, _, _ = self._state(rows)
            if call_id not in reserved or call_id in settled:
                raise BudgetRefused("settlement requires one unsettled reservation")
            row = {"event": "record", "call_id": call_id, "cost_usd": cost_usd,
                   "input_tokens": input_tokens, "output_tokens": output_tokens}
            self.append(stream, row)
            _, _, committed, _ = self._state(rows + [row])
            if committed >= self.header["cap_usd"] * .85 and not any(r["event"] == "warning_85" for r in rows):
                self.append(stream, {"event": "warning_85", "committed_usd": committed})
                warnings.warn("LCI shared spend reached 85% of its cap", RuntimeWarning, stacklevel=2)


def open_ledger(path, *, cap_usd, approval_id):
    """Prefer B's port if it is delivered; an incompatible port fails explicitly."""
    from pathlib import Path
    if (Path(__file__).absolute().parents[1] / "scripts/cost_ledger.py").is_file():
        from scripts.cost_ledger import SpendLedger as SharedLedger
        return SharedLedger(path, cap_usd=cap_usd, approval_id=approval_id)
    return SpendLedger(path, cap_usd=cap_usd, approval_id=approval_id)
