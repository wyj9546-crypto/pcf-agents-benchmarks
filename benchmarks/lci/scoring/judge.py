"""LLM judge: an OpenAI-compatible chat endpoint, a response cache, and the name-matching call.

The name-matching prompt is the bill-of-materials judge prompt of PCFBench (Apache License 2.0), with one added
sentence that asks for a JSON object. Prompt texts sent to the judge are part of the scoring method: do not edit them.

Cache: every successful HTTP response is appended to <cache_dir>/<case id>.jsonl, keyed by a hash of the request and
an occurrence number (the scorer sends some requests several times on purpose, e.g. three judge passes). A later
run with the same answers and the same judge settings replays the stored responses instead of calling the endpoint;
with --offline a request missing from the cache is an error instead of a call.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import httpx

DEFAULT_BASE_URL = "https://aihubmix.com/v1"
DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_EXTRA_BODY = {"reasoning_effort": "none"}

MATCH_SYSTEM = (
    'You are an LCA expert grading a model\'s bill-of-materials decomposition.\n\nYou are given:\n  - PREDICTED: a model\'s list of input materials, ordered from highest to lowest mass contribution.\n  - EXPECTED: the ground-truth list of input materials, ordered from highest to lowest mass contribution.\n\nYour job: align the PREDICTED list with the EXPECTED list using semantic equivalence at the level of an LCA practitioner.  Models legitimately decompose products at different fabrication levels, so both finer- and coarser-than-expected breakdowns are valid as long as they are COMPOSITIONALLY CONSISTENT.\n\nA "match group" is one-or-more PREDICTED items that together correspond to one-or-more EXPECTED items.  Four group types are valid:\n\n  (a) 1-to-1 -- direct match at the same fabrication level.\n      "PE" <-> "polyethylene"\n      "aluminium scrap (pre-consumer)" <-> "aluminium scrap"\n      "PVB" <-> "polyvinyl butyral"\n      "flat glass" <-> "PLANICLEAR(R) glass"\n\n  (b) 1-to-N -- one PREDICTED aggregate that decomposes into N EXPECTED sub-components (the prediction is COARSER than the ground truth).\n      "concrete" <-> {"sand", "water", "cement"}\n      "stainless steel" <-> {"iron", "chromium", "nickel"}\n      "dough" <-> {"flour", "water", "yeast"}\n\n  (c) N-to-1 -- N PREDICTED sub-components that compose one EXPECTED aggregate (the prediction is FINER than the ground truth).\n      {"iron", "carbon"} <-> "steel"\n      {"sand", "water", "cement"} <-> "concrete"\n      {"cotton fibre", "weaving"} <-> "cotton fabric"\n\n  (d) N-to-N -- M PREDICTED items collectively correspond to N EXPECTED items where neither side is a single aggregate of the other, but the two sides cover the same set of inputs at compatible fabrication levels.\n      {"silicon", "copper", "zinc", "magnesium"} <-> {"alloying elements", "alloying elements (scrap)"}\n      {"polyethylene", "ethylene vinyl acetate"} <-> {"thermoplastic polymer", "rubber-like polymer"}\n      {"flour", "sugar", "yeast"} <-> {"baking dry mix", "leavening agents"}\n\nRecycled-content qualifier: the presence or absence of a "recycled" prefix on either side is NOT grounds for refusing a match.  "plastic" matches "recycled plastic"; "cotton fibre" matches "recycled cotton fibre"; "aluminium" matches "recycled aluminium".  Treat "recycled X" and "X" as compositionally equivalent for the purpose of group alignment.\n\nFor every group, the predicted side and expected side must be COMPOSITIONALLY EQUIVALENT: the aggregated items, taken together, plausibly form the other side of the group.  Match by material identity only -- ignore percentages, masses, and ordering.\n\nEach PREDICTED index appears in AT MOST ONE group.  Each EXPECTED index appears in AT MOST ONE group.  Items that don\'t fit any defensible group are left unmatched.\n\nINVALID matches:\n  - "polyethylene" does NOT match "polypropylene" (chemically distinct).\n  - "polyethylene" does NOT match "concrete" (no compositional relationship).\n  - {"oxygen", "hydrogen"} does NOT match "milk" (true at the molecular level but absurd at the LCA fabrication level).\n  - "aluminium" does NOT match "iron".\n  - "water" does NOT match "fruit concentrates".\n\nPick the alignment that maximizes coverage of compositionally-defensible match groups.'
    '\nSubmit your judgment as one JSON object: {"matches": [{"predicted_indices": [int], '
    '"expected_indices": [int]}]}. No Markdown.'
)
MATCH_MAX_TOKENS = 32000
ATTEMPTS = 3


def match_user_prompt(predicted: list[str], expected: list[str]) -> str:
    pred_lines = "\n".join(f"  [{i}] {name}" for i, name in enumerate(predicted))
    exp_lines = "\n".join(f"  [{i}] {name}" for i, name in enumerate(expected))
    return (f"PREDICTED ({len(predicted)} items):\n{pred_lines}\n\n"
            f"EXPECTED ({len(expected)} items):\n{exp_lines}\n\n"
            f"Return every valid match group as a (predicted_indices, "
            f"expected_indices) pair.  Use 1-to-1 groups for direct matches, "
            f"1-to-N groups when a predicted item aggregates several expected "
            f"items, and N-to-1 groups when several predicted items together "
            f"compose one expected item.")


class CacheMiss(RuntimeError):
    """Raised in offline mode when a request has no stored response."""


class JudgeHTTPError(RuntimeError):
    def __init__(self, status: int, text: str, headers=None):
        super().__init__(f"HTTP {status}: {text[:300]}")
        self.status, self.headers = status, headers or {}


def permanent_error(exc: Exception) -> bool:
    """Errors that retrying cannot fix: authentication, payment, exhausted credit."""
    if isinstance(exc, JudgeHTTPError):
        if exc.status in (401, 402, 403):
            return True
        return "insufficient" in str(exc).lower()
    return False


def retry_delay(exc: Exception, default: float) -> float:
    if isinstance(exc, JudgeHTTPError) and exc.status == 429:
        try:
            return max(default, float(exc.headers.get("Retry-After", 0)))
        except (TypeError, ValueError):
            pass
    return default


class Judge:
    """One judge endpoint shared by all cases; `for_case` gives the per-case view that owns a cache file."""

    def __init__(self, base_url: str, api_key: str | None, model: str, extra_body: dict | None = None,
                 cache_dir: Path | None = None, offline: bool = False, concurrency: int = 8, timeout: float = 240):
        self.base_url, self.api_key, self.model = base_url.rstrip("/"), api_key, model
        self.extra_body = dict(extra_body or {})
        self.cache_dir, self.offline = cache_dir, offline
        self.slots = asyncio.Semaphore(concurrency)
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=20))

    async def aclose(self):
        await self.client.aclose()

    def for_case(self, case_id: str) -> "CaseJudge":
        return CaseJudge(self, case_id)


class CaseJudge:
    def __init__(self, judge: Judge, case_id: str):
        self.judge, self.case_id = judge, case_id
        self.failed = False  # set when a judge call failed for good (the item it fed was scored as no match)
        self.calls = self.cached = 0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self._seen: dict[str, int] = {}
        self._stored: dict[tuple[str, int], dict] = {}
        self._count: dict[str, int] = {}  # stored responses per request key
        self._lock = asyncio.Lock()
        self.path = judge.cache_dir / f"{case_id}.jsonl" if judge.cache_dir else None
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._stored[(row["key"], row["n"])] = row["response"]
                    self._count[row["key"]] = max(self._count.get(row["key"], 0), row["n"] + 1)

    def _key(self, body: dict) -> str:
        text = json.dumps(body, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    async def chat(self, system: str, prompt: str, max_tokens: int) -> dict:
        """One chat completion (the parsed response body), from the cache when it holds this request."""
        j = self.judge
        body = {"model": j.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0, "response_format": {"type": "json_object"}, **j.extra_body}
        key = self._key(body)
        async with self._lock:
            n = self._seen.get(key, 0)
            self._seen[key] = n + 1
        if (key, n) in self._stored:
            self.cached += 1
            return self._stored[(key, n)]
        if j.offline:
            raise CacheMiss(f"{self.case_id}: no stored judge response for a request (run without --offline to call the judge)")
        if not j.api_key:
            raise RuntimeError("JUDGE_API_KEY is not set")
        async with j.slots:
            r = await asyncio.wait_for(j.client.post(f"{j.base_url}/chat/completions",
                                                     headers={"Authorization": f"Bearer {j.api_key}"}, json=body), 900)
        if r.status_code != 200:
            raise JudgeHTTPError(r.status_code, r.text, getattr(r, "headers", {}))
        response = r.json()
        self.calls += 1
        for k in self.usage:
            self.usage[k] += int((response.get("usage") or {}).get(k) or 0)
        if self.path:
            keep = {"choices": [{"message": {"content": response["choices"][0]["message"]["content"]}}],
                    "usage": response.get("usage")}
            async with self._lock:
                # Store under the next free number for this request rather than `n`: a failed call (retried later)
                # leaves no gap, so a replay finds every response without needing the failed attempt.
                m = self._count.get(key, 0)
                self._count[key] = m + 1
                self._stored[(key, m)] = keep
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"key": key, "n": m, "response": keep}, ensure_ascii=False) + "\n")
        return response

    async def pause(self, seconds: float):
        if not self.judge.offline:
            await asyncio.sleep(seconds)


def clean_groups(raw: dict, n_pred: int, n_exp: int) -> list[dict]:
    """Drop out-of-range and reused indices (as upstream PCFBench does)."""
    used_p, used_e, out = set(), set(), []
    for g in raw.get("matches", []):
        p = [i for i in g.get("predicted_indices", []) if isinstance(i, int) and 0 <= i < n_pred and i not in used_p]
        e = [i for i in g.get("expected_indices", []) if isinstance(i, int) and 0 <= i < n_exp and i not in used_e]
        if p and e:
            used_p.update(p)
            used_e.update(e)
            out.append({"predicted_indices": p, "expected_indices": e})
    return out


async def match(judge: CaseJudge, predicted: list[str], expected: list[str]) -> dict:
    """Match groups between two name lists: {"groups": [...], "judge_failed": bool}.

    Three attempts; when all fail and the expected list is long, the list is judged in two halves and the groups
    joined. A call that fails for good counts as no match and marks the case as judge_failed.
    """
    if not predicted or not expected:
        return {"groups": [], "judge_failed": False}
    for attempt in range(1, ATTEMPTS + 1):
        try:
            resp = await judge.chat(MATCH_SYSTEM, match_user_prompt(predicted, expected), MATCH_MAX_TOKENS)
            text = resp["choices"][0]["message"]["content"]
            raw, _ = json.JSONDecoder().raw_decode(text, text.index("{"))
            if not isinstance(raw, dict) or not isinstance(raw.get("matches"), list):
                raise ValueError("expected a matches list")
            for group in raw["matches"]:
                if not isinstance(group, dict) or not all(isinstance(group.get(k), list) for k in ("predicted_indices", "expected_indices")):
                    raise ValueError("each match must contain two index lists")
            return {"groups": clean_groups(raw, len(predicted), len(expected)), "judge_failed": False}
        except CacheMiss:
            raise
        except Exception as exc:  # noqa: BLE001 - retried, then scored as no match
            print(f"{judge.case_id}: judge attempt {attempt}: {type(exc).__name__}", flush=True)
            if permanent_error(exc):
                judge.failed = True
                return {"groups": [], "judge_failed": True, "unresolved": True}
            if attempt < ATTEMPTS:
                await judge.pause(retry_delay(exc, 3 * attempt))
    if len(expected) > 20:  # a long reply came back broken: judge the list in two halves and join the groups
        half = len(expected) // 2
        left, right = await match(judge, predicted, expected[:half]), await match(judge, predicted, expected[half:])
        moved = [{**g, "expected_indices": [i + half for i in g["expected_indices"]]} for g in right["groups"]]
        unresolved = left.get("unresolved", False) or right.get("unresolved", False)
        groups = [] if unresolved else clean_groups({"matches": left["groups"] + moved}, len(predicted), len(expected))
        judge.failed = True
        return {"groups": groups, "judge_failed": True, "unresolved": unresolved}
    print(f"{judge.case_id}: judge failed for {len(predicted)} vs {len(expected)} items; scored as no match", flush=True)
    judge.failed = True
    return {"groups": [], "judge_failed": True, "unresolved": True}
