"""Model endpoints.

Every model is reached through one OpenAI-compatible endpoint, set by the environment:

    LLM_BASE_URL   base URL of the endpoint (default https://aihubmix.com/v1)
    LLM_API_KEY    its API key

The models below carry the request settings the system was tested with (thinking off, JSON mode where the model
handles it) and list prices in US dollars per million tokens, used only to report the cost of a run. Any other model
name is sent as given, with no extra settings and no price.
"""
from __future__ import annotations

import json
import os
import re
from email.utils import parsedate_to_datetime
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

CNY_PER_USD = 7.1  # cost conversion for endpoints priced in CNY
KEY_NAMES = ("LLM_API_KEY",)
BASE_URL = os.environ.get("LLM_BASE_URL", "https://aihubmix.com/v1")


@dataclass(frozen=True)
class Endpoint:
    name: str
    base_url: str
    key_env: str
    wire_model: str
    extra: dict = field(default_factory=dict)  # added to every request body
    currency: str = "USD"
    input_per_million: float | None = None  # uncached input
    cached_per_million: float | None = None
    output_per_million: float | None = None
    off_peak: tuple | None = None  # (input, cached, output) outside the provider's peak hours
    drop_temperature: bool = False  # the provider fixes temperature for this model
    long_tier: tuple | None = None  # (prompt tokens above which, input, output): the whole request is billed at this tier
    needs_json_word: bool = False  # JSON mode needs the word "json" in the user message
    json_mode: bool = True  # send response_format json_object; off where the model's JSON mode degenerates
    cap_field: str = "max_tokens"  # the name this model takes for the output limit

    @property
    def openrouter(self):
        return False


def _endpoint(wire_model, extra, prices, **more):
    return Endpoint("llm", BASE_URL, "LLM_API_KEY", wire_model, extra, "USD", *prices, **more)


ENDPOINTS = {
    "deepseek/deepseek-v4-flash": _endpoint("deepseek-v4-flash", {"thinking": {"type": "disabled"}, "reasoning_effort": "none"}, (0.142, 0.0284, 0.284)),
    "qwen/qwen3.8-flash": _endpoint("qwen3.8-flash", {"enable_thinking": False, "reasoning_effort": "none"}, (0.1126, 0.014075, 0.380025),
                                    needs_json_word=True, json_mode=False),
    "z-ai/glm-5.3-flash": _endpoint("glm-5.3-flash", {"reasoning_effort": "none", "thinking": {"type": "disabled"}},
                                    (0.11268, 0.032396, 0.39438)),
    "google/gemini-3.1-flash-lite": _endpoint("gemini-3.1-flash-lite", {"reasoning_effort": "none"}, (0.25, 0.025, 1.5)),
}


def endpoint_for(model):
    if model in ENDPOINTS:
        return ENDPOINTS[model]
    return Endpoint("llm", BASE_URL, "LLM_API_KEY", model.split("/", 1)[-1], {}, "USD", 0.0, 0.0, 0.0)


def request_body(endpoint, body):
    """Turn a generic chat-completions body into the one this endpoint accepts."""
    if endpoint.openrouter:
        return body
    out = {k: v for k, v in body.items() if k not in ("provider", "reasoning")}
    out["model"] = endpoint.wire_model
    out.update(endpoint.extra)
    if endpoint.drop_temperature:
        out.pop("temperature", None)
    if endpoint.cap_field != "max_tokens" and "max_tokens" in out:
        out[endpoint.cap_field] = out.pop("max_tokens")
    if out.get("response_format") and out.get("messages"):
        out["messages"] = [*out["messages"][:-1], {**out["messages"][-1],
                           "content": json_hint(endpoint, out["messages"][-1]["content"])}]
    if not endpoint.json_mode:
        out.pop("response_format", None)
    return out


def loads_reply(endpoint, content):
    """Parse a reply: the JSON as sent, or else the outermost {...} in it. Code fences and a sentence before or after
    the object are tolerated on every endpoint: some models wrap their JSON despite response_format."""
    if not isinstance(content, str):
        return json.loads(content)
    text = content.strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start:end + 1])


def json_hint(endpoint, user_text):
    """Some providers' JSON mode needs the word json in the user message; elsewhere the text is unchanged."""
    if endpoint.needs_json_word and "json" not in user_text.lower():
        return user_text + "\nReply in JSON."
    return user_text


def http_status(exc):
    response = getattr(exc, "response", None)
    status = getattr(exc, "code", None) or getattr(response, "status_code", None)
    match = re.search(r"\bHTTP (\d{3})\b", str(exc))
    return status or (int(match[1]) if match else None)


def permanent_channel_error(exc, detail=""):
    """Accept a transport exception or a status code with the provider's error body."""
    status = exc if isinstance(exc, int) else http_status(exc)
    if status in (401, 402, 403):
        return True
    response = getattr(exc, "response", None)
    body = getattr(exc, "body_bytes", b"").decode("utf-8", "replace")
    text = " ".join(str(s) for s in (exc, detail, getattr(exc, "detail", ""), body, getattr(response, "text", ""))).lower().strip()
    insufficient = re.search(r"insufficient(?:[ _-]*(?:account|user))?[ _-]*(?:balance|funds|credit|quota)|"
                             r"\binsufficient\b(?=[\s\x22}:,]*$)|余额不足", text)
    return bool(insufficient or status == 400 and ("arrearage" in text or "overdue-payment" in text))


def retry_delay(exc, default):
    headers = getattr(exc, "headers", None) or getattr(getattr(exc, "response", None), "headers", {})
    value = headers.get("Retry-After") if headers else None
    if http_status(exc) == 429 and value:
        try:
            return max(default, float(value))
        except ValueError:
            try:
                return max(default, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    return default


def reservation_rates(endpoint, input_bound, now=None):
    divisor = CNY_PER_USD if endpoint.currency == "CNY" else 1
    if endpoint.long_tier and input_bound > endpoint.long_tier[0]:
        return endpoint.long_tier[1] / divisor, endpoint.long_tier[2] / divisor
    if endpoint.off_peak and not _peak(now or datetime.now(timezone.utc)):
        return endpoint.off_peak[0] / divisor, endpoint.off_peak[2] / divisor
    return endpoint.input_per_million / divisor, endpoint.output_per_million / divisor


def cached_tokens(usage):
    details = usage.get("prompt_tokens_details") or {}
    vendor = usage.get("claude_cache_tokens_details") or {}  # provider-specific cache counts
    counts = (usage.get("prompt_cache_hit_tokens"), vendor.get("cache_read_input_tokens"),
              usage.get("cache_read_input_tokens"), details.get("cached_tokens"), usage.get("cached_tokens"))
    return max((v for v in counts if isinstance(v, int) and v >= 0), default=0)


def _peak(now):
    """DeepSeek peak hours: Beijing time, Monday to Friday, 09-12 and 14-18 (public holidays not known here, so billed as peak)."""
    beijing = now.astimezone(timezone(timedelta(hours=8)))
    return beijing.weekday() < 5 and (9 <= beijing.hour < 12 or 14 <= beijing.hour < 18)


def cost(endpoint, usage, now=None):
    """(native amount, currency, US dollars) for one reply; a router endpoint reports its own bill."""
    if endpoint.openrouter:
        return usage.get("cost"), "USD", usage.get("cost")
    if endpoint.input_per_million is None:
        raise RuntimeError(f"no price set for {endpoint.name}/{endpoint.wire_model}; fill it in agents/llm_endpoints.py")
    rates = (endpoint.input_per_million, endpoint.cached_per_million, endpoint.output_per_million)
    if endpoint.off_peak and not _peak(now or datetime.now(timezone.utc)):
        rates = endpoint.off_peak
    read = cached_tokens(usage)
    vendor = usage.get("claude_cache_tokens_details") or {}  # provider-specific cache counts
    creation = usage.get("cache_creation") or {}
    hour = vendor.get("cache_write_1_hour_input_tokens", usage.get("cache_write_1_hour_input_tokens", creation.get("ephemeral_1h_input_tokens", 0)))
    short = vendor.get("cache_write_5_minutes_input_tokens", usage.get("cache_write_5_minutes_input_tokens", creation.get("ephemeral_5m_input_tokens", 0)))
    written = vendor.get("cache_creation_input_tokens") or usage.get("cache_creation_input_tokens") or short + hour
    total = usage.get("prompt_tokens")
    if total is None and isinstance(usage.get("input_tokens"), int):
        total = usage["input_tokens"] + read + written
    output = usage.get("completion_tokens", usage.get("output_tokens"))
    if not isinstance(total, int) or not isinstance(output, int):
        return None, endpoint.currency, None
    if endpoint.long_tier and total > endpoint.long_tier[0]:
        rates = (endpoint.long_tier[1], endpoint.long_tier[3] if len(endpoint.long_tier) > 3 else None, endpoint.long_tier[2])
    hit = read
    miss = max(total - hit - written, 0)
    native = (miss * rates[0] + hit * (rates[1] if rates[1] is not None else rates[0])
              + ((written - hour) * 1.25 + hour * 2) * rates[0] + output * rates[2]) / 1e6
    return native, endpoint.currency, native / CNY_PER_USD if endpoint.currency == "CNY" else native
