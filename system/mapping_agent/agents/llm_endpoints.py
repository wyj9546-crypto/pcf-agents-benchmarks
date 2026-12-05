"""Model endpoint for the mapping agent.

Models are named "gateway:<model id>" and reached through one OpenAI-compatible endpoint set by the environment
(LLM_BASE_URL, LLM_API_KEY; see agents/gateway.py). Cost is taken from the provider's reply when it reports one,
otherwise estimated from the price list in agents/gateway_models.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from . import gateway
from datetime import datetime, timedelta, timezone

CNY_PER_USD = 7.1  # ledger conversion only
KEY_NAMES = ("LLM_API_KEY",)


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
    json_mode: bool = True  # send response_format json_object; off where the provider's JSON mode degenerates
    long_cached_per_million: float | None = None

    @property
    def openrouter(self):
        return False


MAPPING_MODELS = {}


def endpoint_for(model):
    wire = gateway.wire_id(model)
    if wire is None:
        raise ValueError("Name the model as gateway:<model id>, e.g. gateway:qwen3.8-flash")
    return Endpoint("gateway", gateway.BASE_URL, "LLM_API_KEY", wire, gateway.request_options(wire), json_mode=False)


def mapping_model_id(alias):
    if gateway.wire_id(alias) is None:
        raise ValueError("Unknown model: " + alias)
    return alias


def model_alias(name):
    return mapping_model_id(name)


def mapping_request_options(model):
    return {}


def request_body(endpoint, body):
    """Turn a request body into the one this endpoint accepts."""
    out = {k: v for k, v in body.items() if k not in ("provider", "reasoning")}
    out["model"] = endpoint.wire_model
    out.update(endpoint.extra)
    if endpoint.drop_temperature:
        out.pop("temperature", None)
    if out.get("response_format") and out.get("messages"):
        out["messages"] = [*out["messages"][:-1], {**out["messages"][-1],
                           "content": json_hint(endpoint, out["messages"][-1]["content"])}]
    if not endpoint.json_mode:
        out.pop("response_format", None)
    return gateway.chat_body(endpoint.wire_model, out)


def loads_reply(endpoint, content):
    """Parse a reply. With JSON mode on the reply must be JSON as sent; with it off, code fences and text
    around the outermost {...} are tolerated, since nothing forces the provider to send bare JSON."""
    if endpoint.json_mode or not isinstance(content, str):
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


def cached_tokens(usage):
    details = usage.get("prompt_tokens_details") or {}
    for value in (usage.get("prompt_cache_hit_tokens"), details.get("cached_tokens"), usage.get("cached_tokens")):
        if isinstance(value, int):
            return value
    return 0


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
    if endpoint.long_tier and (usage.get("prompt_tokens") or 0) > endpoint.long_tier[0]:
        rates = (endpoint.long_tier[1], endpoint.long_cached_per_million, endpoint.long_tier[2])
    hit = cached_tokens(usage)
    miss = max((usage.get("prompt_tokens") or 0) - hit, 0)
    native = (miss * rates[0] + hit * (rates[1] if rates[1] is not None else rates[0])
              + (usage.get("completion_tokens") or 0) * rates[2]) / 1e6
    return native, endpoint.currency, native / CNY_PER_USD if endpoint.currency == "CNY" else native
