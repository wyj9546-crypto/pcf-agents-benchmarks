"""Routing to the OpenAI-compatible chat endpoint (LLM_BASE_URL). The wire model is always supplied explicitly."""
from functools import lru_cache
import json
import os
from pathlib import Path

PREFIX = 'gateway:'
BASE_URL = os.environ.get('LLM_BASE_URL', 'https://aihubmix.com/v1')
# Public price list of the default endpoint, used only for models missing from gateway_models.json.
CATALOG_URL = 'https://aihubmix.com/api/v1/models'


def wire_id(model):
    if not model.startswith(PREFIX):
        return None
    wire = model[len(PREFIX):]
    if not wire or wire != wire.strip():
        raise ValueError('Name the model as gateway:<model id>.')
    return wire


def extended_output(model):
    return False


def full_mapping_output_limit(model):
    return 4096


@lru_cache(maxsize=1)
def catalogue():
    path = Path(__file__).with_name('gateway_models.json')
    return json.loads(path.read_text(encoding='utf-8'))['models']


def request_options(wire):
    """Consistent non-thinking request parameters across all supported models."""
    slug = wire.lower().rsplit('/', 1)[-1]
    if slug in ('deepseek-v4.1-flash', 'deepseek-v4-flash', 'deepseek-v4-pro', 'glm-5.1', 'kimi-k2.6'):
        return {'thinking': {'type': 'disabled'}}
    if slug in ('qwen3.5-4b', 'qwen3.5-9b', 'qwen3.5-27b', 'qwen3.7-max', 'qwen3.8-flash'):
        return {'enable_thinking': False}
    if slug == 'glm-5.3-flash':
        return {'thinking': {'type': 'disabled'}, 'reasoning_effort': 'none'}
    if slug in ('gpt-5.4', 'gemini-3.1-flash-lite'):
        return {'reasoning_effort': 'none'}
    # Models whose API requires a minimum reasoning_effort of 'low' rather than 'none'.
    if slug in ('gemini-3.1-pro-preview', 'gpt-6.1-sol', 'muse-glimmer-30b'):
        return {'reasoning_effort': 'low'}
    return {}


def chat_body(wire, body):
    payload = {**body, 'model': wire, **request_options(wire)}
    slug = wire.lower().rsplit('/', 1)[-1]
    if slug == 'claude-sonnet-4-6':
        # Without a thinking option this model runs without thinking.
        for key in ('reasoning', 'reasoning_effort', 'thinking'):
            payload.pop(key, None)
        if 'temperature' in payload:
            payload.pop('top_p', None)
    elif slug.startswith(('gpt-5', 'gpt-6', 'o1', 'o3', 'o4')):
        payload['max_completion_tokens'] = payload.pop('max_tokens')
        payload.pop('temperature', None)
        payload.pop('top_p', None)
    elif slug.startswith('kimi-'):
        payload.pop('temperature', None)
        payload.pop('top_p', None)
    return payload


def reservation_prices(pricing):
    """Catalog USD per million tokens -> the agent's per-token reservation."""
    tiers = [pricing, *pricing.get('tiers', ())]
    prompt = max(max(t.get(k) or 0 for k in ('input', 'cache_read', 'cache_write')) for t in tiers)
    completion = max(t.get('output') or 0 for t in tiers)
    return prompt / 1e6, completion / 1e6


def response_cost(pricing, usage, cache_hit):
    """Prefer an explicit USD charge; otherwise return a labelled catalogue-rate estimate."""
    actual = usage.get('cost_usd')
    if type(actual) in (int, float) and actual >= 0:
        return actual, 'provider_usd'
    ins, outs = usage.get('prompt_tokens'), usage.get('completion_tokens')
    if type(ins) is not int or type(outs) is not int:
        return None, 'not_reported'
    rates = dict(pricing)
    tiers = sorted((t for t in pricing.get('tiers', ()) if t.get('tier', {}).get('type') == 'context'),
                   key=lambda t: t['tier']['size'])
    for tier in tiers:
        if ins > tier['tier']['size']:
            rates.update(tier)
    hit = min(ins, max(0, cache_hit))
    return ((ins - hit) * rates['input'] + hit * rates.get('cache_read', rates['input'])
            + outs * rates['output']) / 1e6, 'public_catalogue_estimate'
