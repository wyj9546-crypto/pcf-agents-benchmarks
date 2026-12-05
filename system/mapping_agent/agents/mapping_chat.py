"""Base mapping client for a router-style endpoint (kept as the parent class of DirectMappingLLM, which the system
uses); accounting belongs to v2 BudgetGate."""
from dataclasses import dataclass
import asyncio
import json
import math
import os

import httpx
from agents.mapping_sql_exact import set_sql_messages, sql_reply


def exception_details(exc):
    """Diagnostics only: retain channel errors without changing exception handling."""
    details = {'type': type(exc).__name__, 'message': str(exc)}
    response = getattr(exc, 'response', None)
    if response is not None:
        details['http_status'] = response.status_code
    if hasattr(exc, 'mapping_retries_used'):
        details['transport_retries_used'] = exc.mapping_retries_used
    return details


@dataclass(frozen=True)
class PriceQuote:
    input_per_token: float
    output_per_token: float
    per_request: float = 0.0

    def __post_init__(self):
        if any(isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in (
                self.input_per_token, self.output_per_token, self.per_request)):
            raise ValueError('Invalid model price')

    def reserve(self, input_cap, output_cap):
        return self.input_per_token * input_cap + self.output_per_token * output_cap + self.per_request


class ChatMappingLLM:
    is_mock = False
    provider = 'openrouter'
    base_url = 'https://openrouter.ai/api/v1'

    def __init__(self, model_id, *, approved=False, transport=None, provider_order=None,
                 allow_fallbacks=False, disable_reasoning=False, transport_retries=0, temperature=0,
                 provider_options=None, reasoning=None):
        if approved is not True:
            raise ValueError('Explicit paid-call approval required')
        if not isinstance(model_id, str) or '/' not in model_id or model_id.endswith(':online'):
            raise ValueError('Explicit database-only model ID required')
        self.model_id, self.approved = model_id, approved
        self._transport = transport  # httpx.MockTransport in zero-cost tests only.
        self.quote = None
        # Optional provider routing; defaults keep the strict original body.
        self.provider_order, self.allow_fallbacks = provider_order, allow_fallbacks
        self.disable_reasoning = disable_reasoning
        self.transport_retries = transport_retries
        self.temperature = temperature
        self.provider_options = provider_options
        self.reasoning = reasoning

    async def prepare(self):
        self._check_approval()
        if not os.environ.get('OPENROUTER_API_KEY'):
            raise ValueError('OPENROUTER_API_KEY is missing')
        # Public model catalog; never charge or send a question to obtain pricing.
        async with httpx.AsyncClient(transport=self._transport, timeout=30) as client:
            response = await client.get(self.base_url + '/models')
            response.raise_for_status()
            models = response.json()['data']
        model = next((m for m in models if m['id'] == self.model_id), None)
        if model is None:
            raise ValueError('Model ID unavailable in OpenRouter catalog')
        pricing = model['pricing']
        if self.provider_options is not None:
            # Providers can charge different token prices. Include the configured fallback
            # providers in accounting; this quote does not filter API routing by price.
            async with httpx.AsyncClient(transport=self._transport, timeout=30) as client:
                response = await client.get(self.base_url + '/models/' + self.model_id + '/endpoints')
                response.raise_for_status()
                endpoints = response.json()['data']['endpoints']
            only = self.provider_options.get('only', [])
            endpoints = [e for e in endpoints if not only or any(
                e.get('tag', '').split('/')[0] == name or e.get('provider_name', '').lower() == name.lower()
                for name in only)]
            rates = [pricing] + [e['pricing'] for e in endpoints]
            # Price tiers and optional cache prices are rates, not always-active extra fees.
            # This database-only client never enables OpenRouter's billed web-search plugin.
            rates += [tier for row in list(rates) for tier in row.get('overrides', [])]
            def highest(*keys):
                return max(float(row.get(key) or 0) for row in rates for key in keys)
            self.quote = PriceQuote(highest('prompt', 'input_cache_read', 'input_cache_write'),
                                    highest('completion'), highest('request'))
            return
        # Fail closed on unknown active fees, rather than silently under-reserve.
        supported = {'prompt', 'completion', 'request', 'input_cache_read', 'input_cache_write'}
        if any(float(v) != 0 for k, v in pricing.items() if k not in supported):
            raise ValueError('Unsupported non-token pricing; no paid call dispatched')
        prompt = max(float(pricing['prompt']), float(pricing.get('input_cache_read', 0)),
                     float(pricing.get('input_cache_write', 0)))
        self.quote = PriceQuote(prompt, float(pricing['completion']), float(pricing.get('request', 0)))

    def _check_approval(self):
        if self.approved is not True:
            raise ValueError('Explicit paid-call approval required')

    async def complete(self, *, role, system_prompt, payload, max_output_tokens):
        self._check_approval()
        if self.quote is None:
            raise ValueError('Pricing preflight required')
        key = os.environ.get('OPENROUTER_API_KEY')
        if not key:
            raise ValueError('OPENROUTER_API_KEY is missing')
        if role == 'external':
            raise ValueError('Live runtime is database-only')
        body = dict(model=self.model_id, stream=False, max_tokens=max_output_tokens,
                    messages=[{'role': 'system', 'content': system_prompt},
                              {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
                    response_format={'type': 'json_object'}, plugins=[],
                    provider={'allow_fallbacks': False, 'require_parameters': True,
                              'data_collection': 'deny',
                              'max_price': {'prompt': self.quote.input_per_token * 1e6,
                                            'completion': self.quote.output_per_token * 1e6,
                                            'request': self.quote.per_request}})
        sql_tools = role == 'sql_exact' and not (payload.get('format_repair') and 'response_schema' in payload)
        if sql_tools:
            set_sql_messages(body, system_prompt, payload)
        if self.provider_order:
            body['provider'].update(order=list(self.provider_order), allow_fallbacks=self.allow_fallbacks)
        if self.provider_options is not None:
            body['provider'] = dict(self.provider_options)
        if self.disable_reasoning:
            body['reasoning'] = {'enabled': False}
        if self.reasoning is not None:
            body['reasoning'] = dict(self.reasoning)
        # Sol's reasoning endpoints expose neither temperature nor top_p.
        if self.temperature is not None and self.model_id != 'openai/gpt-6.1-sol':
            body['temperature'] = self.temperature
            body['top_p'] = 1.0
        attempt = 0
        while True:
            try:
                async with httpx.AsyncClient(transport=self._transport, timeout=120) as client:
                    response = await client.post(self.base_url + '/chat/completions', json=body,
                                                 headers={'Authorization': 'Bearer ' + key})
                    response.raise_for_status()
                    raw = response.json()
                break
            except (httpx.TransportError, httpx.HTTPStatusError, ValueError) as exc:
                # Optional resend for dropped connections / 429 / 5xx only; 0 keeps one attempt.
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                if attempt >= self.transport_retries or (status is not None and status not in {408, 429, 500, 502, 503, 504}):
                    exc.mapping_retries_used = attempt
                    raise
                attempt += 1
                await asyncio.sleep(5 * attempt)
        usage = raw.get('usage') or {}
        # Parse content after extracting usage; invalid JSON is still a billed response.
        choice = (raw.get('choices') or [{}])[0]
        content = choice.get('message', {}).get('content')
        visible_chars = len(content) if isinstance(content, str) else 0
        parse_error = None
        try:
            content = sql_reply(choice.get('message')) if sql_tools else json.loads(content)
        except (TypeError, ValueError) as exc:
            parse_error = str(exc)
            content = None
        return {'content': content,
                **({'raw_content': choice.get('message', {}).get('content')}
                   if parse_error and payload.get('phase') in ('proxy_select', 'local_repair') else {}),
                'usage': {'input_tokens': usage.get('prompt_tokens'),
                          'output_tokens': usage.get('completion_tokens'),
                          'cost_usd': usage.get('cost')},
                'provider_details': {'generation_id': raw.get('id'), 'model': raw.get('model'),
                                     'provider': raw.get('provider'),
                                     'finish_reason': choice.get('finish_reason'),
                                     'native_finish_reason': choice.get('native_finish_reason'),
                                     'requested_max_output_tokens': max_output_tokens,
                                     'requested_sampling': {k: body[k] for k in ('temperature', 'top_p') if k in body},
                                     'visible_content_chars': visible_chars,
                                     'json_parse_error': parse_error,
                                     'transport_retries_used': attempt,
                                     'prompt_tokens_details': usage.get('prompt_tokens_details'),
                                     'completion_tokens_details': usage.get('completion_tokens_details')}}
