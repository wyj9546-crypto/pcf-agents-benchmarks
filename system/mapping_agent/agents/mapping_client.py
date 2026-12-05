"""Mapping model calls through the same endpoint table as the LCI agent (agents/llm_endpoints.py).

Every model goes to the OpenAI-compatible endpoint configured there. Accounting stays with BudgetGate.
"""
import asyncio
import json
import os

import httpx
from agents.mapping_sql_exact import set_sql_messages, sql_reply

from agents import gateway
from agents.llm_endpoints import CNY_PER_USD, cached_tokens, cost, endpoint_for, loads_reply, request_body, mapping_request_options
from agents.mapping_chat import ChatMappingLLM, PriceQuote


class DirectMappingLLM(ChatMappingLLM):
    """A Chat Completions provider with a direct endpoint and USD cost accounting."""

    def __init__(self, model_id, *, approved=False, transport=None, transport_retries=0, temperature=0):
        if approved is not True:
            raise ValueError('Explicit paid-call approval required')
        self.endpoint = endpoint_for(model_id)
        if self.endpoint.openrouter:
            raise ValueError('Not a direct-endpoint model')
        self.model_id, self.approved = model_id, approved
        self.provider, self.base_url = self.endpoint.name, self.endpoint.base_url
        self._transport = transport
        self.transport_retries, self.temperature = transport_retries, temperature
        self.quote = None

    async def prepare(self):
        self._check_approval()
        if not os.environ.get(self.endpoint.key_env):
            raise ValueError(self.endpoint.key_env + ' is missing')
        e = self.endpoint
        if e.name == 'gateway':
            entry = gateway.catalogue().get(e.wire_model, {})
            if not entry:
                # A new model can be used before the next release of the local price catalogue.
                async with httpx.AsyncClient(transport=self._transport, timeout=30) as client:
                    response = await client.get(gateway.CATALOG_URL)
                    response.raise_for_status()
                    entry = next((row for row in response.json()['data'] if row.get('model_id') == e.wire_model), {})
            rates = entry.get('pricing') or {}
            if any(not isinstance(rates.get(k), (int, float)) for k in ('input', 'output')):
                raise ValueError('The price list has no text-token prices for ' + e.wire_model)
            self.gateway_pricing = rates
            self.quote = PriceQuote(*gateway.reservation_prices(rates))
            return
        if e.input_per_million is None or e.output_per_million is None:
            raise ValueError('No list price for this endpoint')
        # Reserve at the dearest tier, so a long prompt or peak hours cannot exceed the reservation.
        rate = (1 / CNY_PER_USD if e.currency == 'CNY' else 1.0) / 1e6
        long_in, long_out = (e.long_tier[1], e.long_tier[2]) if e.long_tier else (0, 0)
        self.quote = PriceQuote(max(e.input_per_million, long_in) * rate, max(e.output_per_million, long_out) * rate)

    async def complete(self, *, role, system_prompt, payload, max_output_tokens):
        self._check_approval()
        if self.quote is None:
            raise ValueError('Pricing preflight required')
        key = os.environ.get(self.endpoint.key_env)
        if not key:
            raise ValueError(self.endpoint.key_env + ' is missing')
        if role == 'external':
            raise ValueError('Live runtime is database-only')
        body = dict(model=self.model_id, stream=False, max_tokens=max_output_tokens,
                    messages=[{'role': 'system', 'content': system_prompt},
                              {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
                    response_format={'type': 'json_object'})
        if self.temperature is not None:
            body['temperature'] = self.temperature
            body['top_p'] = 0.95 if self.endpoint.drop_temperature else 1.0
        sql_tools = role == 'sql_exact' and not (payload.get('format_repair') and 'response_schema' in payload)
        if sql_tools:
            set_sql_messages(body, system_prompt, payload)
        body = request_body(self.endpoint, body)
        attempt = 0
        while True:
            try:
                async with httpx.AsyncClient(transport=self._transport, timeout=120) as client:
                    response = await client.post(self.base_url + '/chat/completions', json=body,
                                                 headers={'Authorization': 'Bearer ' + key})
                    response.raise_for_status()
                    raw = response.json()
                    if self.provider == 'gateway' and raw.get('error'):
                        raise RuntimeError('Model endpoint: ' + str(raw['error']))
                break
            except (httpx.TransportError, httpx.HTTPStatusError, ValueError) as exc:
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                if attempt >= self.transport_retries or (status is not None and status not in {408, 429, 500, 502, 503, 504}):
                    exc.mapping_retries_used = attempt
                    raise
                attempt += 1
                await asyncio.sleep(5 * attempt)
        usage = raw.get('usage') or {}
        choice = (raw.get('choices') or [{}])[0]
        content = choice.get('message', {}).get('content')
        visible_chars = len(content) if isinstance(content, str) else 0
        parse_error = None
        try:
            content = sql_reply(choice.get('message')) if sql_tools else loads_reply(self.endpoint, content)
        except (TypeError, ValueError) as exc:
            parse_error = str(exc)
            content = None  # still a billed response
        billing = {}
        if self.provider == 'gateway':
            usd, source = gateway.response_cost(self.gateway_pricing, usage, cached_tokens(usage))
            native, currency = usd, 'USD'
            billing = {'cost_source': source}
        else:
            native, currency, usd = cost(self.endpoint, usage)
        return {'content': content,
                **({'raw_content': choice.get('message', {}).get('content')}
                   if parse_error and payload.get('phase') in ('proxy_select', 'local_repair') else {}),
                'usage': {'input_tokens': usage.get('prompt_tokens'), 'output_tokens': usage.get('completion_tokens'),
                          'cost_usd': usd},
                'provider_details': {'generation_id': raw.get('id'), 'model': raw.get('model'), 'provider': self.provider,
                                     'native_cost': native, 'currency': currency, **billing,
                                     'finish_reason': choice.get('finish_reason'),
                                     'native_finish_reason': choice.get('native_finish_reason'),
                                     'requested_max_output_tokens': max_output_tokens,
                                     'requested_sampling': {k: body[k] for k in ('temperature', 'top_p') if k in body},
                                     'requested_thinking': {k: body[k] for k in
                                                            ('thinking', 'enable_thinking', 'reasoning_effort') if k in body},
                                     'visible_content_chars': visible_chars,
                                     'json_parse_error': parse_error,
                                     'transport_retries_used': attempt,
                                     'prompt_tokens_details': usage.get('prompt_tokens_details'),
                                     'completion_tokens_details': usage.get('completion_tokens_details')}}


def mapping_llm(model_id, *, approved=False, **kw):
    """Create the client selected by the model route."""
    if endpoint_for(model_id).openrouter:
        return ChatMappingLLM(model_id, approved=approved, **(mapping_request_options(model_id) | kw))
    return DirectMappingLLM(model_id, approved=approved, **{k: v for k, v in kw.items()
                                                           if k in {'transport', 'transport_retries', 'temperature'}})
