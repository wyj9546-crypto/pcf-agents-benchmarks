"""Observations only: no request, answer, budget or stopping-policy changes."""
import json
from pathlib import Path
from agents.mapping_proxy_agent import estimated_input_tokens


class ObservedLLM:
    def __init__(self, native, directory, original_prompt):
        self.native = native
        self._native_complete = native.complete
        self.directory = directory
        self.original_prompt = original_prompt
        self.calls = []

    def attach(self):
        # Keep the actual approved client (and its concrete type) visible to
        # the native Agent. Only observe complete; approval/prepare stay native.
        self.native.complete = self.complete
        return self.native

    def __getattr__(self, name):
        return getattr(self.native, name)

    async def complete(self, **kwargs):
        # Same arithmetic as the current BudgetGate.reserve. This is recorded,
        # never substituted for the native gate or used to admit/reject a call.
        payload = json.dumps(kwargs['payload'], ensure_ascii=False)
        input_cap = estimated_input_tokens(kwargs['system_prompt'], kwargs['payload'])
        quote = None if getattr(self.native, 'is_mock', False) else getattr(self.native, 'quote', None)
        output_cap = kwargs['max_output_tokens']
        reserved_usd = quote.reserve(input_cap, output_cap) if quote else 0.0
        row = {'sequence': len(self.calls) + 1, 'role': kwargs['role'],
               'input_reservation_tokens': input_cap, 'output_reservation_tokens': output_cap,
               'reserved_usd': reserved_usd,
               'full_original_prompt_in_payload': json.dumps(self.original_prompt, ensure_ascii=False)[1:-1] in payload,
               'usage': None, 'overrun_dimensions': []}
        self.calls.append(row)
        write_json(self.directory / 'call_observations.json', self.calls)
        try:
            response = await self._native_complete(**kwargs)
            row['usage'] = response.get('usage')
            row['provider_details'] = response.get('provider_details')
            for field, cap in [('input_tokens', input_cap), ('output_tokens', output_cap), ('cost_usd', reserved_usd)]:
                value = (row['usage'] or {}).get(field)
                if isinstance(value, (int, float)) and not isinstance(value, bool) and value > cap + (1e-12 if field == 'cost_usd' else 0):
                    row['overrun_dimensions'].append(field)
            return response  # Same object, including native errors/None content.
        except BaseException as exc:
            row['exception'] = {'type': type(exc).__name__, 'message': str(exc)}
            raise
        finally:
            write_json(self.directory / 'call_observations.json', self.calls)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
