"""Mapping agent v2: maps a fixed LCI to database records, with task memory and approved paid model calls.

The coordinator owns dispatch, tools, budgets, arithmetic and local repair.
Workers return JSON requests, never executable callbacks. This is a capability
boundary, not an OS sandbox for arbitrary Python supplied by the host.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from pathlib import Path
import time
import uuid

from agents.prompts_mapping import (KEY_REPAIR_PROMPT, LOCAL_REPAIR_PROMPT, selection_schema, PROMPTS, PROMPTS_V21, PROMPTS_V22, PROMPTS_V23,
                                      PROMPTS_V23_FUNCTION, PROMPTS_V23_ROUGH, ROUGH_MATERIAL_POLICY, ROUGH_FUNCTION_POLICY)
from agents.gateway import full_mapping_output_limit
from agents.mapping_memory import MappingMemory
from agents.mapping_chat import ChatMappingLLM, exception_details
from scripts.ecoinvent_features import normalise
from tools import proxy_estimator
from tools.mapping_sql_catalogue import without_values
from agents.mapping_sql_exact import SQL_EXACT_PROMPT, SQL_QUERY_LIMIT, find_exact
from tools.external_factor_card import ExternalFactorCard
from tools.local_web_search import LocalWebSearch
from tools.mapping_tools import MappingTrialTools, safe_path
from tools.requirement_card import RequirementCard, unit_info


def prompts_for(cfg, cards=(), payload=None):
    prompts = _role_prompts(cfg, cards, payload)
    if cfg.system_notice:
        return {role: prompt + '\n\n' + cfg.system_notice for role, prompt in prompts.items()}
    return prompts


def _role_prompts(cfg, cards, payload):
    local_repair = payload and payload.get('phase') == 'local_repair'
    if payload and payload.get('format_repair') and 'response_schema' in payload:
        return dict.fromkeys((*PROMPTS, 'sql_exact'), KEY_REPAIR_PROMPT)
    if payload and payload.get('phase') == 'sql_exact':
        return {'sql_exact': SQL_EXACT_PROMPT}
    if not cfg.read_question:
        if local_repair:
            return {'retrieval': LOCAL_REPAIR_PROMPT}
        if cfg.proxy_fallback:
            return PROMPTS_V22
        return PROMPTS_V21 if cfg.extract_constraints or cfg.lenient_contracts else PROMPTS
    scopes = set()
    for card in cards:
        if card.get('task_mode') != 'rough':
            continue
        scopes.add(proxy_estimator.material_prompt_scope(
            [card.get('name_en'), *(card.get('core_entity_terms') or ()), *(card.get('identity_terms') or ())]))
    if scopes:
        data = payload or {}
        offered = (r for rows in data.get('topk', {}).values() for r in rows)
        chosen = (r.get('selected_record', {}) for r in data.get('records', []))
        if ('shape' in scopes or any(r.get('processing_service_only') for r in offered)
                or any(r.get('processing_service_only') for r in chosen)):
            return {'retrieval': LOCAL_REPAIR_PROMPT + ROUGH_MATERIAL_POLICY} if local_repair else PROMPTS_V23_ROUGH
        if 'function' in scopes:
            return {'retrieval': LOCAL_REPAIR_PROMPT + ROUGH_FUNCTION_POLICY} if local_repair else PROMPTS_V23_FUNCTION
    return {'retrieval': LOCAL_REPAIR_PROMPT} if local_repair else PROMPTS_V23


VERSION = 'mapping-v2-proxy/memory'
EXCLUSIONS = frozenset({'different_route', 'wrong_basis', 'boundary_mismatch',
                        'wrong_role', 'wrong_geography_scope'})
EXCLUSIONS_V22 = EXCLUSIONS | {'different_material'}
STAND_IN_FLAGS = ('proxy_terms_used', 'similar_material_used')
REASONS = EXCLUSIONS | {'identity_match', 'acceptable_variant', 'no_suitable_record',
                       'insufficient_evidence'}
GATES = {'search_per_item': 6, 'read_per_item': 10, 'batch_size': 5,
         'parallel_workers': 4, 'rounds': 2, 'defer_only': 'requirement_ambiguous',
         'external_condition': 'W', 'exclusion_reasons': sorted(EXCLUSIONS),
         'numeric_authority': 'code_only', 'subagent_dispatch': False}
CARD_FIELDS = set(RequirementCard.__dataclass_fields__)
PUBLIC_EXTRA = {'generic_name_en', 'generic_name_zh', 'boundary', 'gwp_method', 'protocol_constraints',
                'functional_unit', 'geography_parents', 'inventory_unit', 'row_constraints'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode('utf8')).hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class Handback(RuntimeError):
    pass


class StructuredOutputError(RuntimeError):
    """A failed one-step format recovery, reported instead of an empty decision."""
    pass


class ContractError(ValueError):
    pass


def compact_repair_payload(payload, ids):
    """Keep evidence, remove previous answer contracts, and send just the two-key schema."""
    def strip_fields(value):
        if isinstance(value, list):
            return [strip_fields(x) for x in value]
        if isinstance(value, dict):
            return {k: strip_fields(v) for k, v in value.items()
                    if k not in {'agent_exclusions', 'selection_reason'}}
        return value

    context = {k: strip_fields(payload[k]) for k in (
        'phase', 'cards', 'card', 'original_question', 'topk', 'read_evidence', 'evidence',
        'records', 'best_so_far', 'repair_violations', 'initial_choice') if k in payload}
    if 'messages' in payload:
        context['observations'] = [m['content'] for m in payload['messages']
                                   if m.get('role') in {'user', 'tool'}]
    return dict(context, item_ids=list(ids), format_repair=True, response_schema=selection_schema(compact=True))


def prefix_selection_keys(text, item_id):
    """Read complete JSON string members even when the enclosing document is unfinished."""
    if not isinstance(text, str):
        return
    decoder = json.JSONDecoder()
    item = None
    for token in re.finditer(r'"(?:\\.|[^"\\])*"', text):
        if token[0] not in ('"item_id"', '"selected_key"'):
            continue
        colon = re.match(r'\s*:\s*', text[token.end():])
        if colon is None:
            continue
        try:
            value, _ = decoder.raw_decode(text, token.end() + colon.end())
        except ValueError:
            continue
        if token[0] == '"item_id"':
            item = value
        elif item in (None, item_id) and isinstance(value, str) and value:
            yield value


def estimated_input_tokens(system_prompt, payload):
    """User-authorized accounting estimate; not an exact model tokenizer."""
    return len((system_prompt + json.dumps(payload, ensure_ascii=False)).encode('utf8')) // 3 + 256


@dataclass(frozen=True)
class MappingV2Config:
    condition: str = 'F'
    max_parallel_workers: int = 4
    batch_size: int = 5
    rounds: int = 2
    max_model_calls: int = 64
    max_total_tokens: int = 1000000
    max_output_tokens: int | None = None
    max_cost_usd: float = 0.0
    paid_approved: bool = False
    model_id: str = ''
    memory_public: bool = False
    memory_related: bool = False
    # v2.1 fixes (opt-in): main extracts identity/route/role constraints from the public card text;
    # sub-agent enum slips are normalized, exclusions auto-read, and one contract error is fed back.
    extract_constraints: bool = False
    lenient_contracts: bool = False
    # v2.2 fixes (opt-in, needs the two above): a substance with no record is estimated from named
    # substitutes; the search limit no longer skips proxy review; the checker's identity flag stays.
    proxy_fallback: bool = False
    # Opt-in: the no-model fast match also checks the card's market/production role and
    # required route, and steps aside when several records share the product name and geography.
    strict_fast_path: bool = False
    # Opt-in: carbon values stay in code; no model call sees a factor, estimate or interval.
    hide_values: bool = False
    # Opt-in, needs proxy_fallback: the agent takes a whole question as free text and reads
    # unit, geography and the item description from it itself (answer_question); no caller-built card.
    read_question: bool = False
    system_notice: str = ''

    def __post_init__(self):
        if self.max_output_tokens is None:
            object.__setattr__(self, 'max_output_tokens', full_mapping_output_limit(self.model_id))
        if self.read_question and not self.proxy_fallback:
            raise ValueError('read_question builds on proxy_fallback')
        if self.proxy_fallback and not (self.extract_constraints and self.lenient_contracts):
            raise ValueError('proxy_fallback builds on extract_constraints and lenient_contracts')
        if self.condition not in {'F', 'W'}:
            raise ValueError('M5 supports F and W over the F database scope')
        if not 1 <= self.max_parallel_workers <= 4 or not 1 <= self.batch_size <= 5:
            raise ValueError('At most four workers, five same-category items each')
        if self.rounds != 2:
            raise ValueError('rounds=2 means initial check plus one local repair/check')
        if any(type(x) is not int or x < 0 for x in (self.max_model_calls, self.max_total_tokens, self.max_output_tokens)):
            raise ValueError('Negative budget')
        if not finite(self.max_cost_usd) or self.max_cost_usd < 0:
            raise ValueError('Invalid dollar budget')
        if self.max_cost_usd != 0 and self.paid_approved is not True:
            raise ValueError('Unapproved runtime requires a zero paid-call budget')
        if self.paid_approved and (self.condition != 'F' or not self.model_id or self.max_cost_usd <= 0):
            raise ValueError('Paid runtime requires F, model_id and a positive budget')


class BudgetGate:
    """Account known usage and label estimates; per-call discrepancies only warn."""

    def __init__(self, cfg, ceiling, item_ids):
        self.cfg, self.ceiling = cfg, dict(ceiling)
        for key in ('search_calls', 'read_calls', 'search_page_limit', 'ranked_keys', 'wall_clock_seconds'):
            value = self.ceiling.get(key)
            if not finite(value) or value < 0:
                raise ValueError('resource_ceiling requires nonnegative ' + key)
            if key != 'wall_clock_seconds' and type(value) is not int:
                raise ValueError('resource_ceiling integer required: ' + key)
        if self.ceiling['ranked_keys'] < 1:
            raise ValueError('ranked_keys must allow at least one selected key')
        self.start = time.monotonic()
        self.items = {i: dict(sql_query_calls=0, search_calls=0, read_calls=0, input_tokens=0, output_tokens=0) for i in item_ids}
        self.proxy_handoffs = set()
        self.search_calls = self.read_calls = self.model_calls = 0
        self.input_tokens = self.output_tokens = 0
        self.reservations = {}
        self.cost_reservations = {}
        self.reservation_details = {}
        self.settled_usd = 0.0
        self.estimated_input_tokens = self.estimated_output_tokens = 0
        self.estimated_usd = 0.0
        self.unresolved_calls = []
        self.quote = None
        self.stop_reason = None
        self.calls, self.warnings = [], []
        self.proxy_estimator_calls = 0
        self.repair_allowances = {}

    def sql_probe(self, item_id):
        self.check_time()
        if self.items[item_id]['sql_query_calls'] >= SQL_QUERY_LIMIT:
            raise Handback('sql_query_limit')
        self.items[item_id]['sql_query_calls'] += 1

    def begin_proxy(self, item_id):
        self.proxy_handoffs.add(item_id)

    def begin_repair(self, item_id):
        """One user-authorized emergency pool; original counters are never reset."""
        if item_id not in self.repair_allowances and not all(
                self._base_available(item_id, kind) for kind in ('search', 'read')):
            self.repair_allowances[item_id] = dict(search_calls=0, read_calls=0,
                                                  search_limit=2, read_limit=4)

    def _base_available(self, item_id, kind):
        field = kind + '_calls'
        spent = sum(r[field] for r in self.repair_allowances.values())
        own = self.repair_allowances.get(item_id, {}).get(field, 0)
        used = self.items[item_id][field] - own
        guaranteed = item_id in self.proxy_handoffs and used < (3 if kind == 'search' else 4)
        return used < (6 if kind == 'search' else 10) and (guaranteed or getattr(self, field) - spent < self.ceiling[field])

    def _repair_available(self, item_id, kind):
        allowance = self.repair_allowances.get(item_id)
        return bool(allowance and allowance[kind + '_calls'] < allowance[kind + '_limit'])

    def time_left(self):
        return self.ceiling['wall_clock_seconds'] - (time.monotonic() - self.start)

    def check_time(self):
        if self.time_left() <= 0:
            raise Handback('wall_clock_seconds')

    def exhausted(self, item_id, reads_only=False):
        if item_id in self.repair_allowances or item_id in self.proxy_handoffs:
            kinds = ('read',) if reads_only else ('search', 'read')
            return self.time_left() <= 0 or not any(
                self._base_available(item_id, k) or self._repair_available(item_id, k) for k in kinds)
        u = self.items[item_id]
        if reads_only:
            return u['read_calls'] >= 10 or self.read_calls >= self.ceiling['read_calls'] or self.time_left() <= 0
        return (u['search_calls'] >= 6 or u['read_calls'] >= 10 or
                self.search_calls >= self.ceiling['search_calls'] or
                self.read_calls >= self.ceiling['read_calls'] or self.time_left() <= 0)

    def tool(self, item_id, kind):
        self.check_time()
        if item_id in self.repair_allowances or item_id in self.proxy_handoffs:
            if not self._base_available(item_id, kind):
                if not self._repair_available(item_id, kind):
                    raise Handback('resource_ceiling')
                self.repair_allowances[item_id][kind + '_calls'] += 1
            self.items[item_id][kind + '_calls'] += 1
            setattr(self, kind + '_calls', getattr(self, kind + '_calls') + 1)
            return
        if self.exhausted(item_id, reads_only=self.cfg.proxy_fallback and kind == 'read'):
            raise Handback('resource_ceiling')
        field = kind + '_calls'
        self.items[item_id][field] += 1
        setattr(self, field, getattr(self, field) + 1)

    def reserve(self, role, payload):
        self.check_time()
        if self.stop_reason:
            raise Handback(self.stop_reason)
        tokens = estimated_input_tokens(prompts_for(self.cfg, payload.get('cards', ()), payload)[role], payload)
        amount = tokens + self.cfg.max_output_tokens
        committed = (self.input_tokens + self.output_tokens + self.estimated_input_tokens +
                     self.estimated_output_tokens + sum(self.reservations.values()))
        if self.model_calls >= self.cfg.max_model_calls or committed + amount > self.cfg.max_total_tokens:
            raise Handback('model_budget')
        cost = self.quote.reserve(tokens, self.cfg.max_output_tokens) if self.quote else 0.0
        committed_usd = self.settled_usd + self.estimated_usd + sum(self.cost_reservations.values())
        if committed_usd + cost > self.cfg.max_cost_usd:
            raise Handback('cost_budget')
        call_id = str(uuid.uuid4())
        self.reservations[call_id] = amount
        self.cost_reservations[call_id] = cost
        self.model_calls += 1
        if committed + amount >= self.cfg.max_total_tokens * .85:
            self.warnings.append('token_budget_85_percent')
        if self.cfg.max_cost_usd and committed_usd + cost >= self.cfg.max_cost_usd * .85:
            self.warnings.append('cost_budget_85_percent')
        return call_id, tokens

    def settle(self, call_id, role, ids, response, input_cap, payload):
        usage = response.get('usage') or {}
        usage = usage if isinstance(usage, dict) else {}
        valid_count = lambda v: type(v) is int and v >= 0
        ins = usage.get('input_tokens') if valid_count(usage.get('input_tokens')) else None
        outs = usage.get('output_tokens') if valid_count(usage.get('output_tokens')) else None
        cost = usage.get('cost_usd', 0) if not self.cfg.paid_approved else usage.get('cost_usd')
        cost = cost if not isinstance(cost, bool) and finite(cost) and cost >= 0 else None
        if not self.cfg.paid_approved and cost not in (None, 0):
            raise ContractError('usage_exceeds_reservation_or_paid_call')
        response_hash = digest(response)
        reserved_usd = self.cost_reservations.pop(call_id)
        self.reservations.pop(call_id)
        self.input_tokens += ins or 0
        self.output_tokens += outs or 0
        self.settled_usd += cost or 0
        estimates = {'input_tokens': input_cap if ins is None else 0,
                     'output_tokens': self.cfg.max_output_tokens if outs is None else 0,
                     'cost_usd': reserved_usd if cost is None else 0.0}
        self.estimated_input_tokens += estimates['input_tokens']
        self.estimated_output_tokens += estimates['output_tokens']
        self.estimated_usd += estimates['cost_usd']
        warnings = []
        if ins is None or outs is None or cost is None:
            warnings.append('unresolved_paid_call')
            self.unresolved_calls.append({'call_id': call_id, 'reason': 'missing_or_invalid_usage_or_cost',
                                          'reported_usage': {'input_tokens': ins, 'output_tokens': outs, 'cost_usd': cost},
                                          'accounting_estimates': estimates})
        overrun = [k for k, value, cap in [('input_tokens', ins, input_cap),
                                          ('output_tokens', outs, self.cfg.max_output_tokens),
                                          ('cost_usd', cost, reserved_usd)]
                   if value is not None and value > cap + (1e-12 if k == 'cost_usd' else 0)]
        if overrun:
            warnings.append('provider_usage_exceeds_reservation')
        self.warnings.extend(warnings)
        # Shared main/checker/batch tokens are split deterministically, without loss.
        for field, count in [('input_tokens', ins or 0), ('output_tokens', outs or 0)]:
            for n, item_id in enumerate(ids):
                self.items[item_id][field] += count // len(ids) + (n < count % len(ids))
        self.calls.append(dict(call_id=call_id, role=role, item_ids=ids, status='succeeded',
                               input_tokens=ins, output_tokens=outs, cost_usd=cost,
                               accounting_estimates=estimates, accounting_warnings=warnings,
                               overrun_dimensions=overrun,
                               reservation={'input_tokens': input_cap, 'output_tokens': self.cfg.max_output_tokens, 'cost_usd': reserved_usd},
                               provider_details=deepcopy(response.get('provider_details', {})),
                               cache_status='not_used', system_prompt_hash=digest(prompts_for(self.cfg, payload.get('cards', ()), payload)[role]),
                               user_prompt_hash=digest(payload), raw_response_hash=response_hash))

    def record_failure(self, call_id, role, ids, input_cap, exc):
        """A completed failed call is no longer in flight; retain unknown spend separately."""
        reserved_usd = self.cost_reservations.pop(call_id, 0.0)
        self.reservations.pop(call_id, None)
        estimates = {'input_tokens': input_cap, 'output_tokens': self.cfg.max_output_tokens, 'cost_usd': reserved_usd}
        self.estimated_input_tokens += input_cap
        self.estimated_output_tokens += self.cfg.max_output_tokens
        self.estimated_usd += reserved_usd
        self.warnings.append('unresolved_paid_call')
        self.unresolved_calls.append({'call_id': call_id, 'reason': type(exc).__name__, 'accounting_estimates': estimates})
        self.calls.append(dict(call_id=call_id, role=role, item_ids=ids,
                               status='unknown_or_invalid', error=type(exc).__name__, error_details=exception_details(exc),
                               input_tokens=None, output_tokens=None, cost_usd=None,
                               accounting_estimates=estimates, accounting_warnings=['unresolved_paid_call']))


def normalize_card(raw):
    card = {k: deepcopy(v) for k, v in raw.items() if k in CARD_FIELDS | PUBLIC_EXTRA}
    for field in ('name_en', 'name_raw', 'original_question', 'category', 'unit', 'unit_dim', 'geography', 'tech_hint', 'isic4'):
        if card.get(field) is not None and not isinstance(card[field], str):
            raise ContractError('invalid_card_field:' + field)
    parents = card.get('geography_parents', [])
    if not isinstance(parents, list) or any(not isinstance(x, str) for x in parents):
        raise ContractError('invalid_geography_parents')
    card.setdefault('name_en', '')
    card.setdefault('original_question', card.get('name_raw', ''))
    card.setdefault('basis', {'type': None, 'concentration': None, 'known': False})
    card.setdefault('role_hint', 'unknown')
    info = unit_info(card.get('unit'))
    card.setdefault('unit_dim', info[1] if info else None)
    supplied_unknown = card.get('unknown_fields') or []
    if not isinstance(supplied_unknown, list) or any(not isinstance(x, str) for x in supplied_unknown):
        raise ContractError('invalid_unknown_fields')
    unknown = set(supplied_unknown)
    for name in ('name_en', 'category', 'unit', 'geography', 'year', 'tech_hint', 'isic4'):
        if card.get(name) in (None, ''):
            unknown.add(name)
    if not isinstance(card['basis'], dict):
        raise ContractError('invalid_basis')
    if not card['basis'].get('known'):
        unknown.add('basis')
    if card['role_hint'] == 'unknown':
        unknown.add('role_hint')
    card['unknown_fields'] = sorted(unknown)
    return card


def compatible_geo(card, row):
    target = str(card.get('geography') or '').upper()
    candidate = str(row.get('geography') or '').upper()
    # No inference from M1's heuristic continent table. Only explicit parents.
    parents = {str(p).upper() for p in card.get('geography_parents', [])}
    return bool(target and candidate and (target == candidate or candidate in parents))


def direct_value(card, row):
    wanted, observed = unit_info(card.get('unit')), unit_info(row.get('unit'))
    raw = row.get('gwp', row.get('raw_impact_value'))
    amount = row.get('reference_amount')
    if not wanted or not observed or wanted[1] != observed[1]:
        return None
    if not finite(raw) or not finite(amount) or amount == 0:
        return None
    factor = proxy_estimator._basis_factor(RequirementCard.from_mapping(card), row)
    if factor is None:
        return None
    scale = wanted[2] / observed[2] / abs(amount) * factor
    return raw * scale, {'source_unit': row['unit'], 'demand_unit': card['unit'],
                         'reference_amount': amount, 'basis_factor': factor, 'factor': scale}


def is_t0(card, row):
    amount = row.get('reference_amount')
    return (normalise(card['name_en']) == normalise(row.get('reference_product')) and
            bool(normalise(card['name_en'])) and compatible_geo(card, row) and
            row.get('is_waste_treatment') is not True and row.get('is_waste_treatment') != 1 and
            finite(amount) and amount > 0 and direct_value(card, row) is not None)


def fits_role_and_route(card, row):
    """The card's explicit market/production role and required route words, when it has them."""
    role = card.get('supply_role')
    is_market = str(row.get('activity_type') or '').casefold().startswith('market')
    if role in ('market', 'production') and (role == 'market') != is_market:
        return False
    words = set(normalise(row.get('name')).split())
    excluded = [set(normalise(t).split()) for t in card.get('excluded_route_terms') or []]
    required = [set(normalise(t).split()) for t in card.get('required_route_terms') or []]
    if any(t and t <= words for t in excluded):
        return False
    return not required or any(t and t <= words for t in required)


def read_fields(card, row):
    """Fill a free-text card with what the main model read from the question text."""
    card.setdefault('original_question', card.get('name_raw', ''))
    info = unit_info(row.get('unit') if isinstance(row.get('unit'), str) else None)
    inventory = unit_info(card.get('inventory_unit')) or unit_info(row.get('inventory_unit')) or info
    guessed = info is None and inventory is None
    info = info or inventory or unit_info('kg')
    card['catalogue_mapping'] = True
    card['inventory_unit'] = inventory[0] if inventory else None
    card['inventory_dimension'] = inventory[1] if inventory else None
    card['unit'], card['unit_dim'] = info[0], info[1]
    card['category'] = ('transport' if info[1] == 'mass_distance' else 'electricity' if info[0] in {'kWh', 'MWh', 'Wh'}
                        else 'fuels_heat' if info[1] == 'energy' else 'materials')
    geography = row.get('geography')
    if isinstance(geography, str) and 0 < len(geography.strip()) <= 20:
        card['geography'] = geography.strip()
    text = row.get('requirement_text')
    if isinstance(text, str) and text.strip() and text.strip() in card['name_raw']:
        card['name_raw'] = text.strip()  # only a verbatim part of the question, never a rewrite
    unknown = set(card.get('unknown_fields', [])) - {'unit', 'category', 'geography'}
    unknown |= ({'unit'} if guessed else set()) | (set() if card.get('geography') else {'geography'})
    card['unknown_fields'] = sorted(unknown)


def empty_record(item_id):
    return dict(item_id=item_id, route='B3-trim', decision='proxy', selected_key=None,
                ef_point=None, ef_interval=None, high_uncertainty=True, confidence='low',
                reason=None, reason_codes=[], topk=[], conversion=None, assumptions=[],
                agent_exclusions=[], checker={'rounds': 0, 'violations': []},
                usage={}, estimate_status='pending', handback_reason=None)


def validate_record(r):
    required = set(empty_record('x'))
    if not required <= r.keys():
        raise ContractError('missing_record_fields')
    if r['route'] not in {'T0', 'T1', 'W', 'B3-trim', 'validation'}:
        raise ContractError('invalid_route')
    if r['decision'] not in {'exact', 'acceptable_variant', 'external', 'proxy', 'defer'}:
        raise ContractError('invalid_decision')
    if r['decision'] == 'defer' and (r['reason'] != 'requirement_ambiguous' or r['selected_key'] is not None):
        raise ContractError('invalid_defer')
    if not isinstance(r['high_uncertainty'], bool) or r['confidence'] not in {'low', 'medium', 'high'}:
        raise ContractError('invalid_confidence')
    if r['ef_point'] is not None:
        interval = r['ef_interval']
        if not finite(r['ef_point']) or not isinstance(interval, list) or len(interval) != 2 or not all(map(finite, interval)) or interval[0] > interval[1]:
            raise ContractError('invalid_numeric_estimate')
    elif r['ef_interval'] is not None:
        raise ContractError('interval_without_point')
    if r['decision'] in {'exact', 'acceptable_variant'} and (not r['selected_key'] or (r['ef_point'] is None and r.get('estimate_status') != 'catalogue_mapping')):
        raise ContractError('direct_without_factor')
    if not isinstance(r['topk'], list) or not isinstance(r['agent_exclusions'], list):
        raise ContractError('invalid_candidate_lists')
    for x in r['agent_exclusions']:
        if set(x) != {'key', 'reason'} or x['reason'] not in EXCLUSIONS_V22:
            raise ContractError('invalid_exclusion_schema')
    for key in ('search_calls', 'read_calls', 'input_tokens', 'output_tokens'):
        if type(r['usage'].get(key)) is not int or r['usage'][key] < 0:
            raise ContractError('invalid_usage')
    json.dumps(r, allow_nan=False)


class MappingProxyAgent:
    def __init__(self, *, llm, db=None, estimator=None, web=None, config=None):
        self.config = config or MappingV2Config()
        if getattr(llm, 'is_mock', False) is not True:
            if not isinstance(llm, ChatMappingLLM):
                raise ValueError('Use an explicitly marked mock or an approved model runtime')
            if (self.config.paid_approved is not True or llm.approved is not True or
                    self.config.model_id != llm.model_id or self.config.condition != 'F' or web is not None):
                raise ValueError('Approved matching model configuration and database-only runtime required')
        if web is not None and not isinstance(web, LocalWebSearch) and getattr(web, 'is_mock', False) is not True:
            raise ValueError('External worker requires local_web_search or an explicit test mock')
        self.llm, self.db, self.web = llm, db, web
        self.estimator = estimator or proxy_estimator.estimate
        self._used = False
        self._free_text = set()  # item ids whose card is a whole free-text question (answer_question)
        self.memory = None
        self._output_dir = None
        self.run_id = str(uuid.uuid4())
        self.format_recoveries = []
        self.proxy_concerns = {}
        self.best_so_far = {}
        self.initial_choices = {}
        self.selection_pools = {}
        self.pick_reasons = {}

    def _visible_proxy_row(self, item, key, offered=()):
        if not isinstance(key, str) or not key:
            return None
        row = next((r for r in offered if r.get('key') == key), None) or self.reads[item].get(key)
        if row is not None or self.db is None:
            return row
        try:
            row = self.db.read(key)
        except (LookupError, ValueError, FileNotFoundError):
            return None
        if isinstance(row, dict) and row.get('key') == key:
            self.reads[item][key] = row
            return row
        return None

    def _log_repair_response(self, item, call_id, payload, response):
        """Persist what the model actually sent before any field normalization or recovery."""
        if self._output_dir is None:
            return
        details = response.get('provider_details') or {}
        receipt = dict(item_id=item, call_id=call_id, parsed_response=response.get('content'),
                       initial_key=payload['initial_choice']['selected_key'],
                       recommended_keys=[v['better_candidate_key'] for v in payload['repair_violations']],
                       candidate_keys=[row['key'] for row in payload['selection_candidates']],
                       finish_reason=details.get('finish_reason'), json_parse_error=details.get('json_parse_error'),
                       usage=response.get('usage'))
        if 'raw_content' in response:
            receipt['raw_content'] = response['raw_content']
        with (self._output_dir / 'repair_responses.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(receipt, ensure_ascii=False) + '\n')

    def _adapt_compact_reply(self, role, payload, rows):
        # Recovered keys are evidence. A key alone cannot certify an exact match or
        # reconstruct an audit/requirement card. Keep the existing role handoffs.
        if role in {'main', 'external'}:
            raise Handback('compact_reply_has_no_' + ('requirement_card' if role == 'main' else 'external_factor'))
        if payload.get('phase') == 'decision':
            decisions, reads = [], []
            for row in rows:
                item, key = row['item_id'], row['selected_key']
                if key and key not in self.reads[item]:
                    reads.append({'item_id': item, 'name': 'read', 'arguments': {'key': key}})
                else:
                    decisions.append(dict(row, decision='acceptable_variant' if key else 'none',
                                          reason_codes=['acceptable_variant' if key else 'no_suitable_record']))
            return {'results': decisions, 'tool_calls': reads}
        if payload.get('phase') == 'proxy_review':
            return {'results': [dict(r, agent_exclusions=[]) for r in rows]}
        return {'results': rows}

    async def _model(self, role, ids, payload, *, _format_retry=False):
        payload = deepcopy(payload)
        if self.memory is not None and role != 'checker' and not _format_retry:
            payload['memory'] = self.memory.context(role, ids)
        if role == 'checker':
            payload.pop('memory', None)
        if self.config.hide_values:
            payload = without_values(payload)
        call_id, cap = self.budget.reserve(role, payload)
        self.budget.reservation_details[call_id] = dict(role=role, item_ids=list(ids),
                                                       user_prompt_hash=digest(payload))
        self._checkpoint()  # Persist in-flight reserves before network dispatch.
        try:
            response = await asyncio.wait_for(self.llm.complete(
                role=role, system_prompt=prompts_for(self.config, payload.get('cards', ()), payload)[role], payload=deepcopy(payload),
                max_output_tokens=self.config.max_output_tokens), timeout=self.budget.time_left())
            if payload.get('phase') == 'local_repair':
                self._log_repair_response(ids[0], call_id, payload, response)
            self.budget.settle(call_id, role, ids, response, cap, payload)
            entry = next(c for c in self.budget.calls if c['call_id'] == call_id)
            entry['phase'] = payload.get('phase', role)
            entry['format_repair'] = _format_retry
        except Exception as exc:
            error_details = exception_details(exc)
            self.budget.record_failure(call_id, role, ids, cap, exc)
            print('模型调用异常 ' + json.dumps({'item_ids': ids, 'role': role, **error_details},
                                             ensure_ascii=False), flush=True)
            # This role receives its real error. Future native calls remain allowed;
            # the failed call's unknown usage is recorded, not counted twice in flight.
            raise Handback('model_failure:' + type(exc).__name__) from exc
        finally:
            self._checkpoint()
        details = response.get('provider_details') or {}
        if details.get('finish_reason') in {'length', 'max_tokens', 'max_output_tokens'} or details.get('json_parse_error'):
            print('模型输出告警 ' + json.dumps({'item_ids': ids, 'role': role,
                  'finish_reason': details.get('finish_reason'),
                  'json_parse_error': details.get('json_parse_error'),
                  'completion_tokens_details': details.get('completion_tokens_details')}, ensure_ascii=False), flush=True)
        content = response.get('content')
        if payload.get('phase') == 'local_repair':
            if details.get('json_parse_error') or not isinstance(content, (dict, list)):
                raise StructuredOutputError('local_repair_response_not_json_object_or_list')
            return content
        malformed = (details.get('finish_reason') in {'length', 'max_tokens', 'max_output_tokens'}
                     or details.get('json_parse_error'))
        if malformed and payload.get('repair_violations'):
            raise StructuredOutputError('malformed_local_repair_response')
        if role == 'checker' and _format_retry:
            if malformed or not isinstance(content, dict) or not isinstance(content.get('violations'), list):
                raise StructuredOutputError('malformed_comparative_review')
            return content
        if payload.get('phase') == 'proxy_select':
            item = ids[0]
            rows = content.get('results', []) if isinstance(content, dict) else []
            rows = [rows] if isinstance(rows, dict) else rows
            choice = next((r for r in rows if isinstance(r, dict) and r.get('item_id') == item), {}) if isinstance(rows, list) else {}
            offered = payload.get('topk', {}).get(item, [])
            key = choice.get('selected_key')
            if malformed:
                keys = [key] if key else []
                keys.extend(prefix_selection_keys(response.get('raw_content', content), item))
                for candidate in dict.fromkeys(k for k in keys if isinstance(k, str)):
                    if self._visible_proxy_row(item, candidate, offered) is not None:
                        entry['selection_recovery'] = 'truncated_key'
                        self.trace[item].append({'name': 'truncated_selection_recovered',
                                                 'result': {'selected_key': candidate, 'call_id': call_id}})
                        self._checkpoint()
                        return {'results': [{'item_id': item, 'selected_key': candidate}]}
            elif _format_retry or any(c.get('catalogue_mapping') for c in payload.get('cards', ())):
                malformed = ('selected_key' not in choice or
                             ((key is not None or _format_retry) and self._visible_proxy_row(item, key, offered) is None))
        if _format_retry and not malformed:
            rows = content.get('results') if isinstance(content, dict) else None
            if not isinstance(rows, list):
                raise StructuredOutputError('model_format_error:compact_recovery_failed:' + role)
            projected = [{'item_id': r['item_id'], 'selected_key': r.get('selected_key')} for r in rows
                         if isinstance(r, dict) and r.get('item_id') in ids and 'selected_key' in r and
                         (r.get('selected_key') is None or isinstance(r['selected_key'], str))]
            if {r['item_id'] for r in projected} != set(ids):
                raise StructuredOutputError('model_format_error:compact_recovery_failed:' + role)
            return self._adapt_compact_reply(role, payload, projected)
        if malformed:
            if payload.get('repair_violations'):
                raise StructuredOutputError('malformed_local_repair_response')
            if _format_retry:
                raise StructuredOutputError('model_format_error:compact_recovery_failed:' + role)
            event = {'role': role, 'phase': payload.get('phase', role), 'item_ids': list(ids),
                     'original_call_id': call_id, 'finish_reason': details.get('finish_reason'),
                     'json_parse_error': details.get('json_parse_error'), 'outcome': 'pending'}
            self.format_recoveries.append(event)
            retry_payload = (dict(payload, format_repair=True) if role == 'checker'
                             else compact_repair_payload(payload, ids))
            self._checkpoint()
            try:
                content = await self._model(role, ids, retry_payload, _format_retry=True)
                event['outcome'] = 'recovered'
            except BaseException:
                event['outcome'] = 'unrecovered'
                raise
            finally:
                self._checkpoint()
        if not isinstance(content, dict):
            entry['status'] = 'invalid_response'
            raise Handback('model_format_error:object_required')
        return content

    def _remember(self, card, record, by='main'):
        if self.memory is not None:
            self.memory.publish(card, record, by=by)
        return record

    def _remember_issues(self, violations):
        # The coordinator publishes QA outcomes; the checker never reads memory.
        if self.memory is not None:
            for card in self.cards:
                issues = [v for v in violations if v['item_id'] == card['item_id']]
                if issues:
                    self.memory.manager.shared.set_fact('open_issues', card['item_id'],
                        {'status': 'unresolved', 'checker_violations': deepcopy(issues)}, by='main')

    def _checkpoint(self):
        if self._output_dir is not None:
            manifest = self._manifest(self._public_input, [])
            manifest['status'] = 'running'
            manifest['budget']['inflight_reserved_usd'] = sum(self.budget.cost_reservations.values())
            target = self._output_dir / 'run_manifest.json'
            temp = self._output_dir / 'run_manifest.pending.json'
            temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
            temp.replace(target)
            # Preserve evidence even if the outer deadline cancels this question.
            for name, value in [('search_trace', getattr(self, 'trace', {})),
                                ('requirement_cards', self.cards)]:
                target = self._output_dir / (name + '.json')
                temp = target.with_suffix('.pending.json')
                temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
                temp.replace(target)

            for card in self.cards:
                if not card.get('catalogue_mapping'):
                    continue
                stage, row = self._evidence_choice(card)
                if row is None:
                    continue
                product = row.get('reference_product') or row.get('product')
                answer = dict(activity_name=row.get('name') or row.get('activity_name'),
                              reference_product=product, geography=row.get('geography'), unit=row.get('unit'))
                answer = {field: answer[field] for field in getattr(self.db, 'submission_fields', answer)}
                if all(answer.values()):
                    target = self._output_dir / 'evidence_answer.json'
                    temp = target.with_suffix('.pending.json')
                    temp.write_text(json.dumps(dict(question_id=card['item_id'], output=answer,
                        selected_key=row['key'], fallback_stage=stage), ensure_ascii=False), encoding='utf8')
                    temp.replace(target)

    async def _tool(self, item_id, name, args, *, external=False):
        allowed = {'web_search', 'web_fetch'} if external else {'search', 'read', 'read-exchanges'}
        if name not in allowed:
            raise ContractError('tool_not_allowed:' + str(name))
        if external and (self.config.condition != 'W' or self.web is None):
            raise ContractError('web_not_enabled')
        specs = {'search': {'query', 'offset', 'limit'}, 'read': {'key'},
                 'read-exchanges': {'key', 'offset', 'limit'},
                 'web_search': {'query', 'k'}, 'web_fetch': {'url'}}
        if not isinstance(args, dict) or set(args) - specs[name]:
            raise ContractError('invalid_tool_arguments')
        if name in {'search', 'read-exchanges', 'web_search'}:
            field = 'k' if name == 'web_search' else 'limit'
            limit = args.get(field, 10)
            if type(limit) is not int or not 1 <= limit <= min(50, self.budget.ceiling['search_page_limit']):
                raise ContractError('search_page_limit')
        self.budget.tool(item_id, 'search' if name in {'search', 'web_search'} else 'read')
        target = self.web if external else self.db
        method = name.replace('-', '_')
        try:
            result = await asyncio.wait_for(asyncio.to_thread(getattr(target, method), **args),
                                            timeout=self.budget.time_left())
        except Exception as exc:
            self.trace[item_id].append({'name': name, 'arguments': args, 'error': type(exc).__name__})
            raise Handback('tool_failure:' + type(exc).__name__) from exc
        if name == 'search' and 'records' in result:
            result = dict(result, records=[proxy_estimator.mark_forming_service(r) for r in result['records']])
        elif name == 'read':
            result = proxy_estimator.mark_forming_service(result)
        self.trace[item_id].append({'name': name, 'arguments': deepcopy(args), 'result': deepcopy(result)})
        if name == 'read':
            if result.get('key') != args['key']:
                raise ContractError('record_key_mismatch')
            self.reads[item_id][args['key']] = result
        elif name == 'web_fetch':
            self.fetched[item_id][args['url']] = result
        self._checkpoint()
        if name == 'search' and self.config.proxy_fallback:
            card = next((c for c in self.cards if c['item_id'] == item_id), None)
            if card is not None:
                await self._progressive_reads(card)
        return result

    def _direct(self, card, row, decision, route, reasons, *, sql_confirmed=False):
        if card.get('task_mode') == 'rough' and not sql_confirmed:
            # The public task permits proxies. A read is evidence for the estimator,
            # even when the shortened English name has a unique literal match.
            self.trace[card['item_id']].append({
                'name': 'rough_provisional_match', 'arguments': {'route': route},
                'result': {'key': row['key'], 'decision': decision}})
            return None
        record = self._record_from_row(card, row, decision, route, reasons)
        return self._remember(card, record, 'retrieval' if route == 'T1' else 'main')

    def _record_from_row(self, card, row, decision, route, reasons, *, repair=False):
        limit = min(10, self.budget.ceiling['ranked_keys'])
        # Lock evidence-backed keys before accepting the worker's decision.
        ranked = list(self.reads[card['item_id']])[:limit]
        if (self.config.proxy_fallback or repair) and row['key'] in self.reads[card['item_id']]:
            ranked = [row['key']] + [k for k in ranked if k != row['key']][:limit - 1]
        if row['key'] not in ranked:
            raise ContractError('selected_key_outside_locked_shortlist')
        value = direct_value(card, row)
        mapping_only = value is None and (card.get('catalogue_mapping') or repair)
        if value is None and not mapping_only:
            raise ContractError('selected_record_not_convertible')
        point, conversion = value or (None, None)
        r = empty_record(card['item_id'])
        r.update(route=route, decision=decision, selected_key=row['key'], ef_point=point,
                 ef_interval=None if mapping_only else [point, point], conversion=conversion, reason_codes=reasons,
                 high_uncertainty=decision != 'exact', confidence='high' if decision == 'exact' else 'medium',
                 estimate_status='catalogue_mapping' if mapping_only else 'database_factor', handback_reason='accepted',
                 topk=[{'key': row['key'], 'status': 'selected', 'w': 1.0}],
                 assumptions=['Degenerate interval: source point only, not measured uncertainty.'])
        r['retrieved_ranked_keys'] = ranked
        return r

    async def _fast(self, card):
        item_id = card['item_id']
        try:
            if self.config.strict_fast_path and hasattr(self.db, 'exact_product_records'):
                self.budget.tool(item_id, 'search')
                exact = await asyncio.to_thread(self.db.exact_product_records, card['name_en'])
                eligible = []
                for row in exact:
                    check_geo = bool(card.get("geography")) or not card.get("catalogue_mapping")
                    product_only = getattr(self.db, 'submission_fields', None) == ('reference_product',)
                    if (check_geo and not product_only and not compatible_geo(card, row)) or not fits_role_and_route(card, row):
                        continue
                    if card.get('catalogue_mapping'):
                        dimensions = {'mass', card.get('unit_dim'), card.get('inventory_dimension')}
                        info = unit_info(row.get('unit'))
                        if product_only or (info and info[1] in dimensions):
                            eligible.append(row)
                    else:
                        observed = dict(row, gwp=row.get('raw_impact_value'),
                                        is_waste_treatment=(row.get('reference_amount') or 0) < 0)
                        if is_t0(card, observed):
                            eligible.append(row)
                self.trace[item_id].append({'name':'exact_product_scan', 'arguments':{'query':card['name_en']},
                    'result':{'matched_product_records':len(exact),'eligible_records':len(eligible)}})
                if card.get('catalogue_mapping') and card.get('task_mode') == 'unspecified':
                    words = proxy_estimator.word_set(card['name_en'])
                    qualified = any(proxy_estimator.word_set(term) - words
                                    for field in ('identity_terms', 'core_entity_terms', 'required_route_terms',
                                                  'material_function_terms')
                                    for term in card.get(field, ()))
                    if len(eligible) != 1 or qualified:
                        card['task_mode'] = 'rough'
                        self.trace[item_id].append({'name': 'auto_proxy_mode', 'result': {
                            'eligible_rows': len(eligible), 'qualified_demand': qualified}})
                if len(eligible) == 1:
                    row = await self._tool(item_id, 'read', {'key':eligible[0]['key']})
                    return self._direct(card, row, 'exact', 'T0', ['identity_match'])
                return None
            if card.get('catalogue_mapping') and card.get('task_mode') == 'unspecified':
                card['task_mode'] = 'rough'
                self.trace[item_id].append({'name': 'auto_proxy_mode', 'result': {'full_scan_unavailable': True}})
                return None
            result = await self._tool(item_id, 'search', {'query': card['name_en'], 'limit': min(10, self.budget.ceiling['search_page_limit'])})
            if self.config.strict_fast_path:
                page_size = len(result.get('records', []))
                count = result.get('matched_records')
                if (count is None and page_size >= min(10, self.budget.ceiling['search_page_limit'])) or (count is not None and count > page_size):
                    return None
            matches = []
            for hit in result.get('records', []):
                # Do not spend reads on visibly nonidentical products.
                if normalise(hit.get('reference_product', hit.get('product'))) != normalise(card['name_en']):
                    continue
                row = await self._tool(item_id, 'read', {'key': hit['key']})
                if is_t0(card, row):
                    if not self.config.strict_fast_path:
                        return self._direct(card, row, 'exact', 'T0', ['identity_match'])
                    if fits_role_and_route(card, row):
                        matches.append(row)
            # Several records with this product and geography: the worker decides, with these reads as evidence.
            if len(matches) == 1:
                return self._direct(card, matches[0], 'exact', 'T0', ['identity_match'])
        except (Handback, ContractError) as exc:
            self.handbacks[item_id] = str(exc)
        return None

    async def _retrieve_batch(self, cards, *, repair=None):
        async with self.semaphore:
            pending = {c['item_id']: c for c in cards}
            results = {}
            handed_back = set()
            contract_feedback, feedback_used = None, 0
            for _ in range(18):
                active = [i for i in pending if repair or not self.budget.exhausted(i)]
                if not active:
                    break
                payload = {'phase': 'decision', 'cards': [pending[i] for i in active],
                           'tools': ['search', 'read', 'read-exchanges'] if getattr(self.db, 'has_exchanges', True) else ['search', 'read'],
                           'evidence': {i: self.trace[i] for i in active},
                           'search_progress': {i: self._search_progress(pending[i]) for i in active},
                           'best_so_far': {i: self.best_so_far.get(i, []) for i in active},
                           'repair_violations': repair['violations'] if repair else [],
                           'repair_allowances': deepcopy(self.budget.repair_allowances)}
                if repair:
                    # A local repair handles one challenged item. The estimator has already
                    # supplied its pool; the model can resolve a key without another tool call.
                    item = active[0]
                    payload['phase'] = 'local_repair'
                    payload['initial_choice'] = repair['initial_choice']
                    payload['recommended_records'] = repair['recommended_records']
                    payload['selection_candidates'] = [
                        {k: row[k] for k in ('key', 'name', 'reference_product', 'geography', 'unit', 'activity_type')
                         if k in row} for row in repair['original_pool']]
                    if self.budget.exhausted(item):
                        payload['tools'] = []
                if contract_feedback:
                    payload['contract_error'] = contract_feedback
                try:
                    reply = await self._model('retrieval', active, payload)
                    if repair:
                        selected = await self._repair_reply(pending[item], repair, reply, payload['tools'])
                        if selected is not None:
                            return {item: selected}
                        continue  # a valid tool was used; present its evidence to the model
                    if self.config.lenient_contracts:
                        reply = self._lenient_retrieval(reply, active)
                    if not isinstance(reply, dict) or set(reply) - {'results', 'tool_calls'}:
                        raise ContractError('invalid_retrieval_response')
                    if any(not isinstance(reply.get(k, []), list) for k in ('results', 'tool_calls')):
                        raise ContractError('invalid_retrieval_lists')
                    for row in reply.get('results', []):
                        item_id = row.get('item_id')
                        if item_id not in active or item_id not in pending:
                            raise ContractError('out_of_batch_or_duplicate_item')
                        if set(row) - {'item_id', 'decision', 'selected_key', 'reason_codes'}:
                            raise ContractError('worker_numeric_or_unknown_fields')
                        decision, reasons = row.get('decision'), row.get('reason_codes')
                        if decision == 'acceptable':
                            decision = 'acceptable_variant'
                        if decision not in {'exact', 'acceptable_variant', 'none'} or not isinstance(reasons, list) or not reasons or any(not isinstance(x, str) for x in reasons) or not set(reasons) <= REASONS:
                            raise ContractError('invalid_decision_or_reason')
                        if decision != 'none':
                            selected = self.reads[item_id].get(row.get('selected_key'))
                            if selected is None:
                                raise ContractError('selected_key_not_read')
                            results[item_id] = self._direct(pending[item_id], selected, decision, 'T1', reasons)
                        else:
                            results[item_id] = None
                            self._remember(pending[item_id], dict(item_id=item_id, decision='none',
                                selected_key=None, reason_codes=reasons, handback_reason='no_suitable_record'), 'retrieval')
                        del pending[item_id]
                    for call in reply.get('tool_calls', []):
                        item_id = call.get('item_id')
                        if item_id not in pending:
                            # Decisions take precedence: no more tools after adoption.
                            if item_id in results or item_id in handed_back:
                                continue
                            raise ContractError('out_of_batch_tool_item')
                        try:
                            await self._tool(item_id, call.get('name'), call.get('arguments', {}))
                        except Handback as exc:
                            self.handbacks[item_id] = str(exc)
                            pending.pop(item_id)
                            handed_back.add(item_id)
                    if not reply.get('tool_calls'):
                        break
                except (Handback, ContractError, TypeError, AttributeError) as exc:
                    if repair:
                        raise
                    if (self.config.lenient_contracts and isinstance(exc, ContractError)
                            and feedback_used < 2 and pending):
                        # Feed the contract violation back once more instead of abandoning the batch.
                        feedback_used += 1
                        contract_feedback = f'previous reply rejected: {exc}; follow the JSON contract exactly'
                        continue
                    for item_id in pending:
                        self.handbacks[item_id] = str(exc)
                    break
                contract_feedback = None
            for item_id in pending:
                self.handbacks.setdefault(item_id, 'resource_ceiling' if self.budget.exhausted(item_id) else 'worker_returned')
            return results

    async def _repair_reply(self, card, repair, reply, tools):
        """Accept an explicit visible key, or execute the model's evidence requests."""
        item = card['item_id']
        results = reply.get('results', [reply]) if isinstance(reply, dict) else reply
        if isinstance(results, dict):
            results = [results]
        for choice in results if isinstance(results, list) else ():
            if not isinstance(choice, dict) or choice.get('item_id') != item:
                continue
            key = choice.get('selected_key')
            if not isinstance(key, str) or not key.strip():
                continue
            # Resolve through the current question's library to also obtain the full row.
            row = self._visible_proxy_row(item, key)
            if row is None:
                row = next((r for r in repair['original_pool'] if r['key'] == key), None)
            if row is None:
                continue
            self.reads[item][key] = row
            if key == repair['draft']['selected_key']:
                result = deepcopy(repair['draft'])
            else:
                decision = choice.get('decision')
                if decision not in ('exact', 'acceptable_variant'):
                    decision = 'acceptable_variant'
                codes = choice.get('reason_codes')
                reasons = [c for c in codes if isinstance(c, str) and c in REASONS] if isinstance(codes, list) else []
                result = self._record_from_row(card, row, decision, 'T1', reasons, repair=True)
                result['selection_candidates'] = list(repair['original_pool'])
                if not any(r['key'] == key for r in result['selection_candidates']):
                    result['selection_candidates'].append(row)
            if isinstance(choice.get('selection_reason'), str):
                result['selection_reason'] = choice['selection_reason']
            return result

        calls = reply.get('tool_calls') if isinstance(reply, dict) else None
        used = False
        for call in calls if isinstance(calls, list) else ():
            if (not isinstance(call, dict) or call.get('item_id', item) != item
                    or call.get('name') not in tools or not isinstance(call.get('arguments'), dict)):
                continue
            try:
                await self._tool(item, call['name'], call['arguments'])
                used = True
            except (ContractError, Handback) as exc:
                self.trace[item].append({'name': 'repair_tool_error', 'arguments': deepcopy(call), 'error': str(exc)})
        if not used:
            raise ContractError('repair_no_visible_choice_or_valid_tool')
        return None

    def _search_progress(self, card):
        next_search = self.budget.items[card['item_id']]['search_calls'] + 1
        if next_search <= 2:
            stage, terms = 'specific', list(card.get('identity_terms') or [card['name_en']])
        elif next_search <= 4:
            stage, terms = 'parent_or_family', [*card.get('parent_system_terms', []),
                                               *card.get('proxy_terms', [])]
        else:
            stage, terms = 'bulk_category', [*card.get('generic_proxy_terms', []),
                                             *card.get('material_function_terms', [])]
        return {'next_search_number': next_search, 'stage': stage,
                'suggested_queries': list(dict.fromkeys(terms)),
                'read_count': len(self.reads[card['item_id']]),
                'instruction': 'Use read evidence to decide; broaden at this stage instead of repeating a literal query.'}

    async def _progressive_reads(self, card):
        """Turn two consecutive search-only actions into local evidence, not an answer."""
        item_id = card['item_id']
        since_read = []
        for event in reversed(self.trace[item_id]):
            if event['name'] == 'read':
                break
            if event['name'] == 'search':
                since_read.append(event)
        if len(since_read) < 2:
            return
        typed = RequirementCard.from_mapping(card)
        pool = self._recalled_candidates(item_id)
        def relevance(row):
            rank = row.get('search_rank') or 10
            return (proxy_estimator.entity_relevance(typed, row) + .1 / rank
                    + (.05 if compatible_geo(card, row) else 0))
        unread = sorted((r for r in pool if r['key'] not in self.reads[item_id]),
                        key=lambda r: (-relevance(r), r['key']))[:2]
        obtained = []
        for row in unread:
            if self.budget.exhausted(item_id, reads_only=True):
                break
            try:
                value = await self._tool(item_id, 'read', {'key': row['key']})
                obtained.append({k: value.get(k) for k in
                    ('key', 'name', 'reference_product', 'geography', 'unit', 'activity_type', 'technology')})
            except (Handback, ContractError) as exc:
                self.trace[item_id].append({'name': 'progressive_read_error',
                    'arguments': {'key': row['key']}, 'error': str(exc)})
        if obtained:
            self.best_so_far[item_id] = obtained
            self.trace[item_id].append({'name': 'progressive_read_candidates', 'arguments': {},
                'result': {'records': obtained, 'provisional_only': True, 'final_choice_by_model': True}})
            self._checkpoint()

    def _external_check(self, card, raw):
        factor = ExternalFactorCard(**raw)
        check = factor.check('kg CO2e/' + card['unit'])
        reasons = list(check['reasons'])
        for field in ('functional_unit', 'boundary', 'gwp_method', 'year', 'geography'):
            if card.get(field) is None or factor.__dict__[field] != card[field]:
                reasons.append(field + '_mismatch_or_unknown')
        fetched = self.fetched[card['item_id']].get(factor.url)
        body = fetched.get('body', fetched.get('text', '')) if isinstance(fetched, dict) else fetched
        if not body or factor.quote_span not in body:
            reasons.append('quote_not_in_fetched_snapshot')
        generic = card.get('generic_name_en') or card['name_en']
        if normalise(generic) not in normalise(factor.quote_span):
            reasons.append('material_not_in_quote')
        # Bind the reported number to the fetched evidence, not just to model JSON.
        import re
        numbers = [float(x) for x in re.findall(r'(?<!\w)[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?', factor.quote_span)]
        if factor.value not in numbers:
            reasons.append('factor_value_not_in_quote')
        for field in ('unit', 'functional_unit', 'boundary', 'gwp_method', 'year', 'geography', 'source_type'):
            if normalise(str(getattr(factor, field))) not in normalise(factor.quote_span):
                reasons.append(field + '_not_in_quote')
        return check, sorted(set(reasons))

    async def _external(self, card):
        if card.get('task_mode') == 'rough':
            return None  # Compare the visible catalogue candidates, including the provisional read.
        item_id = card['item_id']
        if self.config.condition == 'W' and self.web is None:
            self.handbacks[item_id] = 'local_web_search_unavailable'
        if self.config.condition != 'W' or self.web is None or self.budget.exhausted(item_id):
            return None
        if getattr(self.web, 'case_id', None) != self.case_id:
            self.handbacks[item_id] = 'web_snapshot_case_mismatch'
            return None
        evidence = []
        for _ in range(18):
            if self.budget.exhausted(item_id):
                break
            try:
                reply = await self._model('external', [item_id], {'card': card, 'evidence': evidence,
                                            'tools': ['web_search', 'web_fetch']})
                if not isinstance(reply, dict) or set(reply) - {'factor_card', 'tool_calls'}:
                    raise ContractError('invalid_external_response')
                if reply.get('factor_card') is not None:
                    check, reasons = self._external_check(card, reply['factor_card'])
                    if reasons:
                        self.handbacks[item_id] = 'external_consistency_failed:' + ','.join(reasons)
                        return None
                    point = check['converted_value']
                    external_key = 'external:' + digest(reply['factor_card'])
                    r = empty_record(item_id)
                    r.update(route='W', decision='external', selected_key=external_key, ef_point=point, ef_interval=[point, point],
                             reason='external_consistency_passed', estimate_status='external_factor',
                             conversion={'factor': check['conversion']}, handback_reason='accepted',
                             external_factor=deepcopy(reply['factor_card']),
                             topk=[{'key': external_key, 'status': 'selected', 'w': 1.0}],
                             retrieved_ranked_keys=[external_key],
                             assumptions=['Source point only; interval uncertainty unavailable.'])
                    return self._remember(card, r, 'external')
                if not reply.get('tool_calls'):
                    break
                for call in reply['tool_calls']:
                    if call.get('item_id') != item_id:
                        raise ContractError('out_of_batch_tool_item')
                    result = await self._tool(item_id, call.get('name'), call.get('arguments', {}), external=True)
                    evidence.append({'name': call['name'], 'arguments': call['arguments'], 'result': result})
            except (Handback, ContractError, TypeError, ValueError, AttributeError) as exc:
                self.handbacks[item_id] = str(exc)
                return None
        return None

    def _lenient_retrieval(self, reply, active):
        """Normalize common enum/ID slips; never adds a decision the worker did not make."""
        if not isinstance(reply, dict):
            return reply
        reply = {k: v for k, v in reply.items() if k in {'results', 'tool_calls'} or v}
        none_words = {'no_suitable_record', 'no_match', 'none_found', 'no', 'not_found', 'no_record'}
        for row in reply.get('results') or []:
            if not isinstance(row, dict):
                continue
            if row.get('item_id') not in active and len(active) == 1:
                if row.get('item_id') and not row.get('selected_key'):
                    row['selected_key'] = row['item_id']
                row['item_id'] = active[0]
            decision = row.get('decision')
            if decision in none_words or (isinstance(decision, str) and decision in REASONS - {'acceptable_variant', 'identity_match'}):
                row.setdefault('reason_codes', [decision] if decision in REASONS else [])
                row['decision'] = 'none'
            reasons = [x for x in (row.get('reason_codes') or []) if isinstance(x, str) and x in REASONS]
            if not reasons:
                reasons = ['no_suitable_record' if row.get('decision') == 'none' else 'acceptable_variant']
            row['reason_codes'] = reasons
            for k in [k for k in row if k not in {'item_id', 'decision', 'selected_key', 'reason_codes'}]:
                row.pop(k)
        for call in reply.get('tool_calls') or []:
            if isinstance(call, dict) and call.get('item_id') not in active and len(active) == 1:
                args = call.setdefault('arguments', {})
                if isinstance(args, dict) and call.get('name') == 'read' and not args.get('key') and call.get('item_id'):
                    args['key'] = call['item_id']
                call['item_id'] = active[0]
        return reply

    async def _review_proxy(self, card, top):
        """Inspect merged evidence; no numerical or dispatch authority."""
        item_id = card['item_id']
        known = {x['key'] for x in top}
        tools = ['read', 'read-exchanges'] if getattr(self.db, 'has_exchanges', True) else ['read']
        if self.db is None:
            tools = []
        for _ in range(11):  # Ten reads plus a possible final structured reply.
            if self.budget.exhausted(item_id, reads_only=self.config.proxy_fallback):
                raise Handback('resource_ceiling')
            evidence = [e for e in self.trace[item_id]
                        if e['name'] in {'read', 'read-exchanges'} and
                        e['arguments'].get('key') in known]
            reply = await self._model('retrieval', [item_id], {
                'phase': 'proxy_review', 'cards': [card], 'topk': {item_id: top},
                'evidence': {item_id: evidence}, 'tools': tools})
            if set(reply) == {'results'}:
                rows = reply['results']
                if (not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict)
                        or rows[0].get('item_id') != item_id
                        or not {'item_id', 'agent_exclusions'} <= set(rows[0]) <= {'item_id', 'agent_exclusions', 'selected_key', 'selection_reason'}):
                    raise ContractError('invalid_proxy_review')
                exclusions = rows[0]['agent_exclusions']
                chosen = rows[0].get('selected_key')  # the one closest Top-10 record; checked below
                if not isinstance(exclusions, list):
                    raise ContractError('invalid_agent_exclusions')
                allowed = EXCLUSIONS_V22 if self.config.proxy_fallback else EXCLUSIONS
                if self.config.lenient_contracts:
                    # Drop unknown reasons; read unread keys in code (local, free) rather than reject.
                    kept = []
                    for x in exclusions:
                        # Geography is a weighted score in B3-trim, not an agent exclusion ground.
                        if (isinstance(x, dict) and set(x) == {'key', 'reason'} and x['key'] in known
                                and x['reason'] in allowed - {'wrong_geography_scope'}
                                # An unknown basis cannot prove a record has the wrong basis.
                                and not (x['reason'] == 'wrong_basis' and not (card.get('basis') or {}).get('known'))):
                            if x['key'] not in self.reads[item_id] and not self.config.proxy_fallback:
                                try:
                                    await self._tool(item_id, 'read', {'key': x['key']})
                                except (Handback, ContractError):
                                    continue
                            kept.append(x)
                    exclusions = kept
                for x in exclusions:
                    if (not isinstance(x, dict) or set(x) != {'key', 'reason'}
                            or x['key'] not in known or x['reason'] not in allowed):
                        raise ContractError('invalid_agent_exclusion')
                    if x['key'] not in self.reads[item_id] and not self.config.proxy_fallback:
                        raise ContractError('agent_exclusion_without_read')
                if chosen is not None:
                    if chosen not in known or (not self.config.proxy_fallback and chosen in {x['key'] for x in exclusions}):
                        chosen = None  # ask the model explicitly below; no weight-based default
                    elif chosen not in self.reads[item_id]:
                        try:  # reading the picked record locally is free and keeps the read-before-adopt rule
                            await self._tool(item_id, 'read', {'key': chosen})
                        except (Handback, ContractError):
                            chosen = None
                self.picks[item_id] = chosen
                self.pick_reasons[item_id] = rows[0].get('selection_reason')
                self.trace[item_id].append({'name': 'proxy_review_choice', 'arguments': {},
                    'result': {'selected_key': chosen, 'selection_reason': rows[0].get('selection_reason'),
                               'concerns': deepcopy(exclusions)}})
                return exclusions
            if set(reply) != {'tool_calls'} or not isinstance(reply['tool_calls'], list) or not reply['tool_calls']:
                raise ContractError('invalid_proxy_review')
            for call in reply['tool_calls']:
                if (not isinstance(call, dict) or set(call) != {'item_id', 'name', 'arguments'}
                        or call['item_id'] != item_id or call['name'] not in tools):
                    raise ContractError('proxy_tool_not_allowed')
                args = call['arguments']
                if not isinstance(args, dict) or args.get('key') not in known:
                    raise ContractError('proxy_tool_key_not_in_top10')
                if call['name'] == 'read-exchanges' and args['key'] not in self.reads[item_id]:
                    raise ContractError('read_required_before_exchanges')
                await self._tool(item_id, call['name'], args)
        raise Handback('proxy_review_limit')

    async def _select_proxy(self, card, top):
        """The model owns the final proxy choice; tool exhaustion is not a blind pick."""
        item_id = card['item_id']
        fields = ('key', 'name', 'reference_product', 'geography', 'unit', 'activity_type', 'technology',
                  'product_information', 'sql_handover_rank', 'sql_evidence', 'generic_tail_term')
        def facts(row, keys):
            selected = {k: row[k] for k in keys if k in row}
            return proxy_estimator.mark_forming_service(selected)
        payload = {
            'phase': 'proxy_select', 'cards': [card],
            'response_schema': selection_schema(),
            'original_question': card.get('original_question') or card.get('name_raw', ''),
            'topk': {item_id: [facts(r, fields) for r in top]},
            'read_evidence': [facts(r, (*fields, 'general_comment', 'product_comment'))
                              for r in self.reads[item_id].values()],
            'merged_review_and_selection': self.config.proxy_fallback,
            'repair_violations': [], 'tools': []}
        reply = await self._model('retrieval', [item_id], payload)
        rows = reply.get('results', []) if isinstance(reply, dict) else []
        if isinstance(rows, dict):
            rows = [rows]
        row = next((r for r in rows if isinstance(r, dict) and r.get('item_id') == item_id), {})
        if 'selected_key' not in row:
            raise ContractError('proxy_selection_missing')
        chosen = row['selected_key']
        if chosen is None and top and self.config.proxy_fallback:
            # Ask the tested model to complete the requested task. Never fabricate a
            # choice in code, consult gold answers, or semantically veto its selection.
            self.trace[item_id].append({'name': 'proxy_choice_clarification', 'arguments': {},
                                       'result': deepcopy(row)})
            payload['previous_choice'] = row
            payload['completion_request'] = ('The pool is nonempty and this is Best Available Proxy '
                'selection. Select one available key, explaining approximation; uncertainty is '
                'not an abstention option. Do not require physical interchangeability.')
            reply = await self._model('retrieval', [item_id], payload)
            rows = reply.get('results', []) if isinstance(reply, dict) else []
            if isinstance(rows, dict):
                rows = [rows]
            row = next((r for r in rows if isinstance(r, dict) and r.get('item_id') == item_id), {})
            chosen = row.get('selected_key')
        concerns = row.get('agent_exclusions') or []
        self.proxy_concerns[item_id] = [dict(key=x['key'], reason=x['reason']) for x in concerns
            if isinstance(x, dict) and x.get('key') and x.get('reason') in EXCLUSIONS_V22][:3]
        # Existing catalogue scope resolves the key; no new semantic or candidate whitelist.
        if chosen is not None and chosen not in {r['key'] for r in top} and chosen not in self.reads[item_id]:
            if self.db is None:
                raise ContractError('proxy_selection_record_unavailable')
            self.reads[item_id][chosen] = await asyncio.to_thread(self.db.read, chosen)
        elif (self.config.proxy_fallback and chosen is not None
              and chosen not in self.reads[item_id] and self.db is not None):
            if not self.budget.exhausted(item_id, reads_only=True):
                try:
                    await self._tool(item_id, 'read', {'key': chosen})
                except (Handback, ContractError):
                    pass  # supplied candidate facts remain evidence; do not erase the model's choice
        self.picks[item_id] = chosen
        self.pick_reasons[item_id] = row.get('selection_reason')
        self.trace[item_id].append({'name': 'proxy_selection', 'arguments': {'phase': 'proxy_select'},
                                   'result': {'selected_key': chosen, 'selection_reason': row.get('selection_reason'),
                                              'agent_exclusions': self.proxy_concerns[item_id]}})
        return chosen

    def _recalled_candidates(self, item_id):
        """Search front rows and read evidence survive independent estimator recall."""
        pool = {}
        for event in self.trace[item_id]:
            if event['name'] not in ('search', 'sql_exact_decision') or not isinstance(event.get('result'), dict):
                continue
            rows = event['result'].get('records', [])
            for rank, row in enumerate(rows if event['name'] == 'sql_exact_decision' else rows[:5], 1):
                entry = pool.setdefault(row['key'], dict(row, recall_sources=[], was_read=False))
                entry['search_rank'] = min(rank, entry.get('search_rank', rank))
                channel = 'sql_handover' if event['name'] == 'sql_exact_decision' else 'tool_search'
                if channel not in entry['recall_sources']:
                    entry['recall_sources'].append(channel)
                if channel == 'sql_handover':
                    entry.update(sql_handover_rank=rank, sql_evidence='[SQL_HANDOVER_TOP]')
        for key, row in self.reads[item_id].items():
            entry = pool.setdefault(key, dict(row, recall_sources=[]))
            entry['was_read'] = True
            if 'tool_read' not in entry['recall_sources']:
                entry['recall_sources'].append('tool_read')
        return list(pool.values())

    def _evidence_choice(self, card):
        """Return a real, observed row and the recovery stage without consulting any answers."""
        item = card['item_id']
        recalled = self._recalled_candidates(item)
        pool = self.selection_pools.get(item, [])
        evidence = {r['key']: r for r in [*recalled, *pool, *self.reads[item].values()]}
        initial = self.initial_choices.get(item)
        if initial in evidence:
            return 1, evidence[initial]
        score_by_key = {r['key']: float(r.get('S') or 0.0) for r in pool}
        ranks = {r['key']: r.get('search_rank', 1000) for r in recalled}
        anchors = set(normalise(' '.join([card.get('name_en') or '', *card.get('identity_terms', []),
                                            *card.get('core_entity_terms', [])])).split())
        def read_rank(row):
            words = set(normalise(str(row.get('reference_product') or row.get('product') or '') + ' ' +
                                  str(row.get('name') or '')).split())
            overlap = len(words & anchors) / max(1, len(anchors))
            return (overlap + score_by_key.get(row['key'], 0), -ranks.get(row['key'], 1000))
        if self.reads[item]:
            best = [self.reads[item][r['key']] for r in self.best_so_far.get(item, [])
                    if r.get('key') in self.reads[item]]
            return 2, max(best or self.reads[item].values(), key=read_rank)
        if pool:
            return 3, max(pool, key=lambda row: (row.get('S') is not None, score_by_key[row['key']]))
        # A timeout between search and estimation can still have a ranked search result.
        return (3, min(recalled, key=lambda row: ranks[row['key']])) if recalled else (0, None)

    def _apply_evidence(self, card, record, *, checkpoint_first=False):
        item = card['item_id']
        stage, row = 0, None
        recovered_from = 'in_memory'
        if checkpoint_first and self._output_dir is not None:
            path = self._output_dir / 'evidence_answer.json'
            if path.is_file():
                try:
                    saved = json.loads(path.read_text(encoding='utf8'))
                except (OSError, ValueError):
                    saved = None
                if (isinstance(saved, dict) and saved.get('question_id') == item
                        and saved.get('fallback_stage') in (1, 2, 3)):
                    row = self._visible_proxy_row(item, saved.get('selected_key'), self.selection_pools.get(item, ()))
                    stage = saved['fallback_stage']
                    if row is not None:
                        recovered_from = 'evidence_answer.json'
        if row is None:
            stage, row = self._evidence_choice(card)
        if row is not None:
            key = row['key']
            record.update(selected_key=key, retrieved_ranked_keys=[key], fallback_stage=stage)
            record['reason_codes'].append('retained_evidence')
            self.trace[item].append({'name':'fallback_selection', 'arguments':{},
                'result':{'selected_key':key, 'fallback_stage':stage, 'source':recovered_from}})
        return record

    async def _proxy(self, card):
        item_id = card['item_id']
        self.picks.pop(item_id, None)
        self.pick_reasons.pop(item_id, None)
        r = empty_record(item_id)
        exclusions = []
        selection_attempted = False
        format_failed = False
        recall = {'recalled_candidates': self._recalled_candidates(item_id)} if self.config.proxy_fallback else {}
        # Resource ceilings govern the exposed search/read tools. The fixed,
        # non-agent estimator is the required handback fallback even at that cap;
        # its internal recalls are recorded separately, never reported as free
        # worker searches or allowed to reopen an exhausted worker.
        try:
            self.budget.proxy_estimator_calls += 1
            estimate = self.estimator(card, **recall)
        except (FileNotFoundError, ImportError) as exc:
            estimate = {'status': 'dependency_unavailable', 'reason': type(exc).__name__}
        estimate = dict(estimate or {'status': 'unavailable'})
        if self.config.proxy_fallback:
            top = estimate.get('selection_candidates') or [x for x in estimate.get('topk', []) if x.get('S') is not None][:10]
            if card.get('catalogue_mapping'):
                by_key = {x['key']: dict(x) for x in top}
                for observed in recall.get('recalled_candidates', []):
                    row = by_key.setdefault(observed['key'], dict(observed))
                    row.setdefault('reference_product', observed.get('reference_product') or observed.get('product'))
                    row.update({k: observed[k] for k in ('sql_handover_rank', 'sql_evidence') if k in observed})
                top = estimate['selection_candidates'] = proxy_estimator.merged_menu(list(by_key.values()), card['name_en'])
                if 'candidate_flow' in estimate:
                    estimate['candidate_flow']['selection_keys'] = [row['key'] for row in top]
            if top:
                self.selection_pools[item_id] = list(top)
                self._checkpoint()
                selection_attempted = True
                try:
                    await self._select_proxy(card, top)
                    exclusions = self.proxy_concerns.get(item_id, [])
                    if exclusions:
                        self.budget.proxy_estimator_calls += 1
                        revised = self.estimator(card, agent_exclusions=exclusions,
                                                recalled_candidates=self._recalled_candidates(item_id))
                        # Reweighting concerns does not require another model choice or hide prior facts.
                        merged = {c['key']: c for c in top}
                        merged.update({c['key']: c for c in revised.get('selection_candidates', [])})
                        revised['selection_candidates'] = proxy_estimator.merged_menu(list(merged.values()), card['name_en'])
                        if 'candidate_flow' in revised:
                            revised['candidate_flow']['selection_keys'] = [r['key'] for r in revised['selection_candidates']]
                        estimate = revised
                except (StructuredOutputError, Handback, ContractError, TypeError, ValueError, KeyError, AttributeError,
                        FileNotFoundError, ImportError) as exc:
                    format_failed = isinstance(exc, StructuredOutputError)
                    self.handbacks[item_id] = str(exc)
                    r['selection_error'] = str(exc)
        elif estimate is not None and not self.budget.exhausted(item_id):
            top = estimate.get('selection_candidates') or [x for x in estimate.get('topk', []) if x.get('S') is not None][:10]
            if top:
                try:
                    exclusions = await self._review_proxy(card, top)
                    if exclusions:
                        # Production M1 estimate accepts these enums and recomputes
                        # all weights; the worker never supplies a numerical result.
                        self.budget.proxy_estimator_calls += 1
                        if self.config.proxy_fallback:
                            recall = {'recalled_candidates': self._recalled_candidates(item_id)}
                        revised = self.estimator(card, agent_exclusions=exclusions, **recall)
                        estimate = revised
                except (Handback, ContractError, TypeError, ValueError, KeyError, AttributeError,
                        FileNotFoundError, ImportError) as exc:
                    exclusions = []
                    self.handbacks[item_id] = str(exc)
        for key in ('selected_key', 'ef_point', 'ef_interval', 'high_uncertainty', 'topk', 'conversion', 'reason',
                    'selection_candidates', 'candidate_flow'):
            if key in estimate:
                r[key] = deepcopy(estimate[key])
        # Numerical trimming/deduplication does not remove a catalogue record from model choice.
        candidates = r.get('selection_candidates') or [x for x in r['topk'] if x.get('S') is not None][:10]
        r['selection_candidates'] = candidates
        if 'candidate_flow' in r:
            r['candidate_flow']['selection_keys'] = [row['key'] for row in candidates]
        pick = self.picks.get(item_id)
        if candidates and not selection_attempted and pick not in {x['key'] for x in candidates}:
            self.selection_pools[item_id] = list(candidates)
            try:
                pick = await self._select_proxy(card, candidates)
            except (StructuredOutputError, Handback, ContractError, TypeError, ValueError, KeyError, AttributeError) as exc:
                format_failed = isinstance(exc, StructuredOutputError)
                pick = None
                self.handbacks.setdefault(item_id, str(exc))
                r['selection_error'] = str(exc)
        r['selected_key'] = pick if candidates else None
        if r['selected_key']:
            r['selection_reason'] = self.pick_reasons.get(item_id)
            r['reason_codes'] = r['reason_codes'] + ['agent_selected_closest']
        # One closest answer is output; the full merged pool stays available to the checker.
        r['retrieved_ranked_keys'] = [r['selected_key']] if r['selected_key'] else []
        for flag in ('required_route_unmatched', 'supply_role_relaxed') + STAND_IN_FLAGS:
            if estimate.get(flag):
                r['reason_codes'] = r['reason_codes'] + [flag]
        r['fallback_attempts'] = deepcopy(estimate.get('fallback_attempts', []))
        if candidates and r['selected_key'] is None:
            r['reason_codes'].append('no_explicit_model_selection')
        r.update(agent_exclusions=deepcopy(exclusions), estimate_status=estimate['status'],
                 confidence='low' if r['high_uncertainty'] else 'medium',
                 handback_reason=self.handbacks.get(item_id, 'proxy_estimated'),
                 assumptions=['B3-trim interval describes candidate dispersion, not statistical confidence.'])
        if (card.get('catalogue_mapping') or format_failed) and not r.get('selected_key'):
            self._apply_evidence(card, r, checkpoint_first=format_failed)
        return self._remember(card, r, 'retrieval')

    def _comparative_violations(self, findings, records, round_number):
        by_item = {r['item_id']: r for r in records}
        verified = []
        for finding in findings:
            if not isinstance(finding, dict) or not isinstance(finding.get('code'), str):
                continue
            item = finding.get('item_id')
            if not isinstance(item, str) or item not in by_item:
                continue
            current = by_item[item]
            proposed = finding.get('better_candidate_key')
            candidate = next((r for r in current.get('selection_candidates', ())
                              if r.get('key') == proposed), {}) if isinstance(proposed, str) and proposed else {}
            previous = proxy_estimator.product_name(current['selected_record'])
            alternative = proxy_estimator.product_name(candidate)
            supported = bool(previous and alternative and alternative != previous
                             and proposed != current.get('selected_key'))
            severity = finding.get('severity')
            if severity not in ('low', 'medium', 'high'):
                severity = 'low'
            if severity in ('high', 'medium') and not supported:
                self.trace[item].append({'name': 'checker_evidence_downgrade', 'result': {
                    'round': round_number, 'code': finding['code'], 'reported_severity': severity,
                    'proposed_key': proposed, 'reason': 'missing_or_outside_pool' if not candidate
                    else 'same_or_unidentified_reference_product'}})
                severity = 'low'
            verified.append(dict(item_id=item, code=finding['code'], severity=severity,
                                 better_candidate_key=proposed if supported else None))
        return verified

    async def _checker(self, records, round_number):
        # The reviewer sees the selection rationale and the actual comparison pool.
        keys = ('item_id', 'route', 'decision', 'selected_key', 'ef_point', 'ef_interval',
                'high_uncertainty', 'confidence', 'topk', 'conversion', 'agent_exclusions',
                'reason', 'selection_reason', 'estimate_status', 'external_factor', 'assumptions', 'selection_candidates')
        public = [{k: deepcopy(r[k]) for k in keys if k in r} for r in records]
        for r in public:
            r['usage'] = dict(self.budget.items[r['item_id']])
            selected = self.reads[r['item_id']].get(r.get('selected_key')) or next(
                (x for x in r.get('selection_candidates', r.get('topk', [])) if x['key'] == r.get('selected_key')), {})
            r['selected_record'] = {k: selected[k] for k in
                ('key', 'name', 'reference_product', 'geography', 'unit', 'activity_type', 'technology',
                 'product_information', 'product_comment') if k in selected}
            r['selected_record'] = proxy_estimator.mark_forming_service(r['selected_record'])
        gates = dict(GATES, batch_size=self.config.batch_size,
                     parallel_workers=self.config.max_parallel_workers,
                     resource_ceiling=dict(self.budget.ceiling))
        if self.config.proxy_fallback:
            gates['exclusion_reasons'] = sorted(EXCLUSIONS_V22)
        ids = [r['item_id'] for r in records]
        cards = [c for c in self.cards if c['item_id'] in ids]
        try:
            reply = await self._model('checker', ids, {'cards': cards, 'records': public, 'gate_table': gates})
            if not isinstance(reply, dict) or not isinstance(reply.get('violations'), list):
                raise ContractError('invalid_checker_response')
            violations = self._comparative_violations(reply['violations'], public, round_number)
        except (StructuredOutputError, Handback, ContractError, TypeError, KeyError, TimeoutError) as exc:
            violations = [dict(item_id=i, code='checker_unavailable:' + str(exc), severity='low',
                               better_candidate_key=None) for i in ids]
        for r in records:
            r['checker'] = {'rounds': round_number, 'violations': [v for v in violations if v['item_id'] == r['item_id']]}
        return violations

    async def _repair_record(self, card, draft, issues):
        item = card['item_id']
        key = draft['selected_key']
        pool = {r['key']: r for r in draft.get('selection_candidates', ())}
        initial = self.reads[item].get(key) or pool[key]
        # A read row can contain full exchanges. Pass just its identity for comparison.
        initial_choice = {k: initial[k] for k in ('name', 'geography', 'unit') if k in initial}
        initial_choice.update(selected_key=key, reference_product=initial.get('reference_product') or initial.get('product'),
                              selection_reason=draft.get('selection_reason'))
        pool.setdefault(key, dict(initial_choice, key=key))
        recommended = list(dict.fromkeys(v['better_candidate_key'] for v in issues))
        repair = dict(violations=issues, initial_choice=initial_choice, draft=draft,
                      original_pool=list(pool.values()), recommended_records=[pool[k] for k in recommended])
        try:
            response = await self._retrieve_batch([card], repair=repair)
            updated = response.get(item)
            if not updated or not updated.get('selected_key'):
                raise ContractError('empty_repair_choice')
            chosen = updated['selected_key']
            event = 'repair_initial_confirmed' if chosen == key else 'repair_choice_adopted'
            self.trace[item].append({'name': event, 'result': {
                'initial_key': key, 'selected_key': chosen, 'model_key': chosen, 'recommended_keys': recommended}})
            return self._remember(card, updated, 'retrieval')
        except (StructuredOutputError, Handback, TimeoutError, ValueError, LookupError, TypeError,
                AttributeError, OSError, ImportError) as exc:
            restored = dict(deepcopy(draft), fallback_stage=1)
            self.trace[item].append({'name': 'repair_initial_restored', 'result': {
                'selected_key': key, 'fallback_stage': 1, 'reason': str(exc)}})
            return self._remember(card, restored, 'retrieval')

    async def answer_question(self, question_id, text, *, resource_ceiling, output_dir=None,
                              task_mode='unspecified', constraints='', inventory_unit=None, row_constraints=None):
        """The whole task on one free-text question: read it, search this agent's library, rank, pick one record.

        Returns (answer, result); answer is {activity_name, reference_product, geography, unit} copied from
        the selected record of the library, or None when the agent selects nothing.
        """
        if not self.config.read_question:
            raise ValueError('answer_question needs read_question')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Nonempty question text required')
        self._free_text = {question_id}
        if task_mode not in ('exact', 'rough', 'unspecified'):
            raise ValueError('Unknown task mode: ' + str(task_mode))
        result = await self.run({'case_id': question_id, 'resource_ceiling': resource_ceiling,
                                 'requirements': [{'item_id': question_id, 'name_raw': text,
                                                    'original_question': text, 'catalogue_mapping': True,
                                                    'task_mode': task_mode, 'protocol_constraints': constraints, 'inventory_unit': inventory_unit,
                                                    'row_constraints': row_constraints or {}}]}, output_dir=output_dir)
        key, answer = result['item_records'][0]['selected_key'], None
        if key and self.db is not None:
            row = self.reads[question_id].get(key) or await asyncio.to_thread(self.db.read, key)
            answer = {'activity_name': row['name'], 'reference_product': row['reference_product'],
                      'geography': row['geography'], 'unit': row['unit']}
            answer = {field: answer[field] for field in getattr(self.db, 'submission_fields', answer)}
        result['answer'] = answer
        if self._output_dir is not None:
            (self._output_dir / 'answer.json').write_text(json.dumps(answer, ensure_ascii=False, indent=2), encoding='utf8')
        return answer, result

    async def run(self, public_input, *, output_dir=None):
        if self._used:
            raise ValueError('One pipeline instance per question; no implicit resume/retry')
        self._used = True
        if output_dir is not None:
            output_dir = safe_path(output_dir)
            if output_dir.exists():
                raise FileExistsError(output_dir)
        if getattr(self.llm, 'is_mock', False) is not True and output_dir is None:
            raise ValueError('Paid runs require an output directory for reservation persistence')
        self._public_input = deepcopy(public_input)
        result = None
        try:
            result = await self._run(public_input, output_dir=output_dir)
            return result
        except BaseException as exc:
            if self._output_dir is not None and hasattr(self, 'budget'):
                manifest = self._manifest(public_input, [])
                manifest.update(status='incomplete', fatal_error=type(exc).__name__)
                (self._output_dir / 'run_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
            raise
        finally:
            if self.memory is not None:
                archive = self.memory.archive_and_clear()
                self.memory = None
                if result is not None:
                    result['memory_archive'] = archive
                if self._output_dir is not None:
                    (self._output_dir / 'memory_archive.json').write_text(json.dumps(archive, ensure_ascii=False, indent=2), encoding='utf8')

    async def _run(self, public_input, *, output_dir):
        self.case_id = public_input['case_id']
        raw_cards = public_input.get('requirements', public_input.get('fixed_lci_demand', {}).get('items'))
        if not isinstance(raw_cards, list) or not raw_cards:
            raise ValueError('Provide explicit public requirements (or fixed_lci_demand.items); no workbook loader')
        ids = [c.get('item_id') for c in raw_cards]
        if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError('Unique, nonempty item IDs required')
        self.budget = BudgetGate(self.config, public_input['resource_ceiling'], ids)
        self.trace, self.reads, self.fetched = defaultdict(list), defaultdict(dict), defaultdict(dict)
        self.handbacks, self.picks = {}, {}
        self.semaphore = asyncio.Semaphore(self.config.max_parallel_workers)
        self.cards = []
        invalid_ids = set()
        for c in raw_cards:
            try:
                self.cards.append(normalize_card(c))
            except (ContractError, TypeError):
                invalid_ids.add(c['item_id'])
                self.cards.append({'item_id': c['item_id'], 'name_en': '', 'unknown_fields': ['invalid_card']})
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=False)
            self._output_dir = output_dir
        if self.config.memory_public or self.config.memory_related:
            self.memory = MappingMemory(self.case_id, self.cards, public=self.config.memory_public,
                                        related=self.config.memory_related)
        if getattr(self.llm, 'is_mock', False) is not True:
            try:
                await self.llm.prepare()
                self.budget.quote = self.llm.quote
            except Exception as exc:
                self.budget.stop_reason = 'model_preflight_unavailable:' + type(exc).__name__
                self.preflight_error = exception_details(exc)
                print('model endpoint preflight failed ' + json.dumps(self.preflight_error, ensure_ascii=False), flush=True)
        if self._free_text and self.db is None:
            self.db = MappingTrialTools()
        confirmed, sql_tried = {}, set()
        for card in self.cards:
            item = card['item_id']
            if item not in self._free_text or item in invalid_ids or not hasattr(self.db, 'sql_catalogue'):
                continue
            sql_tried.add(item)
            key = await find_exact(self, card)
            if key is None:
                card['task_mode'] = 'rough'
                continue
            row = await self._tool(item, 'read', {'key': key})
            confirmed[item] = self._direct(card, row, 'exact', 'T0', ['identity_match'], sql_confirmed=True)
        missing = [c for c in self.cards if c['item_id'] not in confirmed and c.get('name_raw') and c['item_id'] not in invalid_ids
                   and (not c['name_en'] or self.config.extract_constraints)]
        attempts = 2 if self.config.lenient_contracts else 1
        read_rows = {}
        while missing and attempts:
            attempts -= 1
            try:
                reply = await self._model('main', [c['item_id'] for c in missing], {'cards': missing, 'tools': []})
                rows = reply.get('names', [])
                if self.config.lenient_contracts:
                    rows = reply.get('names') or reply.get('cards') or reply.get('results') or (
                        [reply] if 'name_en' in reply else [])
                    if isinstance(rows, dict):
                        rows = [rows]
                    if len(missing) == 1 and len(rows) == 1 and isinstance(rows[0], dict):
                        rows[0].setdefault('item_id', missing[0]['item_id'])
                names = {x['item_id']: x for x in rows if isinstance(x, dict)
                         and isinstance(x.get('item_id'), str) and isinstance(x.get('name_en'), str)}
                read_rows.update({i: x for i, x in names.items() if i in self._free_text and i not in read_rows})
                for c in missing:
                    row = names.get(c['item_id'], {})
                    if self.config.lenient_contracts and not row.get('name_en', '').isascii():
                        row = {}  # an untranslated name is not an English name
                    if row.get('name_en') and not c['name_en']:
                        c['name_en'] = row['name_en']
                        c['unknown_fields'] = [x for x in c['unknown_fields'] if x != 'name_en']
                    if self.config.extract_constraints:
                        for field in ('identity_terms', 'material_function_terms', 'required_route_terms', 'excluded_route_terms',
                                      'core_entity_terms', 'parent_system_terms', 'generic_proxy_terms'):
                            terms = row.get(field)
                            if isinstance(terms, list) and all(isinstance(t, str) for t in terms) and not c.get(field):
                                c[field] = [t.strip() for t in terms if t.strip()][:6]
                        if row.get('supply_role') in ('market', 'production') and not c.get('supply_role'):
                            c['supply_role'] = row['supply_role']
                    if self.config.proxy_fallback and isinstance(row.get('proxy_terms'), list):
                        c['proxy_terms'] = [t.strip() for t in row['proxy_terms'] if isinstance(t, str) and t.strip()][:6]
                if self.memory is not None:
                    self.memory.cards.update({c['item_id']: deepcopy(c) for c in missing})
                    self.memory.manager.shared.set_fact('task_card', 'requirements', deepcopy(self.cards), by='main')
            except (Handback, TypeError, KeyError, AttributeError):
                pass
            # Only cards still lacking an English name get the second attempt.
            missing = [c for c in missing if not c['name_en']]
        for c in self.cards:
            if c['item_id'] in self._free_text and c['item_id'] not in invalid_ids and c['item_id'] not in confirmed:
                read_fields(c, read_rows.get(c['item_id'], {}))
        if self.config.extract_constraints:
            for c in self.cards:
                # Without explicit identity terms the short English name itself identifies the substance.
                if not c.get('identity_terms') and c.get('name_en') and len(c['name_en'].split()) <= 4:
                    c['identity_terms'] = [c['name_en']]
                if self.config.proxy_fallback:
                    c['proxy_fallback'] = True
        if self.db is None:
            try:
                self.db = MappingTrialTools()
            except (ImportError, FileNotFoundError):
                self.db = None  # Explicit dependency placeholder; B3 remains usable.
                for item_id in ids:
                    self.handbacks[item_id] = 'mapping_trial_tools_unavailable'
        records, pending = dict(confirmed), []
        for c in self.cards:
            if c['item_id'] in confirmed:
                continue
            try:
                valid = c['item_id'] not in invalid_ids and RequirementCard.from_mapping(c).validate()['status'] == 'valid'
            except (ValueError, TypeError):
                valid = False
            if not valid:
                r = empty_record(c['item_id'])
                r.update(route='validation', decision='defer', reason='requirement_ambiguous',
                         estimate_status='requirement_ambiguous', handback_reason='requirement_ambiguous')
                records[c['item_id']] = r
                self._remember(c, r)
                continue
            hit = await self._fast(c) if self.db is not None and c['item_id'] not in sql_tried else None
            if hit:
                records[c['item_id']] = hit
            else:
                if c.get('catalogue_mapping') and c.get('task_mode') == 'unspecified':
                    c['task_mode'] = 'rough'
                pending.append(c)
        groups = defaultdict(list)
        for c in pending:
            groups[c['category']].append(c)
        batches = [g[n:n+self.config.batch_size] for g in groups.values() for n in range(0, len(g), self.config.batch_size)]
        outcomes = await asyncio.gather(*(self._retrieve_batch(b) for b in batches)) if self.db is not None else []
        decisions = {i: r for outcome in outcomes for i, r in outcome.items()}
        for c in pending:
            i = c['item_id']
            r = decisions.get(i)
            # W is entered only on an explicit none verdict, never on budget/error handback.
            if r is None and i in decisions and not (c.get('catalogue_mapping') and c.get('task_mode') == 'rough'):
                r = await self._external(c)
            records[i] = r if r is not None else await self._proxy(c)
        ordered = [records[i] for i in ids]
        self.initial_choices.update({r['item_id']: r['selected_key'] for r in ordered if r.get('selected_key')})
        self._checkpoint()
        initial = deepcopy(ordered)
        needs_checker = [r for r in ordered if r['item_id'] not in confirmed]
        violations = await self._checker(needs_checker, 1) if needs_checker else []
        self._remember_issues(violations)
        repair_ids = {v['item_id'] for v in violations if v['severity'] in ('medium', 'high')}
        repair_cards = [c for c in self.cards if c['item_id'] in repair_ids and records[c['item_id']]['decision'] != 'defer']
        for c in repair_cards:
            issues = [v for v in violations if v['item_id'] == c['item_id'] and v['severity'] in ('medium', 'high')]
            if any(v['severity'] == 'high' for v in issues):
                self.budget.begin_repair(c['item_id'])
            records[c['item_id']] = await self._repair_record(c, records[c['item_id']], issues)
        if repair_cards:
            ordered = [records[i] for i in ids]
            final_violations = await self._checker([records[c['item_id']] for c in repair_cards], 2)
            self._remember_issues(final_violations)
        for before, after in zip(initial, ordered):
            if before['item_id'] not in repair_ids:
                comparable = lambda r: {k: v for k, v in r.items() if k not in {'checker', 'usage'}}
                if comparable(before) != comparable(after):
                    raise ContractError('repair_changed_unrelated_item')
        for r in ordered:
            r['usage'] = dict(self.budget.items[r['item_id']])
            validate_record(r)
        result = {'item_records': ordered, 'submission': self._submission(ordered),
                  'run_manifest': self._manifest(public_input, ordered), 'requirement_cards': self.cards,
                  'initial_records': initial, 'checker_initial_violations': violations}
        if output_dir is not None:
            self._write(output_dir, result, owned=True)
        return result

    def _submission(self, records):
        items = []
        limit = min(10, int(self.budget.ceiling['ranked_keys']))
        for r in records:
            ranked = r.get('retrieved_ranked_keys', [])[:limit]
            selected = r['selected_key']
            if selected and selected not in ranked:
                raise ContractError('submission_selected_key_not_locked')
            items.append(dict(item_id=r['item_id'], retrieved_ranked_keys=ranked,
                              decision='direct' if r['decision'] in {'exact', 'acceptable_variant'} else 'defer' if r['decision'] == 'defer' else 'proxy',
                              selected_key=selected, candidate_proposals=[], reference_quantity=None,
                              conditions=r['assumptions'], evidence=[{'record_key': selected, 'source_locator': r['external_factor']['url'], 'source_kind': 'external_factor'}] if 'external_factor' in r else [{'record_key': selected, 'source_locator': 'proxy_estimator.estimate:topk' if r['route'] == 'B3-trim' else 'mapping_trial_tools:read'}] if selected else [],
                              defer_reason=r['reason'] if r['decision'] == 'defer' else None,
                              search_trace=self.trace[r['item_id']], ef_point=r['ef_point'], ef_interval=r['ef_interval']))
        envelope = {'case_id': self.case_id, 'condition': self.config.condition, 'items': items,
                    'external_factors': {r['selected_key']: r['external_factor'] for r in records if 'external_factor' in r}}
        # The current development preview has one requirement per case and uses
        # these fields at the top level. Multi-item cases retain the items array.
        if len(items) == 1:
            envelope.update(items[0])
        return envelope

    def _manifest(self, public_input, records):
        b = self.budget
        source_root = Path(__file__).resolve().parents[1]
        sources = ('agents/mapping_proxy_agent.py', 'agents/prompts_mapping.py',
                   'agents/mapping_memory.py', 'agents/mapping_chat.py', 'agents/mapping_client.py',
                   'agents/mapping_sql_exact.py', 'tools/mapping_sql_catalogue.py',
                   'agents/memory/hierarchical.py',
                   'tools/mapping_tools.py', 'tools/proxy_estimator.py', 'tools/mapping_text.py',
                   'tools/requirement_card.py',
                   'configs/mapping_proxy.yaml')
        code_hashes = {p: hashlib.sha256((source_root / p).read_bytes()).hexdigest() for p in sources}
        failures = [{'item_id': r['item_id'], 'estimate_status': r['estimate_status'],
                     'handback_reason': r['handback_reason'], 'violations': r['checker']['violations']}
                    for r in records if [v for v in r['checker']['violations'] if v['severity'] != 'low' or not self.config.lenient_contracts]
                    or r['estimate_status'] in {'dependency_unavailable', 'pending'}]
        return dict(schema_version=VERSION, run_id=self.run_id, case_id=self.case_id,
                    created_at=datetime.now(timezone.utc).isoformat(), purpose='mock_contract_validation' if getattr(self.llm, 'is_mock', False) else 'live_mapping',
                    condition=self.config.condition, config=asdict(self.config), resource_ceiling=b.ceiling,
                    public_input_hash=digest(public_input), requirement_cards_hash=digest(self.cards),
                    code_hashes=code_hashes, snapshot_id=public_input.get('snapshot_id'),
                    prompt_hashes={k: digest(v) for k, v in prompts_for(self.config, self.cards).items()},
                    a7_contract='v2_reservation_and_manifest_only', requested_model=getattr(self.llm, 'model_id', 'mock'), provider=getattr(self.llm, 'provider', 'mock'),
                    paid_approved=self.config.paid_approved,
                    price_quote=asdict(b.quote) if b.quote else None,
                    product_name_strategies_enabled=False,
                    memory_layers={'public': self.config.memory_public, 'related': self.config.memory_related,
                                   'checker_access': False, 'archive': 'memory_archive.json' if self.memory else None},
                    cache_status='not_used', automatic_retries=len(self.format_recoveries),
                    format_recoveries=deepcopy(self.format_recoveries), calls=b.calls,
                    usage=dict(sql_query_calls=sum(v['sql_query_calls'] for v in b.items.values()),
                               search_calls=b.search_calls, read_calls=b.read_calls,
                               input_tokens=b.input_tokens, output_tokens=b.output_tokens, model_calls=b.model_calls,
                               estimated_input_tokens=b.estimated_input_tokens, estimated_output_tokens=b.estimated_output_tokens),
                    repair_allowances=deepcopy(b.repair_allowances),
                    budget=dict(approved_usd=self.config.max_cost_usd, settled_usd=b.settled_usd,
                                unknown_reserved_usd=sum(b.cost_reservations.values()) + b.estimated_usd,
                                completed_unknown_cost_estimate_usd=b.estimated_usd,
                                completed_unknown_token_estimate=b.estimated_input_tokens + b.estimated_output_tokens,
                                completed_unresolved_calls=b.unresolved_calls,
                                reservations={k: dict(tokens=v, usd=b.cost_reservations[k],
                                                      **b.reservation_details.get(k, {})) for k, v in b.reservations.items()},
                                unknown_reserved_tokens=sum(b.reservations.values()), warnings=sorted(set(b.warnings))),
                    elapsed_seconds=time.monotonic()-b.start,
                    deterministic_proxy_estimator_calls=b.proxy_estimator_calls,
                    failures=failures,
                    preflight_error=getattr(self, 'preflight_error', None),
                    stop_reason=b.stop_reason,
                    status='incomplete' if b.reservations or failures or b.stop_reason else 'completed',
                    limitations=['No scientific efficacy claim.', 'Accounting uses v2 reservations and run_manifest; no separate shared ledger.'])

    @staticmethod
    def _write(output_dir, result, *, owned=False):
        root = safe_path(output_dir)
        if not owned:
            root.mkdir(parents=True, exist_ok=False)  # Never overwrite a prior run.
        with (root / 'item_records.jsonl').open('x', encoding='utf8') as f:
            for row in result['item_records']:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        for name in ('submission', 'run_manifest', 'requirement_cards', 'initial_records', 'checker_initial_violations'):
            (root / (name + '.json')).write_text(json.dumps(result[name], ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


async def run_from_state(state):
    """Explicit switch adapter; dependencies are host objects, never model inputs."""
    deps = state.get('mapping_v2_dependencies') or {}
    runner = MappingProxyAgent(**deps)
    return await runner.run(state['factor_matching_input'], output_dir=state.get('mapping_v2_output_dir'))
