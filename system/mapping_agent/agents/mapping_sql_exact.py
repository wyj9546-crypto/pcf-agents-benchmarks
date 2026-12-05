"""Model-directed exact lookup and evidence handoff on the currently visible SQL view."""
import asyncio
import json
import re
import sqlite3
import time

from tools.mapping_sql_catalogue import QUERY, without_values
from tools.requirement_card import unit_info


SQL_QUERY_LIMIT = 10
SQL_PREVIEW_LIMIT = 2
SUBMISSION_CORRECTION_LIMIT = 2
CONSTRAINT_ARGS = {'geography': 'explicit_geography', 'unit': 'explicit_unit', 'supply_role': 'explicit_supply_stage'}
SQL_EXACT_PROMPT = f"""You are an LCA mapper checking whether the requested inventory item itself exists in the visible SQLite table catalogue. Read the original question including its context. Write and refine your own queries with query_sql. You have up to {SQL_QUERY_LIMIT} successfully executed filtered queries or pages, including searches yielding zero matches. Rejected queries and execution errors do not count. Unfiltered table previews and their pages have a separate allowance of {SQL_PREVIEW_LIMIT}. Select record_key alongside product and relevant evidence. A query yielding one row or LIMIT 1 is not proof of identity. Inspect alternatives where necessary.
Use submit_exact only when an observed row represents the same requested product or activity and satisfies explicit material, technology, application and row constraints. Synonyms and different word order are fine. Read requirements in the language of the question. Declare the explicitly REQUIRED catalogue geography (as a catalogue code), reference unit and supply stage. Use null if unspecified. A supplier location, an inventory quantity unit, illustrative output codes or the wording of a candidate are not requirements. When only a product name is requested, activities delivering that identical product do not create ambiguity. For a row-level request, resolve distinct rows from public evidence.
If an exact item is unconfirmed, call use_proxy. Rank one to three relevant observed record keys as the best available proxies, highest first; use an empty list when no relevant row was observed. If a narrow record only represents a constituent or target substrate, or serves an incompatible process, do not recommend it as the sole preferred proxy. If you observed a general industrial class compatible in function or properties, include its key in top_proxy_keys for comparison in that case. Rows from an unfiltered table preview are handed over only if you explicitly nominate them. Supply other relevant keys and one short factual sentence naming the searches, the unresolved exact constraint, and the closest observed candidate by application or grade. This conclusion accompanies the records into the next stage. Use tools for your decision."""

SQL_EXACT_PROMPT += (' On pages with more than five rows long descriptions are previewed. '
                     'Request at most five rows per page for the complete text.')

KEY_LIST = {'type': 'array', 'items': {'type': 'string'}}
NULLABLE_TEXT = {'type': ['string', 'null']}


def terminal(name, description, properties):
    return {'type': 'function', 'function': {'name': name, 'description': description,
            'parameters': {'type': 'object', 'properties': properties,
                           'required': list(properties), 'additionalProperties': False}}}


SUBMIT = terminal('submit_exact', 'Confirm an observed exact row; declare only explicit row constraints.', {
    'record_key': {'type': 'string'}, 'explicit_geography': NULLABLE_TEXT, 'explicit_unit': NULLABLE_TEXT,
    'explicit_supply_stage': {'type': ['string', 'null'], 'enum': ['market', 'production', None]}})
PROXY = terminal('use_proxy', 'Hand over ranked observed proxy keys and a concise evidence conclusion.', {
    'candidate_keys': KEY_LIST, 'top_proxy_keys': dict(KEY_LIST, maxItems=3),
    'sql_handover_notes': {'type': 'string'}})
TOOLS = [QUERY, SUBMIT, PROXY]


def set_sql_messages(body, prompt, payload):
    body.pop('response_format', None)
    body['messages'] = [{'role': 'system', 'content': prompt}, *payload['messages']]
    if payload.get('format_repair'):
        body['messages'].append({'role': 'user', 'content':
            'The last reply did not contain a valid SQL tool action. Retry in this conversation '
            'using one available tool and all its required arguments.'})
    body['tools'] = payload.get('tools', TOOLS)


def sql_reply(message):
    if not isinstance(message, dict) or not isinstance(message.get('tool_calls'), list) or not message['tool_calls']:
        raise ValueError('Expected an SQL query, exact submission or proxy handoff tool call.')
    for call in message['tool_calls']:
        fn = call.get('function', {}) if isinstance(call, dict) else {}
        if (not isinstance(fn, dict) or fn.get('name') not in ('query_sql', 'submit_exact', 'use_proxy')
                or not isinstance(call.get('id'), str) or not call['id']
                or not isinstance(fn.get('arguments'), str) or not isinstance(json.loads(fn['arguments']), dict)):
            raise ValueError('Expected a named SQL tool, JSON object arguments and a tool call ID.')
    return {k: v for k, v in message.items()
            if k in {'role', 'content', 'tool_calls', 'reasoning_content', 'reasoning_details'}}


async def sql_turn(agent, item, history, tools, repairing):
    """Keep native tools and their messages on format retries; charge each request to the usual gate."""
    # The coordinator imports this module and owns the shared budget and provider error contract.
    from agents.mapping_proxy_agent import Handback, digest, prompts_for
    from agents.mapping_chat import exception_details

    payload = {'phase': 'sql_exact', 'messages': history, 'tools': tools}
    if repairing:
        payload['format_repair'] = True
    elif agent.memory is not None:
        payload['memory'] = agent.memory.context('sql_exact', [item])
    if agent.config.hide_values:
        payload = without_values(payload)
    budget = agent.budget
    call_id, cap = budget.reserve('sql_exact', payload)
    budget.reservation_details[call_id] = dict(role='sql_exact', item_ids=[item], user_prompt_hash=digest(payload))
    agent._checkpoint()
    try:
        response = await asyncio.wait_for(agent.llm.complete(
            role='sql_exact', system_prompt=prompts_for(agent.config, payload=payload)['sql_exact'],
            payload=payload, max_output_tokens=agent.config.max_output_tokens), timeout=budget.time_left())
        budget.settle(call_id, 'sql_exact', [item], response, cap, payload)
        budget.calls[-1].update(phase='sql_exact', format_repair=repairing)
    except Exception as exc:
        budget.record_failure(call_id, 'sql_exact', [item], cap, exc)
        print('模型调用异常 ' + json.dumps({'item_ids': [item], 'role': 'sql_exact', **exception_details(exc)},
                                         ensure_ascii=False), flush=True)
        raise Handback('model_failure:' + type(exc).__name__) from exc
    finally:
        agent._checkpoint()
    details = response.get('provider_details') or {}
    try:
        reply = sql_reply(response.get('content'))
    except (TypeError, ValueError) as exc:
        return None, call_id, details.get('json_parse_error') or str(exc), details.get('finish_reason')
    return reply, call_id, None, details.get('finish_reason')


ROW_FIELDS = {'key': ('record_key', 'activity_uuid_product_uuid'), 'name': ('activity_name', 'name'),
              'reference_product': ('reference_product', 'reference_product_name', 'product'),
              'geography': ('geography',), 'unit': ('unit',), 'activity_type': ('activity_type', 'special_activity_type'),
              'product_information': ('product_information',)}


def view_fields(catalogue):
    columns = [r[1] for r in catalogue.connection.execute('PRAGMA table_info(catalogue)')]
    available = {c.casefold().replace(' ', '_'): c for c in columns}
    fields = {name: next(available[a] for a in aliases if a in available)
              for name, aliases in ROW_FIELDS.items() if any(a in available for a in aliases)}
    return columns, fields


def observed_row(catalogue, fields, key):
    def identifier(name):
        return '"' + name.replace('"', '""') + '"'
    projection = ', '.join(identifier(c) for c in fields.values())
    statement = f'SELECT {projection} FROM catalogue WHERE {identifier(fields["key"])} = ?'
    row = catalogue.connection.execute(statement, (key,)).fetchone()
    return dict(zip(fields, row)) if row is not None else None


def row_conflict(row, constraints):
    for field in ('geography', 'unit'):
        expected = constraints.get(field)
        if field in row and expected:
            actual = str(row[field] or '').strip().casefold()
            expected = expected.strip().casefold()
            if expected != actual and not (field == 'unit' and unit_info(expected)
                                            and unit_info(expected) == unit_info(actual)):
                return field
    role = constraints.get('supply_role')
    if role and 'activity_type' in row:
        kind = str(row['activity_type'] or '').strip().casefold()
        if not kind or kind.startswith('market') != (role == 'market'):
            return 'supply_role'
    return None


def encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'))


def observed_keys(values, observed):
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(k for k in values if isinstance(k, str) and k in observed))


_SQL_TOKENS = re.compile(
    r"""--[^\n]*|/\*.*?(?:\*/|$)|'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]|[\w$]+|[^\s]""",
    re.DOTALL)


def has_search_predicate(sql):
    """Identify row filters for automatic handoff; the lookup itself stays unrestricted."""
    tokens = [t.casefold() for t in _SQL_TOKENS.findall(sql)
              if not t.startswith(('--', '/*'))]
    # A filtered scalar subquery in a SELECT list does not filter the outer rows.
    # Follow subqueries supplying FROM/JOIN and CTEs actually read by that query.
    def row_query(parts):
        outer, derived, ctes = [], [], {}
        pos = 0
        while pos < len(parts):
            token = parts[pos]
            if token == '(' and pos+1 < len(parts) and parts[pos+1] in {'select', 'with'}:
                end, depth = pos+1, 1
                while end < len(parts) and depth:
                    depth += (parts[end] == '(') - (parts[end] == ')')
                    end += 1
                if outer and outer[-1] in {'from', 'join'}:
                    derived.append(parts[pos+1:end-1])
                elif outer[:1] == ['with'] and len(outer) >= 2 and outer[-1] == 'as':
                    ctes[outer[-2]] = parts[pos+1:end-1]
                outer.append('()')
                pos = end
                continue
            outer.append(token)
            pos += 1
        for i, preceding in enumerate(outer[:-1]):
            if preceding in {'from', 'join'} and outer[i+1] in ctes:
                derived.append(ctes[outer[i+1]])
        return outer, derived

    outer, derived = row_query(tokens)
    boundaries = {'group', 'order', 'limit', 'offset', 'union', 'except', 'intersect',
                  'window', 'join', 'left', 'right', 'inner', 'cross', 'full', ';'}
    constants = {'and', 'or', 'not', 'null', 'true', 'false', 'is', 'in', 'like',
                 'glob', 'match', 'between', 'collate', 'escape', 'as'}
    def filtered(parts):
        for pos, token in enumerate(parts):
            if token == 'natural' and 'join' in parts[pos+1:pos+4]:
                return True
            if token not in {'where', 'having', 'on', 'using'}:
                continue
            for word in parts[pos+1:]:
                if word in boundaries:
                    break
                if word.startswith(('"', '`', '[')) or (word.isidentifier() and word not in constants):
                    return True
        return False

    return filtered(outer) or any(has_search_predicate(' '.join(query)) for query in derived)


async def find_exact(agent, card):
    from agents.mapping_proxy_agent import Handback

    item = card['item_id']
    observed, filtered_keys, leading, product_hits, searched = set(), set(), {}, {}, {}
    cursor_filters = {}
    previews_used = 0
    budget = agent.budget
    with agent.db.sql_catalogue(time.monotonic() + budget.time_left()) as catalogue:
        columns, fields = view_fields(catalogue)
        history = [{'role': 'user', 'content': card['original_question'] + '\n\nVisible table: catalogue. Fields: '
                    + ', '.join(columns) + '. The requested deliverable uses ' + ', '.join(agent.db.submission_fields) + '.'}]

        def finish(reason, keys=(), exact=None, top=(), notes='', constraints=None, source='model'):
            evidence = []
            if exact is None:
                for key in dict.fromkeys([*top, *keys, *leading]):
                    row = observed_row(catalogue, fields, key)
                    if row:
                        evidence.append(row)
                visible = {row['key'] for row in evidence}
                top = [key for key in top if key in visible]
                if not top and evidence:
                    top = [r['key'] for r in evidence[:3]]
                    source = 'observed_order'
                if not notes:
                    nearest = next((r['reference_product'] for r in evidence if r['key'] in top), None)
                    notes = ('SQL did not confirm an exact row after searching ' +
                             (', '.join(list(searched)[:SQL_QUERY_LIMIT]) or 'the visible catalogue') +
                             (f'; first available observation: {nearest}.' if nearest else '; no visible candidate key.'))
                card['sql_handover'] = {'top_proxy_keys': list(top), 'sql_handover_notes': notes,
                                        'recommendation_source': source}
                budget.begin_proxy(item)
            agent.trace[item].append({'name': 'sql_exact_decision', 'arguments': {}, 'result': {
                'outcome': 'exact' if exact else 'proxy', 'reason': reason, 'selected_key': exact,
                'records': evidence, 'product_hits': list(product_hits),
                'row_constraints': constraints or {}, 'view_columns': columns,
                'effective_queries_used': budget.items[item]['sql_query_calls'], 'previews_used': previews_used,
                **card.get('sql_handover', {})}})
            return exact

        terminal_feedback = False
        conflict_reason = None
        recovery = None
        correcting_submission = False
        submission_retries = 0
        while True:
            spent = budget.items[item]['sql_query_calls'] >= SQL_QUERY_LIMIT
            tools = [SUBMIT, PROXY] if spent else TOOLS
            try:
                reply, call_id, error, stop = await sql_turn(agent, item, history, tools, recovery is not None)
            except Handback as exc:
                if recovery is not None:
                    recovery['outcome'] = 'unrecovered'
                if str(exc) == 'model_budget':
                    return finish('model_budget_spent')
                raise
            if recovery is not None:
                recovery['retry_call_ids'].append(call_id)
            if error:
                if recovery is None:
                    recovery = dict(role='sql_exact', phase='sql_exact', item_ids=[item], original_call_id=call_id,
                                    finish_reason=stop, json_parse_error=error, retry_call_ids=[], outcome='pending')
                    agent.format_recoveries.append(recovery)
                if spent and recovery['retry_call_ids']:
                    recovery['outcome'] = 'unrecovered'
                    return finish('search_budget_spent')
                terminal_feedback = spent
                agent._checkpoint()
                continue
            if recovery is not None:
                recovery['outcome'] = 'recovered'
                recovery = None
            history.append(reply)
            # Multiple tool calls in one reply precede the next feedback the model can see.
            count_correction = correcting_submission
            gave_declaration_feedback = False
            for call in reply['tool_calls']:
                fn = call['function']
                args = json.loads(fn['arguments'])
                name = fn['name']
                if name == 'query_sql':
                    sql = args.get('sql')
                    cursor = args.get('cursor')
                    filtered = has_search_predicate(sql) if isinstance(sql, str) else None
                    if sql is None and isinstance(cursor, str):
                        filtered = cursor_filters.get(cursor)
                    charge = None
                    if budget.items[item]['sql_query_calls'] >= SQL_QUERY_LIMIT:
                        result = {'error': 'Effective search allowance spent. Use submit_exact or use_proxy.'}
                    elif filtered is False and previews_used >= SQL_PREVIEW_LIMIT:
                        result = {'error': 'Unfiltered preview allowance spent. Use a filtered query, submit_exact or use_proxy.'}
                    else:
                        try:
                            result = catalogue.query(**args)
                        except (ValueError, sqlite3.Error, TypeError) as exc:
                            result = {'error': str(exc)}
                    if 'error' not in result:
                        if filtered:
                            budget.sql_probe(item)
                            charge = 'effective'
                        else:
                            previews_used += 1
                            charge = 'preview'
                        if cursor is not None:
                            cursor_filters.pop(cursor, None)
                        if result.get('next_cursor') is not None:
                            cursor_filters[result['next_cursor']] = filtered
                    cols = [str(c).casefold() for c in result.get('columns', [])]
                    rows = result.get('rows', [])
                    id_col = next((cols.index(c) for c in (*ROW_FIELDS['key'], 'key') if c in cols), None)
                    keys = [r[id_col] for r in rows if id_col is not None and isinstance(r[id_col], str)]
                    observed.update(keys)
                    if charge == 'effective':
                        searched.update(dict.fromkeys(term.strip('%_ ') for term in
                                        re.findall(r"'((?:''|[^'])+)'", sql or '') if term.strip('%_ ')))
                        filtered_keys.update(keys)
                        leading.update(dict.fromkeys(keys[:5]))
                        for alias in ROW_FIELDS['reference_product']:
                            if alias in cols:
                                product_hits.update(dict.fromkeys(r[cols.index(alias)] for r in rows[:5]
                                                                   if isinstance(r[cols.index(alias)], str)))
                                break
                    agent.trace[item].append({'name': 'query_sql', 'arguments': args, 'result': {
                        'columns': cols, 'row_count': len(rows), 'first_keys': keys[:5] if charge == 'effective' else [],
                        'filtered_for_handover': charge == 'effective', 'quota_charge': charge,
                        'error': result.get('error'), 'next_cursor': result.get('next_cursor')}})
                elif name == 'submit_exact':
                    key = args.get('record_key')
                    row = observed_row(catalogue, fields, key) if isinstance(key, str) and key in observed else None
                    if count_correction:
                        submission_retries += 1
                        count_correction = False
                    missing = [arg for arg in CONSTRAINT_ARGS.values() if arg not in args]
                    invalid = [arg for arg in CONSTRAINT_ARGS.values()
                               if arg in args and args[arg] is not None and not isinstance(args[arg], str)]
                    if (args.get('explicit_supply_stage') not in ('market', 'production', None)
                            and 'explicit_supply_stage' not in invalid):
                        invalid.append('explicit_supply_stage')
                    if missing or invalid:
                        correcting_submission = gave_declaration_feedback = True
                        reason = 'missing_explicit_constraint_declaration' if missing else 'invalid_explicit_constraint_declaration'
                        result = {'error': 'Supply the missing or invalid fields and retry submit_exact, or call use_proxy. '
                                           'Use explicit null for unspecified constraints; supply stage is market or production.',
                                  'missing_fields': missing, 'invalid_fields': invalid}
                    elif row is None:
                        reason = 'unobserved_exact_record'
                        result = {'error': 'Select record_key in a query and submit an observed row, or call use_proxy.'}
                    else:
                        declared = {field: args[arg] for field, arg in CONSTRAINT_ARGS.items()}
                        declared.update(card.get('row_constraints') or {})
                        conflict = row_conflict(row, declared)
                        if not conflict:
                            return finish('confirmed_same_item', exact=key, constraints=declared)
                        reason = conflict_reason = 'explicit_' + conflict + '_mismatch'
                        result = {'error': f'Explicit {conflict} mismatch. Expected {declared[conflict]!r}. '
                                           'Check another row against the question, or call use_proxy.'}
                    if correcting_submission:
                        result['submission_retries_remaining'] = SUBMISSION_CORRECTION_LIMIT - submission_retries
                    agent.trace[item].append({'name': 'submit_exact_rejected', 'arguments': {'record_key': key},
                                              'result': result})
                    if correcting_submission and submission_retries >= SUBMISSION_CORRECTION_LIMIT:
                        return finish(reason)
                elif name == 'use_proxy':
                    keys = observed_keys(args.get('candidate_keys'), observed)
                    top = observed_keys(args.get('top_proxy_keys'), observed)[:3]
                    notes = args.get('sql_handover_notes')
                    if isinstance(notes, str) and notes.strip() and (top or not filtered_keys):
                        reason = conflict_reason or ('search_budget_spent' if spent else 'model_requested_proxy')
                        return finish(reason, keys, top=top, notes=notes.strip())
                    result = {'error': 'Provide one evidence sentence and 1–3 observed top_proxy_keys (empty only if none observed).'}
                else:
                    result = {'error': 'Query allowance spent or unavailable. Submit the exact row or use_proxy with the best observed keys and conclusion.'}
                history.append({'role': 'tool', 'tool_call_id': call['id'], 'content': encode(result)})
            if gave_declaration_feedback:
                terminal_feedback = False
            elif spent:
                if terminal_feedback:
                    explicit = args if name == 'use_proxy' else {}
                    return finish('handover_without_model_summary',
                                  observed_keys(explicit.get('candidate_keys'), observed),
                                  top=observed_keys(explicit.get('top_proxy_keys'), observed)[:3],
                                  source='model' if explicit.get('top_proxy_keys') else 'observed_order')
                terminal_feedback = True
            if budget.items[item]['sql_query_calls'] >= SQL_QUERY_LIMIT:
                history.append({'role': 'user', 'content': f'All {SQL_QUERY_LIMIT} effective SQL queries or pages have been used. Decide from their results now; for a proxy give ranked keys and your one-sentence conclusion.'})
