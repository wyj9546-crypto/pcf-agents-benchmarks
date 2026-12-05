"""Answer one mapping question with the mapping agent and return its submission.

The end-to-end runner (system/run_system.py) calls `run_attempt` for every inventory row it turns into a question.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent  # system/mapping_agent: the agent's own packages (agents, tools, scripts)
REPO = AGENT.parents[1]
MAPPING_BENCHMARK = REPO / "benchmarks" / "mapping"  # its parser reads a submitted record
for path in (HERE, AGENT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from agents.llm_endpoints import mapping_model_id  # noqa: E402

QUESTION_TIMEOUT_SECONDS = 300
PER_QUESTION_USD = 1_000_000_000.0  # no spending cap per question
# Text sent to the model with every question (it says each question is answered once).
SINGLE_SCORE_NOTICE = '每题只算一次。'


async def run_attempt(bench, alias, question, attempt_dir, *, timeout_seconds=QUESTION_TIMEOUT_SECONDS):
    started = time.monotonic()
    from agents.mapping_proxy_agent import MappingV2Config
    from agents.mapping_client import mapping_llm
    from agents.mapping_chat import exception_details
    from scripts import mapping_runner as native
    config = MappingV2Config(condition='F', model_id=mapping_model_id(alias), paid_approved=True,
                             max_cost_usd=PER_QUESTION_USD, hide_values=True,
                             system_notice=SINGLE_SCORE_NOTICE, **native.SWITCHES)
    from diagnostics import ObservedLLM
    from generation_http import GenerationReadTimeout
    transport = GenerationReadTimeout(QUESTION_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds)
    client = mapping_llm(config.model_id, approved=True, transport_retries=5, transport=transport)
    llm = ObservedLLM(client, attempt_dir, question['prompt']).attach()
    error, result, submitted = None, None, None
    try:
        answer, result = await bench.run_question(question, llm=llm, config=config,
                                                 output_dir=attempt_dir / question['question_id'])
        if answer is not None:
            submitted = time.monotonic() - started
        native_status = result['run_manifest']['status']
    except Exception as exc:
        answer, native_status = None, 'error:' + type(exc).__name__
        error = exception_details(exc)
    if answer is None and transport.payment_status is not None:
        error = {'type': 'payment_required', 'http_status': transport.payment_status}
    item = {'question_id': question['question_id'], 'answered': answer is not None,
            'status': native_status, 'error_details': error}
    attempt_dir.mkdir(parents=True, exist_ok=True)
    diagnostics = report_diagnostics(attempt_dir, {'model_id': config.model_id, 'items': [item]})
    records = (result or {}).get('item_records', [])
    fallback = records[0].get('fallback_stage', 0) if records else 0
    return {'output': answer, 'submitted_elapsed_seconds': submitted,
            'native_status': native_status, 'error': error, 'fallback_stage': fallback,
            'diagnostics': diagnostics, 'confidence': None}


def report_diagnostics(directory, summary):
    """Report observed failures without changing predictions, scoring or control flow."""
    rows = []
    for item in summary['items']:
        qid = item['question_id']
        manifest_path = directory / qid / 'run_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
        alerts = []
        for call in manifest.get('calls', []):
            details = call.get('provider_details') or {}
            finish = details.get('finish_reason') or details.get('native_finish_reason')
            cap = details.get('requested_max_output_tokens')
            tokens = call.get('output_tokens')
            reasoning = (details.get('completion_tokens_details') or {}).get('reasoning_tokens')
            evidence = {'call_id': call.get('call_id'), 'role': call.get('role'),
                        'finish_reason': finish, 'output_tokens': tokens,
                        'reasoning_tokens': reasoning, 'requested_max_output_tokens': cap}
            if finish in {'length', 'max_tokens', 'max_output_tokens'}:
                alerts.append({'type': 'output_limit_hit', **evidence,
                               'json_parse_error': details.get('json_parse_error')})
            elif isinstance(cap, int) and isinstance(tokens, int) and tokens >= cap:
                alerts.append({'type': 'output_limit_suspected', **evidence})
            if details.get('json_parse_error'):
                alerts.append({'type': 'json_parse_error', **evidence,
                               'message': details['json_parse_error']})
            if call.get('status') == 'invalid_response':
                alerts.append({'type': 'invalid_response', **evidence})
            if call.get('status') == 'unknown_or_invalid':
                alerts.append({'type': 'model_call_error', 'call_id': call.get('call_id'),
                               'role': call.get('role'), 'error': call.get('error'),
                               'details': call.get('error_details')})
            for warning in call.get('accounting_warnings', []):
                alerts.append({'type': 'accounting_warning', 'reason': warning, **evidence,
                               'overrun_dimensions': call.get('overrun_dimensions', []),
                               'accounting_estimates': call.get('accounting_estimates'),
                               'reported_cost_usd': call.get('cost_usd')})
        if manifest.get('preflight_error'):
            alerts.append({'type': 'preflight_error', 'details': manifest['preflight_error']})
        if manifest.get('stop_reason'):
            alerts.append({'type': 'native_stop_reason', 'reason': manifest['stop_reason']})
        if item.get('error_details'):
            alerts.append({'type': 'question_error', 'details': item['error_details']})
        rows.append({'question_id': qid, 'submitted': item['answered'],
                     'native_status': item['status'], 'alerts': alerts})
        if alerts:
            print('diagnostic alert ' + qid + ': ' + json.dumps(alerts, ensure_ascii=False), flush=True)
    report = {'model_id': summary['model_id'], 'questions': len(rows),
              'questions_with_alerts': sum(bool(row['alerts']) for row in rows), 'rows': rows,
              'policy': 'Diagnostics only. Native fallback, predictions and scoring are unchanged.'}
    (directory / 'diagnostics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# Run diagnostics', '', 'Records failures and truncation only; fallbacks and answers are unchanged.', '',
             'Model: ' + summary['model_id'],
             'Questions with alerts: ' + str(report['questions_with_alerts']) + '/' + str(len(rows)), '',
             'A finish reason such as "length" means the output limit was reached; reaching the token cap alone is '
             'marked as suspected.', '',
             '```json', json.dumps(rows, ensure_ascii=False, indent=2), '```', '']
    (directory / 'diagnostics.md').write_text('\n'.join(lines), encoding='utf-8')
    return report
