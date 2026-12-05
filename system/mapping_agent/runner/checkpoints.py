"""Plain JSON checkpoints and channel diagnostics; never consult answer keys."""
import json
import re
from pathlib import Path


def fatal_status(error):
    if isinstance(error, dict):
        for key, value in error.items():
            if key in {'statusCode', 'http_status', 'status_code', 'status', 'code'} and str(value) in {'401', '402', '403'}:
                return int(value)
            found = fatal_status(value)
            if found is not None:
                return found
    elif isinstance(error, list):
        for value in error:
            found = fatal_status(value)
            if found is not None:
                return found
    return None


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    pending.replace(path)


def predictions(directory):
    path = directory / 'predictions.jsonl'
    rows = {}
    if path.exists():
        lines = path.read_text(encoding='utf-8').splitlines()
        for n, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if n != len(lines) - 1:
                    raise
                # Older versions appended results: preserve a torn final line
                # as evidence, then recover the saved attempt or redo unfinished work.
                save(directory / 'prediction_recovery.json', {'incomplete_final_line': line, 'line': n + 1})
                continue
            rows.setdefault(row['question_id'], row)
    return rows


def save_predictions(directory, rows):
    path = directory / 'predictions.jsonl'
    pending = path.with_name('predictions.jsonl.pending')
    pending.write_text(''.join(json.dumps(v, ensure_ascii=False) + '\n' for v in rows.values()), encoding='utf-8')
    pending.replace(path)


def attempt_records(directory):
    rows = []
    for folder in sorted(directory.glob('attempt_*')):
        if not folder.name.removeprefix('attempt_').isdigit():
            continue
        result = read(folder / 'result.json')
        if result is not None:
            rows.append({'attempt': int(folder.name.removeprefix('attempt_')), 'directory': str(folder),
                         'submitted': result.get('output') is not None, 'error': result.get('error'), 'result': result})
    return rows


def error_evidence(result):
    evidence = [result.get('error')]
    for row in (result.get('diagnostics') or {}).get('rows', []):
        evidence.extend(a.get('details') for a in row.get('alerts', [])
                        if a.get('type') in {'model_call_error', 'question_error', 'preflight_error'})
    return evidence


def billing_error(error):
    """Detect provider payment refusals in error fields, never in model answers."""
    if isinstance(error, (tuple, list)):
        return any(billing_error(item) for item in error)
    if isinstance(error, dict):
        for key, value in error.items():
            if key in {'http_status', 'status_code', 'statusCode', 'status', 'code'} and str(value) == '402':
                return True
            if key in {'error', 'message', 'detail', 'details', 'type', 'code', 'body'} and billing_error(value):
                return True
        return False
    if not isinstance(error, str):
        return False
    return bool(re.search(r'insufficient[ _-]+(?:account[ _-]+)?(?:balance|funds|credits?|quota)'
                          r'|(?:balance|credit balance) (?:is |was )?(?:insufficient|too low|exhausted)'
                          r'|payment[ _-]+required|billing_hard_limit_reached|余额不足|欠费', error, re.I))


def billing_refusal(result):
    return result.get('output') in (None, '') and billing_error(error_evidence(result))


def first_answering_attempt(directory):
    folders = sorted((p for p in directory.glob('attempt_*') if p.name[8:].isdigit()),
                     key=lambda p: int(p.name[8:]))
    for number, folder in enumerate(folders, start=1):
        if int(folder.name[8:]) != number:
            return directory / f'attempt_{number:02d}', None
        result = read(folder / 'result.json')
        if result is None or not billing_refusal(result):
            return folder, result
    return None, None


def eligible_dispatch_number(directory):
    number = 1
    while (directory / f'attempt_{number:02d}').is_dir():
        result = read(directory / f'attempt_{number:02d}' / 'result.json')
        if result is None or not billing_refusal(result):
            return None
        number += 1
    return number


def fatal_channel(result):
    return fatal_status(error_evidence(result))


def channel_failure(result):
    """Distinguish infrastructure failures from bad answers/format/context limits."""
    statuses = {'401','402','403','408','429'}
    network_types = {'ConnectError', 'ConnectTimeout', 'ReadTimeout', 'WriteTimeout',
                     'PoolTimeout', 'ReadError', 'WriteError', 'RemoteProtocolError',
                     'NetworkError', 'TransportError', 'TimeoutException', 'TimeoutError', 'ConnectionError',
                     'ConnectionResetError', 'ConnectionAbortedError', 'BrokenPipeError', 'ConnectNetworkError', 'URLError'}
    def visit(value):
        if isinstance(value, dict):
            if value.get('transport_error') is True:
                return True
            if value.get('exception') in network_types or value.get('type') in network_types:
                return True
            for key in ('http_status', 'statusCode', 'status_code', 'status', 'code'):
                status = str(value.get(key, ''))
                if status in statuses or (len(status)==3 and status.isdigit() and status.startswith('5')):
                    return True
            return any(visit(v) for v in value.values())
        return isinstance(value, list) and any(visit(v) for v in value)
    return visit(error_evidence(result))


def discard_failed_transport_content(result):
    # An upstream error body or partial response is not a model submission. Successful
    # requests with malformed model output continue through the ordinary scorer.
    if (result.get('output') not in (None, '') and isinstance(result.get('submitted_elapsed_seconds'), (int, float))
            and not question_deadline_expired(result)):
        return result
    temporary = channel_failure({'error':result.get('error')}) or (isinstance(result.get('error'),dict) and
                    result['error'].get('type') in {'question_timeout','attempt_timeout'})
    if not temporary or result.get('output') is None:
        return result
    from attempt import MAPPING_BENCHMARK
    import sys
    if str(MAPPING_BENCHMARK) not in sys.path:
        sys.path.insert(0, str(MAPPING_BENCHMARK))
    from score import parse, FIELDS
    parsed = parse(result['output'])
    if isinstance(parsed,dict) and all(isinstance(parsed.get(k),str) and parsed[k].strip() for k in FIELDS):
        return result
    return dict(result, transport_response=result['output'], output=None)


def timed_out(result):
    return result.get('output') is None and isinstance(result.get('error'), dict) and \
        result['error'].get('type') in {'question_timeout', 'attempt_timeout'}


def question_deadline_expired(result):
    """Only the question clock can expire an unanswered submission."""
    if billing_refusal(result):
        return False
    limit = result.get('question_timeout_seconds')
    submitted = result.get('submitted_elapsed_seconds')
    if (result.get('output') not in (None, '') and isinstance(submitted, (int, float))
            and isinstance(limit, (int, float)) and limit > 0):
        return submitted > limit
    error = result.get('error')
    clock_event = bool(result.get('recovered_at_deadline') or
                       (isinstance(error, dict) and error.get('type') in {'question_timeout','attempt_timeout'}))
    elapsed = result.get('elapsed_seconds')
    if isinstance(limit, (int, float)) and limit > 0 and isinstance(elapsed, (int, float)):
        if elapsed < limit or fatal_channel(result) is not None:
            return False
        return elapsed > limit or result.get('output') in (None, '') or clock_event
    return clock_event


def timed_sql_submission(result, directory):
    """A terminal SQL submission can precede the runner's bookkeeping."""
    trace = directory / 'sql_trace.jsonl'
    limit = result.get('question_timeout_seconds')
    if not limit or not trace.is_file() or not question_deadline_expired(result):
        return result
    choice = result.get('selected_key')
    submitted = None
    with trace.open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            stamp = event.get('elapsed_seconds')
            if not isinstance(stamp, (float,int)):
                continue
            if event.get('event') == 'model_response':
                submitted = None
                msg = event.get('message') or {}
                if msg.get('content') and msg['content'] == result.get('output'):
                    submitted = stamp
                for call in msg.get('tool_calls') or []:
                    fn = call.get('function') or {}
                    if fn.get('name') == 'submit_mapping' and choice:
                        try:
                            args = json.loads(fn.get('arguments',''))
                        except (ValueError, TypeError):
                            continue
                        if isinstance(args,dict) and args.get('record_key') == choice:
                            submitted = stamp
            if event.get('event') == 'end' and event.get('output') not in (None, ''):
                received = submitted if submitted is not None else stamp
                if received <= limit:
                    return dict(result, output=event['output'], submitted_elapsed_seconds=received)
    return result


def had_question_timeout(state, attempts):
    active = next((a for a in sorted(attempts, key=lambda a: a['attempt'])
                   if not billing_refusal(a['result'])), None)
    first = active['result'] if active else None
    if first is not None:
        if 'directory' in active:
            first = timed_sql_submission(first, Path(active['directory']))
        return question_deadline_expired(first)
    if attempts:
        return False
    if state.get('termination') in {'first_timeout_incorrect', 'timeout_no_submission'} or state.get('timeouts_observed', 0):
        return True
    return False


def elapsed_attempts(attempts):
    total = 0.0
    for row in attempts:
        seconds = row['result'].get('elapsed_seconds')
        if seconds is None:
            folder = Path(row['directory'])
            stat = folder.stat()
            seconds = (folder / 'result.json').stat().st_mtime - getattr(stat, 'st_birthtime', stat.st_mtime)
        total += max(0.0, seconds)
    return total


def public_attempts(attempts):
    return [{k: v for k, v in a.items() if k != 'result'} for a in attempts]
