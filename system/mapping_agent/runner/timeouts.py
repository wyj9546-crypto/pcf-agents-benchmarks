"""The result recorded when a mapping question runs out of time."""


def timeout_result(seconds):
    return {'output': None, 'error': {'type': 'question_timeout',
            'message': 'The question deadline expired.'},
            'question_timeout_seconds': seconds}
