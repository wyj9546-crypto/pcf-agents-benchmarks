"""Hand one mapping question to the mapping agent on the ecoinvent 3.7 library.

The agent does the whole task itself: it is handed the question text, reads it, searches the library with its own
tools, ranks what it finds and returns one record. This module only prepares the question, sets up the library
tools (the index and features built by setup/build_data.py) and starts a fresh agent per question.
Used by system/run_system.py through runner/attempt.py.
"""
from __future__ import annotations

from functools import partial
import json
import re
from pathlib import Path
import sys

ROOT = Path(__file__).absolute().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.mapping_proxy_agent import MappingProxyAgent
from tools import proxy_estimator
from tools.mapping_tools import MappingTrialTools

CEILING = dict(search_calls=6, read_calls=10, search_page_limit=10, ranked_keys=10, wall_clock_seconds=600)
SWITCHES = dict(extract_constraints=True, lenient_contracts=True, proxy_fallback=True, strict_fast_path=True,
                read_question=True)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def explicit_row_constraints(question):
    """Named lookup fields supplied in the public row-level task."""
    if 'geography' not in question.get('submission_fields', ()):
        return {}
    labels = (('geography', '查询地域'), ('unit', '库记录参考单位'), ('supply_role', '数据环节'))
    result = {}
    for field, label in labels:
        match = re.search(label + r'[：:]\s*([^。；;\n]+)', question['prompt'])
        if match:
            result[field] = match.group(1).strip()
    if 'supply_role' in result:
        role = {'市场供应': 'market', '生产或执行活动': 'production'}.get(result.pop('supply_role'))
        if role:
            result['supply_role'] = role
    return result


class Library:
    """One copy of the ecoinvent library: the agent's database tools and its estimator, both on that copy."""

    def __init__(self, index=None, features=None, allowed_products=None, **tool_options):
        self.index, self.features = index, features
        self.db = MappingTrialTools(index_path=index, allowed_products=allowed_products,
                                    features_path=features, **tool_options)
        self.estimator = partial(proxy_estimator.estimate, source=index, features=features,
                                 allowed_products=allowed_products)



class Benchmark:
    """The questions of one folder (questions.jsonl) and the library they are answered on."""

    def __init__(self, directory, *, question_protocol=None):
        directory = Path(directory)
        if question_protocol is None:
            from scripts.mapping_protocol import prepare_question
            question_protocol = prepare_question
        self.question_protocol = question_protocol
        self.questions = jsonl(directory / 'questions.jsonl')
        self.original = Library()

    def library(self, question_id):
        return self.original

    async def run_question(self, question, *, llm, config, output_dir=None):
        """Hand the question text to a fresh agent on the right library; return (answer, result)."""
        if 'protocol_constraints' not in question:
            question = self.question_protocol(question)
        library = self.library(question['question_id'])
        agent = MappingProxyAgent(llm=llm, config=config, db=library.db, estimator=library.estimator)
        return await agent.answer_question(question['question_id'], question['prompt'],
                                           task_mode=question['task_mode'], constraints=question['protocol_constraints'],
                                           inventory_unit=question.get('inventory_unit'),
                                           row_constraints=explicit_row_constraints(question),
                                           resource_ceiling=dict(CEILING), output_dir=output_dir)
