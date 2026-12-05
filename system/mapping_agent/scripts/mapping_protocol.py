"""Public instructions added to every mapping question, independent of the answer key."""
import re

SUBMISSION_FIELDS = ('activity_name', 'reference_product', 'geography', 'unit')
POLICY = ('从当前可见库同一行交付活动名称、参考产品、地域及该行的参考单位。'
          '需要代理时，优先比较同种物质、同主链或具体同族材料，再比较用途相符的上游物料。'
          '物料投入应选包含材料本体的记录，加工服务需求则选相应服务。')


def prepare_question(question):
    prompt = question['prompt']
    if POLICY not in prompt:
        lead, marker, tail = prompt.partition('请在 ecoinvent')
        prompt = lead.rstrip() + '\n' + POLICY + '\n' + marker + tail
    label = re.search(r'(?:活动单位|清单单位)[：:]\s*([^。；，;\n]+)', prompt)
    # Do not infer exact vs. proxy mode from prompt wording; the agent determines
    # whether an exact record exists solely by querying the visible database.
    return {**question, 'prompt': prompt, 'task_mode': 'unspecified', 'protocol_constraints': POLICY,
            'inventory_unit': label.group(1).strip() if label else None, 'submission_fields': SUBMISSION_FIELDS}
