"""Offer calculate_pcf as a tool on an OpenAI-compatible Chat Completions endpoint and read the model's tool call."""

import json
import os
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .handoff import json_text


DEFAULT_BASE_URL = "https://aihubmix.com/v1"
# The system prompt and the tool schema below are sent to the model and stay in Chinese.
SYSTEM_PROMPT = (
    "你是产品碳足迹计算 Agent。读取 LCI 和 Mapping 的 JSON，按共同的物品或工序编号（如 item_id）逐项配对，"
    "用一次 calculate_pcf 工具调用提交整单 items。照录输入数值、单位和参考基准。"
    "直接质量 mass/mass_unit 填入 amount/unit。按占比给出的物品填写总质量、总质量单位和原始占比，"
    "总质量可来自 LCI 顶层。原有活动量和单位可直接使用，缺失字段可以省略。"
    "单位换算、乘法和加总都交给计算器。"
)
ITEM_FIELDS = {
    "item_id": "上游使用的物品或工序编号", "name": "物品或工序名称",
    "amount": "直接质量或其他活动量", "unit": "直接质量或活动量的单位",
    "total_mass": "计算重量占比所用的总质量", "total_mass_unit": "总质量单位",
    "mass_share": "原始重量占比，可为百分数字符串或 0 到 1 的比例",
    "factor": "Mapping 给出的因子值，单位 kg CO₂e", "reference_amount": "因子对应的参考数量",
    "reference_unit": "因子分母的单位",
}
CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate_pcf",
        "description": "根据各项活动量、因子值和参考基准计算整单的总排放量（kg CO₂e）。",
        "parameters": {
            "type": "object",
            "properties": {"items": {"type": "array", "items": {
                "type": "object", "properties": {
                    key: {"type": "string", "description": label}
                    for key, label in ITEM_FIELDS.items()
                }, "required": ["item_id"],
            }}}, "required": ["items"],
        },
    },
}


def _settings():
    """Settings from the repository's .env file, overridden by environment variables."""
    values = {}
    path = Path(__file__).resolve().parents[2] / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.strip().partition("=")
            if sep and not name.startswith("#"):
                values[name.strip()] = value.strip().strip("\"'")
    return {**values, **os.environ}


def _completion(response):
    if response.headers.get_content_type() != "text/event-stream":
        payload = json.load(response)
        if payload.get("error"):
            raise RuntimeError(str(payload["error"]))
        choice = payload["choices"][0]
        return choice["message"].get("tool_calls") or [], choice.get("finish_reason")

    # A streamed reply may split one call's name and JSON arguments over several data events.
    calls = {}
    finish = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        if not data:
            continue
        chunk = json.loads(data)
        if chunk.get("error"):
            raise RuntimeError(str(chunk["error"]))
        for choice in chunk.get("choices", []):
            finish = choice.get("finish_reason") or finish
            for part in choice.get("delta", {}).get("tool_calls") or []:
                call = calls.setdefault(part["index"], {"id": "", "function": {"name": "", "arguments": ""}})
                if part.get("id"):
                    call["id"] = part["id"]
                function = part.get("function") or {}
                for field in ("name", "arguments"):
                    call["function"][field] += function.get(field) or ""
    return list(calls.values()), finish


def request_calculation(lci, mapping, *, model=None, base_url=None, api_key=None, temperature=0, extra=None):
    env = _settings()
    model = model or env.get("CALCULATION_MODEL")
    if not model:
        raise ValueError("no calculation model given: pass model= or set CALCULATION_MODEL")
    base = (base_url or env.get("CALCULATION_BASE_URL") or env.get("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    if api_key is None:
        api_key = env.get("CALCULATION_API_KEY") or env.get("LLM_API_KEY")

    content = json_text({"lci": lci, "mapping": mapping})
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
        "tools": [CALCULATOR_TOOL],
        "tool_choice": {"type": "function", "function": {"name": "calculate_pcf"}},
        **(extra or {}),
    }
    if temperature is not None:
        body["temperature"] = temperature
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = Request(base + "/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(), headers=headers)
    try:
        with urlopen(request) as response:
            calls, finish = _completion(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"model endpoint HTTP {exc.code}: {detail}") from exc
    if finish == "length":
        raise RuntimeError("the model output was cut off; no complete tool call was received")
    if len(calls) != 1 or calls[0]["function"]["name"] != "calculate_pcf":
        raise RuntimeError(f"the model did not return exactly one calculate_pcf call for the whole list (got {len(calls)})")
    call = calls[0]
    arguments = json.loads(call["function"]["arguments"], parse_float=Decimal)
    return {"model": model, "tool_call_id": call.get("id"), "arguments": arguments}
