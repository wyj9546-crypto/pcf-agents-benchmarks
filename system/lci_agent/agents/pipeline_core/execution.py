"""One metered transport for every role, including estimation and self-check."""
from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from uuid import uuid4

from agents.decomposition.contracts import ModelCallAudit
from agents.estimation_policy import ESTIMATION_PROTOCOL
from agents.pipeline_core.budget import BudgetRefused
from agents.memory.hierarchical import MemoryManager


INSTRUCTIONS = {
    "bom_initial": "Return only a root and first layer. Observe shares, estimated children, material/process diversity and confidence BEFORE dispatch. Unknown child count is null, never zero. Do not use complexity labels.",
    "bom_expand": "Expand ONLY assigned parents, optionally several levels. Never dispatch another agent. Use globally unique stable IDs starting with a letter. Return one patch per parent, even if no expansion is justified. Observe irreducibility with a scientific reason.",
    "database": "Judge records actually read: continue, stop or proxy. Check identity, unit, geography, technology, boundary and required granularity. Search hits alone prove nothing. Candidate IDs are advisory; never perform final Mapping or select by low carbon.",
    "lifecycle": "Supplement ONLY the enabled stages, without changing BOM. Include manufacturing energy/auxiliaries/loss where applicable; upstream transport for every purchased leaf; distribution, packaging, use and waste according to boundary. Distinguish product mass from packaging mass. Emit processes, exchanges, and quantity proposals keyed by exchange ID; no invented zero or source. Declare reference/input/output accounting via the exchange category.",
    "estimate_tiers": "Propose quantities for the requested object. Try T1 then T2 then T3 then T4 then T5. Return proposals keyed by basis tier, omit unsupported tiers. Use only delivered source IDs. Explain arithmetic and assumptions. T5 is a nondegenerate interval only with null value and no source IDs.",
    "estimate_batch": "Estimate every listed item in one reply. Return {proposals:{exchange_id: QuantityEstimate}}, one entry per item, per functional unit. Use the highest tier you can support (T1 task/evidence, T3 calculation, T4 analogy with a source, T5 model experience). T5 has value null and a nondegenerate range; other tiers give value or range. Only delivered source IDs. One short sentence of derivation each.",
    "bare": "Answer the complete LCI task in one response, without tools or other agents: full BOM, runtime observations, lifecycle processes and quantity proposals. No hidden references. Use stable IDs and per-functional-unit quantities.",
    "global_rewrite": "Revise the complete structured document to address the review issues. This is the generic whole-answer rewrite: no owner routing or local node scope. Preserve valid evidence, quantities and uncertainty; do not invent closure losses. Return the entire ReviewDocument.",
}


def clean_memory(value):
    if isinstance(value, list):
        return [clean_memory(v) for v in value]
    if isinstance(value, dict):
        return {k: clean_memory(v) for k, v in value.items()
                if k not in {"notes", "reasoning", "analysis", "chain_of_thought", "answer_notes"}}
    return value


class Gateway:
    def __init__(self, config, gate, transport, archive, public_task):
        self.config, self.gate, self.transport = config, gate, transport
        self.archive = archive
        self.memory = MemoryManager(public_task.case_id)
        self.memory.register_agent("main_agent")
        self.memory.shared.set_fact("task_card", "task", public_task.model_dump(mode="json"), by="controller")
        self.delivered = []
        self.observed_features = {}

    def call(self, operation, actor, payload, schema, cap=None, prompts=None):
        if self.config.orchestration in {"single", "bare"}:
            actor = "main_agent"
        if actor not in self.memory.tree:
            self.memory.register_agent(actor, parent_id="main_agent")
        body = dict(payload)
        tags = list(payload.get("assignment", {}).get("parent_ids", []))
        if payload.get("context", {}).get("node"):
            tags.append(payload["context"]["node"]["node_id"])
        tags.extend(payload.get("contexts", {}).keys())
        if payload.get("context", {}).get("object_id"):
            tags.append(payload["context"]["object_id"])
        tags.extend(payload.get("request", {}).get("purchased_node_ids", []))
        # QA gets ONLY its explicit public/structured payload, never worker memory.
        if operation not in {"obligations", "review", "repair", "global_rewrite", "estimate_tiers"}:
            body["task_memory"] = self.memory.build_context(actor, current_tags=tags)
        if prompts is None:
            from agents.decomposition.runtime import _SYSTEM as LEGACY_SYSTEM
            system = LEGACY_SYSTEM if self.config.prompt_version == "legacy" else (
                "Produce strict JSON for a public-input PCF LCI task. " + ESTIMATION_PROTOCOL)
            user = INSTRUCTIONS[operation] + "\n" + json.dumps(body, ensure_ascii=False, sort_keys=True)
            user += "\nResponse schema:\n" + json.dumps(schema.model_json_schema(), ensure_ascii=False)
        else:
            system, user = prompts(operation, actor, body)
            if self.config.prompt_version == "estimation_v2":
                system += "\n" + ESTIMATION_PROTOCOL
        call_id = "a7-" + uuid4().hex
        cap = self.gate.reserve(call_id, system + user, cap or self.config.budget.max_output_tokens_per_call)
        request = {"call_id": call_id, "operation": operation, "actor": actor,
                   "system": system, "user": user, "max_output_tokens": cap,
                   "model_id": self.config.model_id}
        self.archive("calls/" + call_id + "_request.json", request)
        self.delivered.append({"call_id": call_id, "actor": actor, "operation": operation,
                               "request_path": "calls/" + call_id + "_request.json"})
        receipt = None
        settled = False
        started = monotonic()
        try:
            response = self.transport.generate(request, body, schema)
            self.archive("calls/" + call_id + "_response.json", response)
            inp, out = response.get("input_tokens"), response.get("output_tokens")
            if (not isinstance(inp, int) or not isinstance(out, int) or inp <= 0 or out <= 0
                    or response.get("retry_count", 0)):
                raise RuntimeError("missing usage or unapproved retry")
            cost = (inp * self.config.budget.input_usd_per_million +
                    out * self.config.budget.output_usd_per_million) / 1e6
            receipt = ModelCallAudit(call_id=call_id, role="root" if actor == "main_agent" else "worker",
                model_name=response.get("model_id") or self.config.model_id,
                requested_model=self.config.model_id, provider_response_model=response.get("model_id"),
                input_tokens=inp, output_tokens=out, latency_seconds=monotonic()-started,
                cost_usd=cost, cache_status=response.get("cache_status", "unknown"), finish_reason=response.get("finish_reason"))
            # Settle malformed/truncated JSON too, BEFORE validating the payload.
            settled = True
            self.gate.settle(call_id, receipt)
            if response.get("parse_error") or response.get("finish_reason") in {"length", "max_tokens"}:
                raise ValueError("format_or_truncation_failure")
            parsed = schema.model_validate(response["payload"])
            structured = clean_memory(parsed.model_dump(mode="json"))
            self.memory.record(actor, "assistant", json.dumps(structured, ensure_ascii=False), tags=tags)
            return parsed, receipt
        except BaseException as exc:
            if not settled:
                self.gate.settle(call_id)
            self.gate.journal.append(event="call_failed", call_id=call_id, error_type=type(exc).__name__)
            # A3 and A5 use different receipt attributes; preserve both.
            exc.model_call = exc.receipt = receipt
            exc.call_attempted = exc.attempted = True
            raise


class AdapterTransport:
    """Dedicated no-retry ModelAdapter. Construction alone sends nothing.

    A worker thread owns one persistent asyncio loop, allowing synchronous A4/A6
    hooks inside the asynchronous BOM/QA coordinator without nesting event loops.
    The caller owns the adapter and the atomic campaign ledger.
    """
    def __init__(self, adapter, config):
        if (adapter.max_retries != 1 or adapter.max_parse_retries != 1 or
                getattr(getattr(adapter, "_client", None), "max_retries", None) != 0):
            raise ValueError("dedicated adapter requires transport/parse attempts=1 and SDK retries=0")
        self.adapter, self.config = adapter, config
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="a7-model")
        self.loop = self.pool.submit(asyncio.new_event_loop).result()

    def generate(self, request, payload, schema):
        def invoke():
            return self.loop.run_until_complete(self.adapter.generate_with_parsing(
                prompt=request["user"], system_prompt=request["system"],
                max_tokens=request["max_output_tokens"], response_model=schema,
                **self.config.model_parameters))
        r = self.pool.submit(invoke).result()
        raw = getattr(r, "raw_response", None)
        actual_model = raw.get("model") if isinstance(raw, dict) else getattr(raw, "model", None)
        usage = raw.get("usage") if isinstance(raw, dict) else getattr(raw, "usage", None)
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump(mode="json")
        if not isinstance(usage, dict):
            usage = None
        cached = (usage or {}).get("prompt_tokens_details") or {}
        cache_tokens = cached.get("cached_tokens", (usage or {}).get("cache_read_input_tokens"))
        return {"payload": r.parsed_json, "content": r.content,
                "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                "model_id": actual_model, "requested_model": r.model_name,
                "provider_usage": usage, "cache_status": "unknown" if cache_tokens is None else "hit" if cache_tokens else "miss",
                "finish_reason": getattr(r, "finish_reason", None),
                "retry_count": r.retry_count, "parse_error": r.parse_error}

    def close(self):
        async def close_client():
            client = getattr(self.adapter, "_client", None)
            if client is not None and hasattr(client, "close"):
                result = client.close()
                if hasattr(result, "__await__"):
                    await result
        self.pool.submit(lambda: self.loop.run_until_complete(close_client())).result()
        self.pool.submit(self.loop.close).result()
        self.pool.shutdown(wait=True)
