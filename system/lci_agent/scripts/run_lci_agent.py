"""Run the LCI agent (structure agent, process-and-flow agent, review agent) on one product.

Called by system/lci_stage.py; not meant to be run on its own.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from agents import lci_batch as batch  # noqa: E402
from agents.llm_endpoints import endpoint_for, reservation_rates  # noqa: E402

REPO = ROOT.parents[1]
LCI_BENCHMARK = REPO / "benchmarks" / "lci"
OUTPUT_CAP = 32000  # output tokens per call
FULL_STAGES = ["materials", "manufacturing", "upstream_transport", "distribution_transport", "packaging", "use", "end_of_life"]
GATE_STAGES = ["materials", "manufacturing", "upstream_transport", "packaging"]
_MASS_FACTORS = {"kg": 1.0, "千克": 1.0, "公斤": 1.0, "g": 1e-3, "克": 1e-3, "mg": 1e-6, "毫克": 1e-6, "t": 1e3, "吨": 1e3}


def _parse_mass_kg(text: str) -> float | None:
    """Extract the stated product or functional-unit mass (in kg) directly from the public question text."""
    for pat in (
        r"(?:整机|合计|总重|净重|质量|共)\s*(?:约\s*)?(\d+(?:\.\d+)?)\s*(kg|千克|公斤|g|克|mg|毫克|t|吨)",
        r"(\d+(?:\.\d+)?)\s*(kg|千克|公斤|g|克|mg|毫克|t|吨)",
    ):
        matches = re.findall(pat, text, re.I)
        if matches:
            num, unit = matches[-1]
            return float(num) * _MASS_FACTORS[unit.lower()]
    return None


def _is_bulk_functional_unit(text: str) -> bool:
    """True when the public question specifies a bulk/process functional unit rather than a single discrete item."""
    if "功能单位" in text:
        return True
    return bool(re.search(r"请为\s*\d+(?:\.\d+)?\s*(?:kg|千克|公斤|g|克|t|吨|升|l|m3|立方米)", text, re.I))


def provider_routing(model):
    return {"sort": "throughput", "allow_fallbacks": True}


def public_input(pid):
    """Read ONLY the public question file (questions/<id>/question.json), never benchmark metadata."""
    from agents.pipeline_core.config import PipelineInput
    q = json.loads((LCI_BENCHMARK / "questions" / pid / "question.json").read_text(encoding="utf-8"))
    prompt = q["question"]
    boundary = q.get("boundary") or "cradle-to-grave"
    mass_kg = _parse_mass_kg(prompt)
    stages = GATE_STAGES if boundary == "cradle-to-gate" else FULL_STAGES
    bulk = _is_bulk_functional_unit(prompt) and mass_kg is not None
    functional_unit = ({"product": prompt, "amount": mass_kg, "unit": "kg"} if bulk
                       else {"product": prompt, "amount": 1, "unit": "item"})
    return PipelineInput(
        public_task={"case_id": q.get("case_id", pid), "prompt": prompt,
                     "functional_unit": functional_unit,
                     "boundary_stages": stages, "source_excerpts": {}},
        system_boundary=boundary, geography=None, total_mass_kg=mass_kg,
        question_id=f"{pid}_lci")


# One agent with both completeness steps, followed by the review agent; the product card is written first and
# every later call of the LCI agent follows it.
SYSTEM = {"orchestration": "single", "qa": "off", "complete_flows": True, "review_agent": True, "config_card": True}
VARIANTS = {"system": dict(SYSTEM)}


def variant_settings(name):
    from agents.decomposition.bom_contracts import BOMPolicyV2
    change = dict(VARIANTS[name])
    bom = {"R": 2, **change.pop("bom", {})}  # at most two rounds of splitting
    return {"bom": BOMPolicyV2(**bom), **change}


async def run_one(pid, out, model, ledger_path, variant="system"):
    from agents import lci_pipeline as pipeline
    from agents.pipeline_core.config import Allocation
    from agents.lci_spend_ledger import SpendLedger
    from rag.catalog_provider import Ecoinvent37Catalog, RelaxedSearchCatalog
    from scripts.llm_client import load_env
    from tools.proxy_estimator import DEFAULT_SOURCE, runtime_data_path

    from agents.llm_endpoints import KEY_NAMES
    env = load_env()
    os.environ.update({k: env[k] for k in KEY_NAMES if env.get(k)})
    approval = "local-run"
    endpoint = endpoint_for(model)
    if not os.environ.get(endpoint.key_env):
        raise ValueError(f"{endpoint.key_env} is not set")
    rates = batch.model_rates(ROOT, model, 5000000)
    token_envelope = min(10**9, int(1000e6 / max(*rates, 1)))
    config = pipeline.PipelineConfig(
        model_id=model, execution="paid", paid_approved=True, approval_id=approval, **variant_settings(variant),
        model_parameters={"temperature": 0}, provider_routing=provider_routing(model), disable_reasoning=True,
        transport_retries=5, format_repair_rounds=2, allow_ecoinvent_catalog=True, parallel_subagents=True,
        budget=Allocation(max_calls=100000, max_input_tokens_per_call=5000000, max_output_tokens_per_call=OUTPUT_CAP, max_total_tokens=token_envelope,
                          max_cost_usd=1000, input_usd_per_million=rates[0], output_usd_per_million=rates[1]))
    ledger = SpendLedger(ledger_path, cap_usd=1000, approval_id=approval)
    ledger.tolerate_unknown = True  # a call whose cost is unknown must not stop the run
    catalog = RelaxedSearchCatalog(Ecoinvent37Catalog(runtime_data_path(str(DEFAULT_SOURCE))))
    p = pipeline.Pipeline(public_input(pid), config, output_dir=out, ledger=ledger, catalog=catalog,
                          template_search=lambda *a, **k: [])
    p.gate.reservation_rates = lambda inp: reservation_rates(endpoint, inp)
    p.gateway.transport.meter = batch.Meter(None, pid, variant)
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    m = (await p.run())["manifest"]
    (out.parent / f"summary_{out.name}.json").write_text(json.dumps(
        {"pid": pid, "variant": variant, "outcome": m["outcome"], "status": m["status"], "failure": m["failure"],
         "usage": m["usage"], "minutes": round((time.time() - started) / 60, 1)}, ensure_ascii=False, indent=2), encoding="utf-8")
