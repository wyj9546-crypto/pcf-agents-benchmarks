"""Public inputs and fully resolved experimental conditions (no reference loader)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from agents.decomposition.bom_contracts import BOMPolicyV2
from agents.estimation_protocol import Contract
from datamodel.schemas.lci_scoring import PublicTaskV2


def digest(value):
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Allocation(Contract):
    max_calls: int = Field(default=100, ge=1)
    max_input_tokens_per_call: int = Field(default=80000, ge=1)
    max_output_tokens_per_call: int = Field(default=8192, ge=1)
    max_total_tokens: int = Field(default=500000, ge=1)
    max_cost_usd: float = Field(default=0, ge=0)
    input_usd_per_million: float = Field(default=0, ge=0)
    output_usd_per_million: float = Field(default=0, ge=0)
    warning_fraction: float = Field(default=.85, gt=0, lt=1)
    dispatch_fraction: float = Field(default=1, gt=0, le=1)


class PipelineConfig(Contract):
    version: Literal["lci-pipeline/1"] = "lci-pipeline/1"
    condition_id: str = "C4"
    model_id: str = "fake-offline"
    replicate_id: str = "1"
    execution: Literal["fake", "paid"] = "fake"
    provider: Literal["openai", "deepseek", "kimi"] = "openai"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    allow_ecoinvent_catalog: bool = False  # database records may be shown to the model
    catalog_ids: list[str] = Field(default_factory=list)
    mode: Literal["pipeline", "quantity_pack"] = "pipeline"
    orchestration: Literal["bare", "single", "multi"] = "multi"
    bom: BOMPolicyV2 = Field(default_factory=BOMPolicyV2)
    qa: Literal["off", "independent", "self_check"] = "independent"
    qa_routing: Literal["local", "global_rewrite"] = "local"
    qa_rounds: int = Field(default=2, ge=0, le=2)
    estimation: Literal["prior", "local", "web"] = "local"
    prompt_version: Literal["legacy", "estimation_v2"] = "estimation_v2"
    lifecycle: bool = True
    split_manufacturing: bool = False
    cutoff_enabled: bool = True
    shadow_diagnostics: bool = False
    budget: Allocation = Field(default_factory=Allocation)
    # A paired C4 receipt is control data only; never included in actor prompts.
    paired_c4_manifest: str | None = None
    local_operation_limit: int = Field(default=1000, ge=0)
    web_search_limit: int = Field(default=2, ge=0)
    web_document_limit: int = Field(default=4, ge=0)
    tool_snapshot_id: str = "synthetic-only"
    source_files: list[str] = Field(default_factory=list)
    model_parameters: dict = Field(default_factory=lambda: {"temperature": 0})
    threshold_status: Literal["待开发集诊断确定"] = "待开发集诊断确定"

    @model_validator(mode="after")
    def consistent(self):
        if self.orchestration == "bare" and (self.qa != "off" or self.estimation != "prior"):
            raise ValueError("bare condition has no tools, secondary QA or retrieval")
        if self.orchestration == "single" and self.bom.K != 0:
            raise ValueError("single-agent condition requires K=0")
        if self.qa == "self_check" and self.orchestration != "single":
            raise ValueError("self-check must be the single producer")
        if self.shadow_diagnostics and (self.bom.K != 0 or self.qa != "off"
                                        or self.orchestration != "single"):
            raise ValueError("K0 shadow has no independent actors")
        if self.execution == "paid" and (self.model_id == "fake-offline" or
                min(self.budget.input_usd_per_million, self.budget.output_usd_per_million) <= 0):
            raise ValueError("paid execution needs an explicit model and verified positive prices")
        if set(self.model_parameters) - {"temperature", "top_p"}:
            raise ValueError("model parameters may not override limits or retries")
        return self


class QuantityTarget(Contract):
    object_id: str
    name: str
    unit: str
    quantity_name: str = "mass"


class PipelineInput(Contract):
    public_task: PublicTaskV2
    system_boundary: Literal["cradle-to-gate", "gate-to-gate", "cradle-to-grave"] = "cradle-to-gate"
    geography: str | None = None
    total_mass_kg: float | None = Field(default=None, gt=0)
    target_granularity: str = "material or scientifically applicable product dataset"
    # Authoritative question ID for the source denylist; no question labels.
    question_id: str
    quantity_targets: list[QuantityTarget] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def unique_targets(self):
        if len({t.object_id for t in self.quantity_targets}) != len(self.quantity_targets):
            raise ValueError("duplicate quantity target")
        return self


def load_condition(path: Path, condition: str, overrides: dict | None = None):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    def merge(a, b):
        out = dict(a)
        for k, v in b.items():
            out[k] = merge(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v
        return out
    raw = merge(data.get("base", {}), data["conditions"][condition])
    raw = merge(raw, overrides or {})
    raw["condition_id"] = condition
    return PipelineConfig.model_validate(raw)


def source_identity():
    root = Path(__file__).resolve().parents[2]
    paths = set()
    for folder in ("agents/pipeline_core", "agents/decomposition", "agents/qa",
                   "agents/memory", "datamodel/schemas/task", "datamodel/schemas/inventory"):
        paths.update((root / folder).glob("*.py"))
    paths.update(root / f for f in (
        "agents/estimation_protocol.py", "agents/estimation_policy.py",
        "agents/estimation_retrieval.py", "agents/foreground_lci/lifecycle_agent.py",
        "datamodel/schemas/lci_scoring.py", "benchmark/runners/model_adapter.py",
        "rag/catalog_provider.py", "rag/background_catalog.py", "rag/product_templates.py",
        "rag/leakage.py", "configs/rag_denylist_by_question.yaml"))
    paths.add(root / "scripts/run_lci_pipeline_v1.py")
    return {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if p.is_file()}
