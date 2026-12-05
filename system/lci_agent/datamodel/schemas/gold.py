"""Gold, provenance, leakage, and run-log schemas for LCA-Bench.

These models make the draft/review/verified status of product benchmark
answers explicit. They are intentionally additive: existing benchmark JSON
files remain valid, while new gold ledgers and RAG leakage checks can use this
schema before data is promoted into reviewed or verified evaluation sets.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional, Self

from pydantic import BaseModel, Field, field_validator, model_validator


class VerificationStatus(str, Enum):
    """Gold maturity level."""

    G0_CANDIDATE = "G0_candidate"
    G1_SOURCE_BACKED_DRAFT = "G1_source_backed_draft"
    G2_REVIEWED_GOLD = "G2_reviewed_gold"
    G3_VERIFIED_GOLD = "G3_verified_gold"
    G4_HELDOUT_VERIFIED_GOLD = "G4_heldout_verified_gold"


class GoldFieldStatus(str, Enum):
    """How a gold value is represented."""

    REPORTED = "reported"
    COMPUTED_FROM_REPORTED = "computed_from_reported"
    INFERRED_RANGE = "inferred_range"
    NOT_DISCLOSED = "not_disclosed"
    NOT_APPLICABLE = "not_applicable"
    AMBIGUOUS = "ambiguous"
    REQUIRES_PAID_DATABASE = "requires_paid_database"


class GoldEvidenceLevel(str, Enum):
    """Evidence level for a single gold field."""

    DIRECT_REPORT = "direct_report"
    DERIVED = "derived"
    CROSS_VALIDATED = "cross_validated"
    LITERATURE_RANGE = "literature_range"
    NONE_PUBLIC = "none_public"


class SourceDocType(str, Enum):
    """Supported source document types."""

    EPD = "EPD"
    MANUFACTURER_LCA_REPORT = "manufacturer_lca_report"
    PAPER = "paper"
    INDUSTRY_REPORT = "industry_report"
    DATABASE_RECORD = "database_record"
    STANDARD = "standard"
    TEARDOWN = "teardown"
    SUPPORTING_INFORMATION = "supporting_information"
    OTHER = "other"


SOURCE_DOC_TYPE_ALIASES = {
    "dataset_report": SourceDocType.DATABASE_RECORD.value,
    "journal_article": SourceDocType.PAPER.value,
    "literature": SourceDocType.PAPER.value,
    "product_report": SourceDocType.INDUSTRY_REPORT.value,
}


class SourceVerification(str, Enum):
    """Verification state of a source document."""

    THIRD_PARTY_VERIFIED = "third_party_verified"
    CRITICAL_REVIEWED = "critical_reviewed"
    NOT_VERIFIED = "not_verified"
    UNKNOWN = "unknown"


class ExtractionMethod(str, Enum):
    """How a value or excerpt was extracted."""

    MANUAL = "manual"
    PDF_TEXT = "pdf_text"
    SCRIPT = "script"
    DATABASE_LOOKUP = "database_lookup"


class ReviewStatus(str, Enum):
    """Review status for provenance records."""

    UNREVIEWED = "unreviewed"
    REVIEWED = "reviewed"
    VERIFIED = "verified"


class RagCorpusType(str, Enum):
    """RAG corpus visibility class."""

    METHOD = "method"
    EF_MAPPING = "ef_mapping"
    GENERAL_REPORT = "general_report"
    EXACT_PRODUCT_REPORT = "exact_product_report"
    BOM_TEARDOWN = "bom_teardown"
    PAPER_SI = "paper_si"


RAG_CORPUS_TYPE_ALIASES = {
    "emission_factor_report": RagCorpusType.EF_MAPPING.value,
    "literature_lca": RagCorpusType.PAPER_SI.value,
}


class LeakageClass(str, Enum):
    """Answer leakage risk class."""

    UNCLASSIFIED = "unclassified"
    METHOD_ONLY = "method_only"
    BACKGROUND_ONLY = "background_only"
    GOLD_BEARING = "gold_bearing"
    BOM_BEARING = "bom_bearing"
    MIXED = "mixed"


class GoldField(BaseModel):
    """Auditable unit of a gold answer."""

    gold_field_id: str = Field(..., min_length=1)
    product_id: str = Field(..., min_length=1)
    question_id: str = Field(..., min_length=1)
    stage: Literal[
        "scope",
        "inventory",
        "mapping",
        "calculation",
        "interpretation",
        "end_to_end",
    ]
    field_path: str = Field(..., min_length=1)
    field_name: Optional[str] = None
    answer_value: Any | None = None
    unit: Optional[str] = None
    status: GoldFieldStatus
    evidence_level: GoldEvidenceLevel
    verification_status: VerificationStatus
    confidence: float = Field(..., ge=0.0, le=1.0)
    scoring_rule: Optional[str] = None
    acceptable_answers: list[dict[str, Any]] = Field(default_factory=list)
    penalty_rules: list[str] = Field(default_factory=list)
    provenance_ids: list[str] = Field(default_factory=list)
    notes: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _accept_research_brief_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        if "status" not in payload and "answer_status" in payload:
            payload["status"] = payload["answer_status"]
        if "field_path" not in payload and payload.get("field_name"):
            payload["field_path"] = f"$.{payload['field_name']}"
        if "field_name" not in payload and payload.get("field_path"):
            payload["field_name"] = str(payload["field_path"]).split(".")[-1]
        if (
            "question_id" not in payload
            and payload.get("product_id")
            and payload.get("stage")
        ):
            payload["question_id"] = f"{payload['product_id']}__{payload['stage']}"
        return payload

    @field_validator("provenance_ids")
    @classmethod
    def _require_provenance_ids(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("gold fields require at least one provenance_id")
        return value

    @model_validator(mode="after")
    def _check_value_unit_and_unknown_status(self) -> Self:
        if isinstance(self.answer_value, (int, float)) and not self.unit:
            raise ValueError("numeric gold fields require a unit")
        if self.status == GoldFieldStatus.NOT_DISCLOSED:
            if self.answer_value is not None:
                raise ValueError("not_disclosed gold fields must use answer_value=null")
            if self.evidence_level != GoldEvidenceLevel.NONE_PUBLIC:
                raise ValueError("not_disclosed gold fields should use evidence_level=none_public")
        if self.status in {
            GoldFieldStatus.REQUIRES_PAID_DATABASE,
            GoldFieldStatus.NOT_APPLICABLE,
        } and self.answer_value is not None:
            raise ValueError(f"{self.status.value} gold fields must use answer_value=null")
        return self


class SourceRecord(BaseModel):
    """Registry entry for an evidence source."""

    source_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    doc_type: SourceDocType
    authors_or_org: list[str] = Field(..., min_length=1)
    publication_date: Optional[str] = None
    version: Optional[str] = None
    url_or_doi: Optional[str] = None
    access_date: str = Field(..., min_length=1)
    license: Optional[str] = None
    source_hash: Optional[str] = None
    verification: Optional[SourceVerification] = None
    notes: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_doc_type_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        doc_type = payload.get("doc_type")
        if doc_type is not None:
            payload["doc_type"] = SOURCE_DOC_TYPE_ALIASES.get(str(doc_type), doc_type)
        return payload


class ProvenanceRecord(BaseModel):
    """Pointer from a gold field to a source location or extraction."""

    provenance_id: str = Field(..., min_length=1)
    source_id: str = Field(..., min_length=1)
    gold_field_id: Optional[str] = None
    page: Optional[str] = None
    section: Optional[str] = None
    table_or_figure: Optional[str] = None
    quoted_excerpt: Optional[str] = None
    extracted_value: Any | None = None
    extracted_unit: Optional[str] = None
    boundary_context: Optional[str] = None
    functional_unit_context: Optional[str] = None
    extraction_method: ExtractionMethod
    extractor: Optional[str] = None
    reviewer: Optional[str] = None
    review_status: ReviewStatus = ReviewStatus.UNREVIEWED
    source_hash: Optional[str] = None
    notes: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _accept_research_brief_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        if "quoted_excerpt" not in payload and "quoted_text" in payload:
            payload["quoted_excerpt"] = payload["quoted_text"]
        if "page" in payload and payload["page"] is not None:
            payload["page"] = str(payload["page"])
        return payload

    @model_validator(mode="after")
    def _verified_records_need_reviewer(self) -> Self:
        if self.review_status == ReviewStatus.VERIFIED and not self.reviewer:
            raise ValueError("verified provenance records require reviewer")
        if isinstance(self.extracted_value, (int, float)) and not self.extracted_unit:
            raise ValueError("numeric extracted_value requires extracted_unit")
        return self


class RagSourceRecord(BaseModel):
    """Structured source record before RAG chunking/indexing."""

    source_id: str = Field(..., min_length=1)
    corpus_type: RagCorpusType
    leakage_class: LeakageClass
    contains_gold_answer: bool = False
    contains_bom_answer: bool = False
    product_id: Optional[str] = None
    product_name: Optional[str] = None
    manufacturer: Optional[str] = None
    model: Optional[str] = None
    variant: Optional[str] = None
    title: str = Field(..., min_length=1)
    doc_type: SourceDocType
    publication_date: Optional[str] = None
    version: Optional[str] = None
    url_or_doi: Optional[str] = None
    license: Optional[str] = None
    functional_unit: Optional[str] = None
    declared_unit: Optional[str] = None
    boundary: Optional[str] = None
    impact_method: Optional[str] = None
    geography: Optional[str] = None
    temporal_coverage: Optional[str] = None
    review_status: ReviewStatus = ReviewStatus.UNREVIEWED
    notes: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_source_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        corpus_type = payload.get("corpus_type")
        if corpus_type is not None:
            payload["corpus_type"] = RAG_CORPUS_TYPE_ALIASES.get(
                str(corpus_type), corpus_type
            )
        doc_type = payload.get("doc_type")
        if doc_type is not None:
            payload["doc_type"] = SOURCE_DOC_TYPE_ALIASES.get(str(doc_type), doc_type)
        return payload

    @model_validator(mode="after")
    def _gold_or_bom_flags_match_leakage(self) -> Self:
        if self.contains_gold_answer and self.leakage_class not in {
            LeakageClass.GOLD_BEARING,
            LeakageClass.MIXED,
        }:
            raise ValueError("contains_gold_answer requires gold_bearing or mixed leakage class")
        if self.contains_bom_answer and self.leakage_class not in {
            LeakageClass.BOM_BEARING,
            LeakageClass.MIXED,
        }:
            raise ValueError("contains_bom_answer requires bom_bearing or mixed leakage class")
        return self


class RagChunkRecord(BaseModel):
    """Chunk-level RAG metadata for leakage scanning."""

    chunk_id: str = Field(..., min_length=1)
    source_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    page: Optional[str] = None
    section: Optional[str] = None
    doc_type: Optional[str] = None
    question_stage: Optional[str] = None
    text_hash: str = Field(..., min_length=1)
    leakage_class: LeakageClass
    contains_gold_answer: bool = False
    contains_bom_answer: bool = False
    contains_mapping_answer: bool = False
    gold_field_ids: list[str] = Field(default_factory=list)
    product_ids: list[str] = Field(default_factory=list)
    allowed_conditions: list[str] = Field(default_factory=list)
    denied_conditions: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _accept_research_brief_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        if "product_ids" not in payload and payload.get("product_id"):
            payload["product_ids"] = [str(payload["product_id"])]
        if "page" in payload and payload["page"] is not None:
            payload["page"] = str(payload["page"])
        return payload


class ProductGoldStatus(BaseModel):
    """Gold maturity status by product and stage."""

    product_id: str = Field(..., min_length=1)
    product_name: str = Field(..., min_length=1)
    complexity_level: str = Field(..., min_length=1)
    target_use: list[str] = Field(default_factory=list)
    gold_status_by_stage: dict[str, VerificationStatus] = Field(default_factory=dict)
    main_sources: list[str] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)
    recommended_for_main_experiment: bool = False
    recommended_for_pilot: bool = True

    @model_validator(mode="after")
    def _main_experiment_requires_reviewed_core_stages(self) -> Self:
        if not self.recommended_for_main_experiment:
            return self
        core_stages = ("scope", "calculation", "interpretation")
        allowed = {
            VerificationStatus.G2_REVIEWED_GOLD,
            VerificationStatus.G3_VERIFIED_GOLD,
            VerificationStatus.G4_HELDOUT_VERIFIED_GOLD,
        }
        weak = [
            stage
            for stage in core_stages
            if self.gold_status_by_stage.get(stage) not in allowed
        ]
        if weak:
            raise ValueError(
                "main experiment products require scope/calculation/"
                f"interpretation >= G2; weak stages: {weak}"
            )
        return self


class BenchmarkQuestion(BaseModel):
    """Minimal cross-mode benchmark question descriptor."""

    question_id: str = Field(..., min_length=1)
    product_id: Optional[str] = None
    stage: Optional[str] = None
    prompt: str = Field(..., min_length=1)
    output_schema: Optional[dict[str, Any]] = None
    allowed_gold_field_ids: list[str] = Field(default_factory=list)
    forbidden_source_ids: list[str] = Field(default_factory=list)
    verification_status: VerificationStatus = VerificationStatus.G0_CANDIDATE


class AgentAnswer(BaseModel):
    """Stored model or agent answer before scoring."""

    answer_id: str = Field(..., min_length=1)
    question_id: str = Field(..., min_length=1)
    condition: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    content: dict[str, Any] = Field(default_factory=dict)
    parsed: bool = False
    citations: list[str] = Field(default_factory=list)
    raw_output: Optional[str] = None
    created_at: Optional[str] = None


class RunLog(BaseModel):
    """Run-level log for one benchmark run."""

    run_id: str = Field(..., min_length=1)
    condition: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    question_id: str = Field(..., min_length=1)
    product_id: Optional[str] = None
    stage: Optional[str] = None
    evaluation_policy_id: Optional[str] = None
    evaluation_policy_version: Optional[str] = None
    evaluation_mode: Optional[str] = None
    qa_profile: Optional[str] = None
    run_status: Literal["valid", "invalid", "failed"] = "valid"
    score_eligible: bool = True
    invalid_reasons: list[str] = Field(default_factory=list)
    seed: Optional[int] = None
    temperature: Optional[float] = None
    start_time: str = Field(..., min_length=1)
    end_time: Optional[str] = None
    runtime_seconds: Optional[float] = Field(None, ge=0)
    input_tokens: Optional[int] = Field(None, ge=0)
    output_tokens: Optional[int] = Field(None, ge=0)
    total_tokens: Optional[int] = Field(None, ge=0)
    api_calls: int = Field(0, ge=0)
    model_call_count: int = Field(0, ge=0)
    actual_model_names: list[str] = Field(default_factory=list)
    model_call_records: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: int = Field(0, ge=0)
    recorded_tool_call_count: int = Field(0, ge=0)
    unrecorded_tool_call_count: int = Field(0, ge=0)
    tool_call_records: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_calls: int = Field(0, ge=0)
    retrieval_records: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_source_ids: list[str] = Field(default_factory=list)
    gold_bearing_chunk_hit: bool = False
    bom_bearing_chunk_hit: bool = False
    mapping_bearing_chunk_hit: bool = False
    source_reported_used: bool = False
    product_specific_deterministic_path_used: bool = False
    source_reported_scope_fallback: bool = False
    source_reported_inventory_fallback: bool = False
    source_reported_mapping_fallback: bool = False
    source_reported_result_fallback: bool = False
    source_reported_interpretation_fallback: bool = False
    deterministic_inventory_structure_fallback: bool = False
    deterministic_mapping_strategy_fallback: bool = False
    builtin_factor_fallback_used: bool = False
    placeholder_factor_used: bool = False
    exact_product_oracle_used: bool = False
    gold_accessed: bool = False
    cross_condition_cache_used: bool = False
    no_verified_factor_found: bool = False
    no_verified_factor_flows: list[str] = Field(default_factory=list)
    fallback_events: list[str] = Field(default_factory=list)
    response_error: Optional[str] = None
    response_error_recovered: bool = False
    manual_intervention_count: int = Field(0, ge=0)
    failure_types: list[str] = Field(default_factory=list)
    answer_path: str = Field(..., min_length=1)
    score_path: Optional[str] = None

    @model_validator(mode="after")
    def _token_total_should_be_consistent(self) -> Self:
        if (
            self.total_tokens is None
            and self.input_tokens is not None
            and self.output_tokens is not None
        ):
            self.total_tokens = self.input_tokens + self.output_tokens
        if self.run_status == "invalid":
            if not self.invalid_reasons:
                raise ValueError("invalid runs require invalid_reasons")
            self.score_eligible = False
        elif self.invalid_reasons:
            raise ValueError("invalid_reasons are only valid for invalid runs")
        return self


__all__ = [
    "AgentAnswer",
    "BenchmarkQuestion",
    "ExtractionMethod",
    "GoldEvidenceLevel",
    "GoldField",
    "GoldFieldStatus",
    "LeakageClass",
    "ProductGoldStatus",
    "ProvenanceRecord",
    "RagChunkRecord",
    "RagCorpusType",
    "RagSourceRecord",
    "ReviewStatus",
    "RunLog",
    "SourceDocType",
    "SourceRecord",
    "SourceVerification",
    "VerificationStatus",
]
