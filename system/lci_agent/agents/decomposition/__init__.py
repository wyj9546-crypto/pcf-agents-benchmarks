"""Public product-decomposition service boundary."""

from agents.decomposition.contracts import (
    DecompositionBudget,
    DecompositionExecutor,
    DecompositionMode,
    DecompositionPolicy,
    DecompositionRequest,
    DecompositionResult,
    DecompositionRunAudit,
    DispatchPolicy,
    EvidenceArtifact,
    EvidenceBundle,
    InitialDecomposition,
    QARepairRequest,
    RootPromptProfile,
    StopReason,
    SubtreePatch,
    WorkerContext,
)
from agents.decomposition.service import DecompositionServiceError, decompose_product

__all__ = [
    "DecompositionBudget",
    "DecompositionExecutor",
    "DecompositionMode",
    "DecompositionPolicy",
    "DecompositionRequest",
    "DecompositionResult",
    "DecompositionRunAudit",
    "DecompositionServiceError",
    "DispatchPolicy",
    "EvidenceArtifact",
    "EvidenceBundle",
    "InitialDecomposition",
    "QARepairRequest",
    "RootPromptProfile",
    "StopReason",
    "SubtreePatch",
    "WorkerContext",
    "decompose_product",
]
