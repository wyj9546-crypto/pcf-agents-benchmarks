"""LCA Multi-Agent system built on LangGraph.

Exports the adapter, orchestrator, and state schema.
"""

from __future__ import annotations

__all__ = ["AgentState", "MultiAgentAdapter", "build_graph"]


def __getattr__(name: str):  # pragma: no cover - lazy imports keep optional deps light
    if name == "AgentState":
        from agents.state import AgentState

        return AgentState
    if name == "MultiAgentAdapter":
        from agents.adapter import MultiAgentAdapter

        return MultiAgentAdapter
    if name == "build_graph":
        from agents.orchestrator import build_graph

        return build_graph
    raise AttributeError(f"module 'agents' has no attribute {name!r}")
