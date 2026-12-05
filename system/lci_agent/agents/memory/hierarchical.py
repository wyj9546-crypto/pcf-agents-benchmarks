"""Hierarchical, task-scoped memory shared by the agents working on one product.

Four layers are assembled into each agent's context:

* **shared** – a structured fact table (task card, decisions, claimed items,
  open issues, version pointer) that is never compressed, plus a progress
  summary rewritten by the coordinator under a fixed token budget.
* **short-term** – the agent's own most recent messages, trimmed FIFO by
  token budget.
* **kin** – the most recent short-term messages of the agent's parent and
  sibling agents in the delegation tree.
* **tagged** – records from any agent that mention the objects the agent is
  working on, matched by tag and expanded along an object-relation graph.

Agents listed as *blind* (e.g. the requirement deriver while it drafts its
requirement list) see only the task card, so their independence from the
draft is enforced by the memory layer rather than by prompt wording.

Memory is reset for every task; nothing carries over between products.
"""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_CJK = re.compile(r"[　-〿㐀-䶿一-鿿＀-￯]")


def estimate_tokens(text: str) -> int:
    """Approximate token count: one per CJK character, one per four other characters."""
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    other = len(text) - cjk
    return cjk + (other + 3) // 4


def truncate_to_tokens(text: str, budget: int, *, keep: str = "head") -> str:
    """Cut ``text`` to roughly ``budget`` tokens, keeping the head or the tail."""
    if budget <= 0:
        return ""
    if estimate_tokens(text) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        piece = text[:mid] if keep == "head" else text[len(text) - mid:]
        if estimate_tokens(piece) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] if keep == "head" else text[len(text) - lo:]


@dataclass(frozen=True)
class MemoryConfig:
    """Token budgets for each memory layer (deliberately small; tune per model)."""

    shared_summary_tokens: int = 1000
    short_term_tokens: int = 2000
    kin_tokens_per_agent: int = 500
    kin_max_siblings: int = 3
    tag_top_k: int = 3
    tag_record_tokens: int = 300
    tag_hops: int = 1


@dataclass
class Message:
    agent_id: str
    role: str
    content: str
    tags: Tuple[str, ...] = ()
    seq: int = 0

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.content)


class ShortTermMemory:
    """FIFO window of one agent's own messages, bounded by tokens."""

    def __init__(self, budget: int) -> None:
        self.budget = budget
        self._messages: Deque[Message] = deque()
        self._tokens = 0

    def append(self, message: Message) -> None:
        self._messages.append(message)
        self._tokens += message.tokens
        # Always keep the newest message, even if it alone exceeds the budget.
        while self._tokens > self.budget and len(self._messages) > 1:
            self._tokens -= self._messages.popleft().tokens

    def messages(self) -> List[Message]:
        return list(self._messages)

    def tail(self, budget: int) -> List[Message]:
        """Most recent messages that fit in ``budget`` tokens, oldest first."""
        out: List[Message] = []
        used = 0
        for message in reversed(self._messages):
            if out and used + message.tokens > budget:
                break
            out.append(message)
            used += message.tokens
        return list(reversed(out))


class SharedMemory:
    """Uncompressed fact table plus a bounded progress summary."""

    CATEGORIES = ("task_card", "decisions", "claims", "open_issues", "version")

    def __init__(self, summary_budget: int) -> None:
        self.summary_budget = summary_budget
        self.facts: Dict[str, Dict[str, Dict[str, Any]]] = {c: {} for c in self.CATEGORIES}
        self.summary = ""
        self.summary_history: List[Dict[str, Any]] = []

    def set_fact(self, category: str, key: str, value: Any, *, by: str) -> None:
        if category not in self.facts:
            raise KeyError(f"unknown fact category {category!r}")
        self.facts[category][key] = {"value": value, "by": by}

    def claim(self, item: str, agent_id: str) -> Optional[str]:
        """Claim an inventory item; return the existing owner if another agent holds it."""
        current = self.facts["claims"].get(item)
        if current is not None and current["by"] != agent_id:
            return current["by"]
        self.facts["claims"][item] = {"value": item, "by": agent_id}
        return None

    def set_summary(self, text: str, *, by: str) -> bool:
        """Store a new progress summary; return True if it had to be truncated."""
        clipped = truncate_to_tokens(text, self.summary_budget)
        self.summary_history.append({"by": by, "summary": clipped, "truncated": clipped != text})
        self.summary = clipped
        return clipped != text

    def render(self, *, task_card_only: bool = False) -> Dict[str, Any]:
        if task_card_only:
            return {"task_card": {k: v["value"] for k, v in self.facts["task_card"].items()}}
        rendered: Dict[str, Any] = {
            category: {k: v["value"] if category == "task_card" else v for k, v in items.items()}
            for category, items in self.facts.items()
        }
        rendered["summary"] = self.summary
        return rendered


class AgentTree:
    """Delegation tree: the coordinator or main agent spawns sub-agents."""

    def __init__(self) -> None:
        self._parent: Dict[str, Optional[str]] = {}
        self._order: List[str] = []

    def register(self, agent_id: str, parent_id: Optional[str] = None) -> None:
        if parent_id is not None and parent_id not in self._parent:
            raise KeyError(f"parent {parent_id!r} is not registered")
        if agent_id not in self._parent:
            self._order.append(agent_id)
        self._parent[agent_id] = parent_id

    def __contains__(self, agent_id: str) -> bool:
        return agent_id in self._parent

    def parent(self, agent_id: str) -> Optional[str]:
        return self._parent.get(agent_id)

    def siblings(self, agent_id: str) -> List[str]:
        if agent_id not in self._parent:
            return []
        parent = self._parent[agent_id]
        return [a for a in self._order if a != agent_id and self._parent[a] == parent]


@dataclass
class _TagRecord:
    seq: int
    agent_id: str
    content: str
    tags: Tuple[str, ...]


class TagIndex:
    """Records indexed by object tags, with an undirected object-relation graph."""

    def __init__(self) -> None:
        self.records: List[_TagRecord] = []
        self.edges: Dict[str, Set[str]] = {}

    def relate(self, a: str, b: str) -> None:
        self.edges.setdefault(a, set()).add(b)
        self.edges.setdefault(b, set()).add(a)

    def add(self, seq: int, agent_id: str, content: str, tags: Iterable[str]) -> None:
        tags = tuple(dict.fromkeys(t for t in tags if t))
        if tags:
            self.records.append(_TagRecord(seq, agent_id, content, tags))

    def expand(self, tags: Iterable[str], hops: int) -> Dict[str, int]:
        """Map each reachable tag to its hop distance from the query tags."""
        dist = {t: 0 for t in tags}
        frontier = list(dist)
        for hop in range(1, hops + 1):
            nxt = []
            for tag in frontier:
                for neighbour in self.edges.get(tag, ()):
                    if neighbour not in dist:
                        dist[neighbour] = hop
                        nxt.append(neighbour)
            frontier = nxt
        return dist

    def query(
        self,
        tags: Sequence[str],
        *,
        exclude_agents: Iterable[str] = (),
        exclude_seqs: Iterable[int] = (),
        hops: int,
        top_k: int,
    ) -> List[Tuple[_TagRecord, List[str]]]:
        """Best records for ``tags``: exact matches outrank graph neighbours, then recency."""
        if not tags or top_k <= 0:
            return []
        dist = self.expand(tags, hops)
        skip_agents, skip_seqs = set(exclude_agents), set(exclude_seqs)
        scored = []
        for record in self.records:
            if record.agent_id in skip_agents or record.seq in skip_seqs:
                continue
            matched = [t for t in record.tags if t in dist]
            if not matched:
                continue
            score = sum(1.0 / (1 + dist[t]) for t in matched)
            scored.append((score, record.seq, record, matched))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [(record, matched) for _, _, record, matched in scored[:top_k]]


class MemoryManager:
    """All memory for one task; build each agent's context from the four layers."""

    def __init__(self, task_id: str, config: Optional[MemoryConfig] = None) -> None:
        self.task_id = task_id
        self.config = config or MemoryConfig()
        self.tree = AgentTree()
        self.shared = SharedMemory(self.config.shared_summary_tokens)
        self.tags = TagIndex()
        self.blind_agents: Set[str] = set()
        self._short: Dict[str, ShortTermMemory] = {}
        self._seq = 0

    def register_agent(self, agent_id: str, parent_id: Optional[str] = None, *, blind: bool = False) -> None:
        self.tree.register(agent_id, parent_id)
        self._short.setdefault(agent_id, ShortTermMemory(self.config.short_term_tokens))
        if blind:
            self.blind_agents.add(agent_id)

    def set_blind(self, agent_id: str, blind: bool) -> None:
        """Toggle blindness, e.g. lift it once the requirement list is sealed."""
        (self.blind_agents.add if blind else self.blind_agents.discard)(agent_id)

    def record(self, agent_id: str, role: str, content: str, tags: Iterable[str] = ()) -> Message:
        if agent_id not in self.tree:
            raise KeyError(f"agent {agent_id!r} is not registered")
        self._seq += 1
        message = Message(agent_id, role, content, tuple(tags), self._seq)
        self._short[agent_id].append(message)
        self.tags.add(message.seq, agent_id, content, message.tags)
        return message

    def build_context(self, agent_id: str, current_tags: Sequence[str] = ()) -> Dict[str, Any]:
        if agent_id not in self.tree:
            raise KeyError(f"agent {agent_id!r} is not registered")
        cfg = self.config
        if agent_id in self.blind_agents:
            shared = self.shared.render(task_card_only=True)
            return {"agent_id": agent_id, "blind": True, "shared": shared,
                    "kin": [], "tagged": [], "short_term": [],
                    "tokens": {"shared": estimate_tokens(json.dumps(shared, ensure_ascii=False)),
                               "kin": 0, "tagged": 0, "short_term": 0}}

        short = self._short[agent_id].messages()
        kin_ids: List[str] = []
        parent = self.tree.parent(agent_id)
        if parent is not None:
            kin_ids.append(parent)
        kin_ids.extend(self.tree.siblings(agent_id)[: cfg.kin_max_siblings])
        kin = []
        for kin_id in kin_ids:
            if kin_id in self.blind_agents:
                continue
            for m in self._short[kin_id].tail(cfg.kin_tokens_per_agent):
                kin.append({"from": kin_id, "relation": "parent" if kin_id == parent else "sibling",
                            "role": m.role, "seq": m.seq,
                            "content": truncate_to_tokens(m.content, cfg.kin_tokens_per_agent)})

        # Skip anything already visible through short-term or kin memory.
        seen = {m.seq for m in short} | {k["seq"] for k in kin}
        tagged = [
            {"from": rec.agent_id, "matched_tags": matched, "seq": rec.seq,
             "content": truncate_to_tokens(rec.content, cfg.tag_record_tokens)}
            for rec, matched in self.tags.query(
                current_tags, exclude_agents=[agent_id, *self.blind_agents], exclude_seqs=seen,
                hops=cfg.tag_hops, top_k=cfg.tag_top_k)
        ]
        shared = self.shared.render()
        return {
            "agent_id": agent_id,
            "blind": False,
            "shared": shared,
            "kin": kin,
            "tagged": tagged,
            "short_term": [{"role": m.role, "content": m.content, "seq": m.seq} for m in short],
            "tokens": {
                "shared": estimate_tokens(json.dumps(shared, ensure_ascii=False)),
                "kin": sum(estimate_tokens(k["content"]) for k in kin),
                "tagged": sum(estimate_tokens(t["content"]) for t in tagged),
                "short_term": sum(m.tokens for m in short),
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "config": asdict(self.config),
            "blind_agents": sorted(self.blind_agents),
            "agents": {a: {"parent": self.tree.parent(a), "short_term": [asdict(m) for m in s.messages()]}
                       for a, s in self._short.items()},
            "shared": {"facts": self.shared.facts, "summary": self.shared.summary,
                       "summary_history": self.shared.summary_history},
            "tag_records": [asdict(r) for r in self.tags.records],
            "tag_edges": {k: sorted(v) for k, v in self.tags.edges.items()},
        }

    def save(self, path: Path) -> None:
        """Archive this task's memory; a new task must start from a new manager."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
