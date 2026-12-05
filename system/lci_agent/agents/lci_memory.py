"""Task memory as delivered to the agents.

Three parts; parts and related records together at most 1500 tokens, the task card kept whole:
- task card: the public task (product, functional unit, boundary, total mass; sources by id only);
- parts: for each part the call works on, the names along its path from the product and the names of its sibling
  parts, so a worker knows where it sits and what its neighbours already cover;
- related: up to three earlier replies of other agents about the same or directly connected parts (300 tokens each).

Left out on purpose: the claims table (who owns which id), open-issue texts, version hashes, the raw
event log of parent and sibling agents, and the agent's own reply history. They took most of every part expansion
prompt and were mostly bookkeeping. The underlying store is unchanged and still archived in memory.json.
"""
from agents.estimation_protocol import Contract
from agents.memory.hierarchical import MemoryConfig, MemoryManager, estimate_tokens, truncate_to_tokens

BOOKKEEPING = '{"event": "accepted_bom_node"'  # code's own record of an admitted part, not an agent's reply
MAX_SIBLINGS = 20


class MemoryLayers(Contract):
    task_card: bool = True
    parts: bool = True
    related: bool = True
    total_tokens: int = 1500
    related_records: int = 3
    related_record_tokens: int = 300


class PipelineMemory(MemoryManager):
    def __init__(self, task_id, layers):
        super().__init__(task_id, MemoryConfig(tag_top_k=layers.related_records + 5,
                                               tag_record_tokens=layers.related_record_tokens))
        self.layers = layers
        self.parts_index = {}  # node_id -> (name, parent_id), from the parts code has admitted

    def note_part(self, node_id, name, parent_id):
        self.parts_index[node_id] = (name, parent_id)

    def _part_view(self, node_id):
        if node_id not in self.parts_index:
            return None
        path, seen, current = [], set(), node_id
        while current in self.parts_index and current not in seen:
            seen.add(current)
            path.append(self.parts_index[current][0])
            current = self.parts_index[current][1]
        parent = self.parts_index[node_id][1]
        siblings = [name for nid, (name, pid) in self.parts_index.items() if pid == parent and nid != node_id]
        return {"part": node_id, "path": list(reversed(path)), "siblings": siblings[:MAX_SIBLINGS]}

    def build_context(self, agent_id, current_tags=()):
        if agent_id not in self.tree:
            raise KeyError(f"agent {agent_id!r} is not registered")
        if agent_id in self.blind_agents:
            return super().build_context(agent_id, current_tags)
        layers = self.layers
        card = self.shared.render(task_card_only=True)["task_card"] if layers.task_card else {}
        parts = [v for v in (self._part_view(t) for t in dict.fromkeys(current_tags)) if v] if layers.parts else []
        related = []
        if layers.related:
            for record, tags in self.tags.query(list(current_tags), exclude_agents=[agent_id, *self.blind_agents],
                                                hops=self.config.tag_hops, top_k=self.config.tag_top_k):
                if record.content.startswith(BOOKKEEPING):
                    continue
                related.append({"from": record.agent_id, "about": tags,
                                "content": truncate_to_tokens(record.content, layers.related_record_tokens)})
                if len(related) >= layers.related_records:
                    break
        result = {"agent_id": agent_id, "blind": False, "task_card": card, "parts": parts, "related": related}
        # The task card (about 1.1-1.3k tokens on the benchmark) is kept whole; the shared content (parts and
        # related records) is capped: related records go first, then the last parts.
        def size(key):
            return estimate_tokens(__import__("json").dumps(result[key], ensure_ascii=False)) if result[key] else 0
        while size("parts") + size("related") > layers.total_tokens and (result["related"] or result["parts"]):
            (result["related"] or result["parts"]).pop()
        result["tokens"] = {k: size(k) for k in ("task_card", "parts", "related")}
        return result
