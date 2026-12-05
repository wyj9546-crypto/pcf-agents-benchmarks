"""Two opt-in Mapping views over the shared memory package; no cross-case state."""
from copy import deepcopy
import json
import re

from agents.memory import MemoryManager
from agents.memory.hierarchical import truncate_to_tokens


class MappingMemory:
    def __init__(self, case_id, cards, *, public=False, related=False):
        self.public, self.related = public, related
        self.manager = MemoryManager(case_id)
        self.manager.register_agent('main')
        for role in ('retrieval', 'external', 'checker'):
            self.manager.register_agent(role, 'main', blind=role == 'checker')
        self.cards = {c['item_id']: deepcopy(c) for c in cards}
        self.latest = {}
        self.manager.shared.set_fact('task_card', 'case_id', case_id, by='main')
        self.manager.shared.set_fact('task_card', 'requirements', deepcopy(cards), by='main')
        for c in cards:
            self.manager.shared.set_fact('open_issues', c['item_id'], {'status': 'pending'}, by='main')

    @staticmethod
    def tags(card):
        # Deterministic lexical retrieval, not an embedding or identity assertion.
        names = [card.get(k) or '' for k in ('name_en', 'name_raw', 'generic_name_en', 'generic_name_zh')]
        tags = []
        for name in names:
            words = re.findall(r'[^\W_]+', name.casefold())
            if words:
                tags.append('name:' + ' '.join(words))
            tags.extend('material:' + w for w in words if len(w) >= 3 and w not in {
                'for', 'the', 'and', 'production', 'market', 'material', 'process'})
        return list(dict.fromkeys(tags))

    def publish(self, card, record, *, by='main'):
        item = card['item_id']
        decision = {k: deepcopy(record[k]) for k in (
            'item_id', 'decision', 'selected_key', 'reason', 'reason_codes',
            'agent_exclusions', 'estimate_status', 'handback_reason') if k in record}
        decision['requirement'] = {k: card.get(k) for k in ('name_en', 'unit', 'geography', 'tech_hint')}
        decision['rejected_records'] = [{k: x[k] for k in ('key', 'status', 'reason', 'gate_reasons') if k in x}
                                        for x in record.get('topk', []) if x.get('status') not in {'kept', 'selected'}]
        self.manager.shared.set_fact('decisions', item, decision, by=by)
        # Exclusions live on the board as part of each versioned item decision.
        issue = {'status': 'resolved'} if record.get('selected_key') else {
            'status': 'unresolved', 'reason': record.get('handback_reason') or record.get('reason')}
        self.manager.shared.set_fact('open_issues', item, issue, by=by)
        msg = self.manager.record(by, 'decision', json.dumps(decision, ensure_ascii=False), self.tags(card))
        self.latest[item] = msg.seq
        self.manager.shared.set_summary(f'{len(self.latest)}/{len(self.cards)} requirements have judgments.', by='main')

    def context(self, role, ids):
        # Stronger than MemoryManager's task-card-only blind view: no memory at all.
        if role == 'checker':
            return {}
        result = {}
        if self.public:
            result['public'] = deepcopy(self.manager.shared.render())
        if self.related:
            tags = list(dict.fromkeys(t for i in ids for t in self.tags(self.cards[i])))
            current = set(self.latest.values())
            stale = [r.seq for r in self.manager.tags.records if r.seq not in current]
            result['related'] = [
                {'from': rec.agent_id, 'matched_tags': matched, 'seq': rec.seq,
                 'content': truncate_to_tokens(rec.content, self.manager.config.tag_record_tokens)}
                for rec, matched in self.manager.tags.query(tags, exclude_agents=['checker'],
                    exclude_seqs=stale, hops=0, top_k=self.manager.config.tag_top_k)]
        return result

    def archive_and_clear(self):
        archive = json.loads(json.dumps(self.manager.to_dict(), ensure_ascii=False))
        archive['enabled_layers'] = {'public': self.public, 'related': self.related}
        self.manager = None
        self.cards.clear()
        self.latest.clear()
        return archive
