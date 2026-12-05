"""Agent-facing, offline-only search over a case-specific published snapshot."""
from __future__ import annotations
import json
import math
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def public_path(path):
    p = Path(path)
    if any(x.casefold() in {'hidden', 'review'} for x in p.parts):
        raise ValueError('Restricted author directory')
    p = p.resolve()
    if any(x.casefold() in {'hidden', 'review'} for x in p.parts):
        raise ValueError('Restricted author directory')
    return p


def tokens(text):
    return re.findall(r'[a-z0-9]+|[\u4e00-\u9fff]', text.casefold())


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class LocalWebSearch:
    def __init__(self, snapshot, log_path, encoder=None):
        self.root = public_path(snapshot)
        self.log_path = public_path(log_path)
        if self.log_path.is_relative_to(self.root):
            raise ValueError('Logs must be outside the frozen snapshot')
        manifest = json.loads(public_path(self.root / 'manifest.json').read_text(encoding='utf8'))
        if manifest.get('stage') != 'filtered' or not manifest.get('case_id'):
            raise ValueError('Only a case-specific filtered snapshot is usable')
        self.case_id = manifest['case_id']
        self.docs = []
        for row in manifest['documents']:
            path = public_path(self.root / row['body_file'])
            if not path.is_relative_to(self.root):
                raise ValueError('Document outside published snapshot')
            self.docs.append({k: row[k] for k in ('title', 'url', 'snippet', 'date')} | {'body': path.read_text(encoding='utf8')})
        self.counts = [Counter(tokens(d['title'] + ' ' + d['body'])) for d in self.docs]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.encoder = encoder
        self.vectors = None
        if encoder is not None:
            try:
                self.vectors = encoder([d['title'] + ' ' + d['body'] for d in self.docs])
                if len(self.vectors) != len(self.docs):
                    raise ValueError('Embedding row count mismatch')
            except Exception:
                self.encoder = None

    def _log(self, operation, argument, outcome):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open('a', encoding='utf8') as f:
            f.write(json.dumps({'at': utc_now(), 'case_id': self.case_id, 'operation': operation,
                                'argument': argument, 'outcome': outcome}, ensure_ascii=False) + '\n')

    def web_search(self, query, k=10):
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            self._log('search', str(query), 'invalid_k')
            raise ValueError('k must be positive')
        if not isinstance(query, str):
            self._log('search', str(query), 'invalid_query')
            raise ValueError('query must be text')
        terms = set(tokens(query))
        n = len(self.docs)
        avg = sum(self.lengths) / max(1, n) or 1
        scores = []
        for c, length in zip(self.counts, self.lengths):
            s = 0.0
            for t in terms:
                df = sum(t in counts for counts in self.counts)
                tf = c[t]
                s += math.log(1 + (n - df + .5) / (df + .5)) * tf * 2.5 / (tf + 1.5 * (.25 + .75 * length / avg))
            scores.append(s)
        ranks = [sorted((i for i in range(n) if scores[i] > 0), key=lambda i: (-scores[i], self.docs[i]['url']))]
        mode = 'bm25'
        if self.encoder is not None:
            try:
                q = self.encoder([query])[0]
                def cosine(v):
                    if len(q) != len(v): raise ValueError('Embedding dimensions differ')
                    return sum(a*b for a,b in zip(q,v)) / ((sum(a*a for a in q)*sum(b*b for b in v))**.5 or 1)
                similarities = [cosine(v) for v in self.vectors]
                ranks.append(sorted((i for i in range(n) if similarities[i] > 0), key=lambda i: (-similarities[i], self.docs[i]['url'])))
                mode = 'bm25_vector'
            except Exception:
                mode = 'bm25_vector_unavailable'
        fused = Counter()
        for ranking in ranks:
            for rank, i in enumerate(ranking, 1): fused[i] += 1 / (60 + rank)
        chosen = sorted(fused, key=lambda i: (-fused[i], self.docs[i]['url']))[:k]
        result = [{key: self.docs[i][key] for key in ('title', 'url', 'snippet', 'date')} for i in chosen]
        self._log('search', query, {'mode': mode, 'urls': [r['url'] for r in result]})
        return result

    def web_fetch(self, url):
        for doc in self.docs:
            if doc['url'] == url:
                self._log('fetch', url, 'found')
                return doc['body']
        self._log('fetch', url, 'not_in_snapshot')
        raise KeyError('URL not in filtered snapshot')


def _configured():
    encoder = local_encoder(os.environ['WEB_SNAPSHOT_MODEL_PATH']) if os.environ.get('WEB_SNAPSHOT_MODEL_PATH') else None
    return LocalWebSearch(os.environ['WEB_SNAPSHOT_PATH'], os.environ['WEB_SNAPSHOT_LOG'], encoder)


def web_search(query, k=10):
    return _configured().web_search(query, k)


def web_fetch(url):
    return _configured().web_fetch(url)


def local_encoder(model_path):
    """Optional offline model; no repository ID or automatic download accepted."""
    path = public_path(model_path)
    if not path.is_dir(): return None
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(str(path), local_files_only=True)
        return lambda texts: model.encode(texts, normalize_embeddings=True).tolist()
    except Exception:
        return None
