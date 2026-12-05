"""Narrow, read-only adapter to the existing ei37 trial tools (F scope)."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import re

from scripts.ecoinvent_features import DEFAULT_SOURCE, infer_basis, runtime_data_path, normalise
from tools.requirement_card import unit_info
from tools.catalogue_scope import apply_product_scope
from tools.mapping_text import fts_query, vocabulary


def safe_path(path):
    p = runtime_data_path(path).resolve()
    if p.suffix.lower() in {'.xls', '.xlsx', '.xlsm', '.xlsb'}:
        raise ValueError('Workbooks are not agent inputs')
    return p


class MappingTrialTools:
    """No public-input, impact, source-file, eval or arbitrary path capability."""

    def __init__(self, index_path=None, allowed_products=None, *, features_path=None,
                 submission_fields=('activity_name','reference_product','geography','unit'), has_exchanges=True):
        """index_path: another copy of the library index (e.g. the masked copy); default is the snapshot."""
        from scripts import ecoinvent_tools as module
        self.allowed_products = allowed_products
        self.features_path = Path(features_path) if features_path else None
        self.submission_fields = tuple(submission_fields)
        self.has_exchanges = has_exchanges
        self.module = module
        self.index_path = safe_path(index_path).absolute() if index_path else None
        if self.index_path is not None and not self.index_path.is_file():
            raise FileNotFoundError(self.index_path)
        if self.index_path is None:
            manifest = json.loads(safe_path(module.SNAP / 'snapshot_manifest.json').read_text(encoding='utf-8-sig'))
            safe_path(manifest['index']['path'])
        self.cache = {}
        # The masked copy preserves descriptions and exchanges of retained records.
        # Deleted datasets are absent from this copy's index; reading their keys fails
        # in the existing get_record() lookup, including before read_exchanges().

    def connect(self):
        """Read-only connection to this agent's library."""
        if self.index_path is None:
            return apply_product_scope(self.module.connect(), getattr(self, "allowed_products", None))
        c = sqlite3.connect(self.index_path.as_uri() + '?mode=ro', uri=True)
        c.row_factory = sqlite3.Row
        c.execute('PRAGMA query_only=ON')
        return apply_product_scope(c, getattr(self, "allowed_products", None))

    def sql_catalogue(self, deadline):
        from tools.mapping_sql_catalogue import Catalogue
        return Catalogue(self.index_path or DEFAULT_SOURCE, deadline, allowed_products=self.allowed_products)

    def exact_product_records(self, name):
        """Enumerate exact product identity over the whole visible catalogue before selecting a page."""
        connection = self.connect()
        try:
            connection.create_function("normalized_product", 1, normalise, deterministic=True)
            matches = connection.execute(
                "SELECT payload FROM records WHERE database_name='ecoinvent' AND normalized_product(product)=?",
                (normalise(name),))
            return [json.loads(row[0]) for row in matches]
        finally:
            connection.close()

    def _call(self, name, **kwargs):
        c = self.connect()
        try:
            return getattr(self.module, name)(c, condition='F', **kwargs)
        finally:
            c.close()

    def search(self, query, offset=0, limit=10):
        """Name/product weighted recall; empty precise recall falls back within this call."""
        if not 1 <= limit <= 50 or offset < 0:
            raise ValueError('Invalid page bounds')
        tokens = re.findall(r'[^\W_]+', query, flags=re.UNICODE)
        if not tokens:
            raise ValueError('Nonempty query required')
        index = self.index_path or DEFAULT_SOURCE
        vocab = vocabulary(index)
        conjunction = fts_query(query, vocab)
        c = self.connect()
        try:
            source = (" FROM search_fts JOIN records r ON r.key=search_fts.key "
                      "WHERE search_fts MATCH ? AND r.database_name='ecoinvent'")
            fields = 'r.key,r.database_name,r.name,r.product,r.geography,r.unit,r.activity_type'
            title_match = '{name product geography}: (' + conjunction + ')'
            exact = c.execute('SELECT count(*)' + source, (title_match,)).fetchone()[0]
            rank_sql = 'bm25(search_fts,0,12,14,4,0.25)'
            if exact:
                count = c.execute('SELECT count(*)' + source, (conjunction,)).fetchone()[0]
                rows = c.execute('SELECT ' + fields + ',' + rank_sql + ' AS rank' + source +
                                 ' ORDER BY rank,r.key LIMIT ? OFFSET ?', (conjunction, limit, offset)).fetchall()
                records = [dict(r) for r in rows]
                retrieval = {'mode': 'name_product_weighted_fts', 'precise_hits': exact}
            else:
                disjunction = fts_query(query, vocab, operator='OR')
                lexical = c.execute('SELECT ' + fields + ',' + rank_sql + ' AS rank' + source +
                                    ' ORDER BY rank,r.key LIMIT 50',
                                    ('{name product geography}: (' + disjunction + ')',)).fetchall()
                from tools.proxy_estimator import local_vector_hits
                features = getattr(self, 'features_path', None) or index.parent / 'proxy_features_ei37_v1.sqlite'
                vector, vector_mode = local_vector_hits(index, features,
                                                       query=query, limit=50, **({"allowed_products": self.allowed_products} if getattr(self,"allowed_products",None) is not None else {}))
                scores, by_key = {}, {}
                for rank, row in enumerate(lexical, 1):
                    by_key[row['key']] = dict(row)
                    scores[row['key']] = scores.get(row['key'], 0) + 1 / (rank + 1)
                for rank, (key, similarity) in enumerate(vector, 1):
                    row = c.execute('SELECT ' + fields + " FROM records r WHERE r.key=? AND r.database_name='ecoinvent'",
                                    (key,)).fetchone()
                    if row is None:
                        continue
                    by_key[key] = dict(row)
                    scores[key] = scores.get(key, 0) + 1 / (rank + 1)
                ordered = sorted(scores, key=lambda key: (-scores[key], key))
                count = len(ordered)
                records = [dict(by_key[key], rank=-scores[key]) for key in ordered[offset:offset + limit]]
                retrieval = {'mode': 'token_vector_fallback', 'precise_hits': 0,
                             'token_hits': len(lexical), 'vector_hits': len(vector), 'embedding': vector_mode}
            return {'matched_records': count, 'offset': offset, 'limit': limit, 'condition': 'F',
                    'ranking': 'FTS weights name=12/product=14/geography=4/documentation=0.25; '
                               'empty precise recall -> token/local-vector rank fusion',
                    'retrieval': retrieval, 'records': records}
        finally:
            c.close()

    def read(self, key):
        r = self._call('get_record', key=key)
        self.cache[key] = r
        info = unit_info(r.get('unit'))
        basis, concentration = infer_basis(r.get('reference_product'))
        # The original record supplies the signed reference amount and raw LCIA.
        # Copy only evidence fields; internal filesystem locators are not tools.
        public = {k: v for k, v in r.items() if k != 'provenance'}
        public.update(unit_dim=info[1] if info else None,
                      to_base=info[2] if info else None,
                      is_waste_treatment=((r.get('reference_amount') or 0) < 0 if self.has_exchanges else None),
                      gwp=r.get('raw_impact_value'), basis_type=basis,
                      basis_concentration=concentration)
        return public

    def read_exchanges(self, key, offset=0, limit=10):
        if key not in self.cache:
            raise ValueError('read the record before read-exchanges')
        if not getattr(self, 'has_exchanges', True):
            return {'key': key, 'exchanges': [], 'available': False,
                    'note': 'The connected catalogue does not publish exchange data.'}
        safe_path(self.cache[key]['provenance']['upr_path'])
        r = self._call('read_exchanges', key=key, offset=offset, limit=limit)
        r = {k: v for k, v in r.items() if k != 'source'}
        return r
