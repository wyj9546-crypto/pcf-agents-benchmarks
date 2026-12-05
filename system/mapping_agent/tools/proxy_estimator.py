"""B3-trim v1: a separate, deterministic proxy-estimation implementation.

Only the declared ecoinvent snapshot and its companion feature store are read.
No Mapping trial answers or review material are accessed.
"""
from __future__ import annotations

import collections
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import statistics
from functools import lru_cache
from typing import Any, Iterable, Mapping

from scripts.ecoinvent_features import (
    COUNTRY_PARENT, DEFAULT_MODEL, DEFAULT_OUTPUT, DEFAULT_SOURCE, load_config, normalise,
    runtime_data_path,
)
from tools.catalogue_scope import apply_product_scope
from tools.requirement_card import RequirementCard, unit_info
from tools.mapping_text import fts_query, tokens, vocabulary, word_set

_ALLOWED_ROLES = {'ordinary transforming', 'ordinary transforming activity',
                  'market activity', 'market group', 'production mix'}
_EXCLUSION_REASONS = {'different_route', 'wrong_basis', 'boundary_mismatch',
                      'wrong_role', 'wrong_geography_scope'}
_ENCODER: Any = None
_ENCODER_ATTEMPTED = False
SEMANTIC_PREFERENCE = 0.05  # bounded adjustments to the existing 0..1 similarity score


def _local_encoder():
    global _ENCODER, _ENCODER_ATTEMPTED
    if _ENCODER_ATTEMPTED:
        return _ENCODER
    _ENCODER_ATTEMPTED = True
    if not (runtime_data_path(DEFAULT_MODEL) / 'model.safetensors').is_file():
        return None
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    try:
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        _ENCODER = SentenceTransformer(str(DEFAULT_MODEL), local_files_only=True, device='cpu')
    except (ImportError, OSError, RuntimeError, ValueError):
        _ENCODER = None
    return _ENCODER


def _tokens(text: str | None) -> set[str]:
    return word_set(text)


def _token_similarity(a: str | None, b: str | None) -> float:
    left, right = _tokens(a), _tokens(b)
    return len(left & right) / len(left | right) if left and right else 0.0


def _cosine(query_vector: Any, blob: bytes | None, query: str, target: str) -> float:
    if query_vector is None or blob is None:
        return _token_similarity(query, target)
    import numpy as np
    vec = np.frombuffer(blob, dtype='<f4')
    if len(vec) != len(query_vector):
        return _token_similarity(query, target)
    norm = float(np.linalg.norm(vec) * np.linalg.norm(query_vector))
    return float(np.dot(query_vector, vec) / norm) if norm else 0.0


def _query_vectors(card: RequirementCard, feature_meta: Mapping[str, Any]):
    if feature_meta.get('embedding', {}).get('mode') != 'local_embeddings':
        return None, None, 'bm25_token_fallback'
    encoder = _local_encoder()
    if encoder is None:
        return None, None, 'bm25_token_fallback'
    identity = ' '.join(_entity_queries(card)) or card.name_en
    texts = [identity, card.tech_hint or card.name_en]
    if card.material_function_terms:
        texts.append(' '.join(card.material_function_terms))
    if card.parent_system_terms:
        texts.append(' '.join(card.parent_system_terms))
    vectors = encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True,
                             convert_to_numpy=True)
    product = .85 * vectors[0] + .15 * vectors[2] if card.material_function_terms else vectors[0]
    if card.parent_system_terms:
        product = .8 * product + .2 * vectors[-1]
    return product, vectors[1] if card.tech_hint else None, 'bm25_vector'


def _read_only(path: Path) -> sqlite3.Connection:
    c = sqlite3.connect(runtime_data_path(path).absolute().as_uri() + '?mode=ro&immutable=1', uri=True)
    c.row_factory = sqlite3.Row
    return c


def _metadata(c: sqlite3.Connection) -> dict[str, Any]:
    return {r['key']: json.loads(r['value']) for r in c.execute('SELECT key,value FROM metadata')}


@lru_cache(maxsize=4)
def _vector_rows(source, features, source_mtime, feature_mtime, allowed_products=None):
    """Cache vectors for this library copy, including its existing masking."""
    import numpy as np
    sc, fc = _read_only(Path(source)), _read_only(Path(features))
    try:
        apply_product_scope(sc, allowed_products)
        visible = {r[0] for r in sc.execute("SELECT key FROM records WHERE database_name='ecoinvent'")}
        rows = [(r['key'], np.frombuffer(r['emb_product'], dtype='<f4'))
                for r in fc.execute('SELECT key,emb_product FROM features WHERE emb_product IS NOT NULL')
                if r['key'] in visible]
    finally:
        sc.close()
        fc.close()
    if not rows:
        return (), np.empty((0, 0), dtype='float32')
    keys, vectors = zip(*rows)
    matrix = np.stack(vectors)
    return keys, matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def local_vector_hits(source, features, *, query=None, vector=None, limit=50, allowed_products=None):
    """Installed all-MiniLM-L6-v2 only; no download, network or paid API."""
    import numpy as np
    source, features = runtime_data_path(source), runtime_data_path(features)
    if not features.is_file():
        return [], 'local_feature_file_missing'
    if vector is None:
        encoder = _local_encoder()
        if encoder is None:
            return [], 'local_encoder_unavailable'
        vector = encoder.encode([query], show_progress_bar=False, normalize_embeddings=True,
                                convert_to_numpy=True)[0]
    keys, matrix = _vector_rows(str(source), str(features), source.stat().st_mtime_ns,
                                features.stat().st_mtime_ns, allowed_products)
    if not keys or matrix.shape[1] != len(vector):
        return [], 'local_vectors_unavailable'
    norm = float(np.linalg.norm(vector))
    scores = matrix @ (vector / norm if norm else vector)
    order = sorted(range(len(keys)), key=lambda i: (-float(scores[i]), keys[i]))[:limit]
    return [(keys[i], float(scores[i])) for i in order], 'all-MiniLM-L6-v2'


_SHAPES = set(tokens(
    'film films foil foils sheet sheets label labels bag bags strip strips tape tapes fabric fabrics '
    'pipe pipes tube tubes component components part parts layer layers panel panels rod rods wire wires '
    'sleeve sleeves pellet pellets granulate granules foam foams board boards moulded molded extruded'))
_FORM_WORDS = _SHAPES | set(tokens(
    'resin resins transfer printed packaging material materials polymer polymers thermoplastic thermoset elastomer '
    'extract extracts concentrate concentrates concentrated extracted binder binders'))
_FUNCTION_WORDS = set(tokens(
    'agent agents additive additives modifier modifiers accelerator inhibitor retarder plasticiser '
    'plasticizer filler stabiliser stabilizer aid aids service services formulation formulations'))
_RELATION = re.compile(r'(?:\s*[-‐‑‒–—]\s*|\s+)(?:based|filled|reinforced|coated)\b', re.I)
_HEAD_STOP = set(tokens(
    'based filled reinforced coated grade grades type types compound compounds material materials '
    'product products agent agents additive additives generic general industrial chemical chemicals '
    'organic inorganic synthetic plastic specific alternative standard raw bulk carrier category '
    'a an for as or on to other industrial processing'))
_FORMULATED = word_set('polymer copolymer resin dispersion emulsion rubber elastomer binder latex adhesive')
_FORMULATED_SUPPLY = _FORMULATED | word_set('oil oils')
_DISPERSED = word_set('dispersion emulsion latex')
_FORMING_SERVICE = re.compile(
    r'^(?:(?:(?:impact|section bar|co)[ -])?extrusion|(?:stretch )?(?:blow |injection )?mou?lding|'
    r'calendering|thermoforming|(?:deep |wire )?drawing|(?:hot |cold |sheet |section bar )rolling|'
    r'forging|casting|tempering|heat treatment|surface treatment|anodi[sz]ing|'
    r'(?:hot[- ]dip )?galvani[sz]ing|laminat(?:ing|ion)|(?:anti-reflex[- ])?coating|'
    r'bleaching(?: and dyeing)?|merceri[sz](?:ing|ation)|texturi[sz]ing|texturing)'
    r'(?=$|,|\s+(?:service\b|of\b|on\b))', re.I)


def forming_service(product):
    """Use the delivered reference product, which also identifies a market for a service."""
    name = re.sub(r'^market (?:group )?for\s+', '', str(product or '').strip(), flags=re.I)
    return bool(_FORMING_SERVICE.match(name) or re.search(r'\b(?:processing|treatment|finishing|forming) service\b', name, re.I))


def mark_forming_service(row):
    if forming_service(row.get('reference_product') or row.get('product') or row.get('name')):
        return dict(row, processing_service_only=True, supply_role_note='[纯加工/处理服务，不含材料本体]')
    return row


def material_demand(card):
    if card.category not in ('materials', 'electricity_intensive') or card.role_hint == 'own_process':
        return False
    target = card.name_en.casefold().removeprefix('market for ').strip()
    text = card.original_question or card.name_raw
    if forming_service(target) or re.search(
            r'(?:清单类型|需求类型)[：:]\s*(?:加工服务|工艺服务|加工工序)|\b(?:processing|forming) service\b', text, re.I):
        return False
    if re.search(r'清单类型[：:]\s*(?:原材料|材料输入|资源输入)', text):
        return True
    return not (_waste_demand(card) or re.search(
        r'\b(?:extrusion|mou?lding|calendering|thermoforming|rolling|forging|drawing)(?: service)?$', target))


def _rough_material(card):
    return card.task_mode == 'rough' and material_demand(card)


def product_name(row):
    return str(row.get('reference_product') or row.get('product') or '').strip().casefold()


def diverse_rows(rows, exact_name):
    """Keep the score order and up to two representatives for each non-exact product."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[product_name(row)].append(row)
    keep = set()
    for name, group in groups.items():
        if not name or name == (exact_name or '').strip().casefold() or len(group) <= 2:
            keep.update(r['key'] for r in group)
            continue
        def market(r):
            return str(r.get('activity_type') or r.get('name') or '').casefold().startswith('market')
        first = group[0]
        second = next((r for r in group[1:] if market(r) != market(first)), group[1])
        keep.update((first['key'], second['key']))
    return [r for r in rows if r['key'] in keep]


def generic_products(sc, terms, vocab, geography):
    """Locate the visible product named by each generic demand term through the product index."""
    ignored = word_set('generic general bulk industrial basic common raw category')
    best = {}
    for term in terms:
        words = word_set(term) - ignored
        if not words:
            continue
        query = 'product : (' + fts_query(' '.join(sorted(words)), vocab) + ')'
        rows = sc.execute('SELECT r.key,r.product,r.geography,r.activity_type FROM search_fts '
                          'JOIN records r ON r.key=search_fts.key WHERE search_fts MATCH ? '
                          "AND r.database_name='ecoinvent' ORDER BY bm25(search_fts,0,12,14,4,.25),r.key", (query,))
        matched = [r for r in rows if words == word_set(r['product']) - ignored]
        if matched:
            row = min(matched, key=lambda r: (bool(geography) and r['geography'] != geography,
                                               not str(r['activity_type']).startswith('market'), r['key']))
            best.setdefault(row['product'], (row['key'], term))
    return list(best.values())


def merged_menu(rows, exact_name):
    """Preserve SQL evidence order and place up to two additional generic products within 15."""
    rows = list({r['key']: r for r in rows}.values())
    anchors = sorted((r for r in rows if r.get('sql_handover_rank')),
                     key=lambda r: r['sql_handover_rank'])
    anchor_keys = {r['key'] for r in anchors}
    primary = [r for r in rows if r['key'] not in anchor_keys and not r.get('generic_tail')]
    kept = anchors + [r for r in diverse_rows(anchors + primary, exact_name) if r['key'] not in anchor_keys]
    generics = {}
    for row in rows:
        if row.get('generic_tail_term') or row.get('generic_tail'):
            generics.setdefault(product_name(row), row)
    # A generic product already represented in the head consumes no extra seat.
    head = {product_name(r) for r in kept[:13]}
    extra = []
    for product, candidate in generics.items():
        if product not in head:
            representative = next((r for r in kept if product_name(r) == product), candidate)
            extra.append(representative)
            if len(extra) == 2:
                break
    # Merge in order: anchors (even if a product has many observed rows), then
    # the general ranking. Only the last seats of the first 15 can be reserved.
    extra_keys = {r['key'] for r in extra}
    base = [r for r in kept if r['key'] not in extra_keys]
    cut = min(len(base), 15 - len(extra))
    return base[:cut] + extra + base[cut:]


def add_product_information(connection, rows):
    """Bring descriptive data from the visible records into the feature projections."""
    by_key = {r['key']: r for r in rows}
    if not by_key or 'payload' not in {r[1] for r in connection.execute('PRAGMA table_info(records)')}:
        return
    keys = list(by_key)
    for offset in range(0, len(keys), 400):
        batch = keys[offset:offset + 400]
        params = ','.join('?' for _ in batch)
        result = connection.execute(f"""SELECT key, coalesce(nullif(json_extract(payload,'$.product_information'),''),
            nullif(json_extract(payload,'$.product_comment'),''), json_extract(payload,'$.general_comment'))
            FROM records WHERE key IN ({params})""", batch)
        for key, information in result:
            if information:
                by_key[key]['product_information'] = information


def corresponding_material(card, service, candidate):
    if not product_name(candidate) or forming_service(product_name(candidate)):
        return False
    if candidate.get('is_waste_treatment') or product_name(candidate).startswith(('waste ', 'treatment of ')):
        return False
    object_words = word_set(product_name(service)) | word_set(card.name_en)
    identity = word_set(' '.join((card.name_en, *card.core_entity_terms, *card.identity_terms)))
    anchors = (identity & object_words) - (_PROCESS_WORDS | _GENERIC_WORDS | _HEAD_STOP | _FORM_WORDS)
    return bool(anchors & word_set(product_name(candidate)))


def material_prompt_scope(terms):
    """Attach form/role advice only when the public description raises the corresponding issue."""
    groups = [set(tokens(t)) for t in terms if t]
    if any(g & _SHAPES for g in groups):
        return 'shape'
    if any(g & _FUNCTION_WORDS for g in groups) and all(
            all(w in _FUNCTION_WORDS or len(w) == 1 or w.isdecimal() for w in g) for g in groups):
        return 'function'
    return None


def _head_words(term):
    # In "X-coated Y" the left constituent identifies the coating. The
    # relationship and the shape/function of Y are not substance names.
    left = _RELATION.split(term, maxsplit=1)[0]
    stop = _HEAD_STOP | _FORM_WORDS | _FUNCTION_WORDS | _GENERIC_WORDS
    return [word for word in tokens(left) if word not in stop and not word.isdecimal()
            and (len(word) > 1 or left != term)]


def _material_stems(card):
    terms = (card.name_en, *card.identity_terms, *card.core_entity_terms, *card.proxy_terms)
    return tuple(dict.fromkeys(head for term in terms if (head := ' '.join(_head_words(term)))))


def _carrier_noun(term):
    words = _head_words(term)
    return (' '.join(words) if _RELATION.search(term) else words[-1]) if words else ''


def _reference_hits(sc, source, features, term, vocab, use_vectors, allowed_products):
    """Query the reference-product field and its local embedding independently of the whole item."""
    def lexical(phrase):
        expression = 'product : (' + fts_query(phrase, vocab) + ')'
        return [r[0] for r in sc.execute(
            """SELECT r.key FROM search_fts JOIN records r ON r.key=search_fts.key
               WHERE search_fts MATCH ? AND r.database_name='ecoinvent'
               ORDER BY bm25(search_fts,0,12,14,4,0.25),r.key LIMIT 50""", (expression,))]
    lexical_keys = lexical(term)
    vector_keys = []
    if use_vectors and (lexical_keys or not re.fullmatch(r'[a-z]{1,4}', term, re.I)):
        hits, _ = local_vector_hits(source, features, query=term, limit=50, allowed_products=allowed_products)
        vector_keys = [key for key, _ in hits]
    scores = collections.Counter()
    for channel in (lexical_keys, vector_keys):
        for rank, key in enumerate(channel, 1):
            scores[key] += 1 / (10 + rank)
    return sorted(scores, key=lambda key: (-scores[key], key)), len(lexical_keys), len(vector_keys)


def _chemical_family(word):
    # An acid adjective and its derived salt/ester may share a lexical root.
    # Use this solely as a weak expansion cue, never as a declaration of identity.
    match = re.fullmatch(r'([a-z]{4,})(?:ic|ate)', word)
    return match.group(1) if match else None


def _proxy_product_seats(sc, card, vocab, limit=6):
    """Reserve distinct products using only FTS in the visible reference-product column."""
    context = word_set(' '.join((card.name_en, *card.identity_terms, *card.core_entity_terms,
                                *card.proxy_terms, *card.material_function_terms, *card.parent_system_terms)))
    generic_words = word_set(' '.join(_HEAD_STOP | _GENERIC_WORDS | _FUNCTION_WORDS))
    by_term = {}
    for term in dict.fromkeys(card.proxy_terms):
        words = word_set(term)
        if len(words) < 2 or not _head_words(term):
            continue
        head = word_set(_carrier_noun(term))
        wanted = words - generic_words
        # Industrial terms sometimes specify a family and a formulation sold under
        # a different physical form. Query either cue, then rank their joint evidence.
        if not wanted:
            continue
        roots = {root for word in wanted if (root := _chemical_family(word))}
        related = {w for w in vocab if roots and _chemical_family(w) in roots}
        forms = _DISPERSED if words & _DISPERSED else set()
        query_words = sorted(wanted | related | forms)
        expr = 'product : (' + fts_query(' '.join(query_words), vocab, operator='OR') + ')'
        rows = sc.execute('''SELECT r.key,r.product,r.geography FROM search_fts
             JOIN records r ON r.key=search_fts.key WHERE search_fts MATCH ?
             AND r.database_name='ecoinvent' ORDER BY bm25(search_fts,0,12,14,4,.25),r.key''', (expr,))
        best = {}
        for idx, (key, product, geo) in enumerate(rows):
            pwords = word_set(product)
            overlap = wanted & pwords
            family_match = bool(related & pwords)
            form_match = bool(forms & pwords)
            if not (overlap or family_match or form_match):
                continue
            # Fully specified product, material/carrier head, and supplied formulation
            # are complementary evidence; a match in a use qualifier alone is weaker.
            primary = word_set(product.split(', for ')[0])
            score = (2 * len(overlap) / len(wanted) + float(wanted <= pwords)
                     + .65 * family_match + .45 * form_match + .75 * (family_match and form_match)
                     + .85 * bool(head & primary) + .45 * bool(context & pwords & _FORMULATED_SUPPLY)
                     + .75 * bool(context & _FORMULATED and pwords & _FORMULATED_SUPPLY)
                     + .45 * len((context - words) & primary) / max(1, len(primary))
                     - .12 * len(primary - context) - .65 * forming_service(product)
                     - .8 * bool(pwords & {'waste','scrap','spent'})
                     - .55 * bool(', for ' in product and not word_set(product.split(', for ',1)[1]) & context))
            # Resolve regional duplicates only after comparing products. Keep a real visible row.
            order = (score, bool(card.geography and card.geography == geo), -idx)
            if product not in best or order > best[product][0]:
                best[product] = (order, key)
        by_term[term] = sorted(((o[0], p, k) for p, (o, k) in best.items()),
                              key=lambda item: (-item[0], item[1], item[2]))
    # One strong product per phrase first, then fill the remaining seats. Duplicate
    # regional records or near-identical queries cannot consume the whole reserve.
    selected = {}
    remaining = sorted(((score, term, prod, key) for term, hits in by_term.items()
                        for score, prod, key in hits), key=lambda x: (-x[0], x[1], x[2], x[3]))
    first = {term: hits[0][1] for term, hits in by_term.items() if hits}
    for _, term, product, key in [r for r in remaining if first.get(r[1]) == r[2]] + remaining:
        selected.setdefault(product, (key, term))
        if len(selected) == limit:
            break
    evidence = [dict(term=term, kind='proxy_term', fts=len(hits),
                     retained_products=[p for p, (_, query) in selected.items() if query == term])
                for term, hits in by_term.items()]
    return selected, evidence


def _retrieve(source: Path, features: Path, card: RequirementCard, extra_queries=(), allowed_products=None):
    """Union of the existing F-scope FTS50 and product-vector top50."""
    sc = _read_only(source)
    fc = _read_only(features)
    try:
        apply_product_scope(sc, allowed_products)
        apply_product_scope(fc, allowed_products, "features")
        meta = _metadata(fc)
        if not meta.get('completed') or meta.get('schema_version') != 'proxy-features-ei37-v1':
            raise ValueError('Feature database is incomplete or incompatible')
        if (features.parent / meta['source_path']).resolve() != source.resolve():
            raise ValueError('Feature database was built from a different index path')
        q_product, q_tech, retrieval_mode = _query_vectors(card, meta)
        name_tokens = tokens(card.name_en)
        vocab = vocabulary(source)
        quote = lambda t: '(' + fts_query(t, vocab) + ')'
        queries = []
        if card.core_entity_terms:
            queries.append(' OR '.join(quote(t) for t in card.core_entity_terms))
        if card.identity_terms:  # short substance names first; long qualified names often hit nothing
            queries.append(' OR '.join(quote(t) for t in card.identity_terms))
        if name_tokens:
            queries += [fts_query(card.name_en, vocab), fts_query(card.name_en, vocab, operator='OR')]
        rows = []
        for match in queries:
            rows = sc.execute('''SELECT r.key FROM search_fts JOIN records r ON r.key=search_fts.key
                                 WHERE search_fts MATCH ? AND r.database_name='ecoinvent'
                                 ORDER BY bm25(search_fts,0,12,14,4,0.25),r.key LIMIT 50''', (match,)).fetchall()
            if rows:
                break
        fts_keys = [r['key'] for r in rows]
        for term in dict.fromkeys([*card.parent_system_terms, *extra_queries]):
            related = sc.execute('''SELECT r.key FROM search_fts JOIN records r ON r.key=search_fts.key
                                   WHERE search_fts MATCH ? AND r.database_name='ecoinvent'
                                   ORDER BY bm25(search_fts,0,12,14,4,0.25),r.key LIMIT 20''',
                                 (quote(term),)).fetchall()
            fts_keys = list(dict.fromkeys(fts_keys + [r['key'] for r in related]))
        if rows and card.supply_role == 'market' and card.identity_terms:
            # Market records are few among hundreds of producers; fetch them explicitly.
            market = sc.execute('''SELECT r.key FROM search_fts JOIN records r ON r.key=search_fts.key
                                   WHERE search_fts MATCH ? AND r.database_name='ecoinvent'
                                   ORDER BY bm25(search_fts,0,12,14,4,0.25),r.key LIMIT 20''',
                                (' OR '.join(quote('market for ' + t) for t in card.identity_terms),)).fetchall()
            fts_keys = list(dict.fromkeys([r['key'] for r in market] + fts_keys))
        if rows and card.geography:
            # Common products have hundreds of regional records; also fetch the requested region's.
            try:
                local = sc.execute('''SELECT r.key FROM search_fts JOIN records r ON r.key=search_fts.key
                                      WHERE search_fts MATCH ? AND r.database_name='ecoinvent' AND upper(r.geography)=?
                                      ORDER BY bm25(search_fts,0,12,14,4,0.25),r.key LIMIT 20''',
                                   (match, str(card.geography).upper())).fetchall()
            except sqlite3.OperationalError:  # index without a geography column
                local = []
            fts_keys = list(dict.fromkeys([r['key'] for r in local] + fts_keys))
        vector_keys = []
        if q_product is not None:
            hits, _ = local_vector_hits(source, features, vector=q_product, limit=50, **({"allowed_products": allowed_products} if allowed_products is not None else {}))
            vector_keys = [key for key, score in hits]
        base_keys = dict.fromkeys(fts_keys + vector_keys)
        union = dict(base_keys)
        channels = []
        proxy_seats, evidence = {}, []
        if _rough_material(card):
            named = {' '.join(_head_words(t)) for t in (card.name_en, *card.identity_terms, *card.core_entity_terms)}
            for term in _material_stems(card):
                kind = 'material_stem' if term in named else 'proxy_material_stem'
                hits, lexical_count, vector_count = _reference_hits(
                    sc, source, features, term, vocab, q_product is not None, allowed_products)
                union.update(dict.fromkeys(hits))
                channels.append((term, kind, hits, lexical_count, vector_count))
        if card.task_mode == 'rough' and card.proxy_terms:
            proxy_seats, evidence = _proxy_product_seats(sc, card, vocab)
            union.update(dict.fromkeys(key for key, _ in proxy_seats.values()))
        tails = generic_products(sc, card.generic_proxy_terms, vocab, card.geography) if card.task_mode == 'rough' else []
        union.update(dict.fromkeys(key for key, _ in tails))
        candidates = {}
        for key in union:
            row = fc.execute('SELECT * FROM features WHERE key=?', (key,)).fetchone()
            if row is None:
                raise ValueError(f'Feature missing for retrieved key: {key}')
            candidates[key] = dict(row)
        for key, term in tails:
            candidates[key]['generic_tail_term'] = term
        for key, term in proxy_seats.values():
            candidates[key].setdefault('recall_sources', []).append('proxy_term')
            candidates[key].setdefault('reference_queries', []).append(term)
        has_named_material = any(nfts for _, _, _, nfts, _ in channels)
        for term, kind, hits, lexical_count, vector_count in channels:
            products = set()
            words = word_set(term)
            related = []
            vector_materials = []
            for key in hits:
                row = candidates[key]
                product = row['reference_product']
                product_words = word_set(product)
                if (forming_service(product) or row.get('is_waste_treatment')
                        or product_words & {'waste', 'scrap', 'spent'}):
                    continue  # Only the extra reserved places are for foreground material supplies.
                if words <= product_words and lexical_count:
                    related.append(key)
                elif row.get('unit_dim') == 'mass':
                    vector_materials.append(key)
            if kind == 'material_stem' and not related and not has_named_material and vector_count:
                # Only longer descriptions may supply vector-only alternatives.
                kind, related = 'material_vector', vector_materials
            for key in related:
                row = candidates[key]
                product = row['reference_product']
                if product in products:
                    continue
                products.add(product)
                row.setdefault('recall_sources', []).append(kind)
                row.setdefault('reference_queries', []).append(term)
                if len(products) >= (3 if kind == 'material_stem' else 2):
                    break
            evidence.append(dict(term=term, kind=kind, fts=lexical_count, vector=vector_count,
                                 retained_products=sorted(products)))
        # The full primary and expansion recall is kept. Supplement it with the retained
        # reference-product hits, rather than injecting every off-topic vector neighbour.
        combined = [row for key, row in candidates.items() if key in base_keys or row.get('reference_queries') or row.get('generic_tail_term')]
        add_product_information(sc, combined)
        return combined, q_product, q_tech, {
            'mode': retrieval_mode, 'fts_count': len(fts_keys), 'vector_count': len(vector_keys),
            'union_count': len(combined), 'reference_queries': evidence}
    finally:
        sc.close()
        fc.close()


def _agent_exclusions(items: Iterable[Mapping[str, str]], *, proxy_fallback: bool = False) -> dict[str, str]:
    result = {}
    allowed = _EXCLUSION_REASONS | {'different_material'} if proxy_fallback else _EXCLUSION_REASONS
    for item in items:
        if not isinstance(item, Mapping) or not item.get('key') or item.get('reason') not in allowed:
            raise ValueError('agent_exclusions require key and an allowed reason')
        key, reason = str(item['key']), str(item['reason'])
        if key in result and result[key] != reason:
            raise ValueError('Conflicting agent exclusion reasons for one key')
        result[key] = reason
    return result


def _basis_factor(card: RequirementCard, candidate: Mapping[str, Any]) -> float | None:
    """Amount of candidate-basis mass per unit demand-basis mass."""
    if not card.basis.known:
        return 1.0
    demand = str(card.basis.type or '').strip().casefold()
    source = str(candidate.get('basis_type') or '').strip().casefold()
    if not source:
        return None
    aliases = {'active_substance_mass': 'active_substance', 'solution': 'solution_mass',
               'dry': 'dry_mass', 'wet': 'wet_mass'}
    demand, source = aliases.get(demand, demand), aliases.get(source, source)
    if demand == source:
        if demand == 'solution_mass':
            demand_conc, source_conc = card.basis.concentration, candidate.get('basis_concentration')
            if demand_conc is None or source_conc is None:
                return None
            if not 0 < float(source_conc) <= 1:
                return None
            return float(demand_conc) / float(source_conc)
        return 1.0
    if demand == 'solution_mass' and source == 'active_substance' and card.basis.concentration:
        return float(card.basis.concentration)
    if demand == 'active_substance' and source == 'solution_mass':
        conc = candidate.get('basis_concentration')
        return 1.0 / float(conc) if conc is not None and 0 < float(conc) <= 1 else None
    return None


def _isic_score(requirement: str | None, candidate: str | None) -> float:
    if not requirement:
        return 0.5
    candidate = str(candidate or '')
    if len(candidate) >= 4 and candidate[:4] == requirement[:4]:
        return 1.0
    if len(candidate) >= 3 and candidate[:3] == requirement[:3]:
        return 0.7
    if len(candidate) >= 2 and candidate[:2] == requirement[:2]:
        return 0.4
    return 0.0


def _geo_score(target: str | None, candidate: Mapping[str, Any], scores: Mapping[str, float]) -> float:
    wanted = str(target or '').strip().upper()
    observed = str(candidate.get('geography') or '').strip().upper()
    regions = set(COUNTRY_PARENT.values())
    def parent_chain(code: str) -> list[str]:
        country = code.split('-', 1)[0]
        chain = [country] if '-' in code and country in COUNTRY_PARENT else []
        region = COUNTRY_PARENT.get(country)
        if region:
            chain.append(region)
        return chain
    def region_for(code: str) -> str | None:
        if code in regions:
            return code
        return COUNTRY_PARENT.get(code.split('-', 1)[0])
    if wanted and observed == wanted:
        return scores['exact']
    if wanted and observed in parent_chain(wanted):
        return scores['parent']
    if observed == 'ROW':
        return scores['RoW']
    if observed == 'GLO':
        return scores['GLO']
    wanted_region = region_for(wanted)
    candidate_region = region_for(observed)
    if wanted_region and candidate_region and wanted_region == candidate_region:
        return scores['same_continent']
    return scores['other']


def _waste_demand(card: RequirementCard) -> bool:
    """Recognise explicit waste-treatment wording, not material content alone."""
    text = normalise(' '.join([card.original_question, card.name_raw, card.name_en,
                              card.tech_hint or '', *card.identity_terms,
                              *card.required_route_terms, *card.material_function_terms]))
    words = set(text.split())
    return (bool(words & {'shredding', 'disposal', 'waste', 'biowaste', 'wastewater', 'eol',
                          'scrap', 'used', 'recycling', 'incineration', 'landfill', 'dismantling'})
            or any(w in text for w in ('treatment of', 'end of life', '废弃', '处置', '报废',
                                      '破碎', '拆解', '回收', '废旧', '垃圾处理')))


# Words that qualify a term but do not identify a substance or route.
_GENERIC_WORDS = {'process', 'processes', 'route', 'method', 'production', 'technology', 'the', 'of',
                  'and', 'from', 'by', 'via', 'with', 'in', 'state', 'solution', 'aqueous', 'product'}


def _word_set(text: Any) -> set[str]:
    return set(re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', str(text or '').casefold()))


def _term_in(term: str, words: set[str]) -> bool:
    """All substantive words of the term occur in the candidate text (order-free)."""
    needed = _word_set(term) - _GENERIC_WORDS
    return bool(needed) and needed <= words


def _word_list(text: Any) -> list[str]:
    return [w for w in re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', str(text or '').casefold())
            if w not in _GENERIC_WORDS]


def _phrase_in(term: str, text: Any) -> bool:
    """The term as a phrase, or spread over whole comma-separated parts ('fibre, polyester')."""
    wanted = _word_list(term)
    if not wanted:
        return False
    if f" {' '.join(wanted)} " in f" {' '.join(_word_list(text))} ":
        return True
    parts = [set(_word_list(p)) for p in str(text or '').split(',')]
    inside = [p for p in parts if p and p <= set(wanted)]
    return bool(inside) and set().union(*inside) == set(wanted)


def _same_substance(card: RequirementCard, product: Any) -> bool:
    if card.proxy_fallback:
        return any(_phrase_in(t, product) for t in card.identity_terms)
    return any(_term_in(t, _word_set(product)) for t in card.identity_terms)


# General process/role vocabulary is not evidence for the object being processed.
# These words never remove records; they only separate entity overlap from process overlap.
_PROCESS_WORDS = word_set('the of and from for with in by to a an process processing '
    'production produce market supply service treatment disposal waste used scrap spent '
    'recycle recycling recovery end life eol landfill incineration dismantling shredding '
    'raw material input output solid generic general category manufacture manufacturing')


def _entity_queries(card):
    terms = card.core_entity_terms or tuple(dict.fromkeys([card.name_en, *card.identity_terms]))
    phrases = [' '.join(w for w in re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', term.casefold())
                        if word_set(w) - _PROCESS_WORDS) for term in terms]
    return [text for text in phrases if text]


def entity_relevance(card, candidate):
    """Continuous object overlap, independent of waste/production boilerplate."""
    words = word_set(' '.join(str(candidate.get(k) or '') for k in
                             ('name', 'reference_product', 'product'))) - _PROCESS_WORDS
    core = [word_set(t) - _PROCESS_WORDS for t in _entity_queries(card)]
    parent = [word_set(t) - _PROCESS_WORDS for t in card.parent_system_terms]
    overlap = lambda terms: max((len(t & words) / len(t) for t in terms if t), default=0.0)
    return max(overlap(core), .9 * overlap(parent))


def _gate(card: RequirementCard, candidate: Mapping[str, Any], exclude: set[str],
          agent_exclusions: Mapping[str, str]) -> tuple[str | None, float | None]:
    key = candidate['key']
    if key in exclude:
        return 'excluded_key', None
    if key in agent_exclusions and not card.proxy_fallback:
        return agent_exclusions[key], None
    # Semantic differences are scored below, never erased by a string-match gate.
    info = unit_info(card.unit)
    if not info or candidate.get('unit_dim') != info[1]:
        return 'unit_dim_mismatch', None
    role = str(candidate.get('activity_type') or '').strip().casefold()
    if role not in _ALLOWED_ROLES:
        return 'activity_type_not_allowed', None
    gwp = candidate.get('gwp')
    if gwp is None or not math.isfinite(float(gwp)) or float(gwp) <= 0:
        return 'gwp_nonpositive_or_missing', None
    factor = _basis_factor(card, candidate)
    if factor is None:
        return 'basis_unconvertible', None
    return None, factor


def _semantic_preferences(card, candidate):
    """Bounded ranking evidence, not a semantic threshold or candidate whitelist."""
    activity = _word_set(candidate.get('name'))
    product = candidate.get('reference_product') or ''
    notes = {}
    entity = entity_relevance(card, candidate)
    if card.proxy_fallback:
        notes['core_entity'] = .30 * entity
    if card.identity_terms:
        notes['identity'] = (SEMANTIC_PREFERENCE * (2 * entity - 1) if card.proxy_fallback else
                             SEMANTIC_PREFERENCE if _same_substance(card, product) else -SEMANTIC_PREFERENCE)
    if card.material_function_terms:
        family = max((_token_similarity(t, product) for t in card.material_function_terms), default=0)
        notes['material_function'] = SEMANTIC_PREFERENCE * family * (entity if card.proxy_fallback else 1)
    if card.required_route_terms:
        notes['required_route'] = (SEMANTIC_PREFERENCE * entity if any(_term_in(t, activity) for t in card.required_route_terms)
                                   else -SEMANTIC_PREFERENCE)
    if card.excluded_route_terms and any(_term_in(t, activity) for t in card.excluded_route_terms):
        notes['excluded_route'] = -SEMANTIC_PREFERENCE
    waste_record = (candidate.get('is_waste_treatment') or
                    bool(_word_set(product) & {'waste', 'scrap', 'spent'}) or
                    'treatment of waste' in str(candidate.get('name') or '').casefold())
    if waste_record:
        text = (card.original_question + ' ' + card.name_raw).casefold()
        forward = (card.category in {'materials', 'electricity_intensive'} and
                   any(t in text for t in ('原材料', '材料输入', '资源', '输入', 'raw material',
                                           'material input', 'feedstock', 'input material', 'resource input')))
        notes['waste_intent'] = (SEMANTIC_PREFERENCE * entity if _waste_demand(card) else
                                -.40 if forward else -SEMANTIC_PREFERENCE)
    elif _waste_demand(card):
        notes['waste_intent'] = -SEMANTIC_PREFERENCE
    is_market = str(candidate.get('activity_type') or '').casefold().startswith('market')
    role = card.supply_role or ('production' if card.role_hint == 'own_process' else None)
    if role:
        notes['supply_role'] = SEMANTIC_PREFERENCE * entity if is_market == (role == 'market') else -SEMANTIC_PREFERENCE
    return notes


def _modes(values: list[Any]) -> set[Any]:
    counts = collections.Counter(values)
    maximum = max(counts.values())
    return {x for x, count in counts.items() if count == maximum}


def _trim(rows: list[dict[str, Any]], cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Apply the user's modal-field clarification to the deduplicated cohort."""
    if len(rows) < cfg['min_for_trim']:
        return rows
    logs = [math.log(r['gwp_base']) for r in rows]
    median = statistics.median(logs)
    mad = statistics.median(abs(x - median) for x in logs)
    def basis(row):
        return row.get('basis_type'), row.get('basis_concentration')
    modes = {'isic4': _modes([r.get('isic4') for r in rows]),
             'basis': _modes([basis(r) for r in rows])}
    labels = {'isic4': 'different_isic4', 'basis': 'different_basis'}
    for row, value in zip(rows, logs, strict=True):
        if abs(value - median) > cfg['mad_c'] * 1.4826 * mad:
            differences = [labels[k] for k in labels
                           if len(modes[k]) == 1 and
                           (basis(row) if k == 'basis' else row.get(k)) not in modes[k]]
            if differences:
                row['status'] = 'trimmed'
                row['reason'] = differences[0]
                row['trim_reasons'] = differences
            else:
                row['outlier_unexplained'] = True
                row['reason'] = 'outlier_unexplained'
    return rows


def _weighted_quantile(items: list[tuple[float, float]], quantile: float) -> float:
    cumulative = 0.0
    ordered = sorted(items)
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= quantile:
            return value
    return ordered[-1][0]


def estimate_from_candidates(card: RequirementCard, candidates: Iterable[Mapping[str, Any]],
                             *, cfg: Mapping[str, Any], exclude_keys: Iterable[str] = (),
                             agent_exclusions: Iterable[Mapping[str, str]] = (),
                             q_product=None, q_tech=None,
                             retrieval: Mapping[str, Any] | None = None,
                             recalled_candidates=()) -> dict[str, Any]:
    """Apply gates, scoring, deduplication, trimming and weighted estimation."""
    validation = card.validate()
    excluded = set(exclude_keys)
    agent_excluded = _agent_exclusions(agent_exclusions, proxy_fallback=card.proxy_fallback)
    result: dict[str, Any] = {'status': validation['status'], 'selected_key': None, 'ef_point': None,
        'ef_interval': None, 'high_uncertainty': True, 'topk': [], 'conversion': None,
        'config_version': cfg['config_version'], 'validation': validation, 'retrieval': dict(retrieval or {})}
    if validation['status'] != 'valid':
        return result
    gated, ranked = [], []
    # Native estimate() resolves recalled keys to features from the current library.
    # Complete synthetic rows can also exercise the same merge without a database.
    by_key = {c['key']: dict(c) for c in candidates}
    for recalled in recalled_candidates:
        key = recalled['key']
        if key not in by_key and 'gwp' in recalled:
            by_key[key] = dict(recalled)
        if key in by_key:
            by_key[key]['recall_sources'] = list(dict.fromkeys(
                [*by_key[key].get('recall_sources', []), *recalled.get('recall_sources', [])]))
            by_key[key]['search_rank'] = recalled.get('search_rank')
            by_key[key]['was_read'] = bool(recalled.get('was_read'))
            for field in ('sql_handover_rank', 'sql_evidence', 'product_information'):
                if recalled.get(field):
                    by_key[key][field] = recalled[field]
    candidates = list(by_key.values())
    material_input = _rough_material(card)
    shaped_input = material_input and material_prompt_scope(
        (card.name_en, *card.core_entity_terms, *card.identity_terms)) == 'shape'
    nonmass_inventory = (card.inventory_dimension or card.unit_dim) in {'length', 'area', 'item'}
    configured = cfg['weights'][card.category]
    tech_query = ' '.join(dict.fromkeys(filter(None, [card.tech_hint, *card.required_route_terms,
                                                      *card.material_function_terms, card.name_en])))
    for raw in candidates:
        c = dict(raw)
        reason, basis_factor = _gate(card, c, excluded, agent_excluded)
        dimensions = {'mass', card.unit_dim, card.inventory_dimension}
        protected = bool(c.get('recall_sources'))
        keep_mapping = card.catalogue_mapping and (protected or (
            (c.get('unit_dim') is None or c['unit_dim'] in dimensions)
            and reason in {'unit_dim_mismatch','basis_unconvertible','gwp_nonpositive_or_missing'}))
        mass_proxy = material_input and nonmass_inventory and c.get('unit_dim') == 'mass' and reason == 'unit_dim_mismatch'
        if mass_proxy:
            keep_mapping = True
        if not reason and (not c.get('reference_amount') or not c.get('to_base')):
            reason = 'basis_unconvertible'
            keep_mapping = card.catalogue_mapping and (protected or c.get('unit_dim') in dimensions)
        if reason and not keep_mapping:
            gated.append({'key': c['key'], 'S': None, 'w': 0.0, 'gwp': c.get('gwp'),
                          'status': 'gated', 'reason': reason, 'name': c.get('name'),
                          'reference_product': c.get('reference_product'), 'geography': c.get('geography')})
            continue
        c['basis_factor'] = basis_factor
        if mass_proxy:
            # No mass-per-item/area/length conversion is known. Mapping may still select the product.
            reason = 'quantity_conversion_required'
        c['numeric_exclusion'] = reason
        if not reason:
            c['gwp_base'] = float(c['gwp']) / (abs(float(c['reference_amount'])) * float(c['to_base'])) * basis_factor
        activity = c.get('name') or c.get('activity_name') or ''
        info = c.get('product_information') or c.get('details') or ''
        if isinstance(info, dict):
            info = ' '.join(str(info[k]) for k in ('technology','product_information','product_comment','general_comment') if info.get(k))
        technology = c.get('technology') or ''
        contextual = max((_token_similarity(tech_query, description) for description in (activity, info, technology)
                          if description), default=0.0)
        tech_score = (max(contextual, _cosine(q_tech, c.get('emb_tech'), card.tech_hint, technology))
                      if card.tech_hint and technology else contextual)
        isic = c.get('isic4') or c.get('isic_code')
        available_dims = [bool(c.get('reference_product')), bool(activity or info or technology),
                          bool(isic), bool(c.get('geography')), c.get('year_mid') is not None]
        present_weight = sum(w for w, present in zip(configured, available_dims) if present)
        weights = [w / present_weight if present and present_weight else 0.0 for w, present in zip(configured, available_dims)]
        components = [_cosine(q_product, c.get('emb_product'), card.name_en, c['reference_product']), tech_score,
            _isic_score(card.isic4, c.get('isic4') or c.get('isic_code')),
            _geo_score(card.geography, c, cfg['geo_scores']),
            0.5 if card.year is None or c.get('year_mid') is None else
            math.exp(-abs(card.year - float(c['year_mid'])) / cfg['time_decay_years'])]
        if card.proxy_fallback:
            components[0] = .75 * components[0] + .25 * entity_relevance(card, c)
        c['effective_weights'] = weights
        c['S'] = sum(a * b for a, b in zip(weights, components, strict=True))
        c['semantic_preferences'] = _semantic_preferences(card, c)
        if material_input or (card.catalogue_mapping and material_demand(card)):
            if forming_service(c.get('reference_product')):
                c['processing_service_only'] = True
                c['semantic_preferences']['forming_service_for_material'] = -.40
            if shaped_input and 'material_stem' in c.get('recall_sources', []):
                c['semantic_preferences']['explicit_material'] = .30
        if c['key'] in agent_excluded and card.proxy_fallback:
            c['semantic_preferences']['model_review_concern'] = -.25
        if c.get('recall_sources'):
            rank = c.get('search_rank')
            c['semantic_preferences']['search_evidence'] = .10 / rank if rank else 0.0
            c['semantic_preferences']['read_evidence'] = .03 if c.get('was_read') else 0.0
        if c.get('sql_handover_rank'):
            c['semantic_preferences']['sql_evidence'] = .10 / c['sql_handover_rank']
        c['S'] += sum(c['semantic_preferences'].values())
        c['score_components'] = components
        c['status'], c['reason'], c['outlier_unexplained'] = 'kept', None, False
        ranked.append(c)
    # Business-role and material consistency are soft preferences and model decisions.
    ranked.sort(key=lambda x: (-x['S'], x['key']))
    available = diverse_rows(ranked, card.name_en) if card.catalogue_mapping else ranked
    selection_keys = {r['key'] for r in available[:cfg['K']]} | {
        r['key'] for r in available if r.get('recall_sources')}
    menu = [r for r in available if r['key'] in selection_keys]
    menu_keys = {r['key'] for r in menu}
    for row in ranked:
        if row['key'] not in menu_keys and (row.get('sql_handover_rank') or row.get('generic_tail_term')):
            menu.append(dict(row, generic_tail=bool(row.get('generic_tail_term'))))
    menu = merged_menu(menu, card.name_en)
    fields = ('key', 'name', 'reference_product', 'geography', 'unit', 'activity_type',
              'technology', 'S', 'recall_sources', 'search_rank', 'was_read', 'semantic_preferences', 'numeric_exclusion',
              'effective_weights')
    result['selection_candidates'] = [
        {k: r.get(k) for k in fields} | {k: r[k] for k in ('processing_service_only','reference_queries',
            'generic_tail','generic_tail_term','sql_handover_rank','sql_evidence','product_information') if k in r}
        for r in menu]
    result['candidate_flow'] = {
        'recalled_keys': [r['key'] for r in recalled_candidates],
        'scored_keys': [r['key'] for r in ranked],
        'selection_keys': [r['key'] for r in result['selection_candidates']],
        'gated': [{'key': r['key'], 'reason': r['reason']} for r in gated],
    }
    top = [r for r in ranked if not r.get('numeric_exclusion')][:cfg['K']]
    groups: dict[str, dict[str, Any]] = {}
    merged = []
    for row in top:
        route = row['route_key']
        if route not in groups:
            groups[route] = row
            row['merged_members'] = []
        else:
            groups[route]['merged_members'].append(row['key'])
            row['status'], row['reason'] = 'merged', 'duplicate_route_key'
            merged.append(row)
    cohort = _trim(list(groups.values()), cfg)
    kept = [r for r in cohort if r['status'] == 'kept']
    if kept:
        peak = max(r['S'] / cfg['softmax_tau'] for r in kept)
        weights = [math.exp(r['S'] / cfg['softmax_tau'] - peak) for r in kept]
        total = sum(weights)
        for r, w in zip(kept, weights, strict=True):
            r['w'] = w / total
        # Weights calculate the numerical estimate, not the submitted mapping answer.
    for r in cohort + merged:
        result['topk'].append({'key': r['key'], 'S': r['S'], 'w': r.get('w', 0.0),
            'gwp': r['gwp'], 'status': r['status'], 'reason': r['reason'],
            'merged_members': r.get('merged_members', []), 'outlier_unexplained': r.get('outlier_unexplained', False),
            'score_components': r['score_components'], 'basis_factor': r['basis_factor'],
            'semantic_preferences': r['semantic_preferences'],
            # Objective record facts so reviewers can check identity/route without a read.
            'name': r.get('name'), 'reference_product': r.get('reference_product'),
            'geography': r.get('geography'), 'unit': r.get('unit'), 'technology': r.get('technology'),
            'activity_type': r.get('activity_type'), 'isic4': r.get('isic4')})
    result['topk'].extend(gated)
    result['topk'].sort(key=lambda r: (r['S'] is None, -(r['S'] or 0), r['key']))
    if not kept:
        if material_input and any(r.get('numeric_exclusion') == 'quantity_conversion_required'
                                  for r in result['selection_candidates']):
            result.update(status='catalogue_mapping', reason='quantity_conversion_required')
            return result
        result.update(status='no_candidate_after_gate', reason='no_candidate_after_gate')
        return result
    log_point = sum(r['w'] * math.log(r['gwp_base']) for r in kept)
    qs = [_weighted_quantile([(math.log(r['gwp_base']), r['w']) for r in kept], q)
          for q in cfg['interval_quantiles']]
    scale = unit_info(card.unit)[2]
    point = math.exp(log_point) * scale
    interval = [math.exp(log_point + cfg['interval_lambda'] * (x - log_point)) * scale for x in qs]
    if len(kept) < cfg['min_for_confidence']:
        interval = [min(r['gwp_base'] for r in kept) * scale,
                    max(r['gwp_base'] for r in kept) * scale]
        result['reason'] = 'few_candidates'
    unexplained = any(r['outlier_unexplained'] for r in kept)
    result.update(status='estimated', ef_point=point, ef_interval=interval,
        high_uncertainty=(interval[1] / interval[0] > cfg['spread_flag_ratio'] or
                          len(kept) < cfg['min_for_confidence'] or unexplained),
        conversion={'demand_unit': card.unit, 'demand_to_base': scale,
                    'candidate_basis_factors': {r['key']: r['basis_factor'] for r in kept},
                    'candidate_reference_amounts': {r['key']: r['reference_amount'] for r in kept},
                    'description': 'raw GWP / abs(reference_amount) / candidate to_base, then basis and demand-unit factors'},
        outlier_unexplained=unexplained)
    return result


def estimate(card: RequirementCard | Mapping[str, Any], exclude_keys=(), agent_exclusions=(), *,
             source: Path | None = None, features: Path | None = None,
             recalled_candidates=(), allowed_products=None) -> dict[str, Any]:
    """source/features: another copy of the library index and its feature file; default is the snapshot."""
    if not isinstance(card, RequirementCard):
        card = RequirementCard.from_mapping(card)
    cfg = load_config()
    validation = card.validate()
    if validation['status'] != 'valid':
        return estimate_from_candidates(card, [], cfg=cfg, exclude_keys=exclude_keys,
                                        agent_exclusions=agent_exclusions)
    source = runtime_data_path(source or os.environ.get('ECOINVENT37_INDEX_PATH', str(DEFAULT_SOURCE)))
    features = runtime_data_path(features or os.environ.get('MAPPING_PROXY_FEATURES_PATH', str(DEFAULT_OUTPUT)))
    if not source.is_file() or not features.is_file():
        return {'status': 'dependency_unavailable', 'reason': 'source_or_feature_database_missing',
                'selected_key': None, 'ef_point': None, 'ef_interval': None, 'high_uncertainty': True,
                'topk': [], 'conversion': None, 'config_version': cfg['config_version']}
    attempts = []
    def attempt(extra_queries=()):
        candidates, qp, qt, retrieval = _retrieve(source, features, card, extra_queries=extra_queries, **({"allowed_products": allowed_products} if allowed_products is not None else {}))
        resolved = []
        if recalled_candidates:
            sc, fc = _read_only(source), _read_only(features)
            try:
                apply_product_scope(sc, allowed_products)
                apply_product_scope(fc, allowed_products, "features")
                by_key = {c['key']: c for c in candidates}
                added = []
                for hint in recalled_candidates:
                    if sc.execute('SELECT 1 FROM records WHERE key=?', (hint['key'],)).fetchone() is None:
                        continue  # Resolve through the chosen visible copy, never the original library.
                    row = fc.execute('SELECT * FROM features WHERE key=?', (hint['key'],)).fetchone()
                    if row is None:
                        continue
                    if hint['key'] not in by_key:
                        added.append(dict(row))
                        by_key[hint['key']] = added[-1]
                    resolved.append(hint)
                add_product_information(sc, added)
                candidates = list(by_key.values())
            finally:
                sc.close(); fc.close()
        outcome = estimate_from_candidates(card, candidates, cfg=cfg, exclude_keys=exclude_keys,
                                        agent_exclusions=agent_exclusions, q_product=qp, q_tech=qt,
                                        retrieval=retrieval, recalled_candidates=resolved)
        attempts.append({'extra_queries': list(extra_queries), 'identity_terms': list(card.identity_terms),
                         'required_route_terms': list(card.required_route_terms),
                         'material_function_terms': list(card.material_function_terms),
                         'status': outcome['status'], 'retrieval': outcome['retrieval']})
        return outcome
    extra = tuple(dict.fromkeys(card.parent_system_terms + card.proxy_terms +
                               card.generic_proxy_terms + card.material_function_terms))
    if card.task_mode == 'rough' and (card.proxy_terms or card.parent_system_terms):
        # _retrieve unions the primary query, expanded queries, and tool evidence in one pass.
        result = attempt(extra)
        result['proxy_terms_used'] = True
    else:
        result = attempt()
        direct = any(r.get('S') is not None and _same_substance(card, r.get('reference_product'))
                     for r in result.get('topk', []))
        if card.proxy_fallback and extra and not direct:
            result = attempt(extra)
            result['proxy_terms_used'] = True
    result['fallback_attempts'] = attempts
    return result
