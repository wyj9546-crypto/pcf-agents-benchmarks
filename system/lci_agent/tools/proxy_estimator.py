"""B3-trim v1: a separate, deterministic proxy-estimation implementation.

Only the declared ecoinvent snapshot and its companion feature store are read.
No Mapping trial answers or review material are accessed.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import statistics
from typing import Any, Iterable, Mapping

from scripts.ecoinvent_features import (
    COUNTRY_PARENT, DEFAULT_MODEL, DEFAULT_OUTPUT, DEFAULT_SOURCE, load_config, normalise,
    runtime_data_path,
)
from tools.requirement_card import RequirementCard, unit_info

_ALLOWED_ROLES = {'ordinary transforming', 'ordinary transforming activity',
                  'market activity', 'market group', 'production mix'}
_EXCLUSION_REASONS = {'different_route', 'wrong_basis', 'boundary_mismatch',
                      'wrong_role', 'wrong_geography_scope'}
# A stand-in for a missing substance is never as tight as the records it was averaged from.
_PROXY_MIN_RATIO = 2.0
_ENCODER: Any = None
_ENCODER_ATTEMPTED = False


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
    return set(normalise(text).split())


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
    texts = [card.name_en] + ([card.tech_hint] if card.tech_hint else [])
    vectors = encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True,
                             convert_to_numpy=True)
    return vectors[0], vectors[1] if card.tech_hint else None, 'bm25_vector'


def _read_only(path: Path) -> sqlite3.Connection:
    c = sqlite3.connect(runtime_data_path(path).absolute().as_uri() + '?mode=ro&immutable=1', uri=True)
    c.row_factory = sqlite3.Row
    return c


def _metadata(c: sqlite3.Connection) -> dict[str, Any]:
    return {r['key']: json.loads(r['value']) for r in c.execute('SELECT key,value FROM metadata')}


def _retrieve(source: Path, features: Path, card: RequirementCard):
    """Union of the existing F-scope FTS50 and product-vector top50."""
    sc = _read_only(source)
    fc = _read_only(features)
    try:
        meta = _metadata(fc)
        if not meta.get('completed') or meta.get('schema_version') != 'proxy-features-ei37-v1':
            raise ValueError('Feature database is incomplete or incompatible')
        if Path(meta['source_path']).absolute() != source.absolute():
            raise ValueError('Feature database was built from a different index path')
        q_product, q_tech, retrieval_mode = _query_vectors(card, meta)
        tokens = re.findall(r'[^\W_]+', card.name_en, flags=re.UNICODE)
        quote = lambda t: '"' + t.replace('"', '""') + '"'
        queries = []
        if card.identity_terms:  # short substance names first; long qualified names often hit nothing
            queries.append(' OR '.join(quote(t) for t in card.identity_terms))
        if tokens:
            queries += [' AND '.join(quote(t) for t in tokens), ' OR '.join(quote(t) for t in tokens)]
        rows = []
        for match in queries:
            rows = sc.execute('''SELECT r.key FROM search_fts JOIN records r ON r.key=search_fts.key
                                 WHERE search_fts MATCH ? AND r.database_name='ecoinvent'
                                 ORDER BY bm25(search_fts,0,8,7,4,1),r.key LIMIT 50''', (match,)).fetchall()
            if rows:
                break
        fts_keys = [r['key'] for r in rows]
        if rows and card.supply_role == 'market' and card.identity_terms:
            # Market records are few among hundreds of producers; fetch them explicitly.
            market = sc.execute('''SELECT r.key FROM search_fts JOIN records r ON r.key=search_fts.key
                                   WHERE search_fts MATCH ? AND r.database_name='ecoinvent'
                                   ORDER BY bm25(search_fts,0,8,7,4,1),r.key LIMIT 20''',
                                (' OR '.join(quote('market for ' + t) for t in card.identity_terms),)).fetchall()
            fts_keys = list(dict.fromkeys([r['key'] for r in market] + fts_keys))
        if rows and card.geography:
            # Common products have hundreds of regional records; also fetch the requested region's.
            try:
                local = sc.execute('''SELECT r.key FROM search_fts JOIN records r ON r.key=search_fts.key
                                      WHERE search_fts MATCH ? AND r.database_name='ecoinvent' AND upper(r.geography)=?
                                      ORDER BY bm25(search_fts,0,8,7,4,1),r.key LIMIT 20''',
                                   (match, str(card.geography).upper())).fetchall()
            except sqlite3.OperationalError:  # index without a geography column
                local = []
            fts_keys = list(dict.fromkeys([r['key'] for r in local] + fts_keys))
        vector_keys = []
        if q_product is not None:
            import numpy as np
            ranked = []
            for row in fc.execute('SELECT key,emb_product FROM features WHERE emb_product IS NOT NULL'):
                vec = np.frombuffer(row['emb_product'], dtype='<f4')
                if vec.size == q_product.size:
                    norm = float(np.linalg.norm(vec) * np.linalg.norm(q_product))
                    if norm:
                        ranked.append((float(np.dot(q_product, vec) / norm), row['key']))
            vector_keys = [key for _, key in sorted(ranked, key=lambda x: (-x[0], x[1]))[:50]]
        union = list(dict.fromkeys(fts_keys + vector_keys))
        candidates = []
        for key in union:
            row = fc.execute('SELECT * FROM features WHERE key=?', (key,)).fetchone()
            if row is None:
                raise ValueError(f'Feature missing for retrieved key: {key}')
            candidates.append(dict(row))
        return candidates, q_product, q_tech, {'mode': retrieval_mode, 'fts_count': len(fts_keys),
                                               'vector_count': len(vector_keys), 'union_count': len(union)}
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
    text = normalise(card.name_raw + ' ' + card.name_en)
    words = set(text.split())
    return ((bool(words & {'waste', 'biowaste', 'wastewater'}) and
             bool(words & {'treatment', 'disposal'})) or
            any(w in text for w in ('废物处理', '废弃物处理', '垃圾处理')))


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


def _gate(card: RequirementCard, candidate: Mapping[str, Any], exclude: set[str],
          agent_exclusions: Mapping[str, str]) -> tuple[str | None, float | None]:
    key = candidate['key']
    if key in exclude:
        return 'excluded_key', None
    if key in agent_exclusions:
        return agent_exclusions[key], None
    # Optional hard constraints from the public requirement text (identity, route).
    activity = _word_set(candidate.get('name'))
    if card.identity_terms and not _same_substance(card, candidate.get('reference_product')):
        return 'identity_mismatch', None
    if card.excluded_route_terms and any(_term_in(t, activity) for t in card.excluded_route_terms):
        return 'route_excluded', None
    if card.required_route_terms and not any(_term_in(t, activity) for t in card.required_route_terms):
        return 'route_required_missing', None
    info = unit_info(card.unit)
    if not info or candidate.get('unit_dim') != info[1]:
        return 'unit_dim_mismatch', None
    code = candidate.get('isic4') or candidate.get('isic_code') or ''
    if card.isic4 and (len(code) < 2 or code[:2] != card.isic4[:2]):
        return 'isic_prefix_mismatch', None
    if not _waste_demand(card) and candidate.get('is_waste_treatment'):
        return 'waste_treatment', None
    role = str(candidate.get('activity_type') or '').strip().casefold()
    if card.role_hint == 'own_process' and role in {'market activity', 'market group'}:
        return 'wrong_role', None
    if role not in _ALLOWED_ROLES:
        return 'activity_type_not_allowed', None
    gwp = candidate.get('gwp')
    if gwp is None or not math.isfinite(float(gwp)) or float(gwp) <= 0:
        return 'gwp_nonpositive_or_missing', None
    factor = _basis_factor(card, candidate)
    if factor is None:
        return 'basis_unconvertible', None
    return None, factor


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
                             retrieval: Mapping[str, Any] | None = None) -> dict[str, Any]:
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
    candidates = list(candidates)
    same_substance = [c for c in candidates if not card.identity_terms or
                      _same_substance(card, c.get('reference_product'))]
    if card.required_route_terms and not any(
            _term_in(t, _word_set(c.get('name'))) for c in same_substance for t in card.required_route_terms):
        # A route word that no retrieved activity contains is not usable as a gate.
        card = dataclasses.replace(card, required_route_terms=())
        result['required_route_unmatched'] = True
    for raw in candidates:
        c = dict(raw)
        reason, basis_factor = _gate(card, c, excluded, agent_excluded)
        if reason:
            gated.append({'key': c['key'], 'S': None, 'w': 0.0, 'gwp': c.get('gwp'),
                          'status': 'gated', 'reason': reason})
            continue
        c['basis_factor'] = basis_factor
        c['gwp_base'] = float(c['gwp']) / (abs(float(c['reference_amount'])) * float(c['to_base'])) * basis_factor
        components = [_cosine(q_product, c.get('emb_product'), card.name_en, c['reference_product']),
            0.5 if not card.tech_hint else _cosine(q_tech, c.get('emb_tech'), card.tech_hint, c.get('technology') or ''),
            _isic_score(card.isic4, c.get('isic4') or c.get('isic_code')),
            _geo_score(card.geography, c, cfg['geo_scores']),
            0.5 if card.year is None or c.get('year_mid') is None else
            math.exp(-abs(card.year - float(c['year_mid'])) / cfg['time_decay_years'])]
        c['S'] = sum(a * b for a, b in zip(cfg['weights'][card.category], components, strict=True))
        c['score_components'] = components
        c['status'], c['reason'], c['outlier_unexplained'] = 'kept', None, False
        ranked.append(c)
    if card.identity_terms and ranked:
        # A record whose activity is not about the product is a by-product of something else.
        primary = [c for c in ranked if any(_term_in(t, _word_set(c.get('name'))) for t in card.identity_terms)]
        if primary:
            for c in ranked:
                if c not in primary:
                    gated.append({'key': c['key'], 'S': None, 'w': 0.0, 'gwp': c.get('gwp'),
                                  'status': 'gated', 'reason': 'byproduct_of_other_activity'})
            ranked = primary
    wanted_text = _word_set(' '.join([card.name_raw, card.name_en, card.tech_hint or '']))
    if ranked and 'industry' not in wanted_text:
        # Sector-specific markets stand in only when the requirement names that sector.
        general = [c for c in ranked if 'industry' not in _word_set(c.get('name'))]
        if general:
            for c in ranked:
                if c not in general:
                    gated.append({'key': c['key'], 'S': None, 'w': 0.0, 'gwp': c.get('gwp'),
                                  'status': 'gated', 'reason': 'sector_specific_activity'})
            ranked = general
    if card.supply_role and ranked:
        # Market demand prefers market activities when any exist (and vice versa); otherwise flag.
        is_market = lambda c: str(c.get('activity_type') or '').casefold() in {'market activity', 'market group'}
        wanted = [c for c in ranked if is_market(c) == (card.supply_role == 'market')]
        if wanted:
            for c in ranked:
                if c not in wanted:
                    gated.append({'key': c['key'], 'S': None, 'w': 0.0, 'gwp': c.get('gwp'),
                                  'status': 'gated', 'reason': 'wrong_supply_role'})
            ranked = wanted
        else:
            result['supply_role_relaxed'] = True
    ranked.sort(key=lambda x: (-x['S'], x['key']))
    top = ranked[:cfg['K']]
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
        result['selected_key'] = min(kept, key=lambda r: (-r['w'], r['key']))['key']
    for r in cohort + merged:
        result['topk'].append({'key': r['key'], 'S': r['S'], 'w': r.get('w', 0.0),
            'gwp': r['gwp'], 'status': r['status'], 'reason': r['reason'],
            'merged_members': r.get('merged_members', []), 'outlier_unexplained': r.get('outlier_unexplained', False),
            'score_components': r['score_components'], 'basis_factor': r['basis_factor'],
            # Objective record facts so reviewers can check identity/route without a read.
            'name': r.get('name'), 'reference_product': r.get('reference_product'),
            'geography': r.get('geography'), 'activity_type': r.get('activity_type'), 'isic4': r.get('isic4')})
    result['topk'].extend(gated)
    result['topk'].sort(key=lambda r: (r['S'] is None, -(r['S'] or 0), r['key']))
    if not kept:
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
             source: Path | None = None, features: Path | None = None) -> dict[str, Any]:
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
    def attempt(current):
        candidates, qp, qt, retrieval = _retrieve(source, features, current)
        return estimate_from_candidates(current, candidates, cfg=cfg, exclude_keys=exclude_keys,
                                        agent_exclusions=agent_exclusions, q_product=qp, q_tech=qt,
                                        retrieval=retrieval)
    result = attempt(card)
    if not card.proxy_fallback or result['status'] != 'no_candidate_after_gate':
        return result
    # No record of the substance: named substitutes first, then the nearest records by description.
    stages = [('proxy_terms_used', card.proxy_terms)] if card.proxy_terms else []
    for flag, terms in stages + [('similar_material_used', ())]:
        wider = attempt(dataclasses.replace(card, identity_terms=terms, required_route_terms=()))
        if wider['ef_point'] is not None:
            point, (low, high) = wider['ef_point'], wider['ef_interval']
            wider.update(ef_interval=[min(low, point / _PROXY_MIN_RATIO), max(high, point * _PROXY_MIN_RATIO)],
                         high_uncertainty=True)
            wider[flag] = True
            return wider
    return result
