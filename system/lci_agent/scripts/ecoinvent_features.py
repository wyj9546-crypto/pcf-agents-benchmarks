"""Build a local, supplementary feature database from the frozen ei37 index.

The source index and XML are opened read-only.  No model is downloaded.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).absolute().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.requirement_card import unit_info  # noqa: E402

# Data built from the user's own ecoinvent 3.7 copy (see setup/); PCF_DATA_DIR overrides the location.
DATA = Path(os.environ.get('PCF_DATA_DIR') or ROOT.parents[1] / 'data').absolute()
BASE = DATA / 'ecoinvent37_source'
SNAP = DATA / 'ecoinvent37'
DEFAULT_SOURCE = SNAP / 'mapping_index.sqlite'
DEFAULT_OUTPUT = SNAP / 'proxy_features_ei37_v1.sqlite'
DEFAULT_GEOGRAPHIES = BASE / 'extracted/01_UPR/MasterData/Geographies.xml'
DEFAULT_MODEL = DATA / 'models' / 'all-MiniLM-L6-v2'
CONFIG = ROOT / 'configs/mapping_proxy.yaml'
NS = {'s': 'http://www.EcoInvent.org/EcoSpold02'}

# Heuristic fallback groups, not an official ecoinvent geography containment graph.
_REGIONS = {
    'RER': 'AL AD AT BA BE BG BY CH CY CZ DE DK EE ES FI FR GB GR HR HU IE IS IT '
           'LI LT LU LV MD ME MK MT NL NO PL PT RO RS SE SI SK TR UA UK'.split(),
    'RAS': 'AE AF AM AZ BD BH BN BT CN GE HK ID IL IN IQ IR JP JO KG KH KP KR KW '
           'KZ LA LB LK MM MN MO MV MY NP OM PK PH PS QA SA SG SY TH TJ TL TM TW '
           'UZ VN YE'.split(),
    'RNA': 'CA US MX BM GL'.split(),
    'RLA': 'AG AR BB BO BR BS BZ CL CO CR CU DM DO EC GD GT GY HN HT JM KN LC NI '
           'PA PE PR PY SR SV TT UY VC VE'.split(),
    'RAF': 'AO BF BI BJ BW CD CF CG CI CM CV DJ DZ EG ER ET GA GH GM GN GQ GW KE '
           'KM LR LS LY MA MG ML MR MU MW MZ NA NE NG RE RW SC SD SL SN SO SS ST '
           'SZ TD TG TN TZ UG ZA ZM ZW'.split(),
}
COUNTRY_PARENT = {country: region for region, countries in _REGIONS.items() for country in countries}


def runtime_data_path(path: str | Path) -> Path:
    """Keep evaluator-only benchmark directories out of runtime file access."""
    path = Path(path)
    restricted = {'hidden', 'review'}
    if any(part.casefold() in restricted for part in path.parts):
        raise ValueError('Runtime cannot access hidden/ or review/ directories')
    if any(part.casefold() in restricted for part in path.resolve().parts):
        raise ValueError('Runtime cannot access hidden/ or review/ directories')
    return path


def load_config(path: Path = CONFIG) -> dict:
    import yaml
    with runtime_data_path(path).open(encoding='utf-8') as f:
        return yaml.safe_load(f)


def normalise(text: str | None) -> str:
    return ' '.join(re.findall(r'[^\W_]+', (text or '').casefold(), flags=re.UNICODE))


def route_key(name: str | None, product: str | None) -> str:
    return normalise(name) + ' | ' + normalise(product)


def geo_catalog(path: Path) -> set[str]:
    root = ET.parse(runtime_data_path(path)).getroot()
    return {g.findtext('s:shortname', default='', namespaces=NS).upper()
            for g in root.findall('s:geography', NS)}


def geo_parent(geo: str | None, valid_geographies: set[str]) -> tuple[str | None, str]:
    g = (geo or '').strip().upper()
    # XML identifies available geography names, but contains no explicit hierarchy.
    if g in {'RER', 'RAS', 'RNA', 'RLA', 'RAF', 'ROW'} and 'GLO' in valid_geographies:
        return 'GLO', 'manual_region_global'
    if '-' in g:
        base = g.split('-', 1)[0]
        if base in valid_geographies and base in COUNTRY_PARENT:
            return base, 'code_prefix_heuristic'
    if g in COUNTRY_PARENT:
        return COUNTRY_PARENT[g], 'manual_country_region'
    return None, 'unknown'


def classify_isic(upr_path: str) -> tuple[str | None, str | None]:
    """Read the actual classification code; do not manufacture missing digits."""
    tag = '{' + NS['s'] + '}classification'
    with runtime_data_path(upr_path).open('rb') as f:
        for _, e in ET.iterparse(f, events=('end',)):
            if e.tag != tag:
                continue
            if e.findtext('s:classificationSystem', namespaces=NS) == 'ISIC rev.4 ecoinvent':
                value = e.findtext('s:classificationValue', default='', namespaces=NS)
                match = re.match(r'^\s*(\d{1,4}):', value)
                code = match.group(1) if match else None
                return (code if code and len(code) == 4 else None), code
    return None, None


def category_for(name: str, product: str, isic4: str | None, unit_dim: str | None,
                 cfg: dict) -> tuple[str, str]:
    text = normalise(name + ' ' + product)
    silicon = next(row for row in cfg['electricity_intensive_materials']
                   if row['name'] == 'silicon_and_polysilicon')
    if (isic4 and isic4[:2] in silicon['isic4_prefixes'] and
            product.casefold().startswith(silicon['reference_product_prefix'].casefold())):
        return 'electricity_intensive', silicon['name']
    for row in cfg['electricity_intensive_materials']:
        if row['name'] == 'silicon_and_polysilicon':
            continue
        if isic4 in row['isic4'] and any(normalise(word) in text for word in row['keywords']):
            return 'electricity_intensive', row['name']
    if isic4 == '3510' and 'electricity' in text:
        return 'electricity', 'isic_and_electricity'
    if isic4 in {'4911', '4912', '4921', '4922', '4923', '4930', '5011', '5012',
                 '5021', '5022', '5110', '5120'} or unit_dim in {'mass_distance', 'person_distance'}:
        return 'transport', 'isic_or_distance_unit'
    if isic4 in {'1920', '3530', '3520', '0620', '0610', '0510', '0520'} or (
            unit_dim == 'energy' and any(w in text for w in ('heat', 'steam', 'fuel', 'natural gas'))):
        return 'fuels_heat', 'isic_or_fuel_heat'
    return 'materials', 'default_materials'


def infer_basis(product: str | None) -> tuple[str | None, float | None]:
    """Only identify explicitly described mass bases; otherwise leave unknown."""
    p = (product or '').casefold()
    match = re.search(r'(\d+(?:\.\d+)?)\s*%\s*solution', p)
    fraction = float(match.group(1)) / 100 if match else None
    if 'without water' in p:
        return 'active_substance', fraction
    if 'measured as dry mass' in p or 'dry mass' in p:
        return 'dry_mass', fraction
    if 'measured as wet mass' in p or 'wet mass' in p:
        return 'wet_mass', fraction
    if match:
        return 'solution_mass', fraction
    return None, fraction


def year_mid(row: dict) -> float | None:
    v = row.get('validity') or {}
    start = re.search(r'\b\d{4}\b', str(v.get('startDate') or ''))
    end = re.search(r'\b\d{4}\b', str(v.get('endDate') or ''))
    if start and end:
        return (int(start.group()) + int(end.group())) / 2
    years = re.findall(r'\b\d{4}\b', str(row.get('time_period') or ''))
    if len(years) >= 2:
        return (int(years[0]) + int(years[1])) / 2
    return float(years[0]) if len(years) == 1 else None


def _encode_local(products: set[str], technologies: set[str], model_path: Path):
    """Load the pinned local cache only. Return token-fallback status on failure."""
    model_path = runtime_data_path(model_path)
    if not (model_path / 'model.safetensors').is_file():
        return {}, {}, {'mode': 'bm25_token_fallback', 'reason': 'local_model_cache_missing'}
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    try:
        import numpy as np
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        model = SentenceTransformer(str(model_path), local_files_only=True, device='cpu')
        encoded = []
        for label, texts in [('product', sorted(products)), ('technology', sorted(technologies))]:
            print(json.dumps({'stage': 'embedding', 'field': label, 'unique_texts': len(texts)}), flush=True)
            vectors = model.encode(texts, batch_size=64, show_progress_bar=False,
                                   normalize_embeddings=True, convert_to_numpy=True)
            encoded.append({text: np.asarray(vector, dtype='<f4').tobytes()
                            for text, vector in zip(texts, vectors, strict=True)})
        return encoded[0], encoded[1], {'mode': 'local_embeddings', 'dimension': 384,
                                        'model': 'sentence-transformers/all-MiniLM-L6-v2',
                                        'local_snapshot': model_path.name}
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return {}, {}, {'mode': 'bm25_token_fallback',
                        'reason': f'local_model_unavailable: {type(exc).__name__}: {exc}'}


def build(source: Path, output: Path, geographies: Path, model_path: Path, cfg: dict) -> dict:
    source = runtime_data_path(source).absolute()
    output = runtime_data_path(output)
    geographies = runtime_data_path(geographies)
    model_path = runtime_data_path(model_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == output.absolute():
        raise ValueError('Output must be separate from the source index')
    if output.exists():
        raise FileExistsError(f'Output already exists; preserve it: {output}')
    valid_geos = geo_catalog(geographies)
    src = sqlite3.connect(source.as_uri() + '?mode=ro&immutable=1', uri=True)
    rows, products, technologies = [], set(), set()
    counts = collections.Counter()
    try:
        for n, (payload,) in enumerate(src.execute(
                "SELECT payload FROM records WHERE database_name='ecoinvent' ORDER BY key"), 1):
            d = json.loads(payload)
            if (d.get('database'), d.get('release'), d.get('system_model')) != ('ecoinvent', '3.7', 'cutoff'):
                raise ValueError('Unexpected database/version/system model')
            info = unit_info(d.get('unit'))
            isic4, isic_code = classify_isic(d['provenance']['upr_path'])
            parent, geo_source = geo_parent(d.get('geography'), valid_geos)
            category, category_basis = category_for(d['name'], d['reference_product'], isic4,
                                                     info[1] if info else None, cfg)
            basis_type, basis_concentration = infer_basis(d['reference_product'])
            tech = (d.get('technology') or '')[:500].strip()
            product = d['reference_product']
            products.add(product)
            if tech:
                technologies.add(tech)
            gwp = d.get('raw_impact_value')
            gwp = float(gwp) if gwp is not None and math.isfinite(float(gwp)) else None
            ref = float(d['reference_amount'])
            rows.append((d['key'], d['name'], product, d['unit'], info[1] if info else None,
                         info[2] if info else None, isic4, isic_code, category, category_basis,
                         int(ref < 0), route_key(d['name'], product), year_mid(d), d['geography'],
                         parent, geo_source, d['activity_type'], ref, basis_type,
                         basis_concentration, tech, gwp, None if gwp is None else int(gwp <= 0)))
            counts['records'] += 1
            counts['isic4_missing'] += isic4 is None
            counts['isic_prefix_missing'] += not isic_code or len(isic_code) < 2
            counts['geo_parent_missing'] += parent is None
            counts['tech_missing'] += not bool(tech)
            counts['unit_missing'] += info is None
            counts['gwp_nonpositive'] += gwp is not None and gwp <= 0
            if n % 4000 == 0:
                print(json.dumps({'stage': 'metadata', 'records': n}), flush=True)
    finally:
        src.close()
    prod_vec, tech_vec, embedding = _encode_local(products, technologies, model_path)
    # Output creation starts only after source parsing and offline encoding.
    if output.exists():
        raise FileExistsError(f'Output appeared while preparing: {output}')
    c = sqlite3.connect(output)
    try:
        c.executescript('''
        CREATE TABLE features(
          key TEXT PRIMARY KEY, name TEXT, reference_product TEXT, unit TEXT, unit_dim TEXT, to_base REAL,
          isic4 TEXT, isic_code TEXT, category TEXT, category_basis TEXT, is_waste_treatment INTEGER,
          route_key TEXT, year_mid REAL, geography TEXT, geo_parent TEXT, geo_parent_source TEXT,
          activity_type TEXT, reference_amount REAL, basis_type TEXT, basis_concentration REAL,
          technology TEXT, gwp REAL, gwp_nonpositive INTEGER, emb_product BLOB, emb_tech BLOB);
        CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);
        ''')
        stmt = 'INSERT INTO features VALUES (' + ','.join('?' * 25) + ')'
        for r in rows:
            c.execute(stmt, r + (prod_vec.get(r[2]), tech_vec.get(r[20]) if r[20] else None))
        metadata = {'schema_version': 'proxy-features-ei37-v1', 'source_path': str(source),
                    'release': '3.7', 'system_model': 'cutoff', 'config_version': cfg['config_version'],
                    'records': counts['records'], 'counts': dict(counts), 'embedding': embedding,
                    'completed': True}
        c.executemany('INSERT INTO metadata VALUES (?,?)',
                      [(k, json.dumps(v, ensure_ascii=False)) for k, v in metadata.items()])
        c.execute('CREATE INDEX feature_geo_idx ON features(geography)')
        c.execute('CREATE INDEX feature_isic_idx ON features(isic4)')
        c.commit()
    finally:
        c.close()
    return metadata


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--geographies', type=Path, default=DEFAULT_GEOGRAPHIES)
    p.add_argument('--model-path', type=Path, default=DEFAULT_MODEL)
    args = p.parse_args()
    started = time.monotonic()
    result = build(args.source, args.output, args.geographies, args.model_path, load_config())
    result['elapsed_seconds'] = round(time.monotonic() - started, 2)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
