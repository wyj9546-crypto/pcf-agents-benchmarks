"""Rules every LCI answer must satisfy, whichever model wrote it. Code enforces them; no model is trusted to.

Runs after the BOM, after each QA repair and on the final document:
  - the root is the functional unit (1 item);
  - mass is in kg, counts in item, flows in one spelling of each unit;
  - ranges are ordered and amounts are positive;
  - children never outweigh their parent, compared at the middle of their ranges (scaled down, disclosed), and
    account for all of it: what is
    missing becomes an explicit remainder node, so no mass is invented or lost silently;
  - each node and its provenance record state the same quantity.
Nothing here improves a model's judgment; it only makes a wrong answer impossible to deliver as a well-formed one.
"""
from __future__ import annotations

import hashlib
import re

TOLERANCE = 0.02  # the QA closure check uses the same relative tolerance
CLOSE_BY_SCALING = 0.5  # listed parts that carry at least this share of their parent are scaled up to it; below, a remainder row is kept
MASS_KINDS = {"product", "assembly", "component", "material", "waste"}
# Items that sit outside the product's stated net mass: packaging, separately supplied chargers/adapters,
# and service-life replacement parts or consumables. Patterns are scoped so they do not match internal
# electronic packages (e.g. "NAND flash package") or internal cables/harnesses.
OUTSIDE_PRODUCT_TEXT = r"packaging|packing material|carton|replacement|spare part|consumable|maintenance|\b(power|ac|mains|usb) adapt[eo]rs?\b|\bchargers?\b|power cord|包装|备件|更换|保养|耗材|适配器|充电器|电源线"
OUTSIDE_PRODUCT_MASS = re.compile(OUTSIDE_PRODUCT_TEXT)
MASS_TO_KG = {"kg": 1.0, "kgs": 1.0, "kilogram": 1.0, "kilograms": 1.0, "千克": 1.0, "公斤": 1.0,
              "g": 1e-3, "gram": 1e-3, "grams": 1e-3, "克": 1e-3, "mg": 1e-6, "毫克": 1e-6,
              "t": 1e3, "ton": 1e3, "tonne": 1e3, "tonnes": 1e3, "吨": 1e3, "lb": 0.45359237}
COUNTS = {"item", "items", "piece", "pieces", "pcs", "pc", "unit", "units", "ea", "个", "件"}
# spelling -> (standard unit, factor)
FLOW_UNITS = {"kwh": ("kWh", 1.0), "wh": ("kWh", 1e-3), "mwh": ("kWh", 1e3), "度": ("kWh", 1.0),
              "mj": ("MJ", 1.0), "kj": ("MJ", 1e-3), "gj": ("MJ", 1e3), "j": ("MJ", 1e-6),
              "tkm": ("tkm", 1.0), "t*km": ("tkm", 1.0), "t.km": ("tkm", 1.0), "t·km": ("tkm", 1.0), "t-km": ("tkm", 1.0),
              "tonne-km": ("tkm", 1.0), "ton-km": ("tkm", 1.0), "kgkm": ("tkm", 1e-3), "kg*km": ("tkm", 1e-3), "kg·km": ("tkm", 1e-3),
              "kg-km": ("tkm", 1e-3), "km": ("km", 1.0), "m3": ("m3", 1.0), "m^3": ("m3", 1.0), "m³": ("m3", 1.0),
              "l": ("L", 1.0), "liter": ("L", 1.0), "litre": ("L", 1.0), "liters": ("L", 1.0), "ml": ("L", 1e-3),
              "m2": ("m2", 1.0), "m²": ("m2", 1.0), "year": ("year", 1.0), "yr": ("year", 1.0), "hour": ("hour", 1.0), "h": ("hour", 1.0)}


def safe_id(raw, used=None):
    """An identifier every contract accepts: ASCII, 3-110 characters, starting with a letter, unique within used."""
    text = re.sub(r"[^A-Za-z0-9_.:-]+", "-", str(raw)).strip("-.:")
    if len(text) < 3 or not text[0].isalpha():
        text = "n-" + (text or hashlib.sha1(str(raw).encode("utf-8")).hexdigest()[:8])
    if len(text) > 100:
        text = text[:88].rstrip("-.:") + "-" + hashlib.sha1(str(raw).encode("utf-8")).hexdigest()[:10]
    if used is not None:
        base, serial = text, 1
        while text in used:
            serial += 1
            text = f"{base}-{serial}"
        used.add(text)
    return text


def standard_unit(unit):
    """(standard unit, factor), or None for a unit nobody can check."""
    text = str(unit or "").strip()
    key = text.casefold()
    if key in MASS_TO_KG:
        return "kg", MASS_TO_KG[key]
    if key in COUNTS:
        return "item", 1.0
    return FLOW_UNITS.get(key) or FLOW_UNITS.get(key.replace(" ", ""))


DIMENSIONS = {"kWh": "energy", "MJ": "energy", "tkm": "transport", "kg": "mass", "L": "volume", "m3": "volume", "m2": "area", "item": "count"}
CATEGORY_DIMENSIONS = {"energy": {"energy"}, "transport": {"transport"},
                       "auxiliary_material": {"mass", "volume", "area", "count"}, "packaging": {"mass", "volume", "area", "count"},
                       "manufacturing_loss": {"mass", "volume", "area", "count"}, "waste": {"mass", "volume", "area", "count", "energy"}}


def fit_category(category, unit):
    """The category a flow's unit can actually express: fuel for a truck in MJ is energy, not a transport service in tkm."""
    standard = standard_unit(unit)
    dimension = DIMENSIONS.get(standard[0]) if standard else None
    if category not in CATEGORY_DIMENSIONS or dimension in CATEGORY_DIMENSIONS[category]:
        return category
    return {"energy": "energy", "transport": "transport"}.get(dimension, "auxiliary_material" if dimension else "use")


def _clean_amount(value, lower, upper):
    """(value, lower, upper) with a valid shape: positive, ordered, a collapsed range becomes a point."""
    if value is not None and value <= 0:
        value = None
    if lower is not None and upper is not None:
        lower, upper = min(lower, upper), max(lower, upper)
        if upper <= 0:
            lower = upper = None
        elif lower < 0:
            lower = 0.0
        elif lower == upper:
            value, lower, upper = value if value is not None else lower, None, None
    else:
        lower = upper = None
    return value, lower, upper


def _interval(node):
    rng = node.get("quantity_range")
    if rng:
        return rng["lower"], rng["upper"]
    value = node.get("quantity_value")
    return (value, value) if value is not None else None


def _is_mass(node):
    rng = node.get("quantity_range")
    unit = rng.get("unit") if rng else node.get("quantity_unit")
    return str(unit).lower() == "kg"


def _note(node, text):
    node["uncertainty_note"] = ((node.get("uncertainty_note") or "") + " [" + text + "]").strip()


def _scale(node, factor):
    if node.get("quantity_value") is not None:
        node["quantity_value"] *= factor
    if node.get("quantity_range"):
        node["quantity_range"] = {**node["quantity_range"], "lower": node["quantity_range"]["lower"] * factor,
                                  "upper": node["quantity_range"]["upper"] * factor}
    _note(node, f"scaled by code x{factor:.3f} so children fit the parent mass")


def _set_interval(node, lower, upper):
    if upper - lower <= 1e-12:
        node.update(quantity_value=upper, quantity_unit="kg", quantity_range=None)
    else:
        node.update(quantity_value=None, quantity_unit=None, quantity_range={"lower": lower, "upper": upper, "unit": "kg"})


def _standard_node(node, moves, left):
    rng = node.get("quantity_range")
    unit = (rng or {}).get("unit") or node.get("quantity_unit")
    if rng is None and node.get("quantity_value") is None:
        return
    standard = standard_unit(unit)
    if standard is None:  # an amount in a unit nobody can read is no amount; the parent's mass fills it below
        node.update(quantity_value=None, quantity_unit=None, quantity_range=None)
        moves.append({"node_id": node["node_id"], "unit": f"unreadable unit {unit!r} removed"})
        return
    factor = standard[1]
    if (standard[0], factor) != (unit, 1.0):
        moves.append({"node_id": node["node_id"], "unit": f"{unit} -> {standard[0]}"})
    value = node.get("quantity_value")
    value = value * factor if value is not None else None
    lower = rng["lower"] * factor if rng else None
    upper = rng["upper"] * factor if rng else None
    before = (value, lower, upper)
    value, lower, upper = _clean_amount(value, lower, upper)
    if before != (value, lower, upper):
        moves.append({"node_id": node["node_id"], "amount": "invalid amount or range corrected"})
    name = standard[0]
    node["quantity_value"], node["quantity_unit"] = value, name if value is not None else None
    node["quantity_range"] = {**rng, "lower": lower, "upper": upper, "unit": name} if lower is not None else None


def _code_node(bom, parent, node_id, name, kind, lower, upper, note, reason, tier, by_id, records):
    """A node written by code, with the provenance record every node needs."""
    node = {**{k: None for k in parent}, "node_id": node_id, "parent_id": parent["node_id"], "name": name[:200], "kind": kind,
            "status": "estimated", "evidence_ids": []}
    _set_interval(node, lower, upper)
    node["uncertainty_note"] = note
    bom["nodes"].append(node)
    by_id[node_id] = node
    template = records.get(parent["node_id"])
    if template:
        records[node_id] = {**template, "node_id": node_id, "parent_id": parent["node_id"], "path": [*template["path"], node_id],
                            "depth": template["depth"] + 1, "status": "proxy", "reason_code": reason,
                            "candidate_dataset": [], "incomplete": False,
                            "evidence_or_assumption": [f"assumption-{node_id}"], "proxy_assumption_id": f"assumption-{node_id}",
                            "proxy_disclosure": note + " No dataset is selected.",
                            "quantity": {**template["quantity"], "basis_tier": tier, "method": reason, "derivation": note,
                                         "confidence": 0.5, "source": [], "assumption_id": f"assumption-{node_id}"}}
        bom["node_records"].append(records[node_id])
    return node


def _remainder(bom, parent, lower, upper, by_id, records):
    node_id = f"{safe_id(parent['node_id'])}.remainder"
    if node_id in by_id:
        return None
    return _code_node(bom, parent, node_id, f"Unallocated remainder of {parent['name']}", "component", lower, upper,
                      "Added by code: the parent's mass minus its listed parts. Composition unknown.",
                      "mass_balance_remainder", "T3", by_id, records)


def _draft_mass(row):
    """(lower, upper) in kg of a first-draft row, or None when it states no mass."""
    standard = standard_unit(row.get("unit"))
    if standard is None or standard[0] != "kg":
        return None
    low, high, amount = row.get("low"), row.get("high"), row.get("amount")
    if isinstance(low, (int, float)) and isinstance(high, (int, float)) and 0 < low <= high:
        return low * standard[1], high * standard[1]
    return (amount * standard[1],) * 2 if isinstance(amount, (int, float)) and not isinstance(amount, bool) and amount > 0 else None


def _covered_by_record(node, by_id, records):
    """True when this part or an ancestor is represented by a database record or proxy: that record already includes its parts."""
    while node is not None:
        record = records.get(node["node_id"]) or {}
        if record.get("candidate_dataset") or record.get("status") in {"proxy", "truncated"} \
                or record.get("reason_code") in {"database_applicable", "database_proxy"}:
            return True
        node = by_id.get(node.get("parent_id"))
    return False


def _plain_name(name):
    """A part name without bracketed detail, case and punctuation, for telling a reworded part from a new one."""
    return re.sub(r"[^a-z0-9一-鿿]+", " ", re.sub(r"[\(（\[].*?[\)）\]]", " ", str(name).casefold())).strip()


def restore_draft(bom, draft, moves, max_depth):
    """Physical parts of the first answer that never reached the tree go back under the part they were drafted in.

    Only under a part that was actually split further: a part never expanded keeps its own quantity for the whole,
    and a part covered by a database record or proxy already includes its parts. Nothing is placed under the root
    for want of a parent (second-layer drafts of unexpanded first-layer parts would be counted twice there).
    """
    by_id = {n["node_id"]: n for n in bom["nodes"]}
    records = {r["node_id"]: r for r in bom["node_records"]}
    root = by_id[bom["root_node_id"]]
    named = {n["name"].strip().casefold(): n for n in bom["nodes"]}
    by_folded_id = {k.casefold(): n for k, n in by_id.items()}
    has_children = {n.get("parent_id") for n in bom["nodes"]}
    rows = {r["id"]: r for r in draft}
    # A sub-agent often keeps a draft part's id and rewords its name ("Backlight Unit (LED + Diffuser)" ->
    # "... + Reflector)"). The part is then already in the tree, and restoring it would list it twice. So a draft part also counts as present when the tree has its id as the last
    # segment of a node id, or a sibling-to-be with the same name once bracketed detail is dropped.
    last_segments = {n["node_id"].rsplit(".", 1)[-1].casefold() for n in bom["nodes"]}
    plain_names = {}
    for n in bom["nodes"]:
        plain_names.setdefault(n.get("parent_id"), set()).add(_plain_name(n["name"]))

    def tree_node(draft_id):
        """The tree part a draft id or name stands for, if any."""
        if draft_id is None:
            return None
        node = by_id.get(draft_id) or by_folded_id.get(str(draft_id).casefold()) or by_folded_id.get(safe_id(draft_id).casefold())
        if node is None and draft_id in rows:
            node = named.get(str(rows[draft_id].get("name") or "").strip().casefold())
        return node

    for row in draft:
        name = str(row.get("name") or "").strip()
        interval = _draft_mass(row)
        if not name or name.casefold() in named or interval is None or row.get("kind") not in {"assembly", "component", "material"}:
            continue
        if safe_id(row["id"]).casefold() in last_segments:
            continue
        anchor, seen, parent = None, set(), row.get("parent")
        while anchor is None and parent is not None and parent not in seen:
            seen.add(parent)
            anchor = tree_node(parent)
            parent = rows[parent].get("parent") if parent in rows else None
        if anchor is None or anchor is root or anchor["node_id"] not in has_children or _covered_by_record(anchor, by_id, records):
            continue
        if OUTSIDE_PRODUCT_MASS.search(name.casefold()) and not OUTSIDE_PRODUCT_MASS.search(anchor["name"].casefold()):
            anchor = root  # packaging drafted inside a product part ships beside the product
        while anchor is not root and records[anchor["node_id"]]["depth"] >= max_depth:
            anchor = by_id[anchor["parent_id"]]
        if _plain_name(name) in plain_names.get(anchor["node_id"], set()):
            continue
        plain_names.setdefault(anchor["node_id"], set()).add(_plain_name(name))
        last_segments.add(safe_id(row["id"]).casefold())
        node_id = safe_id(f"{anchor['node_id']}.{row['id']}", set(by_id))
        named[name.casefold()] = _code_node(bom, anchor, node_id, name, row["kind"] if row["kind"] != "assembly" else "component",
                                            interval[0], interval[1], "Kept from the model's first draft by code.",
                                            "kept_from_first_draft", "T5", by_id, records)
        moves.append({"node_id": node_id, "draft": "part kept from the first draft"})


def _drop_twins(bom, moves):
    """Two parts with the same name under one parent are one part listed twice (a part added by the completeness
    check and the same part written again when its parent was split).
    One stays, the one that was split further if only one was; the other goes with everything below it."""
    def plain(name):
        return re.sub(r"[^a-z0-9一-鿿]+", " ", str(name).casefold()).strip()
    kids = {}
    for node in bom["nodes"]:
        kids.setdefault(node.get("parent_id"), []).append(node)
    gone = set()
    for group in kids.values():
        seen = {}
        for node in group:
            key = plain(node.get("name"))
            if not key or node["node_id"].endswith(".remainder") or node["node_id"] == bom["root_node_id"]:
                continue
            first = seen.get(key)
            if first is None:
                seen[key] = node
                continue
            keep, drop = (node, first) if kids.get(node["node_id"]) and not kids.get(first["node_id"]) else (first, node)
            seen[key] = keep
            stack = [drop["node_id"]]
            while stack:
                current = stack.pop()
                gone.add(current)
                stack.extend(child["node_id"] for child in kids.get(current, []))
            moves.append({"node_id": drop["node_id"], "duplicate": f"same name as {keep['node_id']} under one parent; removed"})
    if gone:
        bom["nodes"] = [n for n in bom["nodes"] if n["node_id"] not in gone]
        bom["node_records"] = [r for r in bom["node_records"] if r["node_id"] not in gone]


def enforce_bom(bom, total_mass_kg=None, draft=None):
    """Enforce the rules on a BOM dict in place. Returns (moves, left); left is what code could not settle."""
    moves, left = [], []
    if draft:
        restore_draft(bom, draft, moves, (bom.get("policy") or {}).get("max_depth", 6) - 1)
    # A remainder is derived, so it is rebuilt each time: a part added later takes its mass from it.
    parents = {n.get("parent_id") for n in bom["nodes"]}
    derived = {n["node_id"] for n in bom["nodes"] if n["node_id"].endswith(".remainder") and n["node_id"] not in parents}
    bom["nodes"] = [n for n in bom["nodes"] if n["node_id"] not in derived]
    bom["node_records"] = [r for r in bom["node_records"] if r["node_id"] not in derived]
    by_id = {n["node_id"]: n for n in bom["nodes"]}
    records = {r["node_id"]: r for r in bom["node_records"]}
    root = by_id[bom["root_node_id"]]
    if (root.get("quantity_value"), root.get("quantity_unit"), root.get("quantity_range")) != (1.0, "item", None):
        root.update(quantity_value=1.0, quantity_unit="item", quantity_range=None)
        moves.append({"node_id": root["node_id"], "root": "set to the functional unit, 1 item"})
    for node in bom["nodes"]:
        if node is not root:
            _standard_node(node, moves, left)
            quantity = records.get(node["node_id"], {}).get("quantity") or {}
            if quantity.get("basis_tier") == "T5" and node.get("quantity_value") is not None:
                # Model experience is a range by definition (estimation protocol).
                value = node.pop("quantity_value")
                node.update(quantity_value=None, quantity_unit=None, quantity_range={"lower": value * .5, "upper": value * 1.5, "unit": node["quantity_unit"]})
                quantity["source"] = []
                _note(node, "model-experience point widened to +/-50% by code")
                moves.append({"node_id": node["node_id"], "tier": "T5 point widened to a range"})
    _drop_twins(bom, moves)
    by_id = {n["node_id"]: n for n in bom["nodes"]}
    records = {r["node_id"]: r for r in bom["node_records"]}
    children = {}
    for node in bom["nodes"]:
        children.setdefault(node.get("parent_id"), []).append(node)
    queue = [root]
    while queue:
        parent = queue.pop(0)
        queue.extend(children.get(parent["node_id"], []))
        is_root = parent is root
        limit = (total_mass_kg, total_mass_kg) if is_root and total_mass_kg else (_interval(parent) if not is_root and _is_mass(parent) else None)
        parts = [c for c in children.get(parent["node_id"], []) if c["kind"] in MASS_KINDS and not c["node_id"].endswith(".remainder")]
        if is_root:
            parts = [c for c in parts if not OUTSIDE_PRODUCT_MASS.search(c["name"].casefold())]
        if limit is None or not parts:
            continue
        known = [c for c in parts if _interval(c) and _is_mass(c)]
        unknown = [c for c in parts if not _interval(c)]
        low, high = sum(_interval(c)[0] for c in known), sum(_interval(c)[1] for c in known)
        slack = TOLERANCE * limit[1]
        # Compared at the middle of the ranges: model-experience masses are widened to +/-50%, so "children's low end
        # against the parent's high end" would let children weigh up to three times their parent.
        middle, parent_middle = (low + high) / 2, (limit[0] + limit[1]) / 2
        if middle > parent_middle * (1 + TOLERANCE) and middle > 0:
            factor = parent_middle / middle
            for child in known:
                _scale(child, factor)
            moves.append({"node_id": parent["node_id"], "closure": "children scaled down", "factor": round(factor, 4)})
            low, high, middle = low * factor, high * factor, parent_middle
        gap_low, gap_high = max(0.0, limit[0] - high), max(0.0, limit[1] - low)
        if unknown:
            if gap_high > slack:
                for child in unknown:
                    _set_interval(child, gap_low / len(unknown), gap_high / len(unknown))
                    _note(child, "amount filled by code from the parent's unassigned mass")
                moves.append({"node_id": parent["node_id"], "closure": "missing child amounts filled from the parent"})
            else:
                left.append({"node_id": parent["node_id"], "rule": "children_without_amount", "children": [c["node_id"] for c in unknown]})
        elif parent_middle - middle > TOLERANCE * parent_middle:
            # Also at the middle of the ranges: with "children's high end below the parent's low end" a part at
            # +/-50% could list a third of its mass and nothing would say so. The remainder is the difference of the middles, a derived figure and therefore a point.
            gap = parent_middle - middle
            if len(known) >= 2 and middle >= CLOSE_BY_SCALING * parent_middle:  # one part alone would become its parent
                # The listed parts carry most of the parent: they take the rest in proportion, as they give way in
                # proportion when they add up to too much. A remainder row names no material, so no emission factor
                # can be found for it.
                factor = parent_middle / middle
                for child in known:
                    _scale(child, factor)
                moves.append({"node_id": parent["node_id"], "closure": "children scaled up", "factor": round(factor, 4)})
                continue
            added = _remainder(bom, parent, gap, gap, by_id, records)
            if added is not None:
                children.setdefault(parent["node_id"], []).append(added)
                moves.append({"node_id": parent["node_id"], "closure": "remainder node added", "kg": round(gap, 6)})
    for node_id, record in records.items():
        node = by_id.get(node_id)
        if node is None:
            left.append({"node_id": node_id, "rule": "record_without_node"})
            continue
        rng = node.get("quantity_range")
        record["quantity"].update(value=node.get("quantity_value"), range=rng,
                                  unit=node.get("quantity_unit") or (rng or {}).get("unit") or record["quantity"].get("unit"))
    return moves, left


def audit_answer(document, total_mass_kg=None):
    """Independent check of a delivered answer (final_document.json). It repairs nothing and shares no steps with the rules above."""
    faults = []
    bom = document["bom"]
    nodes = {n["node_id"]: n for n in bom["nodes"]}
    records = {r["node_id"]: r for r in bom["node_records"]}
    lci = document.get("lci") or {}
    rows = [*(p["node_id"] for p in lci.get("foreground_processes", [])), *(e["exchange_id"] for e in lci.get("exchanges", []))]
    every_id = [*(n["node_id"] for n in bom["nodes"]), *rows]
    if len(set(every_id)) != len(every_id):
        faults.append("duplicate id")
    faults += [f"bad id {i}" for i in every_id if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{2,127}", i)]
    root = nodes[bom["root_node_id"]]
    if (root.get("quantity_value"), root.get("quantity_unit")) != (1.0, "item"):
        faults.append("root is not 1 item")
    if set(nodes) != set(records):
        faults.append("nodes and records differ")
    children = {}
    for node in nodes.values():
        node_id, seen = node["node_id"], set()
        while nodes.get(node_id, {}).get("parent_id") and node_id not in seen:
            seen.add(node_id)
            node_id = nodes[node_id]["parent_id"]
        if node_id != root["node_id"]:
            faults.append(f"{node['node_id']} is not connected to the root")
        children.setdefault(node.get("parent_id"), []).append(node)
        value, rng = node.get("quantity_value"), node.get("quantity_range")
        if value is not None and rng:
            faults.append(f"{node['node_id']} has a point and a range")
        if value is not None and value <= 0:
            faults.append(f"{node['node_id']} amount is not positive")
        if rng and not 0 <= rng["lower"] <= rng["upper"]:
            faults.append(f"{node['node_id']} range is invalid")
        unit = (rng or {}).get("unit") or node.get("quantity_unit")
        if (value is not None or rng) and (standard_unit(unit) or (None,))[0] != unit:
            faults.append(f"{node['node_id']} unit {unit!r} is not standard")
        record = records.get(node["node_id"])
        if record:
            quantity = record["quantity"]
            if quantity.get("value") != value or (quantity.get("range") or None) != (rng or None):
                faults.append(f"{node['node_id']} record disagrees with node")
            if quantity.get("basis_tier") == "T5" and value is not None and node is not root:
                faults.append(f"{node['node_id']} is a T5 point")
    for parent in nodes.values():
        limit = (total_mass_kg, total_mass_kg) if parent is root and total_mass_kg else (_interval(parent) if parent is not root and _is_mass(parent) else None)
        kids = [c for c in children.get(parent["node_id"], []) if c["kind"] in MASS_KINDS and _interval(c) and _is_mass(c)]
        if parent is root:
            kids = [c for c in kids if not OUTSIDE_PRODUCT_MASS.search(c["name"].casefold())]
        if not limit or not kids:
            continue
        low, high = sum(_interval(c)[0] for c in kids), sum(_interval(c)[1] for c in kids)
        complete = len(kids) == len([c for c in children.get(parent["node_id"], []) if c["kind"] in MASS_KINDS and
                                     not (parent is root and OUTSIDE_PRODUCT_MASS.search(c["name"].casefold()))])
        if low + high > (limit[0] + limit[1]) * (1 + TOLERANCE) + 1e-9:  # at the middle of the ranges, as the rule above
            faults.append(f"children of {parent['node_id']} exceed it")
        if complete and low + high < (limit[0] + limit[1]) * (1 - TOLERANCE) - 1e-9:
            faults.append(f"children of {parent['node_id']} lose mass")
    for exchange in lci.get("exchanges", []):
        quantity = exchange["quantity"]
        if quantity.get("state") == "unknown":
            continue
        unit, label = quantity.get("unit"), exchange["exchange_id"]
        standard = standard_unit(unit)
        if standard is None or standard[0] != unit:
            faults.append(f"{label} unit {unit!r} is not standard")
        elif exchange["exchange_type"] in {"energy", "transport"} and DIMENSIONS.get(unit) != exchange["exchange_type"]:
            faults.append(f"{label} unit {unit} does not fit a {exchange['exchange_type']} flow")
        amounts = [float(quantity[k]) for k in ("value", "minimum", "maximum") if quantity.get(k) is not None]
        if any(a < 0 for a in amounts):
            faults.append(f"{label} is negative")
        if quantity.get("minimum") is not None and float(quantity["minimum"]) > float(quantity["maximum"]):
            faults.append(f"{label} range is reversed")
    return faults


def _same_type(old, new):
    return type(old)(str(new)) if old is not None else None


def _standard_exchange(quantity, label, moves, left):
    unit = quantity.get("unit")
    if quantity.get("state") == "unknown" or (quantity.get("value") is None and quantity.get("minimum") is None):
        return
    standard = standard_unit(unit)
    if standard is None:
        left.append({"exchange": label, "rule": "unknown_unit", "unit": str(unit)})
        return
    name, factor = standard
    low, high, value = quantity.get("minimum"), quantity.get("maximum"), quantity.get("value")
    if factor != 1.0:
        value = _same_type(value, float(value) * factor) if value is not None else None
        low = _same_type(low, float(low) * factor) if low is not None else None
        high = _same_type(high, float(high) * factor) if high is not None else None
    if low is not None and high is not None and float(low) > float(high):
        low, high = high, low
        moves.append({"exchange": label, "amount": "range reordered"})
    if name != unit or factor != 1.0:
        moves.append({"exchange": label, "unit": f"{unit} -> {name}"})
    quantity.update(value=value, minimum=low, maximum=high, unit=name)
    if any(x is not None and float(x) < 0 for x in (value, low, high)):
        left.append({"exchange": label, "rule": "negative_amount"})


def _standard_estimate(estimate, moves, left):
    standard = standard_unit(estimate.get("unit"))
    if standard is None:
        return
    name, factor = standard
    if estimate.get("value") is not None:
        estimate["value"] *= factor
    if estimate.get("range"):
        low, high = estimate["range"]["lower"] * factor, estimate["range"]["upper"] * factor
        estimate["range"] = {**estimate["range"], "lower": min(low, high), "upper": max(low, high), "unit": name}
    estimate["unit"] = name


def enforce_document(document, total_mass_kg=None, draft=None):
    """A checked copy of a review document, with what was done and what is still wrong."""
    data = document.model_dump(mode="python")
    moves, left = enforce_bom(data["bom"], total_mass_kg, draft)
    for estimate in data.get("estimates", {}).values():
        _standard_estimate(estimate, moves, left)
    lci = data.get("lci")
    if lci:
        for exchange in lci.get("exchanges", []):
            if exchange.get("quantity"):
                _standard_exchange(exchange["quantity"], exchange.get("exchange_id"), moves, left)
                kind = getattr(exchange.get("exchange_type"), "value", exchange.get("exchange_type"))
                unit = exchange["quantity"].get("unit")
                if unit and kind in {"energy", "transport"} and fit_category(kind, unit) != kind:
                    left.append({"exchange": exchange.get("exchange_id"), "rule": "unit_does_not_fit_flow", "unit": str(unit)})
    return type(document).model_validate(data), moves, left
