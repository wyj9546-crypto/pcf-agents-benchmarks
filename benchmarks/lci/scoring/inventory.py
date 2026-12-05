"""Part-tree items of the score: end-row coverage, first-layer coverage, mass balance, material make-up and, for
process products, key-flow amounts.

Answer parts that can earn credit
  Only quantified parts count: a part earns coverage only if it, or something inside it, states a mass. Node ids
  ending in ".remainder" and nodes listed in `explanatory_node_ids` never count.
Serious errors (checked by code)
  - overflow: the parts inside a part weigh more than 110% of the part, or a part weighs more than 110% of the
    stated product mass (ranges are read at their middle);
  - duplicate: two parts with the same name under the same parent, or a twin id (id + "-<number>").
  A reference first-layer part matched to such an answer part gets no first-layer, end-row or mass credit. If the
  first-layer parts together exceed 110% of the stated product mass, no first-layer part earns matched-mass credit
  (deeper layers still can).
Matching
  The judge matches the answer parts with the reference first layer. A reference end row under first-layer part M can
  only be covered by answer parts inside the answer part(s) matched to M; end rows of unmatched first-layer parts
  (and end rows outside any first-layer part) are matched against the answer parts that belong to no matched module.
  A match earns credit only if the answer mass is within a factor of 10 of the reference mass (same order of
  magnitude). Every first-layer judgement is made PASSES times and the results averaged.
Items
  end rows (detail)    share of the reference end rows covered, weighted by mass; boards, chips, cells and other
                       high-impact rows count as at least 2% of the end-row mass each. One answer row covers at most
                       one reference row.
  first layer (main)   share of the reference first-layer parts matched.
  mass (quantity)      mean of (a) the share of reference mass, over every layer, whose matched answer mass is within
                       a factor of 1.5, and (b) how far the answer's masses add up (first layer against the stated
                       product mass, and every split part against its own parts, within 10%).
  material make-up     the answer's end rows are sorted into material classes (judge, with a pattern fallback); the
                       share of the reference mass whose class total is within a factor of 1.5. Classes below 1% of
                       the product are not scored. Packaging, spare parts, chargers and the like are left out.
  key-flow amounts     (process products) share of the reference key flows whose total amount in the answer is
                       within a factor of 1.5. Answer flows are paired with the reference flow by a judge matching
                       of the flat process and flow name lists (PASSES rounds, averaged). Fuels may be given by mass
                       or by energy; lower heating values convert one into the other.
"""
from __future__ import annotations

import asyncio
import json
import re

from .judge import CacheMiss, CaseJudge, match, permanent_error, retry_delay

PASSES = 3
OVERFLOW = 1.10
SAME_MAGNITUDE = 10.0   # a matched part must be within this factor of the reference mass to earn coverage
WITHIN = 1.5            # masses, class totals and key-flow amounts count when within this factor of the reference
BALANCE = 0.10          # children within this share of their parent count as adding up
MIN_SHARE = 0.01        # material classes below this share of the product are not scored
MASS = {"kg": 1.0, "g": 1e-3, "mg": 1e-6, "t": 1e3}

HIGH_IMPACT = re.compile(
    r"integrated circuit|\bic\b|chip|cpu|processor|soc\b|dram|nand|memory|controller|semiconductor|printed|pcb|pwb|circuit board"
    r"|battery|\bcell|magnet|gold|silver|palladium|platinum|tantalum|cobalt|neodym|rare earth"
    r"|芯片|处理器|存储|闪存|内存|控制器|半导体|印制板|印刷电路|电路板|线路板|裸板|电池|电芯|磁体|磁铁|磁钢|金|银|钯|铂|钽|钴|稀土", re.I)
# Packaging, replacement parts and consumables sit beside the product, not inside its stated net mass.
BESIDE_PRODUCT = (r"packaging|packing material|carton|replacement|spare part|consumable|maintenance|"
                  r"\b(power|ac|mains|usb) adapt[eo]rs?\b|\bchargers?\b|power cord|包装|备件|更换|保养|耗材|适配器|充电器|电源线")

UNITS = {"kg": ("mass", 1), "g": ("mass", 0.001), "t": ("mass", 1000), "tonne": ("mass", 1000), "ton": ("mass", 1000), "mg": ("mass", 1e-6),
         "l": ("mass", 1), "litre": ("mass", 1), "liter": ("mass", 1), "m3": ("mass", 1000),
         "mj": ("energy", 1), "gj": ("energy", 1000), "kj": ("energy", 0.001), "kwh": ("energy", 3.6), "mwh": ("energy", 3600), "wh": ("energy", 0.0036),
         "tkm": ("freight", 1), "t*km": ("freight", 1), "kgkm": ("freight", 0.001)}
# Lower heating values in MJ per kg (and per m3 for gas). First match wins.
FUELS = [(r"natural gas|methane|\blng\b|天然气", 48.0, 36.0), (r"petroleum coke|pet ?coke|石油焦", 32.0, None), (r"lignite|brown coal|褐煤", 12.0, None),
         (r"coal|\bcoke\b|anthracite|煤|焦炭", 26.0, None), (r"diesel|gas ?oil|柴油", 43.0, None), (r"fuel oil|\bhfo\b|重油|燃料油", 41.0, None),
         (r"gasoline|petrol\b|汽油", 43.0, None), (r"\blpg\b|propane|butane|液化石油气", 46.0, None),
         (r"wood|biomass|bagasse|straw|木|生物质|秸秆", 15.0, None), (r"hydrogen|氢气", 120.0, None)]
# Pattern fallback for material classes. First match wins: unmistakable electronics first (their names often carry a
# bulk material, "aluminium electrolytic capacitor"); a bare "board" or "memory" after the bulk materials; cells last.
CLASSES = [
    ("pcb", r"pcb|printed (circuit|wiring)|circuit board|\bchips?\b|\bics?\b|integrated circuit|processor|\bcpu\b|\bgpu\b|"
            r"\bnand\b|\bdram\b|capacitor|resistor|inductor|connectors?\b|solder|semiconductor|transistor|diode|\bleds?\b|"
            r"microcontroller|电路板|芯片|电容|电阻|电感|连接器|焊"),
    ("battery_cells", r"\bcells?\b|li-?ion|lithium|battery|电芯|电池"),
    ("plastic", r"glass.?fib(re|er).{0,12}(reinforced|filled)|fib(re|er)glass|\bgrp\b|\bgfrp\b|glass-filled|composite|复合材料|玻璃钢"),
    ("wood", r"wood|plywood|\boak\b|\bmdf\b|chipboard|timber|veneer|balsa|木"),
    ("textile", r"fabric|textile|upholstery|carpet|\bfelt\b|webbing|wadding|non-woven|ticking|canvas|leather|织物|面料|皮革"),
    ("mineral", r"concrete|ceramic|ferrite|porcelain|mineral wool|\bmica\b|混凝土|陶瓷|铁氧体"),
    ("glass", r"glass|liquid crystal|玻璃"),
    ("steel", r"steel|\biron\b|stainless|钢|铁"),
    ("aluminium", r"alumin|铝"),
    ("copper", r"copper|\bwires?\b|\bcables?\b|winding|\bcoils?\b|heat ?pipe|铜|线缆|绕组"),
    ("other_metals", r"magnesium|zinc|nickel|titanium|magnet|neodymium|\btin\b|brass|bronze|other metal|镁|锌|磁"),
    ("plastic", r"plastic|\babs\b|\bpc\b|\bpa\b|\bhips\b|polycarbonate|pmma|\bpet\b|\bpbt\b|\bpom\b|nylon|pa66|polyamide|polymer|resin|rubber|"
                r"silicone|foam|\bfilms?\b|\btpu\b|\bpvc\b|polyethylene|polypropylene|polystyrene|\bpp\b|\bpe\b|\bps\b|acrylic|塑料|橡胶|硅胶|膜"),
    ("pcb", r"\bboards?\b|motherboard|mainboard|memory|\bram\b|sockets?\b|crystal|主板"),
]
LABELS = ("steel", "aluminium", "copper", "other_metals", "plastic", "pcb", "glass", "battery_cells", "wood", "textile", "mineral", "none")
SORT_SYSTEM = ("You sort parts of a product into material classes for a life cycle inventory. Return JSON only: "
               '{"classes": ["<class>", ...]} with exactly one class per part, in the order given.')
SORT_RULES = ("Classes: steel (steel, stainless steel, cast iron); aluminium; copper (copper, copper wire, windings, cables); "
              "other_metals (magnesium, zinc, brass, bronze, nickel, tin, lead, magnets of rare earths, precious metals); "
              "plastic (all plastics, rubber, foam, films, resins, fibre-reinforced plastics); "
              "pcb (printed circuit boards bare or populated, chips, capacitors, resistors, connectors, solder, LEDs, sensors, any electronic component); "
              "glass (glass, display glass); battery_cells (battery cells and whole batteries); wood (wood, plywood, board of wood fibre, paper, cardboard); "
              "textile (fabrics, fibres, leather); mineral (concrete, ceramics, ferrite, porcelain, mineral wool, stone); "
              "none (fluids, gases, paint, adhesive, mixed assemblies that cannot be given one class). "
              "Choose by what the part is mostly made of; a name such as 'ABS enclosure' is plastic, 'steel shaft' is steel.")
SORT_MAX_TOKENS = 8000


# ---------------------------------------------------------------------------------------------------------------
# Answer tree

def node_mass(n):
    """Mass in kg from the node's range (its middle) or its point value; None without a mass unit."""
    rng = n.get("quantity_range")
    if rng and MASS.get(str(rng.get("unit")).lower()):
        return (rng["lower"] + rng["upper"]) / 2 * MASS[str(rng["unit"]).lower()]
    if n.get("quantity_value") is not None and MASS.get(str(n.get("quantity_unit")).lower()):
        return n["quantity_value"] * MASS[str(n["quantity_unit"]).lower()]
    return None


def _plain(name):
    return re.sub(r"[^a-z0-9一-鿿]+", " ", str(name).casefold()).strip()


def answer_parts(doc):
    """Answer parts that can earn credit and the tree around them."""
    every = doc["bom"]["nodes"]
    root = next((n for n in every if not n.get("parent_id")), None)
    explanatory = set(doc.get("explanatory_node_ids") or [])
    kids = {}
    for n in every:
        kids.setdefault(n.get("parent_id"), []).append(n)
    mass = {n["node_id"]: node_mass(n) for n in every}

    def has_mass(n, seen=()):
        if (mass[n["node_id"]] or 0) > 0:
            return True
        return any(has_mass(c, (*seen, n["node_id"])) for c in kids.get(n["node_id"], []) if c["node_id"] not in seen)

    counted = [n for n in every if n.get("parent_id") and not n["node_id"].endswith(".remainder")
               and n["node_id"] not in explanatory and has_mass(n)]
    return every, root, kids, mass, counted


def serious_errors(every, root, kids, mass, total_kg):
    """{node_id: kind} for parts in error, plus whether the first layer overshoots the stated product mass."""
    bad = {}
    for n in every:
        nid = n["node_id"]
        inside = [mass[c["node_id"]] for c in kids.get(nid, []) if (mass[c["node_id"]] or 0) > 0 and not c["node_id"].endswith(".remainder")]
        if n is not root and (mass.get(nid) or 0) > 0 and inside and sum(inside) > mass[nid] * OVERFLOW:
            bad[nid] = "overflow"
        if n is not root and total_kg and (mass.get(nid) or 0) > total_kg * OVERFLOW:
            bad[nid] = "overflow"
        names = {}
        sibs = [c for c in kids.get(nid, []) if not c["node_id"].endswith(".remainder")]
        sib_ids = {c["node_id"] for c in sibs}
        for c in sibs:
            twin = re.search(r"-\d+$", c["node_id"]) and re.sub(r"-\d+$", "", c["node_id"]) in sib_ids
            if _plain(c["name"]) in names or twin:
                bad[c["node_id"]] = "duplicate"
            names.setdefault(_plain(c["name"]), c["node_id"])
    first = [mass[c["node_id"]] or 0 for c in kids.get(root["node_id"], []) if not re.search(BESIDE_PRODUCT, c["name"].casefold())] if root else []
    root_overflow = bool(total_kg and sum(first) > total_kg * OVERFLOW)
    return bad, root_overflow


def mass_balance(every, root, kids, mass, total_kg):
    """How far the answer's masses add up: the first layer against the stated product mass, and every split part
    against its own parts. Half each; None when the answer gives nothing to add up."""
    def adds_up(parts, whole):
        return whole > 0 and abs(sum(parts) / whole - 1) <= BALANCE

    first = [mass[c["node_id"]] or 0 for c in kids.get(root["node_id"], []) if not re.search(BESIDE_PRODUCT, c["name"].casefold())] if root else []
    top = adds_up(first, total_kg) if total_kg and first else None
    inner = []
    for n in every:
        inside = [mass[c["node_id"]] for c in kids.get(n["node_id"], []) if (mass[c["node_id"]] or 0) > 0]
        if n is not root and (mass.get(n["node_id"]) or 0) > 0 and inside:
            inner.append(adds_up(inside, mass[n["node_id"]]))
    parts = [x for x in (None if top is None else float(top), sum(inner) / len(inner) if inner else None) if x is not None]
    return sum(parts) / len(parts) if parts else None


def subtree(ids, kids):
    out, queue = set(), list(ids)
    while queue:
        nid = queue.pop()
        if nid not in out:
            out.add(nid)
            queue.extend(c["node_id"] for c in kids.get(nid, []))
    return out


def outermost(indices, nodes):
    """Answer items of one group, without any that sit inside another: a part and its contents are one mass."""
    parents = {n["node_id"]: n.get("parent_id") for n in nodes}
    chosen = {nodes[i]["node_id"] for i in indices}

    def nested(start):
        seen, node_id = {start}, parents.get(start)
        while node_id and node_id not in seen:
            if node_id in chosen:
                return True
            seen.add(node_id)
            node_id = parents.get(node_id)
        return False

    return [i for i in indices if not nested(nodes[i]["node_id"])]


def flat_lci_names(doc):
    """Process names followed by exchange names: the flat list used for key-flow pairing."""
    lci = doc.get("lci") if isinstance(doc.get("lci"), dict) else {}
    return [p.get("name", "") for p in lci.get("foreground_processes", [])] + [e.get("name", "") for e in lci.get("exchanges", [])]


# ---------------------------------------------------------------------------------------------------------------
# Tree items: first layer, end rows, mass

async def tree_items(judge: CaseJudge, doc, ref, total_kg, process_type, pairings):
    every, root, kids, mass, counted = answer_parts(doc)
    bad, root_overflow = serious_errors(every, root, kids, mass, total_kg) if root else ({}, False)
    names = [n["name"] for n in counted]
    index = {n["node_id"]: i for i, n in enumerate(counted)}

    comps = [c for c in ref["components"] if c.get("parent_id")]
    ref_kids = {}
    for c in comps:
        ref_kids.setdefault(c["parent_id"], []).append(c)
    leaves = [c for c in comps if c["node_id"] not in ref_kids]
    main = [c for c in comps if c.get("primary_partition_member")] or [c for c in comps if c["parent_id"] == ref["components"][0]["node_id"]]

    def ref_leaves_under(c):
        below = ref_kids.get(c["node_id"])
        return [c] if not below else [x for b in below for x in ref_leaves_under(b)]

    masses = {c["node_id"]: c["reference_mass_kg"] for c in comps if c.get("reference_mass_kg")}
    all_main_kg = sum(masses.get(c["node_id"]) or 0 for c in main)
    # Weight of each end row: its share of the mass of all end rows; high-impact rows count as at least 2% each.
    # Without reference masses every row weighs the same.
    leaf_kg = sum(masses.get(leaf["node_id"]) or 0 for leaf in leaves)
    weight = {leaf["node_id"]: (max(masses.get(leaf["node_id"]) or 0, 0.02 * leaf_kg if HIGH_IMPACT.search(leaf["name"]) else 0)
                                if leaf_kg else 1.0) for leaf in leaves}
    all_weight = sum(weight.values())
    main_ids = {c["node_id"] for c in main}
    deep_kg = sum(masses.get(leaf["node_id"]) or 0 for leaf in leaves if leaf["node_id"] not in main_ids)
    middle = [c for c in comps if not process_type
              and c["node_id"] in ref_kids and c["node_id"] not in main_ids and masses.get(c["node_id"], 0) > 0]
    middle_leaves = {c["node_id"]: {leaf["node_id"] for leaf in ref_leaves_under(c)} for c in middle}
    middle_kg = sum(masses[c["node_id"]] for c in middle)

    async def judged(predicted, expected):
        return await asyncio.gather(*(match(judge, predicted, expected) for _ in range(PASSES)))

    main_names = [c["name"] for c in main]
    if process_type:
        # The flat process-and-flow matching feeds the key-flow amounts of process products.
        outside = sorted({o["name"] for o in ref["outside_bom"]})
        processes = flat_lci_names(doc)
        tops, lifes = await asyncio.gather(judged(names, main_names), judged(processes, outside))
        pairings["outside"] = (outside, processes, lifes)
    else:
        tops = await judged(names, main_names)
    pairings["main"] = (main_names, names, tops)

    parent_of = {n["node_id"]: n.get("parent_id") for n in every}

    def outermost_ids(ids):
        chosen = set(ids)

        def nested(nid):
            seen, up = {nid}, parent_of.get(nid)
            while up and up not in seen:
                if up in chosen:
                    return True
                seen.add(up)
                up = parent_of.get(up)
            return False
        return [i for i in ids if not nested(i)]

    def judge_pool(node_ids, want):
        async def run():
            return await match(judge, [counted[index[n]]["name"] for n in node_ids], [w["name"] for w in want]), node_ids
        return asyncio.ensure_future(run())

    async def one_pass(top):
        """First layer, end rows and mass for one judgement of the first layer."""
        main_hit, credited_kg, in_modules, tasks = 0, 0.0, set(), []
        covered_weight, deep_credit = 0.0, 0.0
        middle_parts = {nid: set() for nid in middle_leaves}
        matched_main = set()
        for g in top["groups"]:
            picked = outermost(g["predicted_indices"], counted)
            inside = subtree([counted[i]["node_id"] for i in picked], kids)
            in_modules |= inside
            targets = [main[i] for i in g["expected_indices"]]
            matched_main |= {t["node_id"] for t in targets}
            if any(counted[i]["node_id"] in bad for i in picked) or any(nid in bad for nid in inside):
                continue
            kg = sum(masses.get(t["node_id"]) or 0 for t in targets)
            got = [mass[counted[i]["node_id"]] for i in picked if (mass[counted[i]["node_id"]] or 0) > 0]
            if not got:  # a module stated only through its contents
                got = [m for nid in inside if nid in index and not kids.get(nid) for m in [mass[nid]] if (m or 0) > 0]
            if kg > 0 and got and max(sum(got) / kg, kg / sum(got)) > SAME_MAGNITUDE:
                continue  # named, but not the same thing by an order of magnitude
            main_hit += len(targets)
            if kg > 0 and got and max(sum(got) / kg, kg / sum(got)) <= WITHIN and not root_overflow:
                credited_kg += kg
            want = [leaf for t in targets for leaf in ref_leaves_under(t)]
            # Answer parts inside the matched module, in the order of the answer (a fixed order keeps the judge
            # request, and so the judge cache, reproducible).
            pool = [n["node_id"] for n in counted if n["node_id"] in inside]
            if len(want) == 1 and want[0]["node_id"] == targets[0]["node_id"]:
                covered_weight += weight.get(want[0]["node_id"], 0)  # the first-layer part is itself an end row
            elif pool and want:
                tasks.append((judge_pool(pool, want), want))
        loose_leaves = [leaf for m in main if m["node_id"] not in matched_main for leaf in ref_leaves_under(m)]
        under_main = {leaf["node_id"] for m in main for leaf in ref_leaves_under(m)}
        loose_leaves += [leaf for leaf in leaves if leaf["node_id"] not in under_main]
        rest = [n["node_id"] for n in counted if n["node_id"] not in in_modules and n["node_id"] not in bad]
        if rest and loose_leaves:
            tasks.append((judge_pool(rest, loose_leaves), loose_leaves))
        for task, want in tasks:
            result, pool = await task
            groups = []
            for g in result["groups"]:
                kg = sum(masses.get(want[i]["node_id"]) or 0 for i in g["expected_indices"])
                got = sum(mass[i] or 0 for i in outermost_ids([pool[i] for i in g["predicted_indices"]]))
                if not (kg > 0 and got > 0 and max(got / kg, kg / got) > SAME_MAGNITUDE):
                    groups.append(g)
                    if middle_parts:
                        targets = {want[i]["node_id"] for i in g["expected_indices"]}
                        for nid, descendants in middle_leaves.items():
                            # A group gives no split of its mass across sibling branches.
                            if targets and targets <= descendants:
                                middle_parts[nid].update(pool[i] for i in g["predicted_indices"])
                if kg > 0 and got > 0 and max(got / kg, kg / got) <= WITHIN:
                    deep_credit += sum(masses.get(want[i]["node_id"]) or 0 for i in g["expected_indices"] if want[i]["node_id"] not in main_ids)
            for g in groups:  # an answer row stands for at most one reference row; pick deterministically by weight
                ordered_expected = sorted(g["expected_indices"], key=lambda idx: (-weight.get(want[idx]["node_id"], 0), idx))
                for i in ordered_expected[:len(g["predicted_indices"])]:
                    covered_weight += weight.get(want[i]["node_id"], 0)
        middle_credit = 0.0
        for nid, parts in middle_parts.items():
            got = sum(mass[i] or 0 for i in outermost_ids(sorted(parts)))
            if got > 0 and max(got / masses[nid], masses[nid] / got) <= WITHIN:
                middle_credit += masses[nid]
        all_layers = all_main_kg + deep_kg + middle_kg
        return {"main": main_hit / len(main) if main else 0.0,
                "detail_weighted": min(1.0, covered_weight / all_weight) if all_weight else 0.0,
                "mass_all_layers": min(1.0, (credited_kg + deep_credit + middle_credit) / all_layers) if all_main_kg or middle_kg else None}

    passes = await asyncio.gather(*(one_pass(t) for t in tops))

    def mean(key):
        vals = [r[key] for r in passes if r[key] is not None]
        return sum(vals) / len(vals) if vals else None

    reasonable = None if mean("mass_all_layers") is None else round(mean("mass_all_layers"), 3)
    balance = (lambda b: None if b is None else round(b, 3))(mass_balance(every, root, kids, mass, total_kg) if root else None)
    kinds = {k: sum(1 for v in bad.values() if v == k) for k in ("overflow", "duplicate")}
    return {"main": round(mean("main"), 3), "detail": round(mean("detail_weighted"), 3),
            "mass_all_layers": reasonable, "mass_balance": balance,
            "serious_errors": {**kinds, "first_layer_over_product_mass": root_overflow},
            "no_serious_error": not bad and not root_overflow,
            "counts": {"answer_nodes": len(every) - 1, "counted_parts": len(counted), "reference_nodes": len(comps),
                       "reference_end_rows": len(leaves)}}


# ---------------------------------------------------------------------------------------------------------------
# Material make-up

def material_class(name):
    text = str(name).casefold()
    return next((label for label, pattern in CLASSES if re.search(pattern, text)), None)


async def sort_materials(judge: CaseJudge, names):
    """{name: class or None} from the judge; names it cannot sort go to the pattern fallback."""
    names = sorted(set(names))
    found = {}
    for start in range(0, len(names), 10):
        chunk = names[start:start + 10]
        for attempt in range(3):
            try:
                resp = await judge.chat(SORT_SYSTEM, SORT_RULES + "\nParts:\n" + json.dumps(chunk, ensure_ascii=False), SORT_MAX_TOKENS)
                text = resp["choices"][0]["message"]["content"]
                raw, _ = json.JSONDecoder().raw_decode(text, text.index("{"))
                classes = raw["classes"]
                if not isinstance(classes, list) or len(classes) != len(chunk):
                    raise ValueError("wrong material class list")
                found.update({n: (c if c != "none" else None) for n, c in zip(chunk, classes) if c in LABELS})
                break
            except CacheMiss:
                raise
            except Exception as exc:  # noqa: BLE001 - retried, then the pattern fallback
                last = attempt == 2 or permanent_error(exc)
                if last:
                    judge.failed = True
                    break
                await judge.pause(retry_delay(exc, 2 * (attempt + 1)))
    return found


def answer_composition(doc, labels=None):
    """kg per material class over the end rows of the answer, and the kg that fit no class."""
    every, root, kids, mass, _ = answer_parts(doc)
    totals, unsorted = {}, 0.0
    for n in every:
        if n is root or kids.get(n["node_id"]) or not (mass[n["node_id"]] or 0) > 0:
            continue
        up, beside = n, False
        while up is not None and not beside:  # packaging and replacement parts sit beside the product
            beside = bool(re.search(BESIDE_PRODUCT, up["name"].casefold()))
            up = next((p for p in every if p["node_id"] == up.get("parent_id")), None)
        if beside:
            continue
        if n["node_id"].endswith(".remainder"):
            label = None
        elif labels is not None and n["name"] in labels:
            label = labels[n["name"]]
        else:
            label = material_class(n["name"])
        if label is None:
            unsorted += mass[n["node_id"]]
        else:
            totals[label] = totals.get(label, 0.0) + mass[n["node_id"]]
    return totals, unsorted


def end_row_names(doc):
    every, root, kids, mass, _ = answer_parts(doc)
    return [n["name"] for n in every if n is not root and not kids.get(n["node_id"]) and (mass[n["node_id"]] or 0) > 0]


def material_score(doc, reference, labels=None):
    """Share of the reference mass whose material class the answer gets within a factor of WITHIN."""
    target = reference.get("material_composition_kg")
    if not target:
        return None, {}
    answer, unsorted = answer_composition(doc, labels)
    whole = sum(target.values())
    scored = {k: v for k, v in target.items() if v / whole >= MIN_SHARE}
    hit = {k: bool(answer.get(k)) and max(answer[k] / v, v / answer[k]) <= WITHIN for k, v in scored.items()}
    detail = {k: {"reference_kg": round(v, 4), "answer_kg": round(answer.get(k, 0.0), 4), "within": hit[k]} for k, v in scored.items()}
    detail["_unsorted_answer_kg"] = round(unsorted, 4)
    return sum(v for k, v in scored.items() if hit[k]) / sum(scored.values()), detail


# ---------------------------------------------------------------------------------------------------------------
# Key-flow amounts (process products)

def _amount(exchange):
    """(kind, amount in the base unit) of one answer flow, or None when it has no usable number."""
    q = exchange.get("quantity") if isinstance(exchange.get("quantity"), dict) else {}

    def number(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
    value = number(q.get("value"))
    if value is None and number(q.get("minimum")) is not None and number(q.get("maximum")) is not None:
        value = (number(q["minimum"]) + number(q["maximum"])) / 2
    unit = UNITS.get(str(q.get("unit") or "").strip().casefold().replace(" ", ""))
    return None if value is None or unit is None else (unit[0], value * unit[1])


def _as_fuel(exchange, amount, kind, reference_name):
    """A fuel written by mass against a reference in energy, or the reverse; None when the flow is not a fuel."""
    if {amount[0], kind} != {"mass", "energy"}:
        return None
    fuel = next((f for name in (exchange.get("name"), reference_name) for f in FUELS if re.search(f[0], str(name).casefold())), None)
    if fuel is None:
        return None
    unit = str((exchange.get("quantity") or {}).get("unit") or "").strip().casefold().replace(" ", "")
    if kind == "energy":
        return kind, amount[1] / 1000 * fuel[2] if unit == "m3" and fuel[2] else amount[1] * fuel[1]
    return kind, amount[1] / fuel[1]


def flow_amount_score(doc, reference, expected, groups):
    """Share of the key flows whose total amount in the answer is within WITHIN of the reference; None when there are none."""
    key = reference.get("key_flows")
    if not key:
        return None, {}
    lci = doc.get("lci") if isinstance(doc.get("lci"), dict) else {}
    n_processes, exchanges = len(lci.get("foreground_processes", [])), lci.get("exchanges", [])
    detail, hit = {}, 0
    for flow in key:
        want = UNITS[flow["unit"].casefold()]
        got, paired = 0.0, set()
        for group in groups:
            if expected.index(flow["name"]) in group["expected_indices"]:
                paired |= {str(exchanges[i - n_processes].get("name", "")).casefold() for i in group["predicted_indices"] if i >= n_processes}
        for exchange in exchanges:
            if str(exchange.get("name", "")).casefold() in paired:
                amount = _amount(exchange)
                if amount and amount[0] != want[0]:
                    amount = _as_fuel(exchange, amount, want[0], flow["name"])
                if amount and amount[0] == want[0]:
                    got += amount[1]
        target = flow["amount"] * want[1]
        within = got > 0 and max(got / target, target / got) <= WITHIN
        hit += within
        detail[flow["name"]] = {"reference": flow["amount"], "unit": flow["unit"], "answer_in_reference_unit": round(got / want[1], 4), "within": within}
    return hit / len(key), detail


def key_flow_rounds(doc, reference, pairing):
    """Key-flow amounts averaged over the judge rounds that succeeded; None when none did."""
    expected, _, rounds = pairing
    values, first_detail = [], None
    for result in rounds:
        if result.get("judge_failed"):
            continue
        value, detail = flow_amount_score(doc, reference, expected, result["groups"])
        first_detail = detail if first_detail is None else first_detail
        if value is not None:
            values.append(value)
    mean = None
    if values:
        mean = values[0] if all(x == values[0] for x in values) else sum(values) / len(values)
    return mean, first_detail or {}


# ---------------------------------------------------------------------------------------------------------------

async def score_parts(judge: CaseJudge, doc, reference, total_kg):
    """Every part-tree item of one answer, rounded as reported, plus the first-pass judge pairs."""
    process_type = reference.get("product_type") == "process"
    pairings = {}
    tree = await tree_items(judge, doc, reference, total_kg, process_type, pairings)
    labels = await sort_materials(judge, end_row_names(doc)) if reference.get("material_composition_kg") else None
    material, material_detail = material_score(doc, reference, labels)
    flow_amounts, flow_detail = None, {}
    if process_type:
        flow_amounts, flow_detail = key_flow_rounds(doc, reference, pairings["outside"])
    reasonable, balance = tree["mass_all_layers"], tree["mass_balance"]
    mass_item = None if reasonable is None else reasonable if balance is None else (reasonable + balance) / 2
    parts = {"main": tree["main"], "detail": tree["detail"], "material": None if material is None else round(material, 3),
             "quantity": None if mass_item is None else round(mass_item, 3),
             "flow_amounts": None if flow_amounts is None else round(flow_amounts, 3)}
    if process_type and reference.get("key_flows") and flow_amounts is None:
        parts["flow_amounts"] = 0.0  # no successful judge round: the item stays in the total at 0
    pairs = {name: [{"reference": [expected[i] for i in g["expected_indices"]], "answer": [predicted[i] for i in g["predicted_indices"]]}
                    for g in rounds[0]["groups"]] for name, (expected, predicted, rounds) in pairings.items()}
    return {"process_type": process_type, "parts": parts, "tree": tree, "material_detail": material_detail,
            "key_flow_detail": flow_detail, "pairs": pairs}
