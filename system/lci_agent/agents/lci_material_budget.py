"""Material make-up of the whole product, judged before the parts tree and used to check it.

Why: a model often judges what a product is made of well when asked for a short material summary, while a parts tree
written bottom-up can drift (for example several times the real amount of copper in a refrigerator). So the main agent first states the make-up of the whole product, and
code compares the material rows of its tree with that statement. A clear contradiction goes back to the model once;
which side is right is the model's judgment. Expansions are told the make-up as well.

Nothing here writes a number into the answer: the make-up is the model's own statement and only triggers a question.
"""
from __future__ import annotations

import re

from agents.lci_invariants import standard_unit

LABELS = ("steel", "aluminium", "copper", "plastics", "electronics", "glass", "battery_cells", "other")
INSTRUCTION = (' For an ASSEMBLED product the reply has one more key, written BEFORE nodes: "materials": {"steel": kg, '
               '"aluminium": kg, "copper": kg, "plastics": kg, "electronics": kg, "glass": kg, "battery_cells": kg, "other": kg}. '
               "It is what the whole product is made of, judged from comparable real products before you write any part "
               "(iron and steel together; plastics include rubber and foam; electronics are circuit boards with their "
               "components; leave out what the product does not contain); the values add up to the product mass. Then "
               "write the tree so that it agrees: the material rows of the tree, added up by material, give about these masses.")
EXPAND_HINT = (" product_materials is the main agent's judgment of what the WHOLE product is made of, in kg: the parts under "
               "your parents must fit into it (never more copper, steel or plastic under one module than the whole product holds).")
# First match wins. Electronics first: their names often carry a bulk material ("aluminium electrolytic capacitor").
CLASSES = [
    ("electronics", r"pcb|printed (circuit|wiring)|circuit board|\bchips?\b|\bics?\b|integrated circuit|processor|\bcpu\b|\bgpu\b|"
                    r"capacitor|resistor|inductor|connectors?\b|solder|semiconductor|transistor|diode|\bleds?\b|microcontroller|"
                    r"电路板|芯片|电容|电阻|电感|连接器|焊"),
    ("plastics", r"glass.?fib(re|er).{0,12}(reinforced|filled)|fib(re|er)glass|\bgf?rp\b|glass-filled|composite|玻璃钢|复合材料"),
    ("glass", r"glass|玻璃"),
    ("steel", r"steel|\biron\b|stainless|钢|铁"),
    ("aluminium", r"alumin|铝"),
    ("copper", r"copper|winding|\bwires?\b|\bcables?\b|铜|线缆|绕组"),
    ("plastics", r"plastic|\babs\b|\bpc\b|polycarbonate|pmma|\bpet\b|\bpbt\b|\bpom\b|nylon|polyamide|polymer|resin|rubber|silicone|"
                 r"foam|polyurethane|\bpur?\b|\bfilms?\b|\btpu\b|\bpvc\b|polyethylene|polypropylene|polystyrene|\bhips\b|\bpp\b|"
                 r"\bpe\b|\bps\b|\bepdm\b|acrylic|塑料|橡胶|硅胶|泡沫|聚"),
    ("battery_cells", r"\bcells?\b|li-?ion|lithium|battery|电芯|电池"),
]
BESIDE = r"packag|carton|accessor|charger|adapt[eo]r|manual|replacement|consumable|包装|配件|说明书|充电器|适配器|备件|耗材"
FACTOR = 1.5      # a class total further than this from the stated make-up is a contradiction
MIN_SHARE = 0.03  # classes below this share of the product are not compared


def material_class(name):
    text = str(name).casefold()
    return next((label for label, pattern in CLASSES if re.search(pattern, text)), None)


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def stated(reply):
    """{class: kg} from the reply's materials key; {} when the model gave none (a process-route product has none)."""
    raw = reply.get("materials") if isinstance(reply, dict) else None
    found = {}
    for key, value in (raw.items() if isinstance(raw, dict) else []):
        label, kg = str(key).strip().casefold().replace("aluminum", "aluminium"), _number(value)
        if label in LABELS and kg is not None and kg > 0:
            found[label] = found.get(label, 0.0) + kg
    return found


def _mass(row):
    unit = standard_unit(row.get("unit") or "kg")
    if unit is None or unit[0] != "kg":
        return None
    amount, low, high = (_number(row.get(k)) for k in ("amount", "low", "high"))
    if amount is None and low is not None and high is not None:
        amount = (low + high) / 2
    return amount * unit[1] if amount is not None and amount > 0 else None


def tree_totals(rows):
    """({class: kg}, kg in rows of no single class) over the end rows of a reply table, packaging and accessories left out."""
    by_id = {str(r.get("id")): r for r in rows if isinstance(r, dict)}
    parents = {str(r.get("parent")) for r in by_id.values()}
    totals, unsorted = {}, 0.0
    for rid, row in by_id.items():
        if rid in parents or row.get("parent") in (None, "", "null"):
            continue
        up, beside, seen = row, False, set()
        while up is not None and not beside and id(up) not in seen:
            seen.add(id(up))
            beside = bool(re.search(BESIDE, str(up.get("name")).casefold()))
            up = by_id.get(str(up.get("parent")))
        kg = _mass(row)
        if beside or kg is None:
            continue
        label = material_class(row.get("name"))
        if label is None:
            unsorted += kg
        else:
            totals[label] = totals.get(label, 0.0) + kg
    return totals, unsorted


def contradictions(budget, rows, total_mass_kg=None):
    """Messages for the model where its tree and its own statement of the make-up cannot both be right."""
    if not budget:
        return []
    whole = total_mass_kg or sum(budget.values())
    tree, unsorted = tree_totals(rows)
    found = []
    if total_mass_kg and not (1 / 1.15 <= sum(budget.values()) / total_mass_kg <= 1.15):
        found.append(f"materials adds up to {sum(budget.values()):.4g} kg but the product weighs {total_mass_kg:.4g} kg.")
    for label in LABELS[:-1]:
        said, got = budget.get(label, 0.0), tree.get(label, 0.0)
        if max(said, got) < MIN_SHARE * whole:
            continue
        if got > said * FACTOR:
            found.append(f"the tree's material rows hold {got:.4g} kg of {label}, but materials says the whole product "
                         f"holds {said:.4g} kg.")
        elif got + unsorted < said / FACTOR:
            found.append(f"materials says the product holds {said:.4g} kg of {label}, but the tree's rows hold only {got:.4g} kg "
                         f"(plus {unsorted:.4g} kg in rows of mixed or other material).")
    if found:
        found.append("Decide from comparable real products which figures are right, then correct the masses so that the "
                     "tree and materials agree.")
    return found
