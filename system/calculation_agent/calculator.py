"""Product carbon footprint calculator; returns kg CO₂e for the functional unit."""

from decimal import Decimal


MASS_IN_KG = {"g": Decimal("0.001"), "kg": Decimal(1), "t": Decimal(1000)}
# Unit spellings (English and Chinese) -> canonical unit.
UNIT_NAMES = {
    "克": "g", "千克": "kg", "公斤": "kg", "吨": "t",
    "kilogram": "kg", "gram": "g", "metric ton": "t", "tonne": "t",
    "千瓦时": "kWh", "千瓦·时": "kWh", "kilowatt hour": "kWh",
    "吨公里": "tkm", "吨·公里": "tkm", "吨千米": "tkm", "吨·千米": "tkm",
    "t·km": "tkm", "t*km": "tkm", "metric ton*km": "tkm",
}


def _number(value):
    if value is None or str(value).strip() == "":
        return None
    return Decimal(str(value).strip())


def _unit(value):
    unit = (value or "").strip()
    return UNIT_NAMES.get(unit, unit)


def _activity(item):
    amount = _number(item.get("amount"))
    if amount is not None:
        return amount, _unit(item.get("unit"))

    mass = _number(item.get("total_mass"))
    share_value = item.get("mass_share")
    share = "" if share_value is None else str(share_value).strip().replace("％", "%")
    if mass is None or not share:
        return None, ""
    if share.endswith("%"):
        fraction = Decimal(share[:-1].strip()) / 100
    else:
        fraction = Decimal(share)
    return mass * fraction, _unit(item.get("total_mass_unit"))


def calculate_pcf(items):
    """Convert each activity amount to the factor's reference amount, multiply by the factor and sum.
    A row with missing numbers is skipped."""
    total = Decimal(0)
    for item in items:
        amount, unit = _activity(item)
        factor = _number(item.get("factor"))
        reference = _number(item.get("reference_amount"))
        target_unit = _unit(item.get("reference_unit"))
        if amount is None or factor is None or not reference or not unit or not target_unit:
            continue
        if unit != target_unit:
            if unit not in MASS_IN_KG or target_unit not in MASS_IN_KG:
                continue
            amount = amount * MASS_IN_KG[unit] / MASS_IN_KG[target_unit]
        total += amount * factor / reference
    return total


def number_text(value):
    """Show at least two decimals while keeping smaller significant digits."""
    integer, _, fraction = format(value, "f").partition(".")
    return integer + "." + fraction.rstrip("0").ljust(2, "0")
