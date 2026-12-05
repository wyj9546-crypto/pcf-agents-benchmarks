"""Unit conversion table: turns an inventory amount into the reference unit of a database record.

Units of the same kind (mass to mass, energy to energy, ...) convert with fixed factors. Different kinds (kg to m3,
items to kg) would need a density or a mass per item, which depend on the material; that is not done here, and the
caller lists such a row as "not calculated" with the reason.

Covers all 18 reference units used in ecoinvent 3.7 (kg, kWh, MJ, m3, l, m2, ha, m, km, hour, unit,
metric ton*km, person*km, m*year, km*year, m2*year, kg*day, guest night), plus the metric, imperial and Chinese
spellings common in LCA and PCF inventories. Factors follow SI definitions and standard conversion values; coal
equivalent and oil equivalent use the Chinese national standard and IEA definitions.

    convert("3.5", "MWh", "kWh")  -> (Decimal("3500"), "MWh→kWh ×1000")
    convert(1, "item", "unit")    -> (Decimal("1"), None)          # two spellings of the same unit
    convert(2, "kg", "m3")        -> None                          # not the same kind of quantity
"""
from decimal import Decimal
import re

D = Decimal
# Kind of quantity -> {canonical unit: factor to the kind's base unit}. The first entry of each kind is the base.
TABLE = {
    "mass": {  # base kg
        "kg": D(1), "ng": D("1e-12"), "ug": D("1e-9"), "mg": D("1e-6"), "g": D("1e-3"), "t": D(1000), "kt": D("1e6"),
        "Mt": D("1e9"), "lb": D("0.45359237"), "oz": D("0.028349523125"), "short ton": D("907.18474"),
        "long ton": D("1016.0469088"), "jin": D("0.5"), "ct": D("0.0002"),
    },
    "energy": {  # base MJ
        "MJ": D(1), "J": D("1e-6"), "kJ": D("1e-3"), "GJ": D(1000), "TJ": D("1e6"), "PJ": D("1e9"),
        "Wh": D("0.0036"), "kWh": D("3.6"), "MWh": D(3600), "GWh": D("3.6e6"), "TWh": D("3.6e9"),
        "cal": D("4.184e-6"), "kcal": D("4.184e-3"), "Mcal": D("4.184"), "Gcal": D(4184),
        "BTU": D("1.05505585262e-3"), "MMBtu": D("1055.05585262"), "therm": D("105.505585262"),
        "toe": D(41868), "ktoe": D("4.1868e7"), "Mtoe": D("4.1868e10"),
        "kgce": D("29.3076"), "tce": D("29307.6"),
    },
    "volume": {  # base m3
        "m3": D(1), "mm3": D("1e-9"), "cm3": D("1e-6"), "mL": D("1e-6"), "dL": D("1e-4"), "l": D("1e-3"), "hL": D("0.1"),
        "ML": D(1000), "in3": D("1.6387064e-5"), "ft3": D("0.028316846592"), "yd3": D("0.764554857984"),
        "gal": D("0.003785411784"), "gal UK": D("0.00454609"), "bbl": D("0.158987294928"),
        "Nm3": D(1), "Sm3": D(1),  # gas volume at standard conditions, counted as m3
    },
    "area": {  # base m2
        "m2": D(1), "mm2": D("1e-6"), "cm2": D("1e-4"), "dm2": D("0.01"), "are": D(100), "ha": D(10000), "km2": D("1e6"),
        "in2": D("6.4516e-4"), "ft2": D("0.09290304"), "yd2": D("0.83612736"), "acre": D("4046.8564224"),
        "mi2": D("2589988.110336"), "mu": D(10000) / D(15),
    },
    "length": {  # base m
        "m": D(1), "um": D("1e-6"), "mm": D("1e-3"), "cm": D("0.01"), "dm": D("0.1"), "km": D(1000),
        "in": D("0.0254"), "ft": D("0.3048"), "yd": D("0.9144"), "mi": D("1609.344"), "nmi": D(1852),
    },
    "time": {  # base hour
        "hour": D(1), "s": D(1) / D(3600), "min": D(1) / D(60), "day": D(24), "week": D(168), "month": D(730),
        "year": D(8760),
    },
    "freight": {  # freight transport, base metric ton*km
        "metric ton*km": D(1), "kg*km": D("1e-3"), "kt*km": D(1000), "t*mi": D("1.609344"),
        "short ton*mi": D("1.4599723"), "t*nmi": D("1.852"),
    },
    "passenger": {"person*km": D(1), "person*mi": D("1.609344")},  # passenger transport
    "count": {"unit": D(1), "dozen": D(12), "thousand units": D(1000), "pair": D(1)},  # item counts
    "length_time": {"m*year": D(1), "km*year": D(1000)},
    "area_time": {"m2*year": D(1), "ha*year": D(10000), "km2*year": D("1e6"), "m2*day": D(1) / D(365), "m2*month": D(1) / D(12)},
    "volume_time": {"m3*year": D(1), "m3*day": D(1) / D(365), "l*day": D("1e-3") / D(365)},
    "mass_time": {"kg*day": D(1), "t*day": D(1000), "kg*year": D(365), "kg*hour": D(1) / D(24)},
    "guest_night": {"guest night": D(1)},
    "radioactivity": {"kBq": D(1), "Bq": D("1e-3"), "MBq": D(1000)},
    "vehicle_distance": {"vkm": D(1), "vehicle*mi": D("1.609344")},  # vehicle-kilometres
}
# Spellings -> canonical unit. Case-sensitive ones go in EXACT (Mg is megagram, i.e. tonne, mg is milligram; MJ vs mJ;
# Mt vs mt).
EXACT = {
    "Mg": "t", "Gg": "kt", "Tg": "Mt", "mg": "mg", "μg": "ug", "µg": "ug", "MJ": "MJ", "mJ": None, "ML": "ML", "mL": "mL",
    "ml": "mL", "Mt": "Mt", "mt": "t", "MT": "t", "T": "t", "L": "l", "l": "l", "M": None, "a": "year", "d": "day", "h": "hour",
    "p": "unit", "Mm3": None, "PJ": "PJ", "TJ": "TJ", "GJ": "GJ", "kJ": "kJ", "J": "J",
}
ALIASES = {  # matched against inventory units, so the Chinese spellings stay
    # mass
    "kilogram": "kg", "kilograms": "kg", "kgs": "kg", "公斤": "kg", "千克": "kg", "gram": "g", "grams": "g", "克": "g",
    "milligram": "mg", "milligrams": "mg", "毫克": "mg", "microgram": "ug", "micrograms": "ug", "mcg": "ug", "微克": "ug",
    "nanogram": "ng", "纳克": "ng", "tonne": "t", "tonnes": "t", "ton": "t", "tons": "t", "metric ton": "t",
    "metric tons": "t", "metric tonne": "t", "吨": "t", "公吨": "t", "kilotonne": "kt", "kiloton": "kt", "千吨": "kt",
    "megatonne": "Mt", "megaton": "Mt", "million tonnes": "Mt", "百万吨": "Mt", "万吨": None, "pound": "lb", "pounds": "lb",
    "lbs": "lb", "磅": "lb", "ounce": "oz", "ounces": "oz", "盎司": "oz", "short tons": "short ton", "us ton": "short ton",
    "美吨": "short ton", "短吨": "short ton", "long tons": "long ton", "uk ton": "long ton", "英吨": "long ton", "长吨": "long ton",
    "斤": "jin", "市斤": "jin", "carat": "ct", "克拉": "ct",
    # energy
    "joule": "J", "joules": "J", "焦": "J", "焦耳": "J", "kilojoule": "kJ", "kilojoules": "kJ", "千焦": "kJ",
    "megajoule": "MJ", "megajoules": "MJ", "兆焦": "MJ", "gigajoule": "GJ", "gigajoules": "GJ", "吉焦": "GJ",
    "terajoule": "TJ", "太焦": "TJ", "petajoule": "PJ", "wh": "Wh", "watt hour": "Wh", "watt-hour": "Wh", "瓦时": "Wh",
    "kwh": "kWh", "kw*h": "kWh", "kw h": "kWh", "kilowatt hour": "kWh", "kilowatt hours": "kWh", "kilowatt-hour": "kWh",
    "kilowatt-hours": "kWh", "千瓦时": "kWh", "千瓦*时": "kWh", "度": "kWh", "度电": "kWh", "mwh": "MWh",
    "megawatt hour": "MWh", "megawatt-hour": "MWh", "兆瓦时": "MWh", "gwh": "GWh", "gigawatt hour": "GWh", "吉瓦时": "GWh",
    "twh": "TWh", "太瓦时": "TWh", "亿千瓦时": None, "calorie": "cal", "calories": "cal", "卡": "cal", "kilocalorie": "kcal",
    "kilocalories": "kcal", "千卡": "kcal", "大卡": "kcal", "mcal": "Mcal", "兆卡": "Mcal", "gcal": "Gcal", "吉卡": "Gcal",
    "btu": "BTU", "british thermal unit": "BTU", "英热单位": "BTU", "mmbtu": "MMBtu", "million btu": "MMBtu",
    "百万英热单位": "MMBtu", "therms": "therm", "tonne of oil equivalent": "toe", "吨油当量": "toe", "吨标准油": "toe",
    "千吨油当量": "ktoe", "百万吨油当量": "Mtoe", "kg ce": "kgce", "kg标准煤": "kgce", "千克标准煤": "kgce", "公斤标准煤": "kgce",
    "kgsce": "kgce", "t ce": "tce", "tsce": "tce", "吨标准煤": "tce", "吨标煤": "tce",
    # volume
    "cubic meter": "m3", "cubic meters": "m3", "cubic metre": "m3", "cubic metres": "m3", "cbm": "m3", "立方米": "m3",
    "立方": "m3", "方": "m3", "cubic centimeter": "cm3", "cubic centimetre": "cm3", "cc": "cm3", "立方厘米": "cm3",
    "cubic millimeter": "mm3", "立方毫米": "mm3", "dm3": "l", "cubic decimeter": "l", "立方分米": "l", "liter": "l",
    "liters": "l", "litre": "l", "litres": "l", "升": "l", "公升": "l", "milliliter": "mL", "milliliters": "mL",
    "millilitre": "mL", "millilitres": "mL", "毫升": "mL", "deciliter": "dL", "分升": "dL", "hectoliter": "hL",
    "hectolitre": "hL", "hl": "hL", "百升": "hL", "megaliter": "ML", "megalitre": "ML", "nm3": "Nm3", "normal cubic meter": "Nm3",
    "标方": "Nm3", "标准立方米": "Nm3", "标立方米": "Nm3", "sm3": "Sm3", "standard cubic meter": "Sm3",
    "cubic foot": "ft3", "cubic feet": "ft3", "cf": "ft3", "scf": "ft3", "立方英尺": "ft3", "cubic inch": "in3",
    "cubic yard": "yd3", "gallon": "gal", "gallons": "gal", "us gallon": "gal", "us gal": "gal", "加仑": "gal",
    "美加仑": "gal", "imperial gallon": "gal UK", "uk gallon": "gal UK", "英加仑": "gal UK", "barrel": "bbl",
    "barrels": "bbl", "桶": "bbl",
    # area
    "square meter": "m2", "square meters": "m2", "square metre": "m2", "square metres": "m2", "sqm": "m2", "sq m": "m2",
    "平方米": "m2", "平米": "m2", "square centimeter": "cm2", "平方厘米": "cm2", "square millimeter": "mm2", "平方毫米": "mm2",
    "平方分米": "dm2", "hectare": "ha", "hectares": "ha", "公顷": "ha", "square kilometer": "km2", "square kilometre": "km2",
    "平方公里": "km2", "平方千米": "km2", "square inch": "in2", "sq in": "in2", "square foot": "ft2", "square feet": "ft2",
    "sq ft": "ft2", "sqft": "ft2", "平方英尺": "ft2", "square yard": "yd2", "acres": "acre", "英亩": "acre",
    "square mile": "mi2", "平方英里": "mi2", "亩": "mu", "市亩": "mu", "公亩": "are",
    # length
    "meter": "m", "meters": "m", "metre": "m", "metres": "m", "米": "m", "micrometer": "um", "micron": "um", "μm": "um",
    "µm": "um", "微米": "um", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "毫米": "mm", "centimeter": "cm",
    "centimeters": "cm", "centimetre": "cm", "厘米": "cm", "decimeter": "dm", "分米": "dm", "kilometer": "km",
    "kilometers": "km", "kilometre": "km", "kilometres": "km", "公里": "km", "千米": "km", "inch": "in", "inches": "in",
    "英寸": "in", "foot": "ft", "feet": "ft", "英尺": "ft", "yard": "yd", "yards": "yd", "码": "yd", "mile": "mi",
    "miles": "mi", "英里": "mi", "nautical mile": "nmi", "nautical miles": "nmi", "海里": "nmi",
    # time
    "hours": "hour", "hr": "hour", "hrs": "hour", "小时": "hour", "时": "hour", "second": "s", "seconds": "s", "sec": "s",
    "秒": "s", "minute": "min", "minutes": "min", "mins": "min", "分钟": "min", "days": "day", "天": "day", "日": "day",
    "weeks": "week", "周": "week", "months": "month", "月": "month", "years": "year", "yr": "year", "yrs": "year",
    "annum": "year", "年": "year",
    # freight transport
    "tkm": "metric ton*km", "t*km": "metric ton*km", "tonne*km": "metric ton*km", "ton*km": "metric ton*km",
    "tonne km": "metric ton*km", "ton km": "metric ton*km", "t km": "metric ton*km", "tonne kilometer": "metric ton*km",
    "tonne kilometre": "metric ton*km", "tonne kilometers": "metric ton*km", "tonne kilometres": "metric ton*km",
    "ton kilometer": "metric ton*km", "metric ton km": "metric ton*km", "metric tonne*km": "metric ton*km",
    "吨公里": "metric ton*km", "吨千米": "metric ton*km", "吨*公里": "metric ton*km", "吨*千米": "metric ton*km",
    "kgkm": "kg*km", "kg km": "kg*km", "千克公里": "kg*km", "公斤公里": "kg*km", "ktkm": "kt*km", "千吨公里": "kt*km",
    "tonne*mile": "t*mi", "tonne mile": "t*mi", "ton*mile": "short ton*mi", "ton mile": "short ton*mi",
    "ton*mi": "short ton*mi", "short ton*mile": "short ton*mi", "吨海里": "t*nmi", "t*nm": "t*nmi", "tonne*nautical mile": "t*nmi",
    # passenger transport, vehicle-kilometres
    "pkm": "person*km", "p*km": "person*km", "passenger*km": "person*km", "passenger km": "person*km",
    "passenger kilometer": "person*km", "passenger kilometre": "person*km", "person km": "person*km", "人公里": "person*km",
    "人*公里": "person*km", "passenger*mile": "person*mi", "passenger mile": "person*mi", "person*mile": "person*mi",
    "vehicle*km": "vkm", "vehicle km": "vkm", "v*km": "vkm", "车公里": "vkm", "vehicle*mile": "vehicle*mi",
    # item counts
    "item": "unit", "items": "unit", "units": "unit", "piece": "unit", "pieces": "unit", "pc": "unit", "pcs": "unit",
    "each": "unit", "ea": "unit", "no": "unit", "nos": "unit", "number": "unit", "count": "unit", "set": "unit", "sets": "unit",
    "件": "unit", "个": "unit", "台": "unit", "只": "unit", "套": "unit", "辆": "unit", "块": "unit", "片": "unit",
    "条": "unit", "根": "unit", "支": "unit", "张": "unit", "双": "pair", "pairs": "pair", "对": "pair", "打": "dozen",
    "thousand pieces": "thousand units", "千件": "thousand units", "千个": "thousand units",
    # compound units with time
    "m*a": "m*year", "m*yr": "m*year", "ma": "m*year", "km*a": "km*year", "km*yr": "km*year", "m2*a": "m2*year",
    "m2*yr": "m2*year", "m2a": "m2*year", "平方米*年": "m2*year", "平方米年": "m2*year", "ha*a": "ha*year", "ha*yr": "ha*year",
    "公顷*年": "ha*year", "公顷年": "ha*year", "km2*a": "km2*year", "m2*d": "m2*day", "m3*a": "m3*year", "m3*yr": "m3*year",
    "m3a": "m3*year", "立方米*年": "m3*year", "m3*d": "m3*day", "l*d": "l*day", "kg*d": "kg*day", "千克*天": "kg*day",
    "千克天": "kg*day", "t*d": "t*day", "kg*a": "kg*year", "kg*yr": "kg*year", "kg*h": "kg*hour",
    "guest nights": "guest night", "guest-night": "guest night", "间夜": "guest night", "人夜": "guest night",
    "bq": "Bq", "kbq": "kBq", "mbq": None, "becquerel": "Bq", "贝克勒尔": "Bq", "千贝克": "kBq",
}
CANONICAL = {name: kind for kind, members in TABLE.items() for name in members}
FOLDED = {name.casefold(): name for name in CANONICAL}
FOLDED.update({alias.casefold(): target for alias, target in ALIASES.items()})
# The reference unit the database uses for each kind (written into the mapping question as the record's reference unit)
LIBRARY_UNIT = {"mass": "kg", "volume": "m3", "area": "m2", "length": "m", "time": "hour", "freight": "metric ton*km",
                "passenger": "person*km", "count": "unit", "length_time": "m*year", "area_time": "m2*year",
                "mass_time": "kg*day", "guest_night": "guest night"}
ELECTRIC = {"Wh", "kWh", "MWh", "GWh", "TWh"}
KIND_NAMES = {"mass": "mass", "energy": "energy", "volume": "volume", "area": "area", "length": "length", "time": "time",
              "freight": "freight transport", "passenger": "passenger transport", "count": "item count",
              "length_time": "length × time", "area_time": "area × time", "volume_time": "volume × time",
              "mass_time": "mass × time", "guest_night": "guest nights", "radioactivity": "radioactivity",
              "vehicle_distance": "vehicle-kilometres"}


def _tidy(text):
    text = str(text or "").strip().strip(".")
    text = text.replace("²", "2").replace("³", "3").replace("^", "").replace("㎡", "m2").replace("㎥", "m3").replace("㎏", "kg")
    text = re.sub(r"\s*[·•×∙⋅\.]\s*", "*", text)       # spellings of the multiplication sign
    text = re.sub(r"(?<=[A-Za-z一-鿿])\s*-\s*(?=[A-Za-z一-鿿])", " ", text)  # tonne-km -> tonne km
    text = re.sub(r"\s*\*\s*", "*", text)
    return re.sub(r"\s+", " ", text)


def canonical(unit):
    """Any spelling -> canonical unit; None if not recognised."""
    text = _tidy(unit)
    if not text:
        return None
    if text in EXACT:
        return EXACT[text]
    if text in CANONICAL:
        return text
    return FOLDED.get(text.casefold())


def kind(unit):
    """What the unit measures (mass, energy, ...); None if not recognised."""
    return CANONICAL.get(canonical(unit))


def library_unit(unit):
    """Inventory unit -> the database reference unit of the same kind (for mapping questions); None if not recognised."""
    name = canonical(unit)
    what = CANONICAL.get(name)
    if what == "energy":
        return "kWh" if name in ELECTRIC else "MJ"
    return LIBRARY_UNIT.get(what)


def convert(amount, unit, target):
    """Convert amount in unit to target. Returns (value, note); the note is None when the two units are the same
    (or two spellings of the same unit). Returns None for different kinds or unrecognised units."""
    source, wanted = canonical(unit), canonical(target)
    if source is None or wanted is None or CANONICAL[source] != CANONICAL[wanted]:
        return None
    value = amount if isinstance(amount, Decimal) else Decimal(str(amount))
    if source == wanted:
        return value, None
    members = TABLE[CANONICAL[source]]
    factor = members[source] / members[wanted]
    if factor == 1:
        return value, None
    return value * factor, f"{source}→{wanted} ×{factor.normalize():g}"


def why_not(unit, target):
    """Why a conversion is not possible, as one readable sentence."""
    source, wanted = canonical(unit), canonical(target)
    if source is None:
        return f"inventory unit '{unit}' is not in the conversion table"
    if wanted is None:
        return f"record reference unit '{target}' is not in the conversion table"
    return (f"the inventory gives {KIND_NAMES[CANONICAL[source]]} ({unit}) and the record is per {KIND_NAMES[CANONICAL[wanted]]} "
            f"({target}); converting between them needs a material-specific number such as a density or a mass per item")


if __name__ == "__main__":  # self-test
    checks = [("1", "t", "kg", "1000"), ("500", "g", "kg", "0.5"), ("1", "MWh", "kWh", "1000"), ("3.6", "MJ", "kWh", "1"),
              ("1", "kWh", "MJ", "3.6"), ("1", "GJ", "MJ", "1000"), ("1", "tce", "MJ", "29307.6"), ("1", "L", "m3", "0.001"),
              ("1", "item", "unit", "1"), ("2", "pcs", "unit", "2"), ("1", "tkm", "metric ton*km", "1"),
              ("1000", "kgkm", "metric ton*km", "1"), ("1", "ha", "m2", "10000"), ("1", "km", "m", "1000"),
              ("1", "year", "hour", "8760"), ("1", "度", "kWh", "1"), ("1", "吨公里", "metric ton*km", "1"),
              ("1", "Mg", "kg", "1000"), ("1", "mg", "kg", "0.000001"), ("1", "m²", "m2", "1"), ("1", "t·km", "metric ton*km", "1"),
              ("1", "tonne-km", "metric ton*km", "1"), ("1", "Nm3", "m3", "1"), ("1", "lb", "kg", "0.45359237"),
              ("1", "km*year", "m*year", "1000"), ("1", "pkm", "person*km", "1"), ("1", "Liter", "l", "1"),
              ("1", "m2*a", "m2*year", "1"), ("12", "件", "unit", "12"), ("1", "kilowatt hour", "kWh", "1")]
    for amount, unit, target, expected in checks:
        got = convert(amount, unit, target)
        assert got is not None and got[0] == Decimal(expected), (amount, unit, target, got)
    assert convert(1, "kg", "m3") is None and convert(1, "item", "kg") is None and convert(1, "kWh/year", "kWh") is None
    library = "kg kWh unit m3 MJ ha metric ton*km m2 hour km m person*km m*year m2*year l kg*day guest night km*year".split(" ")
    names = ["metric ton*km", "person*km", "m*year", "m2*year", "kg*day", "guest night", "km*year"]
    for name in ["kg", "kWh", "unit", "m3", "MJ", "ha", "m2", "hour", "km", "m", "l"] + names:
        assert kind(name) is not None, name
    print(f"{sum(len(v) for v in TABLE.values())} canonical units, {len(ALIASES) + len(EXACT)} other spellings, "
          f"{len(TABLE)} kinds; {len(checks)} self-checks passed")
