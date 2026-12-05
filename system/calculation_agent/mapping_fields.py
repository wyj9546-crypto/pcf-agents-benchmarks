"""Four-field normalisation shared by the mapping benchmark scorer and the factor look-up."""
import re
import unicodedata

FIELDS = ("activity_name", "reference_product", "geography", "unit")
UNIT_SPELLINGS = {
    "tkm": "metricton*km", "t*km": "metricton*km", "ton*km": "metricton*km",
    "kilogram": "kg", "kilowatthour": "kwh", "megajoule": "mj",
    "cubicmeter": "m3", "cubicmetre": "m3", "squaremeter": "m2", "squaremetre": "m2",
    "litre": "l", "liter": "l",
}
DASHES = {ord(c): "-" for c in "‐‑‒–—―−"}
QUOTES = [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")]

def safe_endings(rows):
    found = {unicodedata.normalize("NFKC", row.get(key) or (row.get("product_name", "") if key == "reference_product" else "")).rstrip()[-1:]
             for row in rows for key in FIELDS[:3]}
    return "".join(c for c in ".。,;" if c not in found)


def norm(value, endings):
    """Formatting only; preserve internal punctuation and catalogue-significant endings."""
    text = unicodedata.normalize("NFKC", str(value)).translate(DASHES).strip()
    while True:
        previous = text
        text = text.rstrip(endings).strip() if endings else text.strip()
        for left, right in QUOTES:
            if len(text) >= 2 and text.startswith(left) and text.endswith(right):
                text = text[1:-1].strip()
                break
        if text == previous:
            break
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*([,;:()\[\]])\s*", r"\1", text)
    return text.strip().casefold()


def norm_unit(value, endings):
    """Unit spelling only: no conversion between different units."""
    compact = re.sub(r"\s+", "", norm(value, endings))
    return UNIT_SPELLINGS.get(compact, compact)


def record_key(row, endings):
    return tuple(norm(row[k], endings) for k in FIELDS[:3]) + (norm_unit(row["unit"], endings),)
