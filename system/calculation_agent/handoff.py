"""Hand-off between the upstream results and the calculation agent, plus an optional human-readable Markdown export."""

import json
from decimal import Decimal
from html import escape, unescape
from pathlib import Path


ENRICHED_MAPPING_FORMAT = "ecoinvent-calculation-handoff-v1"
# Field -> column title in the Markdown tables (read_table matches the same titles).
LCI_FIELDS = {
    "item_id": "ID", "name": "Name", "amount": "Activity amount", "unit": "Activity unit",
    "total_mass": "Total mass", "total_mass_unit": "Total mass unit", "mass_share": "Mass share",
}
MAPPING_FIELDS = {
    "item_id": "ID", "name": "Name", "factor": "Factor (kg CO₂e)",
    "reference_amount": "Reference amount", "reference_unit": "Reference unit",
}


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream, parse_float=Decimal)


def decode_result(result):
    return json.loads(result, parse_float=Decimal) if isinstance(result, (str, bytes)) else result


def json_text(value):
    """Serialise a result, keeping Decimal values and their precision."""
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        fields = (json.dumps(str(k), ensure_ascii=False) + ": " + json_text(v) for k, v in value.items())
        return "{" + ", ".join(fields) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(json_text(v) for v in value) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def lci_rows(submission):
    for item in submission["items"]:
        amount, unit = item.get("amount"), item.get("unit")
        if item.get("mass") is not None:
            amount, unit = item["mass"], item.get("mass_unit") or unit
        row = {**item, "amount": amount, "unit": unit}
        if item.get("mass_share") is not None and row.get("total_mass") is None:
            row["total_mass"] = submission.get("total_mass")
            row["total_mass_unit"] = submission.get("total_mass_unit")
        yield row


def _native_items(result):
    submission = result.get("submission", result) if isinstance(result, dict) else None
    items = submission.get("items", []) if isinstance(submission, dict) else []
    return items if any(isinstance(row, dict) and "ef_point" in row for row in items) else []


def model_mapping(result):
    """Plain JSON is passed through; a native mapping-agent result also carries requirement cards, whose units are
    merged into the factors."""
    items = _native_items(result)
    if not items or "requirement_cards" not in result:
        return result
    units = {row["item_id"]: row.get("unit") for row in result["requirement_cards"]}
    # ef_point is already expressed per one requirement unit, for both direct matches and proxy estimates.
    return {"items": [
        {
            "item_id": row["item_id"], "factor": row.get("ef_point"),
            "reference_amount": 1, "reference_unit": units.get(row["item_id"]),
        }
        for row in items
    ]}


def factor_items(result):
    payload = model_mapping(result)
    return payload if isinstance(payload, list) else payload["items"]


def read_mapping_result(source):
    """Read a final factor JSON file or a native mapping-agent result folder."""
    path = Path(source)
    if path.is_dir():
        path = path / "submission.json"
    result = read_json(path)
    cards = path.with_name("requirement_cards.json")
    if _native_items(result) and "requirement_cards" not in result and cards.is_file():
        result = {**result, "requirement_cards": read_json(cards)}
    return result


def mapping_rows(source):
    return factor_items(read_mapping_result(source))


def _cell(value):
    if value is None:
        return ""
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    return escape(text, quote=False).replace("|", "&#124;").replace("\n", "&#10;")


def _table(fields, rows):
    def line(values):
        return "| " + " | ".join(_cell(value) for value in values) + " |"

    lines = [line(fields.values()), line(["---"] * len(fields))]
    lines.extend(line(row.get(key) for key in fields) for row in rows)
    return "\n".join(lines) + "\n"


def read_table(path, fields):
    lines = (line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines())
    table = (line for line in lines if line.startswith("|"))

    def cells(line):
        return [unescape(value.strip()) for value in line[1:].removesuffix("|").split("|")]

    headers = cells(next(table))
    next(table)  # Markdown header separator row
    for line in table:
        row = dict(zip(headers, cells(line)))
        yield {key: row.get(title, "") for key, title in fields.items()}


def write_inputs(lci_file, mapping_files, output_dir):
    """Write the two Markdown tables, each usable on its own by the calculation agent, from local result files."""
    lci = read_json(lci_file)
    factors = [row for source in mapping_files for row in mapping_rows(source)]
    return write_markdown(lci, factors, output_dir)


def write_markdown(lci, factors, output_dir):
    """Human-readable export on request; the calculation itself can use the same JSON directly."""
    parts = list(lci_rows(lci))
    names = {part["item_id"]: part.get("name") for part in parts}
    factors = [
        {**row, "name": names.get(row["item_id"], row.get("name"))}
        for row in factors
    ]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lci_md = output_dir / "lci_items.md"
    mapping_md = output_dir / "mapping_factors.md"
    basis = lci.get("functional_unit")
    basis_line = f"Functional unit: {basis}\n\n" if basis else ""
    if lci.get("total_mass") is not None:
        mass = f"{lci['total_mass']} {lci.get('total_mass_unit') or ''}".strip()
        basis_line += f"Total product mass: {mass}\n\n"
    lci_md.write_text(
        "# LCI items\n\n" + basis_line + _table(LCI_FIELDS, parts), encoding="utf-8",
    )
    mapping_md.write_text("# Mapping factors\n\n" + _table(MAPPING_FIELDS, factors), encoding="utf-8")
    return lci_md, mapping_md
