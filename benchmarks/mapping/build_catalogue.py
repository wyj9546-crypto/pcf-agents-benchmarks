"""Build catalogue_records.jsonl from your own copy of the ecoinvent 3.7 activity overview.

The catalogue is the list of all 19,128 activity/product records of ecoinvent 3.7
(system model "Allocation, cut-off"). It is licensed ecoinvent content and is therefore
not distributed with this benchmark. Licensed ecoinvent users can download the public
overview workbook for release 3.7 from ecoinvent:

    activity_overview_3.7_allocation_cut_off_public.xlsx

and build the catalogue with

    python build_catalogue.py path/to/activity_overview_3.7_allocation_cut_off_public.xlsx

The script reads the sheet "activity overview" (one row per activity/product record) with the
Python standard library only and writes one JSON object per data row, in sheet order:

    source_row        Excel row number in the sheet (header is row 1)
    activity_uuid     column "activity uuid"
    activity_name     column "activity name"
    geography         column "geography"
    time_period       column "time period"
    activity_type     column "special activity type"
    product_name      column "product name"
    unit              column "unit"
    cpc_description   column "CPC classification"
    reference_product column "product name" (repeated; the scorer reads this field)

Cell text is copied unchanged. The output is checked against the SHA-256 of the catalogue
used to produce the reference results; a mismatch is reported but the file is still written.
"""
import argparse
import hashlib
import json
import posixpath
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
SHEET = "activity overview"
MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PACKAGE_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
# Output field -> column header in the overview sheet.
COLUMNS = {
    "activity_uuid": "activity uuid",
    "activity_name": "activity name",
    "geography": "geography",
    "time_period": "time period",
    "activity_type": "special activity type",
    "product_name": "product name",
    "unit": "unit",
    "cpc_description": "CPC classification",
    "reference_product": "product name",
}
EXPECTED_RECORDS = 19128
# SHA-256 of the overview workbook as distributed for ecoinvent 3.7 and of the catalogue built from it.
EXPECTED_INPUT_SHA256 = "4251110fb75bb7f4c3f091241e46b55ea5867a3c93875171b2a1a7744a90a11a"
EXPECTED_OUTPUT_SHA256 = "39aacaa03ce498c95fa4072523f83add3d8cd3808c3ef755ab0c5deff2ad0a29"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def column_letters(reference):
    return "".join(c for c in reference if c.isalpha())


def sheet_path(archive, name):
    """Location of the named worksheet inside the workbook archive."""
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    targets = {r.get("Id"): r.get("Target") for r in rels.iter(PACKAGE_REL + "Relationship")}
    for sheet in workbook.iter(MAIN + "sheet"):
        if sheet.get("name") == name:
            target = targets[sheet.get(REL + "id")]
            return target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
    raise SystemExit(f"error: the workbook has no sheet named {name!r}; is this the ecoinvent 3.7 activity overview?")


def rows(path):
    """Yield (Excel row number, {column letter: cell text}) for every row of the overview sheet."""
    with zipfile.ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = ["".join(item.itertext()) for item in
                      ET.fromstring(archive.read("xl/sharedStrings.xml")).findall(MAIN + "si")]
        with archive.open(sheet_path(archive, SHEET)) as f:
            for _, row in ET.iterparse(f, events=["end"]):
                if row.tag != MAIN + "row":
                    continue
                values = {}
                for cell in row.findall(MAIN + "c"):
                    v = cell.find(MAIN + "v")
                    value = v.text if v is not None else ""
                    if cell.get("t") == "s":
                        value = shared[int(value)]
                    elif cell.get("t") == "inlineStr":
                        value = "".join(cell.find(MAIN + "is").itertext())
                    values[column_letters(cell.get("r"))] = value
                yield int(row.get("r")), values
                row.clear()


def records(path):
    iterator = rows(path)
    number, header = next(iterator)
    if number != 1:
        raise SystemExit("error: the overview sheet does not start with a header row")
    letters = {}
    for field, title in COLUMNS.items():
        found = [letter for letter, text in header.items() if text == title]
        if len(found) != 1:
            raise SystemExit(f"error: column {title!r} not found exactly once in the header row")
        letters[field] = found[0]
    for number, values in iterator:
        if not values.get(letters["activity_uuid"]):
            continue
        yield {"source_row": number, **{field: values.get(letter, "") for field, letter in letters.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overview", type=Path, help="path to activity_overview_3.7_allocation_cut_off_public.xlsx")
    p.add_argument("--output", type=Path, default=ROOT / "catalogue_records.jsonl",
                   help="where to write the catalogue (default: catalogue_records.jsonl next to this script)")
    a = p.parse_args()
    if not a.overview.is_file():
        raise SystemExit(f"error: file not found: {a.overview}")
    if sha256(a.overview) != EXPECTED_INPUT_SHA256:
        print("warning: the workbook differs from the ecoinvent 3.7 cut-off overview used for this benchmark",
              file=sys.stderr)
    count = 0
    with a.output.open("w", encoding="utf-8", newline="\n") as out:
        for record in records(a.overview):
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    digest = sha256(a.output)
    print(json.dumps({"output": str(a.output), "records": count, "sha256": digest,
                      "matches_reference": digest == EXPECTED_OUTPUT_SHA256}, indent=1))
    if count != EXPECTED_RECORDS or digest != EXPECTED_OUTPUT_SHA256:
        print("warning: the catalogue differs from the one the reference answers were checked against",
              file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
