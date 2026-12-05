"""Case file (case.json) -> the human-readable result.md. Rewritten after every step; the programs pass case.json
between them, not this Markdown file."""

STAGE_NAMES = {"lci": "Inventory and review", "requests": "Inventory rows to mapping questions", "mapping": "Mapping",
               "calculation": "Calculation"}
STATUS = {"done": "done", "partial": "partly done", "failed": "failed",
          "interrupted": "interrupted; rerun the same command to continue", None: "not run"}
LIFE_STAGES = {"materials": "Raw materials", "manufacturing": "Manufacturing", "upstream_transport": "Upstream transport",
               "distribution_transport": "Distribution transport", "packaging": "Packaging", "use": "Use",
               "end_of_life": "End of life"}


def _cell(value):
    return "" if value is None else str(value).replace("|", "/").replace("\n", " ")


def _num(value, digits=4):
    if value is None:
        return ""
    try:
        return f"{float(value):.{digits}g}"
    except (TypeError, ValueError):
        return str(value)


def _table(header, lines):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(_cell(c) for c in line) + " |" for line in lines]
    return "\n".join(out)


def _kg(row):
    try:
        import units
        value = units.convert(row["amount"], row["unit"], "kg")
        return float(value[0]) if value else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def credibility(case):
    """How usable this result is: how much was calculated, and what the checks and rechecks changed. Every number is
    counted from the case file."""
    rows = case.get("rows") or []
    checks = case.get("checks") or {}
    result = case.get("result") or {}
    counted = [r for r in rows if r["counted"]]
    lines = []
    if result:
        parts = [r for r in counted if r["row_type"] == "part"]
        mass, covered = sum(_kg(r) for r in parts), sum(_kg(r) for r in parts if r.get("emission_kg_co2e") is not None)
        lines.append(("Rows calculated", f"{sum(1 for r in counted if r.get('emission_kg_co2e') is not None)} of {len(counted)} "
                      "counted rows"
                      + (f"; parts by mass: {covered / mass:.1%} ({covered:.4g} / {mass:.4g} kg)" if mass else "")))
    if checks.get("status") == "done":
        conditions, sorting, quantities = checks.get("conditions") or {}, checks.get("sorting") or {}, checks.get("quantities") or {}
        listed = sum(_kg(r) for r in rows if r["row_type"] == "part" and r["counted"])
        if listed:  # every kilogram of the product should appear once: the counted part rows should add up to the product mass
            stated = conditions.get("product_mass_kg")
            lines.append(("Total part mass", f"counted part rows add up to {listed:.4g} kg"
                          + (f"; the request gives {stated:.4g} kg, a difference of {(listed - stated) / stated:+.1%}" if stated else "")
                          + "; raw-material flows that end up in the product are not counted again in manufacturing"))
        kinds = sorting.get("kinds") or {}
        if conditions.get("status") != "done":
            lines.append(("Request conditions", "not extracted: " + str(conditions.get("error") or conditions.get("note") or "")))
        else:
            stages = ", ".join(LIFE_STAGES.get(s, s) for s in conditions.get("excluded_stages") or []) or "none"
            lines.append(("Stages excluded by the request", f"{stages}; {checks.get('excluded_stage_rows', 0)} rows not counted "
                          f"for this, and {kinds.get('excluded', 0)} more rows fall inside an excluded scope"))
            for item in sorting.get("given") or []:
                lines.append(("Quantity given in the request", f"{item['what']}: request {_num(item['given'], 6)} {item['unit']}, "
                              + (f"inventory {_num(item['listed'], 6)} {item['unit']}, " if item.get("listed") is not None else "")
                              + item["result"]))
            if kinds.get("extra"):
                lines.append(("Consumption added beyond the request", f"{kinds['extra']} rows, not counted"))
            if conditions.get("maintenance_share"):
                lines.append(("Maintenance", f"{conditions['maintenance_share']:.0%} of the materials and manufacturing emissions, "
                              f"as the request says; the inventory's own {kinds.get('maintenance', 0)} maintenance rows are not counted"))
        if sorting.get("status") == "failed":
            lines.append(("Row classification", "failed: " + "; ".join(sorting.get("errors") or [])))
        else:
            lines.append(("Row classification", f"{kinds.get('emission_ghg', 0)} direct greenhouse-gas emissions (converted with "
                          f"characterisation factors), {kinds.get('emission_other', 0)} other direct emissions (zero), "
                          f"{kinds.get('recovered', 0)} recovered products (not counted), "
                          f"{len(sorting.get('splits') or [])} whole items split into materials"
                          + (f"; {len(sorting['errors'])} batches not classified" if sorting.get("errors") else "")))
        if quantities.get("status") == "done":
            lines.append(("Quantity check", f"{len(quantities.get('flagged_before') or [])} processes with energy or material input "
                          f"out of the usual range; re-estimation changed {len(quantities.get('changed') or [])} rows; "
                          f"{len(quantities.get('flagged_after') or [])} still out of range"
                          + (": " + ", ".join(f["process"] for f in quantities["flagged_after"][:8]) if quantities.get("flagged_after") else "")))
    eol = checks.get("end_of_life") or {}
    if eol.get("status") == "done":
        lines.append(("End-of-life mass balance", f"{eol.get('primary_rows')} first-level routes after dismantling, "
                      f"{_num(eol.get('listed_kg'), 5)} kg in total, product {_num(eol.get('product_mass_kg'), 5)} kg: {eol.get('result')}"
                      + (f" ({_num(eol['after_kg'], 5)} kg after the change)" if eol.get("after_kg") is not None else "")))
    rechecked = {}
    for r in counted:
        if r.get("rechecked") and r.get("question_id"):
            rechecked[r["question_id"]] = r["rechecked"]
    if rechecked:
        lines.append(("Mapping recheck", f"{len(rechecked)} questions were asked again after the factors were retrieved; "
                      f"{sum(1 for v in rechecked.values() if v['result'] == 'changed record')} changed their record"))
    extreme = [r for r in counted if r.get("extreme")]
    if extreme:
        lines.append(("High-intensity record verification", f"{len(extreme)} part rows matched records above "
                      "500 kg CO₂e per kg and were verified: "
                      + "; ".join(f"{r['name']} ({r['extreme']['result']})" for r in extreme[:6])))
    total = float(result.get("total_kg_co2e") or 0)
    heavy = [r for r in counted if total and r.get("emission_kg_co2e") and r["emission_kg_co2e"] / total > 0.2
             and r["row_type"] == "part" and (r.get("factor") or 0) > 50]
    for r in heavy:
        lines.append(("Needs a human check", f"the row '{r['name']}' is {r['emission_kg_co2e'] / total:.0%} of the total and its "
                      f"record has {_num(r['factor'])} kg CO₂e per reference unit, which is very high; if this record is "
                      "wrong, the total is not usable"))
    if result.get("rows_fallback"):
        lines.append(("Calculation fallback", f"{len(result['rows_fallback'])} rows were not passed to the calculator or were "
                      "copied wrongly by the model; the directly paired values are used instead"))
    if not lines:
        return []
    text = ["## 0. How reliable this result is", "", _table(["Item", "Status"], lines), ""]
    changed = (checks.get("quantities") or {}).get("changed") or []
    if changed:
        text += ["Rows changed by the quantity check:", "", _table(["Process", "Name", "Before", "After", "Unit", "Reason"], [
            (c.get("process"), c["name"], _num(c["before"]), _num(c["after"]), c["unit"], c.get("reason")) for c in changed]), ""]
    if rechecked:
        names = {}
        for r in counted:
            names.setdefault(r.get("question_id"), r["name"])
        text += ["Mapping questions rechecked:", "", _table(["Question", "Inventory name", "Why rechecked", "First record",
                                                            "First factor", "After recheck", "Factor after recheck", "Result"], [
            (q, names.get(q), v["why"], v["before"].get("activity_name"), _num(v["before"].get("factor")),
             (v.get("after") or {}).get("activity_name"), _num((v.get("after") or {}).get("factor")), v["result"])
            for q, v in rechecked.items()]), ""]
    return text


def render(case):
    rows = case.get("rows") or []
    stages = case.get("stages") or {}
    result = case.get("result") or {}
    settings = case.get("settings") or {}
    text = [f"# {case['request'].get('product') or case['name']}: product carbon footprint", "",
            f"Request: {case['request'].get('text') or '(an existing LCI result was reused)'}", "",
            f"All four steps use the same model: {settings.get('model')}. Mapping searches the ecoinvent 3.7 cut-off "
            f"database (19,128 activities); default geography {settings.get('geography')}, market activities by default, "
            f"{settings.get('question_timeout_seconds')} s per question. Factors are IPCC 2013 GWP 100a.", ""]
    if result.get("total_kg_co2e") is not None:
        text += [f"**Total: {_num(result['total_kg_co2e'], 6)} kg CO₂e** ({result['rows_calculated']} rows calculated; "
                 f"{result['rows_not_calculated']} counted rows could not be calculated, see section 4)", ""]
        total = float(result["total_kg_co2e"]) or 1.0
        shares = sorted((result.get("by_stage_kg_co2e") or {}).items(), key=lambda kv: -abs(kv[1]))
        if shares:
            text += [_table(["Life-cycle stage", "Emissions kg CO₂e", "Share"],
                            [(LIFE_STAGES.get(k, k), _num(v, 5), f"{v / total:.1%}") for k, v in shares]), ""]
        text += [f"Cross-check: the calculator batches report {_num(result.get('sum_reported_by_calculator'), 6)}; pairing the "
                 f"same inventory and factors directly in code gives {_num(result.get('sum_by_direct_pairing'), 6)}; "
                 + (f"{len(result['rows_not_copied_exactly'])} rows passed to the calculator by the model differ from the "
                    "upstream values (" + ", ".join(result["rows_not_copied_exactly"][:10]) + ")."
                    if result.get("rows_not_copied_exactly")
                    else "every row the model passed to the calculator matches the upstream values."), ""]
    text += credibility(case)
    text += ["## 1. Progress", "", _table(["Step", "Status", "Notes", "Time (s)"], [
        (STAGE_NAMES[name], STATUS.get((stages.get(name) or {}).get("status"), (stages.get(name) or {}).get("status")),
         (stages.get(name) or {}).get("note"), (stages.get(name) or {}).get("seconds")) for name in STAGE_NAMES]), ""]
    review = (stages.get("lci") or {}).get("review")
    if review:
        labels = {"vague_rows": "rows with names too vague, sent back for renaming", "missing_before": "items missing at review",
                  "added_processes": "processes added", "missing_after": "items still missing after completion"}
        text += ["Review agent: " + "; ".join(f"{label}: {review[key] if review[key] not in ([], None) else 'none'}"
                                             for key, label in labels.items() if key in review), ""]
    checked = case.get("reconciliation") or {}
    if checked.get("status") == "done":
        text += [f"Inventory reconciliation: production geography {checked.get('production_geography')}, use geography "
                 f"{checked.get('use_geography')}"
                 + (f" ({checked['geography_basis']})" if checked.get("geography_basis") else "")
                 + ". Energy and waste treatment of manufacturing are mapped with the production geography, use and end of "
                 f"life with the use geography, materials and transport with {settings.get('geography')}. "
                 f"{checked.get('decided')} raw-material input flows were decided: those ending up in the product and "
                 "represented by part rows are not counted again; auxiliaries and consumables are counted.", ""]
    mapping = stages.get("mapping") or {}
    if mapping.get("mean_question_seconds") is not None:
        text += [f"Mapping took {mapping['mean_question_seconds']} s per question on average, {mapping.get('max_question_seconds')} s at most"
                 + (f"; about USD {mapping['cost_usd']} by token usage" if mapping.get("cost_usd") is not None else "") + ".", ""]

    counted = [r for r in rows if r["counted"]]
    if rows:
        text += ["## 2. Inventory", "", f"{len(rows)} rows: {len(counted)} counted, {len(rows) - len(counted)} not counted.", "",
                 _table(["Row", "Type", "Stage", "Name", "Belongs to", "Amount", "Unit", "Counted"],
                        [(r["row_id"], {"part": "part", "rule": "rule"}.get(r["row_type"], "flow"), LIFE_STAGES.get(r.get("stage"), r.get("stage")),
                          r["name"], r.get("belongs_to"), _num(r.get("amount")), r.get("unit"),
                          "yes" if r["counted"] else "no: " + (r.get("not_counted_reason") or "")) for r in rows]), ""]
    if any(r.get("question_id") for r in rows):
        seen, lines = set(), []
        for r in counted:
            q = r.get("question_id")
            if not q or q in seen:
                continue
            seen.add(q)
            record = r.get("record") or {}
            lines.append((q, r["name"], sum(1 for x in counted if x.get("question_id") == q), r.get("geography"),
                          # a submitted record that is not in the database or has no factor is still shown, with the reason
                          (record.get("activity_name") + " (not used: " + r["mapping_note"] + ")" if r.get("mapping_note") else
                           record.get("activity_name")) if record.get("activity_name")
                          else "not found: " + (r.get("mapping_note") or "no answer"),
                          record.get("reference_product"), record.get("geography"), record.get("unit"), _num(r.get("factor"))))
        text += ["## 3. Database record for each row", "", f"{len(lines)} questions; rows with the same name share one. "
                 "Factors are kg CO₂e per one reference unit.", "",
                 _table(["Question", "Inventory name", "Rows", "Geography asked", "Activity chosen", "Reference product",
                         "Record geography", "Unit", "Factor"], lines), ""]
    done = sorted((r for r in counted if r.get("emission_kg_co2e") is not None), key=lambda r: -abs(float(r["emission_kg_co2e"])))
    if done or result:
        total = float(result.get("total_kg_co2e") or 0)
        text += ["## 4. Calculation", "", "From largest to smallest emissions:", "",
                 _table(["Row", "Stage", "Name", "Amount", "Unit", "In reference units", "Unit conversion", "Factor",
                         "Emissions kg CO₂e", "Share"],
                        [(r["row_id"], LIFE_STAGES.get(r.get("stage"), r.get("stage")), r["name"], _num(r.get("amount")), r.get("unit"),
                          _num(r.get("amount_in_reference_unit")) + " " + (r.get("record") or {}).get("unit", ""),
                          r.get("unit_conversion") or "", _num(r.get("factor")), _num(r["emission_kg_co2e"]),
                          f"{float(r['emission_kg_co2e']) / total:.1%}" if total else "") for r in done]), ""]
        missed = [r for r in counted if r.get("emission_kg_co2e") is None]
        if missed:
            text += [f"{len(missed)} counted rows that could not be calculated:", "",
                     _table(["Row", "Name", "Amount", "Unit", "Reason"],
                            [(r["row_id"], r["name"], _num(r.get("amount")), r.get("unit"), r.get("calculation_note") or "not calculated")
                             for r in missed]), ""]
    return "\n".join(text) + "\n"
