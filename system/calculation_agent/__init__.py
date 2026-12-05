"""Calculation agent. run_from_results can be chained directly after the LCI and mapping agents."""

from pathlib import Path

from .calculator import calculate_pcf, number_text
from .handoff import (ENRICHED_MAPPING_FORMAT, LCI_FIELDS, MAPPING_FIELDS, decode_result,
                      factor_items, json_text, lci_rows, model_mapping, read_table)
from .model import request_calculation


def _write_trace(path, trace):
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json_text(trace) + "\n", encoding="utf-8")


def run_from_results(lci_result, mapping_result, *, model=None, base_url=None, api_key=None,
                     trace_path=None, offline=False, temperature=0, extra=None):
    """Take the upstream results (dicts or JSON text), run the model's tool call and return a Decimal."""
    trace = {"mode": "offline" if offline else "model_tool_call"}
    try:
        lci_result = decode_result(lci_result)
        mapping_result = decode_result(mapping_result)
        if isinstance(mapping_result, dict) and mapping_result.get("format") == ENRICHED_MAPPING_FORMAT:
            matched = {str(row["item_id"]) for row in mapping_result["items"]}
            trace["mapping_handoff"] = {
                "matched_count": len(mapping_result["items"]),
                "unresolved": [{"item_id": r["item_id"], "reason": r["reason"]} for r in mapping_result["unresolved"]],
            }
            # Keep top-level inputs such as the total product mass; pass the rows that can be calculated, paired
            # by their shared id, to the model or the offline calculator.
            parts = lci_result.get("items") if isinstance(lci_result, dict) else None
            if isinstance(parts, list) and all(isinstance(r, dict) and "item_id" in r for r in parts):
                lci_result = {**lci_result, "items": [r for r in parts if str(r["item_id"]) in matched]}
            mapping_result = {"impact_method": mapping_result["impact_method"], "items": mapping_result["items"]}
        if offline:
            factors = {str(row["item_id"]): row for row in factor_items(mapping_result)}
            items = [{**factors.get(str(part["item_id"]), {}), **part} for part in lci_rows(lci_result)]
            trace["arguments"] = {"items": items}
        else:
            trace.update(request_calculation(lci_result, model_mapping(mapping_result),
                                             model=model, base_url=base_url, api_key=api_key,
                                             temperature=temperature, extra=extra))
        trace["tool"] = "calculate_pcf"
        total = calculate_pcf(**trace["arguments"])
        trace["result"] = number_text(total)
    except Exception as exc:
        trace["error"] = str(exc)
        _write_trace(trace_path, trace)
        raise
    _write_trace(trace_path, trace)
    return total


def run_calculation(lci_md, mapping_md, **options):
    """Read the same data from the two Markdown tables written by handoff.write_markdown."""
    lci = {"items": list(read_table(lci_md, LCI_FIELDS))}
    mapping = {"items": list(read_table(mapping_md, MAPPING_FIELDS))}
    return run_from_results(lci, mapping, **options)
