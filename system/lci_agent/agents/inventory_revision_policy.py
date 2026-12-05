"""Product-independent acceptance checks for automatic website inventory repair."""
from copy import deepcopy
import math


def _nodes(bom, path=()):
    if not isinstance(bom, dict):
        return
    key = path + (str(bom.get("name") or ""),)
    yield key, bom
    for child in bom.get("children") or []:
        yield from _nodes(child, key)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def inventory_metrics(state):
    nodes = list(_nodes(state.get("bom")))
    leaves = [node for _, node in nodes if not node.get("children")]
    missing = sum(not _number(n.get("mass_kg")) or n["mass_kg"] <= 0 for n in leaves)
    deviation = (state.get("mass_conservation_check") or {}).get("deviation_percent")
    return {"leaves": len(leaves), "missing_quantities": missing,
            "mass_deviation_percent": abs(deviation) if _number(deviation) else None}


def evaluate_inventory_revision(before, after):
    """Conservative automatic adoption. Explicit user edits use the normal edit flow."""
    old, new = inventory_metrics(before), inventory_metrics(after)
    reasons = []
    if not new["leaves"]:
        reasons.append("修订未生成可用清单")
    if new["missing_quantities"] > old["missing_quantities"]:
        reasons.append("缺少数量的条目增加")
    a, b = old["mass_deviation_percent"], new["mass_deviation_percent"]
    if a is not None and (b is None or b > a + 0.01):
        reasons.append("质量一致性检查缺失或偏差增大")
    # Multiset comparison handles repeated names without conflating components.
    protected = []
    for path, node in _nodes(before.get("bom")):
        if node.get("evidence_source") and node.get("evidence_level") not in (None, "", "expert_estimate"):
            protected.append((path, node))
    candidates = list(_nodes(after.get("bom")))
    fields = ("mass_kg", "quantity", "unit", "evidence_level", "evidence_source")
    for path, node in protected:
        match = next((i for i, (key, row) in enumerate(candidates)
                      if key == path and all(row.get(f) == node.get(f) for f in fields)), None)
        if match is None:
            reasons.append("有来源的原始条目被删除、移位或改写")
            break
        candidates.pop(match)
    return {"accepted": not reasons, "before": old, "after": new, "reasons": reasons}


def capture_inventory_baseline(record):
    return deepcopy({key: record.get(key) for key in (
        "agent_state", "result", "stage_reviews", "completed_stages",
        "next_stage_index", "paused_stage", "current_stage")})


def invalidate_inventory_dependents(state):
    """A newly adopted BOM cannot retain calculations tied to the previous BOM."""
    for key in ("mappings", "gwp_by_component", "hotspots", "improvements", "lifecycle_stages"):
        state[key] = []
    for key in ("mapping_evidence", "factor_matching_result", "factor_matching_audit", "phase_contributions", "interpretation_evidence"):
        state[key] = {}
    state["total_gwp_kg_co2e"] = None
    state["calculation_mode"] = "incomplete"
    state["calculation_limitations"] = ["清单已更新，等待重新匹配因子并计算；旧结果不再适用。"]
    return state
