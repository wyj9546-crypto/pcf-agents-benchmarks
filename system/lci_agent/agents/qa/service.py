"""Two-checkpoint QA with bounded, independently checked local repair transactions."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import uuid

from agents.decomposition.bom_contracts import PublicBOMRequest
from agents.estimation_protocol import fingerprint
from agents.inventory_revision_policy import invalidate_inventory_dependents
from agents.lci_invariants import enforce_document
from agents.memory.hierarchical import MemoryManager

from .checks import deterministic_checks, make_issue, object_ids, owner_of, route_issue
from .contracts import (ObligationReply, QAResponse, QAReviewPolicy, RepairPatch,
                        ReviewDocument, ReviewReply, ReviewResult)
from .patches import apply_local_patch, dispatch_new_nodes, scope_patch, version
from .runtime import QARuntimeError, focused_evidence, prompts, public_evidence, public_task, structured_result


def code_identity():
    root = Path(__file__).resolve().parents[2]
    paths = [*Path(__file__).parent.glob("*.py"), root / "agents/qa_agent_v2.py",
             *(root / p for p in ("agents/estimation_protocol.py", "agents/estimation_policy.py",
                "agents/inventory_revision_policy.py", "agents/decomposition/merge.py",
                "agents/decomposition/bom_rules.py", "agents/decomposition/bom_contracts.py",
                "agents/decomposition/contracts.py", "agents/decomposition/runtime.py",
                "agents/decomposition/estimation.py", "agents/memory/hierarchical.py",
                "datamodel/schemas/task/decomposition_output.py", "datamodel/schemas/task/common.py",
                "datamodel/schemas/inventory/graph.py", "datamodel/schemas/inventory/quantity.py",
                "datamodel/schemas/inventory/common.py", "benchmark/runners/model_adapter.py",
                "rag/catalog_provider.py"))]
    return {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if p.is_file()}


class _Calls:
    def __init__(self, executor, policy, audit):
        self.executor, self.policy, self.audit = executor, policy, audit
        self.tokens = 0
        self.cost = 0.
        self.stopped = False

    async def run(self, operation, actor, payload, response_type):
        budget = self.policy.budget
        system, user = prompts(operation, actor, payload)
        # Byte length + protocol overhead is a conservative admission bound, not
        # a reported tokenizer measurement. Actual receipt usage is archived.
        reserved_input = len((system + user).encode("utf-8")) + 1024
        reserved_tokens = reserved_input + budget.max_output_tokens
        reserved_cost = (reserved_input * budget.input_cost_per_1k_tokens
                         + budget.max_output_tokens * budget.output_cost_per_1k_tokens) / 1000
        rejection = None
        if self.executor is None:
            rejection = "executor_missing"
        elif self.stopped:
            rejection = "usage_unknown_or_budget_exhausted"
        elif len(self.audit["calls"]) >= budget.max_model_calls:
            rejection = "model_call_cap"
        elif len(system) + len(user) > budget.max_prompt_characters_per_call:
            rejection = "prompt_character_cap"
        elif self.tokens + reserved_tokens > budget.max_total_tokens:
            rejection = "token_admission_cap"
        elif self.cost + reserved_cost > budget.max_cost_usd + 1e-12:
            rejection = "cost_admission_cap"
        if rejection:
            self.audit["events"].append({"operation": operation, "event": rejection})
            return None
        entry = {"operation": operation, "actor": actor, "request": deepcopy(payload),
                 "system_prompt_hash": fingerprint(system), "user_prompt_hash": fingerprint(user),
                 "reserved_input_tokens_upper": reserved_input, "receipt": None}
        self.audit["calls"].append(entry)
        try:
            reply = await asyncio.wait_for(self.executor.execute(operation=operation, actor=actor,
                payload=deepcopy(payload), policy=self.policy.model_copy(deep=True),
                max_output_tokens=budget.max_output_tokens), timeout=budget.timeout_seconds)
            reply = QAResponse.model_validate(reply.model_dump() if isinstance(reply, QAResponse) else reply)
            self._receipt(reply.model_call, entry)
            entry["response"] = deepcopy(reply.payload)
            if (reply.model_call.requested_model or reply.model_call.model_name) != self.policy.model_slug:
                raise ValueError("executor used another requested model")
            if self.stopped or reply.model_call.output_tokens > budget.max_output_tokens:
                self.stopped = True
                raise ValueError("receipt exceeded the declared allocation or output limit")
            if reply.model_call.parse_error or reply.model_call.finish_reason in {"length", "max_tokens"}:
                raise ValueError("invalid or truncated response")
            return response_type.model_validate(reply.payload)
        except Exception as exc:
            receipt = getattr(exc, "receipt", None)
            if entry["receipt"] is None and receipt is not None:
                self._receipt(receipt, entry)
            elif entry["receipt"] is None and getattr(exc, "attempted", True):
                self.stopped = True
                self.audit["usage_incomplete"] = True
                self.audit["usage"] = {"tokens": None, "cost_usd": None,
                    "known_tokens": self.tokens, "known_cost_usd": self.cost}
            entry["error"] = type(exc).__name__
            if isinstance(exc, QARuntimeError) and not exc.attempted:
                entry["not_attempted"] = True
            return None

    def _receipt(self, receipt, entry):
        entry["receipt"] = receipt.model_dump(mode="json")
        self.tokens += receipt.input_tokens + receipt.output_tokens
        self.cost += receipt.cost_usd
        budget = self.policy.budget
        if self.tokens > budget.max_total_tokens or self.cost > budget.max_cost_usd + 1e-12:
            self.stopped = True
            self.audit["events"].append({"event": "actual_usage_exceeded_allocation"})
        for resource, used, limit in (("tokens", self.tokens, budget.max_total_tokens),
                                      ("cost_usd", self.cost, budget.max_cost_usd),
                                      ("model_calls", len(self.audit["calls"]), budget.max_model_calls)):
            if limit > 0 and used >= .85 * limit and not any(
                e.get("event") == "budget_85_percent" and e.get("resource") == resource for e in self.audit["events"]
            ):
                self.audit["events"].append({"event": "budget_85_percent", "resource": resource, "used": used, "limit": limit})
        self.audit["usage"] = {"tokens": self.tokens, "cost_usd": self.cost}


def _regressions(before, after):
    old = {i.issue_id: i for i in before}
    result = []
    for issue in after:
        previous = old.get(issue.issue_id)
        worsened = previous is None
        if previous is not None:
            worsened = ((previous.severity == "warning" and issue.severity == "error") or
                        (previous.certainty == "conditional" and issue.certainty == "confirmed"))
            left = previous.details.get("closure", {}).get("point_difference_kg")
            right = issue.details.get("closure", {}).get("point_difference_kg")
            if left is not None and right is not None and abs(right) > abs(left) + 1e-12:
                worsened = True
            def interval_gap(item):
                closure = item.details.get("closure", {})
                parent = closure.get("parent_range_kg")
                children = closure.get("child_sum_range_kg") or closure.get("known_child_sum_range_kg")
                if parent and children:
                    return max(0., children["lower"] - parent["upper"], parent["lower"] - children["upper"])
                return None
            old_gap, new_gap = interval_gap(previous), interval_gap(issue)
            if old_gap is not None and new_gap is not None and new_gap > old_gap + 1e-12:
                worsened = True
        if worsened:
            result.append(issue)
    return result


def _normalize_findings(reply, document, obligations, program):
    known = object_ids(document)
    modules = {m.module_id: m for m in obligations.modules}
    issues = list(program)
    for finding in reply.findings:
        # One malformed finding is left out; it must not void the rest of the review.
        if set(finding.node_ids) - known or finding.issue_type == "infrastructure":
            continue
        if finding.issue_type == "first_layer_omission":
            if finding.obligation_id not in modules or finding.node_ids != [document.bom.root_node_id]:
                continue
            if modules[finding.obligation_id].applicability == "conditional":
                finding.certainty = "conditional"
        if finding.issue_type == "mass_closure":
            continue  # arithmetic belongs to the program check, which has already run
        if finding.issue_type == "stop":
            finding.severity = "warning"  # a part left at the depth limit is disclosed in the answer, not a fault in it
        if any(i.issue_type == finding.issue_type and set(i.node_ids) == set(finding.node_ids) for i in program):
            continue  # model cannot dismiss, downgrade or relabel a program failure
        groups = {}
        if finding.issue_type in {"quantity", "mass_closure", "hierarchy", "unit", "missing_basis"}:
            for node_id in finding.node_ids:
                groups.setdefault(owner_of(document, node_id), []).append(node_id)
        else:
            groups["one"] = finding.node_ids
        for ids in groups.values():
            issues.append(make_issue(document, ids, finding.issue_type, finding.summary, origin="model",
                severity=finding.severity, certainty=finding.certainty, obligation_id=finding.obligation_id))
    return list({i.issue_id: i for i in issues}.values())


def _catalog_context(catalog, document, route):
    if catalog is None:
        return [], "database CatalogProvider is not supplied"
    records, seen = [], set()
    nodes = {n.node_id: n for n in document.bom.nodes}
    provenance = {r.node_id: r for r in document.bom.node_records}
    try:
        for node_id in route.allowed_node_ids:
            if node_id not in nodes:
                continue
            ids = list(provenance[node_id].candidate_dataset)
            ids.extend(r["record_id"] for r in catalog.search(nodes[node_id].name,
                unit=nodes[node_id].quantity_unit, limit=document.bom.policy.catalog_limit))
            for record_id in ids[:document.bom.policy.catalog_limit]:
                if record_id not in seen:
                    seen.add(record_id)
                    record = catalog.get_record(record_id)
                    if record and record.get("record_id") == record_id:
                        if record.get("license_type") not in {"CC0", "CC0-1.0", "CC-BY-4.0"}:
                            return [], "catalog metadata is restricted or has unknown redistribution rights; use a local database review port"
                        records.append(record)
    except Exception as exc:
        return [], "catalog unavailable: " + type(exc).__name__ + ": " + str(exc)[:200]
    return records, None


async def review(request, evidence, document: ReviewDocument, *, mode, policy=None,
                 executor=None, producer_model_slug=None, catalog=None,
                 lifecycle_executor=None, archive_dir=None):
    """Explicit post-BOM / post-LCI hook; legacy workflows are never auto-switched.

    ``lifecycle_executor`` is the optional A6 repair port (same QAExecutor contract).
    Both executors receive the identical selected model and shared run allocation.
    """
    if mode not in {"bom_review", "lci_review"}:
        raise ValueError("unknown QA checkpoint")
    policy = QAReviewPolicy.model_validate((policy or QAReviewPolicy()).model_dump())
    document = ReviewDocument.model_validate(document.model_dump())
    request = PublicBOMRequest.model_validate(public_task(request))
    if not policy.enabled:
        return ReviewResult(document=document, mode=mode, status="disabled")
    if (policy.model_review or policy.repair_enabled) and (not policy.model_slug or producer_model_slug != policy.model_slug):
        raise ValueError("QA/self-check and repairs require the producer's explicitly selected model")
    run_id = "qa-" + uuid.uuid4().hex
    comparison_policy = policy.model_dump(mode="json", exclude={"reviewer"})
    catalog_identity = {"provider": type(catalog).__name__ if catalog is not None else None}
    if catalog is not None:
        try:
            catalog_identity["registry_hash"] = fingerprint(catalog.list_catalogs())
        except Exception:
            catalog_identity["registry_hash"] = "unavailable"
    comparison = {"policy": comparison_policy, "task": public_task(request),
        "evidence": public_evidence(evidence), "input_version": version(document), "code": code_identity(), "mode": mode,
        "catalog": catalog_identity, "lifecycle_port": type(lifecycle_executor).__name__ if lifecycle_executor else None}
    audit = {"run_id": run_id, "policy": policy.model_dump(mode="json"),
             "identity": fingerprint([comparison, policy.reviewer]), "comparison_key": fingerprint(comparison),
             "code_identity": comparison["code"], "mode": mode, "calls": [], "rounds": [], "events": [],
             "catalog_identity": catalog_identity,
             "comparison_identity_complete": catalog_identity.get("registry_hash") != "unavailable",
             "usage": {"tokens": 0, "cost_usd": 0}, "usage_incomplete": False,
             "scientific_acceptability": "not_evaluated", "input_version": version(document)}
    memory = MemoryManager(request.case_id + ":" + run_id)
    reviewer = "qa_agent" if policy.reviewer == "independent" else document.producer_id
    for actor in {document.producer_id, reviewer, "qa_obligations"}:
        memory.register_agent(actor, blind=actor == "qa_obligations")
    memory.shared.set_fact("task_card", "task", public_task(request), by="controller")
    calls = _Calls(executor, policy, audit)
    program, checks = deterministic_checks(request, evidence, document, mode, policy)
    audit["initial_program_checks"] = checks
    audit["events"].append({"event": "program_checks_completed", "model_calls_so_far": 0})
    obligations = None
    if policy.model_review:
        # Enforced by the payload boundary, not just the instruction: no answer,
        # evidence hints, draft memory or worker messages can reach this first call.
        blind = memory.build_context("qa_obligations")
        obligations = await calls.run("obligations", "qa_obligations", blind["shared"]["task_card"], ObligationReply)
        if obligations is not None:
            audit["sealed_obligations"] = obligations.model_dump(mode="json")
            audit["obligations_hash"] = fingerprint(audit["sealed_obligations"])

    async def examine(current):
        found, current_checks = deterministic_checks(request, evidence, current, mode, policy)
        complete = not policy.model_review
        if policy.model_review and obligations is not None:
            names = [n.name for n in current.bom.nodes] + [p.name for p in current.lci.foreground_processes] if current.lci else [n.name for n in current.bom.nodes]
            payload = {"task": public_task(request), "public_evidence": focused_evidence(evidence, " ".join(names)),
                "mode": mode, "reviewer_condition": policy.reviewer,
                "obligations": obligations.model_dump(mode="json"), "result": structured_result(current),
                "program_issues": [i.model_dump(mode="json") for i in found]}
            reply = await calls.run("review", reviewer, payload, ReviewReply)
            if reply is not None:
                try:
                    found = _normalize_findings(reply, current, obligations, found)
                    complete = True
                except ValueError:
                    audit["events"].append({"event": "invalid_review_scope"})
        return found, current_checks, complete

    issues, checks, complete = await examine(document) if policy.model_review else (program, checks, True)
    initial_issues = {i.issue_id: i.model_copy(deep=True) for i in issues}
    history = dict(initial_issues)
    audit["initial_issues"] = [i.model_dump(mode="json") for i in issues]
    rebuild, dispatch, corrected = set(), [], set()
    dispatch_nodes, dispatch_observations = [], {}
    if policy.repair_enabled:
        for round_index in range(1, policy.max_repair_rounds + 1):
            actionable = [i for i in issues if i.certainty == "confirmed" and i.issue_type != "infrastructure"]
            if policy.repair_errors_only:
                actionable = [i for i in actionable if i.severity == "error"]
            if policy.max_repairs_per_round:
                # Whole-tree problems first: they make several local issues disappear.
                actionable = sorted(actionable, key=lambda i: i.issue_type != "mass_closure")[:policy.max_repairs_per_round]
            if not actionable or not complete:
                break
            round_audit = {"round": round_index, "issues": [i.model_dump(mode="json") for i in issues], "attempts": []}
            audit["rounds"].append(round_audit)
            for issue in actionable:
                if issue.issue_id not in {i.issue_id for i in issues}:
                    continue
                route = route_issue(issue, document, lifecycle_available=lifecycle_executor is not None)
                attempt = {"issue_id": issue.issue_id, "route": route.model_dump(mode="json"),
                           "before_version": version(document), "patch": None, "diff": None,
                           "accepted": False, "corrected": [], "misrepair": False, "new_errors": []}
                round_audit["attempts"].append(attempt)
                if route.dependency:
                    attempt["unresolved_reason"] = route.dependency
                    continue
                catalog_records = []
                if route.role == "database_judge":
                    catalog_records, dependency = _catalog_context(catalog, document, route)
                    if dependency:
                        attempt["unresolved_reason"] = dependency
                        continue
                names = [n.name for n in document.bom.nodes if n.node_id in issue.node_ids]
                payload = {"task": public_task(request), "public_evidence": focused_evidence(evidence, " ".join([issue.summary, *names]), 30000),
                    "result": structured_result(document), "issue": issue.model_dump(mode="json"),
                    "route": route.model_dump(mode="json"), "base_version": version(document),
                    "catalog_records": catalog_records}
                previous_executor = calls.executor
                if route.role == "lifecycle_agent":
                    calls.executor = lifecycle_executor
                try:
                    patch = await calls.run("repair", route.target, payload, RepairPatch)
                finally:
                    calls.executor = previous_executor
                if patch is None:
                    attempt["unresolved_reason"] = "repair_not_available_or_invalid"
                    continue
                attempt["patch"] = patch.model_dump(mode="json")
                try:
                    scoped = scope_patch(document, patch, route, issue)
                    # A patch with nothing inside its scope stays as sent, so the rejection names what it touched.
                    patch = scoped if any(v not in (None, [], {}) for k, v in scoped.model_dump().items()
                                          if k not in {"base_version", "issue_ids"}) else patch
                    candidate, diff = apply_local_patch(document, patch, route, issue, request=request,
                        delivered_catalog_ids=[r["record_id"] for r in catalog_records])
                except (ValueError, KeyError, TypeError) as exc:
                    attempt["unresolved_reason"] = "invalid_patch:" + type(exc).__name__ + ": " + str(exc)[:240]
                    attempt["misrepair"] = True
                    continue
                attempt["diff"] = diff.model_dump(mode="json")
                if not diff.accepted:
                    attempt["misrepair"] = True
                    continue
                if policy.repair_errors_only and policy.enforce_rules:
                    # Mass and unit consequences of a good fix are code's job, not a reason to lose the fix.
                    candidate = enforce_document(candidate, request.total_mass_kg)[0]
                # First re-run the free checks. New program issues reject before
                # spending a model call on an already broken candidate.
                after_program, after_checks = deterministic_checks(request, evidence, candidate, mode, policy)
                before_program, _ = deterministic_checks(request, evidence, document, mode, policy)
                new_program = _regressions(before_program, after_program)
                if policy.repair_errors_only:  # a new reminder is disclosed, it does not undo a real fix
                    new_program = [i for i in new_program if i.severity == "error"]
                attempt["after_program_checks"] = after_checks
                if new_program:
                    attempt["new_errors"] = [i.model_dump(mode="json") for i in new_program]
                    attempt["misrepair"] = True
                    continue
                # A model review after every patch finds fresh wording each time and blocks every fix,
                # so patches pass on the program checks and one review reads the result at the end.
                after = after_program + [i for i in issues if i.origin != "program" and i.issue_id != issue.issue_id]
                before_ids = {i.issue_id for i in issues}
                new = _regressions(issues, after)
                if policy.repair_errors_only:
                    new = [i for i in new if i.severity == "error"]
                after_ids = {i.issue_id for i in after}
                attempt["after_issues"] = [i.model_dump(mode="json") for i in after]
                attempt["new_errors"] = [i.model_dump(mode="json") for i in new]
                if issue.issue_id in after_ids or new:
                    attempt["misrepair"] = bool(new)
                    attempt["unresolved_reason"] = "new_issue_or_target_unresolved"
                    continue
                attempt["accepted"] = True
                attempt["corrected"] = sorted(before_ids - after_ids)
                corrected.update(before_ids - after_ids)
                old_bom = fingerprint(document.bom.model_dump(mode="json"))
                document, issues = candidate, after
                attempt["after_version"] = version(document)
                history.update({i.issue_id: i.model_copy(deep=True) for i in issues})
                if fingerprint(document.bom.model_dump(mode="json")) != old_bom:
                    rebuild.update(["mapping", "calculation"])
                    if document.lci is not None:
                        rebuild.add("lifecycle")
                elif patch.lci_rows or patch.functional_unit is not None or patch.dataset_coverage:
                    rebuild.update(["mapping", "calculation"])
                if diff.added_node_ids:
                    dispatch_nodes.extend(diff.added_node_ids)
                    dispatch_observations.update(patch.observations)
                    rebuild.add("bom_expansion")
                memory.shared.set_fact("version", "current", version(document), by="controller")
            round_audit["unresolved"] = [i.issue_id for i in issues]
        if corrected and policy.model_review:
            found, _, reviewed = await examine(document)
            if reviewed:
                issues = found

    if dispatch_nodes:
        # All additions from both rounds share one remaining K allocation.
        dispatch = dispatch_new_nodes(request, evidence, document, dispatch_observations, dispatch_nodes)

    if not complete:
        issue = make_issue(document, [document.bom.root_node_id], "infrastructure",
            "Independent obligations or semantic review unavailable; no scientific acceptance inferred.",
            origin="controller", check_key="semantic_review_incomplete")
        issues.append(issue)
    unresolved_ids = {i.issue_id for i in issues}
    history.update({i.issue_id: i for i in issues})
    for key, issue in history.items():
        issue.status = "unresolved" if key in unresolved_ids else "resolved"
        memory.shared.set_fact("open_issues", key, issue.model_dump(mode="json"), by="controller")
    audit["final_checks"] = deterministic_checks(request, evidence, document, mode, policy)[1]
    audit["final_version"] = version(document)
    audit["memory"] = memory.to_dict()
    attempts = [a for r in audit["rounds"] for a in r["attempts"]]
    audit["h4"] = {"initial_issues": len(initial_issues), "corrected_issue_ids": sorted(corrected - unresolved_ids),
        "accepted_patches": sum(a["accepted"] for a in attempts),
        "misrepair_candidates": sum(a["misrepair"] for a in attempts),
        "new_error_candidates": sum(bool(a["new_errors"]) for a in attempts),
        "unresolved_issue_ids": sorted(unresolved_ids), "expert_labels": "not_evaluated"}
    audit["semantic_review_complete"] = complete if policy.model_review else False
    status = "unresolved" if issues or rebuild & {"lifecycle", "bom_expansion"} else "completed"
    result = ReviewResult(document=document, mode=mode, status=status, issues=list(history.values()),
        rounds_completed=len(audit["rounds"]), requires_rebuild=sorted(rebuild), dispatch_requests=dispatch, audit=audit)
    if archive_dir is not None:
        destination = Path(archive_dir) / (run_id + ".json")
        destination.parent.mkdir(parents=True, exist_ok=True)
        result.archive_path = str(destination.resolve())
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(result.model_dump(mode="json"), stream, ensure_ascii=False, indent=2)
    return result


def invalidate_after_review(state, result):
    """Reuse the existing invalidator on a copy; never rewrite an old run in place."""
    copied = deepcopy(state)
    if result.requires_rebuild:
        invalidate_inventory_dependents(copied)
    return copied
