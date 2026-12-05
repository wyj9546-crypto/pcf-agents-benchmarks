"""Pure graph validation, scoped patch merge, and local QA requests."""

from __future__ import annotations

from collections import defaultdict

from datamodel.schemas.task.decomposition import ConceptKind
from datamodel.schemas.task.decomposition_output import (
    DecompositionNode,
    DecompositionNodeStatus,
    DecompositionResult,
)

from agents.decomposition.contracts import (
    MergeIssue,
    MergeOutcome,
    QARepairRequest,
    SubtreePatch,
)


_MASS_UNITS = {"kg", "g", "t", "tonne", "mg"}
_ENERGY_UNITS = {"kwh", "mj", "gj", "wh"}
_TRANSPORT_UNITS = {"tkm", "kgkm", "pkm", "vehicle-km"}


def graph_index(result: DecompositionResult) -> dict[str, DecompositionNode]:
    return {node.node_id: node for node in result.nodes}


def child_index(result: DecompositionResult) -> dict[str | None, list[DecompositionNode]]:
    children: dict[str | None, list[DecompositionNode]] = defaultdict(list)
    for node in result.nodes:
        children[node.parent_id].append(node)
    return children


def descendants(result: DecompositionResult, parent_id: str) -> set[str]:
    children = child_index(result)
    found: set[str] = set()
    pending = [parent_id]
    while pending:
        current = pending.pop()
        for child in children.get(current, []):
            if child.node_id in found:
                continue
            found.add(child.node_id)
            pending.append(child.node_id)
    return found


def ancestor_path(result: DecompositionResult, node_id: str) -> list[DecompositionNode]:
    nodes = graph_index(result)
    path: list[DecompositionNode] = []
    current = nodes.get(node_id)
    visited: set[str] = set()
    while current is not None:
        if current.node_id in visited:
            return []
        visited.add(current.node_id)
        path.append(current)
        current = nodes.get(current.parent_id) if current.parent_id else None
    path.reverse()
    return path if path and path[0].node_id == result.root_node_id else []


def node_depth(result: DecompositionResult, node_id: str) -> int:
    return len(ancestor_path(result, node_id))


def validate_graph(result: DecompositionResult) -> list[MergeIssue]:
    issues: list[MergeIssue] = []
    ids = [node.node_id for node in result.nodes]
    if len(ids) != len(set(ids)):
        issues.append(
            MergeIssue(
                code="duplicate_node_id",
                severity="error",
                message="node IDs must be unique",
            )
        )
    nodes = graph_index(result)
    root = nodes.get(result.root_node_id)
    if root is None:
        issues.append(
            MergeIssue(
                code="missing_root",
                severity="error",
                message="root_node_id is absent",
            )
        )
    elif root.parent_id is not None:
        issues.append(
            MergeIssue(
                code="root_has_parent",
                severity="error",
                node_id=root.node_id,
                message="root node cannot have a parent",
            )
        )
    for node in result.nodes:
        if node.node_id != result.root_node_id and node.parent_id not in nodes:
            issues.append(
                MergeIssue(
                    code="dangling_parent",
                    severity="error",
                    node_id=node.node_id,
                    message=f"parent {node.parent_id!r} does not exist",
                )
            )
        if node.node_id != result.root_node_id and not ancestor_path(result, node.node_id):
            issues.append(
                MergeIssue(
                    code="cycle_or_disconnected",
                    severity="error",
                    node_id=node.node_id,
                    message="node is cyclic or disconnected from the root",
                )
            )
    return _unique_issues(issues)


def validate_result_constraints(
    result: DecompositionResult,
    *,
    allowed_evidence_ids: set[str],
    conflicting_evidence_pairs: set[frozenset[str]] | None = None,
) -> list[MergeIssue]:
    """Validate a complete executor result without mutating or scoring it."""

    issues = list(validate_graph(result))
    conflict_pairs = conflicting_evidence_pairs or set()
    siblings: dict[str | None, list[DecompositionNode]] = defaultdict(list)
    for node in result.nodes:
        siblings[node.parent_id].append(node)
        unknown_evidence = sorted(set(node.evidence_ids) - allowed_evidence_ids)
        if unknown_evidence:
            issues.append(
                MergeIssue(
                    code="unknown_evidence_reference",
                    severity="error",
                    node_id=node.node_id,
                    message=f"evidence IDs are outside the bundle: {unknown_evidence}",
                )
            )
        if node.status == DecompositionNodeStatus.EVIDENCE_SUPPORTED and not node.evidence_ids:
            issues.append(
                MergeIssue(
                    code="unsupported_evidence_claim",
                    severity="error",
                    node_id=node.node_id,
                    message="evidence_supported nodes require at least one evidence ID",
                )
            )
        cited = set(node.evidence_ids)
        conflicting = sorted(sorted(pair) for pair in conflict_pairs if pair.issubset(cited))
        if conflicting:
            issues.append(
                MergeIssue(
                    code="conflicting_evidence_claim",
                    severity="error",
                    node_id=node.node_id,
                    message=f"node cites disclosed conflicting evidence together: {conflicting}",
                )
            )
        issues.extend(_unit_issues(node))
    for parent_id, children in siblings.items():
        normalized: dict[str, list[str]] = defaultdict(list)
        for child in children:
            normalized["".join(child.name.casefold().split())].append(child.node_id)
        for name, node_ids in normalized.items():
            if name and len(node_ids) > 1:
                issues.append(
                    MergeIssue(
                        code="duplicate_accounting_node",
                        severity="error",
                        node_id=parent_id,
                        message=f"duplicate sibling concept appears in nodes {node_ids}",
                    )
                )
    return _unique_issues(issues)


def _unit_issues(node: DecompositionNode) -> list[MergeIssue]:
    unit = str(
        node.quantity_unit
        or (node.quantity_range.unit if node.quantity_range else "")
    ).casefold()
    if not unit:
        return []
    invalid = (
        (node.kind == ConceptKind.MATERIAL and unit in _ENERGY_UNITS | _TRANSPORT_UNITS)
        or (node.kind == ConceptKind.ENERGY and unit in _MASS_UNITS | _TRANSPORT_UNITS)
        or (node.kind == ConceptKind.TRANSPORT and unit in _MASS_UNITS | _ENERGY_UNITS)
    )
    if not invalid:
        return []
    return [
        MergeIssue(
            code="incompatible_unit",
            severity="error",
            node_id=node.node_id,
            message=f"kind={node.kind.value} is incompatible with unit={unit}",
        )
    ]


def _patch_scope_issues(
    result: DecompositionResult,
    patch: SubtreePatch,
    *,
    allowed_evidence_ids: set[str],
    conflicting_evidence_pairs: set[frozenset[str]],
    allow_replace_existing_children: bool,
) -> list[MergeIssue]:
    issues: list[MergeIssue] = []
    current = graph_index(result)
    if patch.parent_id not in current:
        return [
            MergeIssue(
                code="unknown_patch_parent",
                severity="error",
                node_id=patch.parent_id,
                message="worker patch parent does not exist",
            )
        ]
    old_descendants = descendants(result, patch.parent_id)
    if old_descendants and not allow_replace_existing_children:
        issues.append(
            MergeIssue(
                code="existing_children_protected",
                severity="error",
                node_id=patch.parent_id,
                message="policy forbids replacing an already populated subtree",
            )
        )
    patch_ids = [node.node_id for node in patch.nodes]
    if len(patch_ids) != len(set(patch_ids)):
        issues.append(
            MergeIssue(
                code="duplicate_patch_id",
                severity="error",
                message="patch node IDs repeat",
            )
        )
    if patch.parent_id in patch_ids:
        issues.append(
            MergeIssue(
                code="parent_mutation_attempt",
                severity="error",
                node_id=patch.parent_id,
                message="worker cannot replace or modify its assigned parent",
            )
        )
    protected = set(current) - old_descendants - {patch.parent_id}
    overlap = sorted(protected & set(patch_ids))
    if overlap:
        issues.append(
            MergeIssue(
                code="out_of_scope_node_id",
                severity="error",
                message=f"patch collides with protected nodes: {overlap}",
            )
        )
    allowed_parents = set(patch_ids) | {patch.parent_id}
    unknown_patch_evidence = sorted(set(patch.evidence_refs) - allowed_evidence_ids)
    if unknown_patch_evidence:
        issues.append(
            MergeIssue(
                code="unknown_patch_evidence_reference",
                severity="error",
                node_id=patch.parent_id,
                message=f"patch evidence IDs are outside the bundle: {unknown_patch_evidence}",
            )
        )
    cited_patch_evidence = {
        evidence_id
        for node in patch.nodes
        for evidence_id in node.evidence_ids
    }
    undeclared_patch_evidence = sorted(cited_patch_evidence - set(patch.evidence_refs))
    if undeclared_patch_evidence:
        issues.append(
            MergeIssue(
                code="undeclared_patch_evidence",
                severity="error",
                node_id=patch.parent_id,
                message=(
                    "node evidence is missing from patch evidence_refs: "
                    f"{undeclared_patch_evidence}"
                ),
            )
        )
    for node in patch.nodes:
        if node.parent_id not in allowed_parents:
            issues.append(
                MergeIssue(
                    code="out_of_scope_parent",
                    severity="error",
                    node_id=node.node_id,
                    message=f"parent {node.parent_id!r} is outside the assigned subtree",
                )
            )
        unknown_evidence = sorted(set(node.evidence_ids) - allowed_evidence_ids)
        if unknown_evidence:
            issues.append(
                MergeIssue(
                    code="unknown_evidence_reference",
                    severity="error",
                    node_id=node.node_id,
                    message=f"evidence IDs are outside the bundle: {unknown_evidence}",
                )
            )
        conflicting_pairs = sorted(
            sorted(pair)
            for pair in conflicting_evidence_pairs
            if pair.issubset(set(node.evidence_ids))
        )
        if conflicting_pairs:
            issues.append(
                MergeIssue(
                    code="conflicting_evidence_claim",
                    severity="error",
                    node_id=node.node_id,
                    message=(
                        "node cites disclosed conflicting evidence together: "
                        f"{conflicting_pairs}"
                    ),
                )
            )
        if node.status == DecompositionNodeStatus.EVIDENCE_SUPPORTED and not node.evidence_ids:
            issues.append(
                MergeIssue(
                    code="unsupported_evidence_claim",
                    severity="error",
                    node_id=node.node_id,
                    message="evidence_supported nodes require at least one evidence ID",
                )
            )
        if node.status == DecompositionNodeStatus.ESTIMATED and not node.evidence_ids:
            issues.append(
                MergeIssue(
                    code="estimate_without_local_evidence",
                    severity="warning",
                    node_id=node.node_id,
                    message="estimated node has no local evidence reference",
                )
            )
        issues.extend(_unit_issues(node))

    siblings: dict[str | None, list[DecompositionNode]] = defaultdict(list)
    for node in patch.nodes:
        siblings[node.parent_id].append(node)
    for parent_id, children in siblings.items():
        names: dict[str, list[str]] = defaultdict(list)
        for child in children:
            names["".join(child.name.casefold().split())].append(child.node_id)
        for name, node_ids in names.items():
            if name and len(node_ids) > 1:
                issues.append(
                    MergeIssue(
                        code="duplicate_accounting_node",
                        severity="error",
                        node_id=parent_id,
                        message=f"duplicate sibling concept appears in nodes {node_ids}",
                    )
                )
    return _unique_issues(issues)


def merge_subtree_patch(
    result: DecompositionResult,
    patch: SubtreePatch,
    *,
    allowed_evidence_ids: set[str],
    conflicting_evidence_pairs: set[frozenset[str]] | None = None,
    allow_replace_existing_children: bool = False,
) -> MergeOutcome:
    issues = [
        *validate_graph(result),
        *_patch_scope_issues(
            result,
            patch,
            allowed_evidence_ids=allowed_evidence_ids,
            conflicting_evidence_pairs=conflicting_evidence_pairs or set(),
            allow_replace_existing_children=allow_replace_existing_children,
        ),
    ]
    if any(issue.severity == "error" for issue in issues):
        return MergeOutcome(accepted=False, result=result, issues=issues)
    removed = descendants(result, patch.parent_id)
    merged = result.model_copy(
        update={
            "nodes": [
                node for node in result.nodes if node.node_id not in removed
            ]
            + list(patch.nodes)
        },
        deep=True,
    )
    issues.extend(validate_graph(merged))
    accepted = not any(issue.severity == "error" for issue in issues)
    return MergeOutcome(
        accepted=accepted,
        result=merged if accepted else result,
        issues=_unique_issues(issues),
    )


def local_qa_requests(
    parent_id: str,
    issues: list[MergeIssue],
    result: DecompositionResult,
) -> list[QARepairRequest]:
    requests: list[QARepairRequest] = []
    for index, issue in enumerate(issues, 1):
        requests.append(
            QARepairRequest(
                request_id=f"qa:{parent_id}:{index}:{issue.code}",
                parent_id=parent_id,
                issue_code=issue.code,
                severity=issue.severity,
                instruction=(
                    f"Repair only the subtree rooted at {parent_id!r}: {issue.message}. "
                    "Do not modify ancestors, siblings, or the product root."
                ),
                evidence_ids=_subtree_evidence_ids(result, parent_id),
            )
        )
    return requests


def _subtree_evidence_ids(result: DecompositionResult, parent_id: str) -> list[str]:
    ids = descendants(result, parent_id) | {parent_id}
    return sorted(
        {
            evidence_id
            for node in result.nodes
            if node.node_id in ids
            for evidence_id in node.evidence_ids
        }
    )


def _unique_issues(issues: list[MergeIssue]) -> list[MergeIssue]:
    unique = {
        (issue.code, issue.severity, issue.node_id, issue.message): issue
        for issue in issues
    }
    return sorted(
        unique.values(),
        key=lambda issue: (issue.severity, issue.code, issue.node_id or "", issue.message),
    )


__all__ = [
    "ancestor_path",
    "child_index",
    "descendants",
    "graph_index",
    "local_qa_requests",
    "merge_subtree_patch",
    "node_depth",
    "validate_graph",
    "validate_result_constraints",
]
