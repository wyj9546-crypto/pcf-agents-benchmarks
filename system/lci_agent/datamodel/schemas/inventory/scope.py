"""Shared deterministic scope guards for Foreground LCI Agent-visible text."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator


LCI_FACTORY_TASK_PROMPT_TEMPLATE_ID = "foreground_lci_construction_only_v1"
LCI_FACTORY_TASK_PROMPT_V1 = (
    "Construct the A-F foreground LCI response using only the frozen visible "
    "evidence. Preserve unknown quantities and do not perform Mapping."
)


_CLAUSE_BOUNDARY = re.compile(r"[.!?;,:。！？；，：\r\n\"]")
_STRONG_MAPPING_ACTION = re.compile(
    r"\b(?:select|choose|match|map|assign|link|retrieve|associate|pair|align|"
    r"resolve|recommend|suggest|propose|determine|nominate|crosswalk|bind|"
    r"look\s+up|connect)\b|"
    r"(?:选择|匹配|映射|指定|查找|寻找|挑选|关联|对应到|对应|链接|连接|"
    r"检索|配上|配对|对接|推荐|建议|确定|绑定|查询)",
    flags=re.IGNORECASE,
)
_DATABASE_LOOKUP_ACTION = re.compile(
    r"\b(?:identify|find)\b|(?:识别|查明)",
    flags=re.IGNORECASE,
)
_CHOICE_MAPPING_ACTION = re.compile(
    r"\b(?:pick|provide|return|output|name|give|supply)\b|"
    r"(?:给出|输出|列出|提供)",
    flags=re.IGNORECASE,
)
_MAPPING_ASSIGNMENT_CONTEXT = re.compile(
    r"\b(?:(?:for\s+)?(?:each|every)\s+(?:inventory\s+)?"
    r"(?:flow|exchange|activity)|"
    r"best|most\s+appropriate|appropriate|suitable|matching|corresponding)\b|"
    r"(?:为)?(?:每个|各)(?:清单)?(?:流|交换流|活动)|"
    r"(?:最合适|合适|匹配|对应)",
    flags=re.IGNORECASE,
)
_EXPLICIT_DATABASE_TARGET = re.compile(
    r"\b(?:(?:database|dataset)\s+(?:process|record|entry|dataset|activity)|"
    r"(?:database|dataset)[^.!?;,:\r\n\"]{0,48}"
    r"(?:process|record|entry|activity)|"
    r"(?:process|record|entry|activity)[^.!?;,:\r\n\"]{0,48}"
    r"(?:database|dataset)|"
    r"(?:inventory|process|lci)\s+(?:database|library|catalog|registry|record)|"
    r"(?:database|dataset|inventory)\s+(?:uuid|id))\b|"
    r"(?:数据库|数据集)(?:中|内|里的|中的)?(?:背景)?"
    r"(?:过程|记录|条目|活动|数据集|编号)|"
    r"(?:库存|过程|清单)(?:数据库|库|目录|记录)",
    flags=re.IGNORECASE,
)
_BACKGROUND_TARGET = re.compile(
    r"\b(?:background\s+(?:activity|process|record|entry|dataset|database)|"
    r"inventory\s+(?:activity|process|record|entry|dataset|database|library))\b|"
    r"(?:背景|库存)(?:过程|记录|条目|活动|数据集|数据库|库)",
    flags=re.IGNORECASE,
)
_DATABASE_MAPPING_TARGET = re.compile(
    r"\b(?:(?:database|dataset)\s+"
    r"(?:process|activity|record|entry|dataset|counterpart)|"
    r"(?:inventory|lci)\s+(?:database|library|catalog|registry)|"
    r"inventory[- ]library\s+"
    r"(?:process|activity|record|entry|dataset|counterpart)|"
    r"(?:process|activity|record|entry|dataset)\s+"
    r"(?:in|from|of)\s+(?:the\s+)?(?:inventory|lci\s+)?"
    r"(?:database|library|catalog|registry))\b|"
    r"(?:数据库|数据集)(?:中|内|里的|中的)?(?:背景)?"
    r"(?:过程|记录|条目|活动|数据集)|"
    r"(?:清单|LCI)(?:数据库|过程库|记录库)|"
    r"(?:数据库|数据集)(?:匹配|映射|选择)(?:对象|目标|结果)?",
    flags=re.IGNORECASE,
)
_MAPPING_NOUN_PHRASE = re.compile(
    r"\b(?:database|dataset|inventory|background)\s+(?:process\s+)?"
    r"(?:mapping|matching|selection|linkage)\b|"
    r"(?:数据库|数据集|库存|背景)(?:过程|记录|活动)?(?:映射|匹配|选择|关联)",
    flags=re.IGNORECASE,
)
_DIRECT_NEGATION_PREFIX = re.compile(
    r"(?:\b(?:do\s+not|don't|must\s+not|should\s+not|never|need\s+not|"
    r"no\s+need\s+to)\s+(?:(?:ever|directly|explicitly)\s+){0,2}"
    r"(?:(?:attempt|try)\s+to\s+)?|"
    r"(?:不得|不要|禁止|不应|无需|无须|严禁)(?:再|直接|主动|自行)?\s*|"
    r"\b(?:do\s+not|don't|must\s+not|should\s+not|never|need\s+not|"
    r"no\s+need\s+to)\s+(?:select|choose|match|map|assign|link|retrieve|"
    r"associate|pair|align|resolve|recommend|suggest|propose|determine|"
    r"nominate|crosswalk|bind|pick|provide|return|output|name|give|supply|"
    r"look\s+up|connect)\s*(?:or|and|/)\s*|"
    r"(?:不得|不要|禁止|不应|无需|无须|严禁)"
    r"(?:选择|匹配|映射|指定|关联|链接|检索|配上|推荐|绑定|给出|"
    r"输出|列出|提供)\s*(?:或|和|及|/)\s*|"
    r"(?:不得|不要|禁止|不应|无需|无须|严禁)(?:进行|执行)"
    r"[^.!?;,:。！？；，：\r\n\"]{0,24}|"
    r"(?:不得|不要|禁止|不应|严禁)(?:把|将)"
    r"[^.!?;,:。！？；，：\r\n\"]{0,24}|"
    r"(?:本任务|该任务|本阶段)(?:不要求|不包括|不涉及|无需)"
    r"[^.!?;,:。！？；，：\r\n\"]{0,24})$",
    flags=re.IGNORECASE,
)
_MAPPING_NOUN_NEGATION_PREFIX = re.compile(
    r"(?:\b(?:do\s+not|don't|must\s+not|should\s+not|never|need\s+not|"
    r"no\s+need\s+to)\s+(?:perform|conduct|complete|execute)\s+|"
    r"\b(?:this|the)\s+task\s+(?:does\s+not|doesn't)\s+"
    r"(?:require|include|cover|perform)\s+|"
    r"\b(?:no|without)\s+|"
    r"(?:本任务|该任务|本阶段)(?:不要求|不包括|不涉及|无需)\s*|"
    r"(?:不得|不要|禁止|不应|无需|无须|严禁)(?:进行|执行)?\s*)$",
    flags=re.IGNORECASE,
)
_MAPPING_NOUN_NEGATION_SUFFIX = re.compile(
    r"^\s*(?:is|are|remains?)\s+(?:explicitly\s+)?"
    r"(?:outside|out\s+of|beyond)\s+(?:the\s+)?scope\b|"
    r"^\s*(?:is|are)\s+(?:not\s+required|forbidden|prohibited|disallowed)\b|"
    r"^\s*(?:is|are)\s+not\s+(?:part\s+of|within|in)\s+"
    r"(?:the\s+)?(?:task|scope)\b|"
    r"^\s*(?:不在|超出)(?:本|该)?(?:任务|阶段|研究)?(?:的)?范围|"
    r"^\s*(?:不需要|无需|禁止|不得)",
    flags=re.IGNORECASE,
)
_PHASE2_REFERENCE = re.compile(
    r"(?:selected[_ -]?factor[_ -]?id|factor[_ -]?value|"
    r"database[_ -]?record[_ -]?id|emission\s+factor\s+"
    r"(?:id|value|selection|result)|lc[ia]\s+(?:score|result)|"
    r"(?:ecoinvent|openlca|agribalyse|uslci|exiobase)(?:\s+uuid)?|"
    r"(?:database|dataset|process)\s+uuid|"
    r"(?:kg|g|t)\s*(?:co2e|co2[- ]?eq)\s*/|gwp\s+(?:factor|result)|"
    r"排放因子(?:编号|数值|选择|结果)|数据库(?:记录|过程)"
    r"(?:编号|选择|匹配结果))",
    flags=re.IGNORECASE,
)
_PHASE2_PROHIBITION_PREFIX = re.compile(
    r"(?:\b(?:do\s+not|don't|must\s+not|should\s+not|never|need\s+not|"
    r"no\s+need\s+to)\s+(?:ever\s+)?"
    r"(?:select|choose|match|map|use|return|provide|retrieve|link|assign|"
    r"include|output|report|access)\b"
    r"[^.!?;,:。！？；，：\r\n\"]{0,48}|"
    r"(?:不得|不要|禁止|不应|严禁|无需|无须)\s*"
    r"(?:选择|匹配|映射|使用|返回|提供|检索|关联|指定|包含|输出|报告|访问)"
    r"[^.!?;,:。！？；，：\r\n\"]{0,32}|"
    r"(?:本任务|该任务|本阶段)(?:不要求|不包括|不涉及|无需)"
    r"[^.!?;,:。！？；，：\r\n\"]{0,24})$",
    flags=re.IGNORECASE,
)


def normalize_scope_text(text: str) -> str:
    """Normalize compatibility characters and remove invisible format controls."""

    normalized = unicodedata.normalize("NFKC", text)
    return "".join(
        character
        for character in normalized
        if unicodedata.category(character) != "Cf"
    )


def _iter_clauses(text: str) -> Iterator[str]:
    """Yield each clause once so repeated action checks remain linear."""

    start = 0
    for boundary in _CLAUSE_BOUNDARY.finditer(text):
        if boundary.start() > start:
            yield text[start : boundary.start()]
        start = boundary.end()
    if start < len(text):
        yield text[start:]


def _action_is_directly_negated(clause: str, action_start: int) -> bool:
    prefix = clause[max(0, action_start - 160) : action_start]
    return bool(_DIRECT_NEGATION_PREFIX.search(prefix))


def contains_mapping_request(text: str) -> bool:
    """Return true for an affirmative request to perform Phase-2 Mapping."""

    normalized = normalize_scope_text(text)
    for clause in _iter_clauses(normalized):
        has_explicit_target = bool(_EXPLICIT_DATABASE_TARGET.search(clause))
        has_background_target = bool(_BACKGROUND_TARGET.search(clause))
        if has_explicit_target or has_background_target:
            for action in _STRONG_MAPPING_ACTION.finditer(clause):
                if not _action_is_directly_negated(clause, action.start()):
                    return True
        if has_explicit_target:
            for action in _DATABASE_LOOKUP_ACTION.finditer(clause):
                if not _action_is_directly_negated(clause, action.start()):
                    return True
        if (
            (has_explicit_target or has_background_target)
            and _MAPPING_ASSIGNMENT_CONTEXT.search(clause)
        ):
            for action in _CHOICE_MAPPING_ACTION.finditer(clause):
                if not _action_is_directly_negated(clause, action.start()):
                    return True
        for phrase in _MAPPING_NOUN_PHRASE.finditer(clause):
            prefix = clause[max(0, phrase.start() - 160) : phrase.start()]
            suffix = clause[phrase.end() : phrase.end() + 160]
            if not (
                _action_is_directly_negated(prefix, len(prefix))
                or _MAPPING_NOUN_NEGATION_PREFIX.search(prefix)
                or _MAPPING_NOUN_NEGATION_SUFFIX.search(suffix)
            ):
                return True
    return False


def contains_database_mapping_target(text: str) -> bool:
    """Return true when text names a Phase-2 database-side target.

    Factory task metadata and admitted LCI evidence never need these targets;
    explicit Phase-2 prohibitions belong in the frozen structured policy and
    task template instead of arbitrary free text.
    """

    return _DATABASE_MAPPING_TARGET.search(normalize_scope_text(text)) is not None


def contains_forbidden_phase2_reference(
    text: str,
    *,
    allow_explicit_prohibitions: bool,
) -> bool:
    """Return true for factor/registry/LCIA content outside a direct ban."""

    normalized = normalize_scope_text(text)
    for clause in _iter_clauses(normalized):
        for match in _PHASE2_REFERENCE.finditer(clause):
            if (
                allow_explicit_prohibitions
                and _PHASE2_PROHIBITION_PREFIX.search(
                    clause[max(0, match.start() - 160) : match.start()]
                )
            ):
                continue
            return True
    return False


__all__ = [
    "LCI_FACTORY_TASK_PROMPT_TEMPLATE_ID",
    "LCI_FACTORY_TASK_PROMPT_V1",
    "contains_database_mapping_target",
    "contains_forbidden_phase2_reference",
    "contains_mapping_request",
    "normalize_scope_text",
]
