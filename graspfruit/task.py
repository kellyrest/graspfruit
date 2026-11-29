"""Parse the supported task grammar independently of visual model output.

Selectors describe what was requested; parsing does not verify image-space
relations or distinguish two instances of the same fruit class.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .models import BinName
from .relations import FRUIT_NAMES, FRUIT_ROUTES, SIMPLE_COMMAND_PREFIXES, nearest_relation


@dataclass(frozen=True)
class TaskSpec:
    target_class: str
    reference_class: str | None
    selector: str
    destination: BinName


_FRUIT_ALIASES = {**FRUIT_NAMES, "青绿色鸭梨": "pear", "青绿色梨": "pear"}
_FRUIT = "(?:" + "|".join(sorted(_FRUIT_ALIASES, key=len, reverse=True)) + ")"
_PREFIX = "(?:" + "|".join(
    re.escape(prefix) for prefix in sorted(SIMPLE_COMMAND_PREFIXES, key=len, reverse=True)
) + ")"
_BASKET = r"(?P<color>蓝色|绿色|蓝|绿)(?:的)?(?:篮子|果篮|篮|框)(?:里|中|内)?"
_COMMAND = re.compile(
    _PREFIX + r"(?P<subject>.+?)放(?:进|入|到)" + _BASKET + r"[。！!]?"
)
_SORT_COMMAND = re.compile(
    r"从桌面待分拣区选择一只尚未分拣的(?P<fruit>" + _FRUIT + r")，"
    r"优先选择靠近左侧机械臂、位于水果阵列左下或中部且无遮挡的实例，"
    r"放进(?P<color>蓝|绿)框。不要选择已经位于任何框内的水果。"
)
_SIMPLE_SUBJECT = re.compile(
    r"(?:(?P<selector>最左(?:边|侧)?|最右(?:边|侧)?|较小|最小)(?:的)?)?"
    r"(?P<fruit>" + _FRUIT + r")"
)
_SMALLER_LEFT_OF = re.compile(
    r"(?P<reference>" + _FRUIT + r")(?:左边|左侧)较小的(?P<fruit>" + _FRUIT + r")"
)
_NEGATION = re.compile(r"不要|别|不是|不能|禁止|不许|不(?:选|抓|放|把)|非")
_MULTIPLE = re.compile(r"然后|同时|以及|并且|再把|再抓|再放|和|与|及|、|[，,;；]")


def _spec(target: str, reference: str | None, selector: str, color: str) -> TaskSpec:
    destination = BinName.BLUE if color.startswith("蓝") else BinName.GREEN
    expected = FRUIT_ROUTES[target]
    if destination != expected:
        raise ValueError(
            f"route conflict: {target} must go to {expected.value}, got {destination.value}"
        )
    return TaskSpec(target, reference, selector, destination)


def parse_task(command: str) -> TaskSpec:
    """Extract one task from the documented grammar, or raise ``ValueError``.

    The exact sort-all template is supported, including its fixed exclusion
    of fruit already in bins. Other negation and multiple actions are rejected.
    ``selector`` is one of any, leftmost, rightmost, smaller, smallest, nearest,
    smaller_left_of, or unsorted_tabletop.
    """
    if not isinstance(command, str) or not command.strip():
        raise ValueError("task command must be a non-empty string")
    normalized = re.sub(r"\s+", "", command)

    # This complete, known template has a useful exclusion clause. Do not make
    # a general exception for commands containing arbitrary negation.
    sorting = _SORT_COMMAND.fullmatch(normalized)
    if sorting is not None:
        return _spec(
            _FRUIT_ALIASES[sorting["fruit"]], None, "unsorted_tabletop", sorting["color"]
        )
    if _NEGATION.search(normalized):
        raise ValueError("negation is unsupported outside the exact sort-all task template")
    if _MULTIPLE.search(normalized):
        raise ValueError("only one fruit target and one placement action are supported")
    match = _COMMAND.fullmatch(normalized)
    if match is None:
        raise ValueError(
            "unsupported task format: expected one fruit target followed by "
            "放进/放入/放到 and a blue or green basket"
        )

    subject = match["subject"]
    # Parse the relation as a subject so basket aliases (e.g. 蓝篮) need not
    # extend the older relation parser's own placement-suffix grammar.
    relation = nearest_relation(subject)
    if relation is not None:
        return _spec(relation.target_name, relation.reference_name, "nearest", match["color"])

    relative = _SMALLER_LEFT_OF.fullmatch(subject)
    if relative is not None:
        return _spec(
            _FRUIT_ALIASES[relative["fruit"]],
            _FRUIT_ALIASES[relative["reference"]],
            "smaller_left_of",
            match["color"],
        )
    simple = _SIMPLE_SUBJECT.fullmatch(subject)
    if simple is None:
        raise ValueError("unsupported fruit selector or reference; no target was inferred from keywords")
    selector = simple["selector"]
    if selector is None:
        parsed_selector = "any"
    elif selector.startswith("最左"):
        parsed_selector = "leftmost"
    elif selector.startswith("最右"):
        parsed_selector = "rightmost"
    else:
        parsed_selector = {"较小": "smaller", "最小": "smallest"}[selector]
    return _spec(_FRUIT_ALIASES[simple["fruit"]], None, parsed_selector, match["color"])
