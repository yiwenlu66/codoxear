"""Pin the composer's draft-comment pill geometry contract.

The review tray pill is a ``.stagedAttachmentChip`` beside the staged files, so
it shares the composer chrome's 32px row height on every pointer. A coarse
pointer must not inflate that box: the 44px touch targets come from invisible
hit lanes, exactly as an in-flight attachment's cancel control already does it.
``scripts/docker_review_pill_geometry_verify.sh`` is authoritative for the real
cascade and for hit testing; these assertions pin the two declarations the
defect came from — a coarse ``height: var(--ctl)`` that made the pill a 44px
block no other composer control shares, and a 44px *visual* cancel box that put
a tiny glyph in a wide empty corner.
"""

from __future__ import annotations

import pytest
import tinycss2
from tinycss2.ast import AtRule, QualifiedRule

from css_tokens import APP_CSS, base_tokens, declarations, parse_stylesheet, resolve, selector_text

BOX_PROPERTIES = ("height", "min-height", "width", "min-width", "padding-block", "padding")
COARSE = "(pointer: coarse)"


def coarse_rules() -> list[QualifiedRule]:
    """Every qualified rule inside a coarse-pointer media block."""
    found: list[QualifiedRule] = []

    def walk(rules: list[object]) -> None:
        for rule in rules:
            if isinstance(rule, QualifiedRule):
                continue
            if isinstance(rule, AtRule) and rule.content is not None:
                inner = tinycss2.parse_rule_list(rule.content, skip_comments=True, skip_whitespace=True)
                if rule.lower_at_keyword == "media" and COARSE in tinycss2.serialize(rule.prelude):
                    found.extend(rule_ for rule_ in inner if isinstance(rule_, QualifiedRule))
                walk(inner)

    walk(parse_stylesheet(APP_CSS))
    return found


def coarse_styles() -> dict[str, dict[str, str]]:
    table: dict[str, dict[str, str]] = {}
    for rule in coarse_rules():
        table.setdefault(selector_text(rule), {}).update(declarations(rule))
    return table


def base_styles() -> dict[str, dict[str, str]]:
    table: dict[str, dict[str, str]] = {}
    for rule in parse_stylesheet(APP_CSS):
        if isinstance(rule, QualifiedRule):
            table.setdefault(selector_text(rule), {}).update(declarations(rule))
    return table


def px(value: str, tokens: dict[str, str]) -> float:
    resolved = resolve(value, tokens).strip()
    if resolved in {"0", "0.0"}:
        return 0.0
    assert resolved.endswith("px"), f"expected a px length, got {resolved!r}"
    return float(resolved[:-2])


def insets(value: str, tokens: dict[str, str]) -> list[float]:
    parts = [px(part, tokens) for part in resolve(value, tokens).split()]
    assert 1 <= len(parts) <= 4, f"not an inset shorthand: {value!r}"
    if len(parts) == 1:
        return parts * 4
    if len(parts) == 2:
        return [parts[0], parts[1], parts[0], parts[1]]
    if len(parts) == 3:
        return [parts[0], parts[1], parts[2], parts[1]]
    return parts


@pytest.fixture(scope="module")
def coarse() -> dict[str, dict[str, str]]:
    return coarse_styles()


@pytest.fixture(scope="module")
def base() -> dict[str, dict[str, str]]:
    return base_styles()


def test_the_pill_keeps_the_chip_height_on_every_pointer(base, coarse) -> None:
    tokens = base_tokens()
    assert px(base[".stagedAttachmentChip"]["height"], tokens) == 32
    # Nothing about the pill's own box may be declared for a coarse pointer:
    # the row height belongs to the shared chip, not to the pointer.
    for selector in (".pcReviewPill", ".pcReviewPill > #pcReviewBtn"):
        declared = coarse.get(selector, {})
        assert not set(BOX_PROPERTIES) & set(declared), f"{selector} must keep the chip's box: {declared}"
    assert base[".pcReviewPill > #pcReviewBtn"]["height"] == "100%"


def test_the_cancel_control_keeps_its_visual_box_on_a_coarse_pointer(base, coarse) -> None:
    tokens = base_tokens()
    assert px(base[".stagedAttachmentRemove"]["width"], tokens) == 18
    assert px(base[".stagedAttachmentRemove"]["height"], tokens) == 18
    declared = coarse.get(".pcReviewPill .stagedAttachmentRemove", {})
    assert not set(BOX_PROPERTIES) & set(declared), f"the pill's cancel control must not grow: {declared}"


def test_both_pill_controls_reach_44px_through_hit_lanes(base, coarse) -> None:
    tokens = base_tokens()
    # The pill's content box is the chip height inside its 1px border.
    trigger_box = px(base[".stagedAttachmentChip"]["height"], tokens) - 2 * px(
        base[".stagedAttachmentChip"].get("border-width", "1px"), tokens)
    cancel_box = px(base[".stagedAttachmentRemove"]["height"], tokens)

    trigger = insets(coarse[".pcReviewPill > #pcReviewBtn::after"]["inset"], tokens)
    cancel = insets(coarse[".pcReviewPill .stagedAttachmentRemove::after"]["inset"], tokens)
    for name, (lane, box) in {"trigger": (trigger, trigger_box), "cancel": (cancel, cancel_box)}.items():
        top, right, bottom, left = lane
        assert box - top - bottom >= 44, f"{name} lane is {box - top - bottom}px tall: {lane}"
        if name == "cancel":
            assert box - left - right >= 44, f"{name} lane is {box - left - right}px wide: {lane}"

    # A lane's bottom edge may not reach the composer's entry row below the
    # tray: the in-flight chip lane and the pill's lane reach upward instead.
    assert -trigger[0] > -trigger[2] and -cancel[0] > -cancel[2]
