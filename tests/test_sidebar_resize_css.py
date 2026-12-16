"""Check parsed sidebar resize rules without coupling tests to CSS formatting."""

import tinycss2
from tinycss2.ast import AtRule, QualifiedRule

from css_tokens import APP_CSS, all_rules, declarations, parse_stylesheet


DESKTOP = "(min-width: 881px)"
FINE_POINTER = "(min-width: 881px) and (hover: hover) and (pointer: fine)"


def parsed_rules(rules, media=None):
    for rule in rules:
        if isinstance(rule, QualifiedRule):
            # Only split top-level commas; commas inside :is() stay in the selector.
            selectors = [[]]
            for token in rule.prelude:
                if token == ",":
                    selectors.append([])
                else:
                    selectors[-1].append(token)
            for tokens in selectors:
                yield media, tinycss2.serialize(tokens).strip(), declarations(rule)
        elif isinstance(rule, AtRule) and rule.at_keyword == "media":
            yield from parsed_rules(
                tinycss2.parse_rule_list(rule.content), tinycss2.serialize(rule.prelude).strip(),
            )


RULES = list(parsed_rules(parse_stylesheet(APP_CSS)))


def style(selector, media=FINE_POINTER):
    result = {}
    for context, name, props in RULES:
        if (context, name) == (media, selector):
            result.update(props)
    return result


def selector_of(rule):
    return tinycss2.serialize(rule.prelude)


def test_width_override_matches_interaction_capabilities():
    assert {(media, selector): props["--sidebar-w"] for media, selector, props in RULES
            if "--sidebar-w" in props} == {
        (None, ":root"): "320px",
        ("(max-width: 520px)", ":root"): "100vw",
        (DESKTOP, ":root"): "380px",
        (FINE_POINTER, ":root"): "clamp(300px, var(--sidebar-user-w, 380px), min(720px, calc(100vw - 320px)))",
    }


def test_handle_hidden_except_fine_pointer_desktop():
    assert style(".sidebarResizer", None)["display"] == "none"
    # Plain wide viewports (hover:none / coarse tablets) keep the fixed width:
    # no rule enables the handle outside the fine-pointer media query.
    assert style(".sidebarResizer", DESKTOP) == {}
    handle = style(".sidebarResizer")
    assert {key: handle[key] for key in ("display", "position", "inset", "width", "cursor", "touch-action")} == {
        "display": "block", "position": "absolute", "inset": "0 auto 0 calc(var(--sidebar-w) - 1px)",
        "width": "6px", "cursor": "col-resize", "touch-action": "none",
    }
    assert "transform" not in handle
    assert style("body.sidebar-collapsed .sidebarResizer")["display"] == "none"
    assert style("body.sidebar-resizing")["user-select"] == "none"
    assert style("body.sidebar-resizing .main")["pointer-events"] == "none"


def test_indicator_is_quiet_at_rest_and_theme_tokened_when_engaged():
    after = style(".sidebarResizer::after")
    assert after["background"] == "transparent"
    # Hover lights up only after the 80ms deliberate-hover delay.
    assert after["transition"] == "background-color 120ms ease 80ms"
    assert after["inset"] == "0 auto 0 0"
    assert after["width"] == "2px"
    assert style(".sidebarResizer:hover::after")["background"] == "var(--muted)"
    # The UA focus outline never paints on the handle.
    assert style(".sidebarResizer:focus")["outline"] == "none"
    accent = {
        ".sidebarResizer:focus-visible::after",
        ':where(html[data-input-modality="keyboard"]) .sidebarResizer:focus::after',
        '.sidebarResizer[data-dragging="true"]::after',
    }
    engaged = [(selector, props) for _, selector, props in RULES if selector in accent]
    assert {selector for selector, _ in engaged} == accent
    for _, props in engaged:
        assert props["background"] == "var(--accent)"
        assert props["transition-delay"] == "0ms"


def test_no_density_tiers_remain():
    stylesheet = parse_stylesheet(APP_CSS)
    assert [rule for rule in all_rules(stylesheet) if "data-sidebar-density" in selector_of(rule)] == []
    assert [rule for rule in stylesheet
            if isinstance(rule, AtRule) and "data-sidebar-density" in tinycss2.serialize(rule.prelude)] == []


def test_desktop_title_can_expand_without_shrinking_badges():
    assert style(".titleLine", None)["max-width"] == "220px"
    assert style(".sidebar .titleLine", DESKTOP)["max-width"] == "100%"
    assert style(".sidebar .sessionBadges", DESKTOP)["flex-shrink"] == "0"
