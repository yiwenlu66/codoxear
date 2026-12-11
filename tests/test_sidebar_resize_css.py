"""Check parsed sidebar resize rules without coupling tests to CSS formatting."""

import tinycss2
from tinycss2.ast import AtRule, QualifiedRule

from css_tokens import APP_CSS, declarations, parse_stylesheet


DESKTOP = "(min-width: 881px)"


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


def style(selector, media=DESKTOP):
    result = {}
    for context, name, props in RULES:
        if (context, name) == (media, selector):
            result.update(props)
    return result


def test_width_override_is_desktop_only():
    assert {(media, selector): props["--sidebar-w"] for media, selector, props in RULES
            if "--sidebar-w" in props} == {
        (None, ":root"): "320px",
        ("(max-width: 520px)", ":root"): "100vw",
        (DESKTOP, ":root"): "clamp(160px, var(--sidebar-user-w, 380px), min(720px, calc(100vw - 320px)))",
    }


def test_handle_visibility_alignment_and_highlights():
    assert style(".sidebarResizer", None)["display"] == "none"
    handle = style(".sidebarResizer")
    assert {key: handle[key] for key in ("display", "position", "inset", "width", "transform", "cursor", "touch-action")} == {
        "display": "block", "position": "absolute", "inset": "0 auto 0 var(--sidebar-w)",
        "width": "9px", "transform": "translateX(-50%)", "cursor": "col-resize", "touch-action": "none",
    }
    assert style("body.sidebar-collapsed .sidebarResizer")["display"] == "none"
    assert style(".sidebarResizer::after")["inset"] == "0 3px"
    assert {selector for _, selector, props in RULES
            if selector.startswith(".sidebarResizer") and "::after" in selector
            and props.get("background", "transparent") != "transparent"} == {
        ".sidebarResizer:hover::after", ".sidebarResizer:focus-visible::after",
        '.sidebarResizer[data-dragging="true"]::after',
    }
    assert style("body.sidebar-resizing")["user-select"] == "none"
    assert style("body.sidebar-resizing .main")["pointer-events"] == "none"


def test_density_styles_affect_only_desktop_sidebar_chrome():
    density = [(media, selector) for media, selector, _ in RULES if "data-sidebar-density" in selector]
    assert density and all(media == DESKTOP and selector.split(" .sidebar ")[1].split()[0] in {"header", "footer"}
                           for media, selector in density)
    assert style(':root[data-sidebar-density] .sidebar header .title')["font-size"] == "0"
    assert style(':root[data-sidebar-density="compact"] .sidebar footer button')["font-size"] == "var(--font-sm)"
    assert style(':root:is([data-sidebar-density="narrow"], [data-sidebar-density="ultranarrow"]) .sidebar header .actions')["gap"] == "var(--space-1)"
    assert style(':root[data-sidebar-density] .sidebar footer button')["font-size"] == "0"
    assert style(':root[data-sidebar-density="ultranarrow"] .sidebar header .title')["display"] == "none"


def test_desktop_title_can_expand_without_shrinking_badges():
    assert style(".titleLine", None)["max-width"] == "220px"
    assert style(".sidebar .titleLine")["max-width"] == "100%"
    assert style(".sidebar .sessionBadges")["flex-shrink"] == "0"
