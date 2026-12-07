"""Behavioral VM coverage for the split session-card DOM contract.

Touch cards use swipe-revealed left/right action groups; fine-pointer desktop cards
use one inline hover-revealed group. Both branches project the same title, badges,
and metadata while retaining their intentionally distinct interaction DOM.
"""

import json
import subprocess
import textwrap
from pathlib import Path

from css_tokens import APP_CSS, THEMES_DIR, custom_properties, declarations, parse_stylesheet, resolve, selector_text, top_level_rules
from frontend_module_loader import module_path


REPO = Path(__file__).resolve().parents[1]


HARNESS = textwrap.dedent(
    r"""
    const vm = require("vm");
    const source = __SESSIONS__;

    function classes(node) {
      return String(node.attrs.class || "").split(/\s+/).filter(Boolean).sort();
    }
    function node(tag, attrs = {}, children = []) {
      const listeners = {};
      const value = {
        tag, attrs, children: [], dataset: {}, style: {}, parentNode: null,
        appendChild(child) { if (child) { child.parentNode = this; this.children.push(child); } return child; },
        remove() { if (!this.parentNode) return; const i = this.parentNode.children.indexOf(this); if (i >= 0) this.parentNode.children.splice(i, 1); this.parentNode = null; },
        addEventListener(type, listener) { (listeners[type] ||= []).push(listener); },
        getBoundingClientRect() { return { top: 0, bottom: 0, left: 0, right: 0, width: 0, height: 0 }; },
        listeners,
        classList: {
          add(name) { if (!classes(value).includes(name)) value.attrs.class = `${value.attrs.class || ""} ${name}`.trim(); },
          remove(name) { value.attrs.class = classes(value).filter((entry) => entry !== name).join(" "); },
        },
      };
      Object.defineProperty(value, "childElementCount", { get: () => value.children.length });
      Object.defineProperty(value, "innerHTML", { get: () => "", set: () => { value.children = []; } });
      children.forEach((child) => value.appendChild(child));
      return value;
    }
    function el(tag, attrs, children) { return node(tag, attrs || {}, Array.isArray(children) ? children : []); }
    function byClass(root, name) {
      if (classes(root).includes(name)) return root;
      for (const child of root.children) { const found = byClass(child, name); if (found) return found; }
      return null;
    }
    function topology(root) {
      return { tag: root.tag, classes: classes(root), children: root.children.map(topology) };
    }
    function textByClass(root, name) {
      const found = byClass(root, name);
      function text(node) { return `${node.attrs.text || ""}${node.children.map(text).join("")}`; }
      return found ? text(found) : "";
    }

    const ctx = { window: {}, performance: { now: () => 0 } };
    vm.createContext(ctx);
    vm.runInContext(source, ctx);

    function renderVariant(swipeActions) {
      const wrap = node("div");
      const selections = [];
      const sidebarOpen = [];
      const sessionState = { get: () => "s1", subscribe: () => () => true };
      const controller = ctx.window.CodoxearSessions.createSessionsController({
        sessionState, sessionsWrap: wrap, sidebarEmptyHint: node("div"), el, iconSvg: (name) => `<svg>${name}</svg>`,
        sidebarRenderSignature: () => `${swipeActions}`, sidebarSessionEntries: (sessions) => sessions.map((session) => ({ type: "session", session })),
        sessionDisplayName: () => "Unified card", sessionLaunchFailed: () => false, sessionLaunchPending: () => false,
        redactedLaunchErrorText: () => "", fmtRelativeAge: () => "2m", sidebarEffortCode: () => "hi", sidebarModelText: () => "model-2026",
        baseName: () => "codoxear", sessionIsFast: () => true, agentBackendLogoPath: () => "/pi.svg", agentBackendDisplayName: () => "Pi",
        sessionAgentBackend: () => "pi", sessionLaunchIcon: () => "terminal", sessionLaunchLabel: () => "Terminal session",
        confirmAction: async () => true, api: async () => ({}), clearDeletedSessionClientState: () => {}, refreshSessions: async () => {},
        setToast: () => {}, openEditSession: () => {}, duplicateSession: async () => {}, selectSession: (id) => selections.push(id),
        setSidebarOpen: (open) => sidebarOpen.push(open), now: () => 0,
      });
      controller.renderSessions([{
        session_id: "s1", busy: true, queue_len: 2, unread_count: 1, cwd: "/work/codoxear", git_branch: "main", agent_backend: "pi", owned: false,
      }], { selectedId: "s1", swipeActions });
      const card = wrap.children[0];
      const swipe = byClass(card, "sessionSwipe");
      const inlineActions = byClass(card, "sessionActionsInline");
      const content = byClass(card, "sessionContent");
      const title = textByClass(card, "titleText");
      const badges = byClass(card, "sessionBadges").children.map((badge) => badge.attrs.text);
      const badgeDetails = byClass(card, "sessionBadges").children.map((badge) => ({
        classes: classes(badge),
        text: badge.attrs.text,
        title: badge.attrs.title || null,
        ariaLabel: badge.attrs["aria-label"] || null,
      }));
      const metadata = textByClass(card, "metaText");
      card.onclick();

      function unreadBadgeFor(unreadCount, busy) {
        const w = node("div");
        const c = ctx.window.CodoxearSessions.createSessionsController({
          sessionState, sessionsWrap: w, sidebarEmptyHint: node("div"), el, iconSvg: (name) => `<svg>${name}</svg>`,
          sidebarRenderSignature: () => `${swipeActions}-${unreadCount}-${busy}`, sidebarSessionEntries: (sessions) => sessions.map((session) => ({ type: "session", session })),
          sessionDisplayName: () => "Unified card", sessionLaunchFailed: () => false, sessionLaunchPending: () => false,
          redactedLaunchErrorText: () => "", fmtRelativeAge: () => "2m", sidebarEffortCode: () => "hi", sidebarModelText: () => "model-2026",
          baseName: () => "codoxear", sessionIsFast: () => false, agentBackendLogoPath: () => "/pi.svg", agentBackendDisplayName: () => "Pi",
          sessionAgentBackend: () => "pi", sessionLaunchIcon: () => "terminal", sessionLaunchLabel: () => "Terminal session",
          confirmAction: async () => true, api: async () => ({}), clearDeletedSessionClientState: () => {}, refreshSessions: async () => {},
          setToast: () => {}, openEditSession: () => {}, duplicateSession: async () => {}, selectSession: () => {},
          setSidebarOpen: () => {}, now: () => 0,
        });
        const row = { session_id: "s2", busy, queue_len: 0, cwd: "/work/codoxear", agent_backend: "pi", owned: false };
        if (unreadCount !== undefined) row.unread_count = unreadCount;
        c.renderSessions([row], { selectedId: "", swipeActions });
        const rendered = w.children[0];
        const dot = byClass(rendered, "stateDot");
        const unread = byClass(rendered, "unread");
        return {
          dotClasses: classes(dot),
          badge: unread ? { text: unread.attrs.text, title: unread.attrs.title || null, ariaLabel: unread.attrs["aria-label"] || null } : null,
        };
      }

      return {
        cardClasses: classes(card), cardTopology: topology(card), contentTopology: topology(content),
        hasSwipeActions: Boolean(swipe), hasInlineActions: Boolean(inlineActions),
        swipeX: Object.hasOwn(content.dataset, "swipeX") ? content.dataset.swipeX : null,
        swipeListeners: Object.keys(content.listeners).sort(), title, badges, badgeDetails, metadata, selections, sidebarOpen,
        unreadStates: {
          zero: unreadBadgeFor(0, false),
          absent: unreadBadgeFor(undefined, true),
          negative: unreadBadgeFor(-2, false),
          pluralBusy: unreadBadgeFor(3, true),
          singularIdle: unreadBadgeFor(1, false),
        },
        touchActionLabels: swipe ? swipe.children.slice(0, 2).flatMap((actions) => actions.children.map((button) => button.attrs["aria-label"])) : [],
        desktopActionLabels: inlineActions ? inlineActions.children.map((button) => button.attrs["aria-label"]) : [],
      };
    }

    process.stdout.write(JSON.stringify({ touch: renderVariant(true), desktop: renderVariant(false) }));
    """
)

HARNESS = HARNESS.replace("__SESSIONS__", json.dumps(module_path("app_sessions.js").read_text(encoding="utf-8")))


def run_harness() -> dict:
    result = subprocess.run(
        ["node", "-e", HARNESS], cwd=REPO, capture_output=True, text=True, check=False, timeout=20
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_session_card_content_tree_is_identical_across_reveal_branches() -> None:
    result = run_harness()
    touch = result["touch"]
    desktop = result["desktop"]

    assert touch["title"] == desktop["title"] == "Unified card"
    assert touch["badges"] == desktop["badges"] == ["queue 2", "1"]
    assert touch["badgeDetails"] == desktop["badgeDetails"] == [
        {"classes": ["badge", "queue"], "text": "queue 2", "title": None, "ariaLabel": None},
        {
            "classes": ["badge", "unread"],
            "text": "1",
            "title": "1 unread completed reply",
            "ariaLabel": "1 unread completed reply",
        },
    ]
    assert touch["unreadStates"] == desktop["unreadStates"] == {
        "zero": {"dotClasses": ["idle", "stateDot"], "badge": None},
        "absent": {"dotClasses": ["busy", "stateDot"], "badge": None},
        "negative": {"dotClasses": ["idle", "stateDot"], "badge": None},
        "pluralBusy": {
            "dotClasses": ["busy", "stateDot"],
            "badge": {
                "text": "3",
                "title": "3 unread completed replies",
                "ariaLabel": "3 unread completed replies",
            },
        },
        "singularIdle": {
            "dotClasses": ["idle", "stateDot"],
            "badge": {
                "text": "1",
                "title": "1 unread completed reply",
                "ariaLabel": "1 unread completed reply",
            },
        },
    }
    assert touch["metadata"] == desktop["metadata"] == "2m | model-2026 ·hi | codoxear | main"

    assert touch["hasSwipeActions"] is True
    assert touch["hasInlineActions"] is False
    assert touch["touchActionLabels"] == ["Delete session", "Edit conversation", "Duplicate session"]
    assert touch["desktopActionLabels"] == []

    assert desktop["hasSwipeActions"] is False
    assert desktop["hasInlineActions"] is True
    assert desktop["touchActionLabels"] == []
    assert desktop["desktopActionLabels"] == ["Edit conversation", "Duplicate session", "Delete session"]

    assert "desktop" not in touch["cardClasses"]
    assert "desktop" in desktop["cardClasses"]
    assert touch["swipeX"] == "0"
    assert touch["swipeListeners"] == ["pointercancel", "pointerdown", "pointermove", "pointerup"]
    assert desktop["swipeX"] is None
    assert desktop["swipeListeners"] == []
    assert touch["sidebarOpen"] == [False]
    assert desktop["sidebarOpen"] == []
    assert touch["selections"] == desktop["selections"] == ["s1"]


def test_unread_badge_uses_tokens_and_survives_active_card_in_all_themes() -> None:
    rules = top_level_rules(parse_stylesheet(APP_CSS))
    matched: dict[str, dict[str, str]] = {}
    for rule in rules:
        selectors = [part.strip() for part in selector_text(rule).split(",")]
        for target in (".session .badge.unread", ".session.active .badge.unread"):
            if target in selectors:
                matched.setdefault(target, {}).update(declarations(rule))

    for target in (".session .badge.unread", ".session.active .badge.unread"):
        decls = matched.get(target, {})
        assert decls.get("color") == "var(--ink)"
        assert decls.get("background") == "var(--accent-weak)"
        assert decls.get("border-color") == "var(--accent)"

    base = custom_properties(rules, ":root")
    palettes = {"paper-light": base}
    for family in ("paper", "clay", "slate"):
        theme_rules = parse_stylesheet(THEMES_DIR / f"{family}.css")
        light = {**base, **custom_properties(theme_rules, f':root[data-theme="{family}"]')}
        dark = {**light, **custom_properties(theme_rules, f':root[data-theme="{family}"][data-mode="dark"]')}
        if family != "paper":
            palettes[f"{family}-light"] = light
        palettes[f"{family}-dark"] = dark

    for name, tokens in palettes.items():
        fg = resolve("var(--ink)", tokens)
        bg = resolve("var(--accent-weak)", tokens)
        border = resolve("var(--accent)", tokens)
        assert fg.startswith("#") and bg.startswith("#") and border.startswith("#"), name
        assert fg != bg, f"{name} unread badge text and fill collide"

