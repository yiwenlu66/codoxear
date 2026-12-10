"""Behavioral tests for forward paging and end-of-log gating.

The transcript must behave as one continuous conversation: scrolling down from
history has to keep loading, and every row that belongs to the log's end (live
deltas, the reader's prompt echo, the in-flight turn) may only be rendered by a
window whose last row *is* the log's end.
"""

from __future__ import annotations
from frontend_module_loader import module_path

import json
import subprocess
import tempfile
import textwrap
from pathlib import Path

TRANSCRIPT_JS = module_path("app_transcript.js")
VIEW_JS = module_path("app_transcript_view.js")
RENDER_JS = module_path("app_transcript_render.js")
MESSAGE_ROWS_JS = module_path("app_message_rows.js")
STATE_JS = module_path("app_session_state.js")


def _run(script: str) -> dict:
    # The embedded module sources exceed a single argv entry's limit, so run the
    # program from a file.
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as handle:
        handle.write(script)
        program_path = handle.name
    try:
        proc = subprocess.run(["node", program_path], check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            raise AssertionError(proc.stderr)
    finally:
        Path(program_path).unlink(missing_ok=True)
    return json.loads(proc.stdout)


def _load(sources: list) -> str:
    return "\n".join(f"vm.runInContext({json.dumps(path.read_text(encoding='utf-8'))}, ctx);" for path in sources)


def test_scroll_runtime_prefetches_each_direction_by_a_viewport_margin() -> None:
    script = textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{ window: {{}}, console }};
        vm.createContext(ctx);
        {_load([TRANSCRIPT_JS])}
        const chat = {{ scrollTop: 0, scrollHeight: 4000, clientHeight: 400 }};
        let older = 0;
        let newer = 0;
        const runtime = ctx.window.CodoxearTranscript.createTranscriptScrollRuntime({{
          chat,
          jumpButton: {{ style: {{ display: "" }} }},
          timeChip: {{ style: {{ display: "" }}, textContent: "" }},
          requestAnimationFrame: (fn) => fn(),
          hasSelection: () => true,
          isSearchOpen: () => false,
          firstVisibleMessageRow: () => null,
          dayLabel: () => "",
          time24: () => "",
          shouldCancelOlderLoad: () => false,
          cancelOlderLoad: () => {{}},
          autoLoadOlder: () => {{ older += 1; }},
          autoLoadNewer: () => {{ newer += 1; }},
          prefetchViewports: 2,
        }});
        const probe = (label) => ({{ label, older, newer, top: runtime.distanceToTop(), bottom: runtime.distanceToBottom() }});
        // Far from both edges: nothing is requested.
        chat.scrollTop = 2000;
        runtime.handleScroll();
        const farFromBoth = probe("far");
        // Within two viewport heights of the top edge: the older page is prefetched
        // while the reader still has content ahead of them.
        chat.scrollTop = 700;
        runtime.handleScroll();
        const nearTop = probe("near-top");
        // The forward lane stays silent while the rendered window ends at the log's
        // end (nothing is missing below it).
        runtime.markLiveTail();
        chat.scrollTop = chat.scrollHeight - chat.clientHeight - 400;
        runtime.handleScroll();
        const nearBottomAttached = probe("bottom-attached");
        // A detached window prefetches the next forward page from the same margin.
        runtime.setRenderedAtLiveTail(false);
        chat.scrollTop += 1;
        runtime.handleScroll();
        const nearBottomDetached = probe("bottom-detached");
        process.stdout.write(JSON.stringify({{ farFromBoth, nearTop, nearBottomAttached, nearBottomDetached }}));
        """
    )
    out = _run(script)
    assert out["farFromBoth"]["older"] == 0 and out["farFromBoth"]["newer"] == 0
    assert out["farFromBoth"]["top"] == 2000
    assert out["nearTop"]["older"] == 1
    assert out["nearTop"]["top"] == 700
    # Exactly at the margin: 400 * 2 = 800 px.
    assert out["nearBottomAttached"]["newer"] == 0
    assert out["nearBottomAttached"]["bottom"] == 400
    assert out["nearBottomDetached"]["newer"] == 1


def test_append_newer_events_extends_below_without_moving_the_reader_and_reports_the_end() -> None:
    script = textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{ window: {{}}, console }};
        vm.createContext(ctx);
        {_load([TRANSCRIPT_JS])}
        const calls = [];
        let attached = false;
        const rows = [];
        const bottom = {{ name: "sentinel" }};
        const root = {{
          children: rows,
          querySelectorAll(selector) {{
            if (selector === ".msg-row[data-message-id]") return rows.slice();
            return [];
          }},
          querySelector() {{ return rows[0] || null; }},
          insertBefore(node, before) {{
            const insert = node.fragment ? node.children : [node];
            for (const child of insert) {{
              const index = before === null ? this.children.length : this.children.indexOf(before);
              this.children.splice(index < 0 ? this.children.length : index, 0, child);
            }}
            calls.push(["insert", insert.map((child) => child.dataset.messageId), before === bottom ? "below" : "above"]);
            return node;
          }},
        }};
        const makeRow = (event) => {{
          const row = {{ dataset: {{ messageId: event.message_id }}, offsetTop: 0, offsetHeight: 50 }};
          return {{ row, bubble: {{}} }};
        }};
        const scrollRuntime = {{
          snapshot: () => ({{ renderedAtLiveTail: attached, autoScroll: false, lastScrollTop: 0 }}),
          shouldStickToBottom: () => false,
          syncJumpButton: () => calls.push(["jump"]),
          scheduleScrollToBottom: () => calls.push(["scroll"]),
          markLiveTail: () => {{ attached = true; }},
          disableAutoScroll: () => calls.push(["disableAuto"]),
          setRenderedAtLiveTail: (value) => {{ attached = Boolean(value); calls.push(["attached", attached]); }},
          setScrollTop: (value) => calls.push(["setScrollTop", value]),
          captureScrollPosition: () => ({{ top: 0, height: 1000 }}),
          preserveScrollFrom: () => calls.push(["preserve"]),
        }};
        const runtime = ctx.window.CodoxearTranscript.createTranscriptRenderRuntime({{
          root,
          bottomSentinel: bottom,
          document: {{ createDocumentFragment: () => ({{ fragment: true, children: [], appendChild(child) {{ this.children.push(child); return child; }} }}) }},
          safeMakeRow: (event) => (calls.push(["make", event.message_id]), makeRow(event)),
          normalizeEvents: () => [],
          consumePendingUserIfMatches: () => false,
          isDuplicateEvent: () => false,
          isAdjacentAssistantDuplicateEvent: () => false,
          markEventSeen: () => {{}},
          markFirstPaint: () => calls.push(["paint"]),
          restorePendingRows: () => {{}},
          resetRecentEvents: () => {{}},
          setOlderState: () => {{}},
          firstVisibleMessageRow: () => null,
          getScrollTop: () => 0,
          getSelectedSessionId: () => "sid",
          domRuntime: {{
            clear: () => {{}},
            rebuildDecorations: () => calls.push(["rebuild"]),
            trimRenderedRows: (options) => {{ calls.push(["trim", options.fromTop, options.claimLiveTail]); return 0; }},
          }},
          scrollRuntime,
          typingRowRuntime: {{ anchor: () => bottom }},
          historySlackRows: 320,
        }});
        // A page that still has newer rows: appended below, window stays detached.
        const first = runtime.appendNewerEvents(
          [
            {{ role: "assistant", message_id: "n1", text: "one" }},
            {{ role: "assistant", message_id: "n1", text: "duplicate row" }},
            {{ role: "assistant", message_id: "n2", text: "two" }},
          ],
          {{ hasNewer: true }},
        );
        const midPage = {{ changed: first, attached, ids: rows.map((row) => row.dataset.messageId) }};
        // The page that reaches the log's end re-establishes the tail.
        const second = runtime.appendNewerEvents([{{ role: "assistant", message_id: "n3", text: "three" }}], {{ hasNewer: false }});
        const finalPage = {{ changed: second, attached, ids: rows.map((row) => row.dataset.messageId) }};
        process.stdout.write(JSON.stringify({{
          midPage,
          finalPage,
          trimCalls: calls.filter((call) => call[0] === "trim"),
          scrollWrites: calls.filter((call) => call[0] === "setScrollTop" || call[0] === "scroll"),
          insertCalls: calls.filter((call) => call[0] === "insert"),
        }}));
        """
    )
    out = _run(script)
    assert out["midPage"] == {"changed": True, "attached": False, "ids": ["n1", "n2"]}
    assert out["finalPage"] == {"changed": True, "attached": True, "ids": ["n1", "n2", "n3"]}
    # Rows were appended below the existing content and the DOM was bounded from
    # the top; the trim never claimed the tail on its own.
    assert out["insertCalls"] == [["insert", ["n1", "n2"], "below"], ["insert", ["n3"], "below"]]
    assert out["trimCalls"] == [["trim", True, False], ["trim", True, False]]
    # Appending below the viewport never moves it.
    assert out["scrollWrites"] == []


def test_view_forward_page_attaches_the_tail_and_reprojects_the_in_flight_turn() -> None:
    script = textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{ window: {{}}, console }};
        vm.createContext(ctx);
        {_load([VIEW_JS])}
        const calls = [];
        let attached = false;
        let horizon = null;
        const scroll = {{
          snapshot: () => ({{ renderedAtLiveTail: attached, autoScroll: false, lastScrollTop: 0 }}),
          shouldStickToBottom: () => false,
          enableAutoScroll: () => calls.push("enable"),
          markLiveTail: () => {{ attached = true; calls.push("mark"); }},
          scheduleScrollToBottom: () => calls.push("bottom"),
          handleScroll: () => calls.push("scroll"),
        }};
        const render = {{
          appendEvent: () => false,
          prependOlderEvents: () => false,
          renderTranscript: () => true,
          renderDetachedTranscriptWindow: () => true,
          appendNewerEvents: (events, options) => {{
            calls.push(["newer", events.length, options.hasNewer]);
            if (!options.hasNewer) attached = true;
            return true;
          }},
        }};
        const controller = ctx.window.CodoxearTranscriptView.createTranscriptViewController({{
          root: {{ querySelectorAll: () => [], insertBefore: () => {{}} }},
          bottomSentinel: {{}},
          document: {{}},
          el: () => ({{ appendChild: () => {{}}, dataset: {{}} }}),
          messageRows: {{
            safeMakeRow: () => ({{ row: {{}} }}),
            renderedMessageRows: () => [],
            loadedUserMessageRows: () => [],
            loadedCopyMessageRows: () => [],
            rowSearchText: () => "",
            clearChatSearchMarks: () => {{}},
            applyChatSearchMarks: () => {{}},
            oldestRenderedHistoryCursor: () => null,
            firstVisibleMessageRow: () => null,
          }},
          transcript: {{ createTranscriptRenderRuntime: () => render }},
          getSelectedSessionId: () => "sid",
          getTranscriptKey: () => "t1|/tmp/log",
          afterReplace: () => calls.push("reproject"),
          getMessageRowDeps: () => ({{}}),
          policyRuntime: {{ domRuntime: {{}}, scrollRuntime: scroll, setOlderState: () => {{}}, getScrollTop: () => 0 }},
          renderRuntime: {{}},
        }});
        // Attached windows have nothing to page forward to.
        attached = true;
        const attachedBegin = controller.beginNewerLoad();
        // A detached window may page forward; the state machine owns the gate.
        attached = false;
        const began = controller.beginNewerLoad();
        const inFlight = controller.state().state;
        const refusedWhileLoading = controller.beginNewerLoad();
        const changed = controller.appendNewerEvents(
          [{{ role: "assistant", message_id: "n1" }}],
          {{ hasNewer: false, liveCursor: "CUR_TAIL" }},
        );
        const after = {{ state: controller.state().state, attached: controller.state().renderedAtLiveTail, horizon: controller.committedHorizon() }};
        process.stdout.write(JSON.stringify({{ attachedBegin, began, inFlight, refusedWhileLoading, changed, after, calls }}));
        """
    )
    out = _run(script)
    assert out["attachedBegin"] is False
    assert out["began"] is True
    assert out["inFlight"] == "LOADING_NEWER"
    assert out["refusedWhileLoading"] is False
    assert out["changed"] is True
    assert out["after"] == {
        "state": "LIVE",
        "attached": True,
        "horizon": {"sessionId": "sid", "transcriptKey": "t1|/tmp/log", "liveCursor": "CUR_TAIL", "finalReplyCursor": None},
    }
    # The page that ends the log re-projects the in-flight turn exactly once.
    assert out["calls"].count("reproject") == 1


def test_in_flight_turn_renders_only_while_the_window_reaches_the_log_end() -> None:
    script = textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{ window: {{}}, console }};
        vm.createContext(ctx);
        {_load([RENDER_JS, STATE_JS, TRANSCRIPT_JS])}
        function node(attrs = {{}}) {{
          const out = {{ ...attrs, children: [], dataset: {{}}, isConnected: false, parentNode: null }};
          out.appendChild = (child) => {{
            if (child.parentNode) child.parentNode.children = child.parentNode.children.filter((item) => item !== child);
            out.children.push(child); child.parentNode = out; child.isConnected = true; return child;
          }};
          out.insertBefore = (child, before) => out.appendChild(child);
          out.remove = () => {{
            if (out.parentNode) out.parentNode.children = out.parentNode.children.filter((item) => item !== out);
            out.parentNode = null; out.isConnected = false;
          }};
          Object.defineProperty(out, "nextSibling", {{ get: () => null }});
          return out;
        }}
        const root = node();
        const bottom = node();
        root.appendChild(bottom);
        let attached = false;
        const typingRowRuntime = ctx.window.CodoxearTranscript.createTypingRowRuntime({{
          root, bottomSentinel: bottom,
          el: (tag, attrs = {{}}) => node(attrs),
          shouldAutoScroll: () => false,
          scheduleScrollToBottom: () => {{}},
        }});
        const sessionState = ctx.window.CodoxearSessionState.createSessionState({{ consoleError: () => {{}} }});
        sessionState.set("selected", "sid");
        const projection = ctx.window.CodoxearTranscriptRender.createTypingRowStoreProjection({{
          sessionState,
          typingRowRuntime,
          isTailAttached: () => attached,
        }});
        sessionState.set("running", true);
        const whileDetached = typingRowRuntime.snapshot().connected;
        attached = true;
        projection.sync();
        const afterReattach = typingRowRuntime.snapshot().connected;
        attached = false;
        projection.sync();
        const afterDetach = typingRowRuntime.snapshot().connected;
        process.stdout.write(JSON.stringify({{ whileDetached, afterReattach, afterDetach }}));
        """
    )
    out = _run(script)
    assert out == {"whileDetached": False, "afterReattach": True, "afterDetach": False}


def test_paging_up_past_the_window_cap_detaches_the_tail_and_removes_the_in_flight_turn() -> None:
    """The reported symptom, end to end through the real view/dom/scroll modules.

    Older pages above the viewport eventually force the DOM to drop the newest
    rows. From that moment the window no longer ends at the log's end, so the
    in-flight turn must be removed rather than left sitting after an old row.
    """
    script = textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{ window: {{}}, console }};
        vm.createContext(ctx);
        {_load([TRANSCRIPT_JS, STATE_JS, MESSAGE_ROWS_JS, RENDER_JS, VIEW_JS])}
        const MRs = ctx.window.CodoxearMessageRows;
        const TX = ctx.window.CodoxearTranscript;
        function conn(n, c) {{ n.isConnected = c; for (const ch of n.children || []) conn(ch, c); }}
        function node(attrs = {{}}) {{
          const out = {{ ...attrs, children: [], dataset: {{ ...(attrs.dataset || {{}}) }}, isConnected: false, parentNode: null,
            classList: {{ add() {{}}, remove() {{}}, contains() {{ return false; }} }}, offsetTop: 0, offsetHeight: 100 }};
          out.appendChild = (ch) => {{ if (ch.parentNode) ch.parentNode.children = ch.parentNode.children.filter((i) => i !== ch); out.children.push(ch); ch.parentNode = out; conn(ch, out.isConnected); out.children.forEach((row, i) => {{ row.offsetTop = i * 100; }}); return ch; }};
          out.insertBefore = (ch, before) => {{ if (ch.fragment) {{ for (const fc of [...ch.children]) out.insertBefore(fc, before); return ch; }} if (ch.parentNode) ch.parentNode.children = ch.parentNode.children.filter((i) => i !== ch); const idx = out.children.indexOf(before); out.children.splice(idx < 0 ? out.children.length : idx, 0, ch); ch.parentNode = out; conn(ch, out.isConnected); out.children.forEach((row, i) => {{ row.offsetTop = i * 100; }}); return ch; }};
          out.remove = () => {{ if (out.parentNode) out.parentNode.children = out.parentNode.children.filter((i) => i !== out); out.parentNode = null; conn(out, false); }};
          Object.defineProperty(out, "innerHTML", {{ get: () => "", set: () => {{ for (const c of out.children) {{ c.parentNode = null; conn(c, false); }} out.children = []; }} }});
          Object.defineProperty(out, "nextSibling", {{ get: () => out.parentNode ? out.parentNode.children[out.parentNode.children.indexOf(out) + 1] || null : null }});
          const all = () => {{ const acc = []; const walk = (n) => {{ for (const c of n.children || []) {{ acc.push(c); walk(c); }} }}; walk(out); return acc; }};
          out.querySelectorAll = (sel) => {{
            const rows = all().filter((n) => typeof n.class === "string" && n.class.includes("msg-row"));
            if (sel === ".msg-row[data-message-id]") return rows.filter((n) => n.dataset.messageId);
            if (sel === ".day-sep") return all().filter((n) => typeof n.class === "string" && n.class.includes("day-sep"));
            return rows;
          }};
          out.querySelector = (sel) => {{
            const rows = out.querySelectorAll(".msg-row");
            if (sel === ".msg-row:not(.typing-row)") return rows.find((n) => !n.class.includes("typing-row")) || null;
            return rows[0] || null;
          }};
          return out;
        }}
        const root = node();
        root.isConnected = true;
        const bottom = node();
        const olderWrap = node();
        root.appendChild(olderWrap);
        root.appendChild(bottom);
        const chat = {{ scrollTop: 0, scrollHeight: 2000, clientHeight: 600 }};
        const jumpButton = {{ style: {{ display: "" }} }};
        const timeChip = {{ style: {{ display: "" }}, textContent: "" }};
        const el = (tag, attrs = {{}}, kids = []) => {{ const out = node(attrs); if (typeof attrs.text === "string") out.textContent = attrs.text; for (const kid of kids) out.appendChild(kid); return out; }};
        const isRow = (n) => typeof n.class === "string" && n.class.includes("msg-row");
        const rows = () => root.children.filter(isRow);
        const msgRows = () => rows().filter((row) => !row.class.includes("typing-row"));
        const scrollRuntime = TX.createTranscriptScrollRuntime({{
          chat, jumpButton, timeChip, requestAnimationFrame: (fn) => fn(),
          hasSelection: () => true, isSearchOpen: () => false,
          firstVisibleMessageRow: () => MRs.firstVisibleMessageRow(rows(), chat.scrollTop + 1),
          dayLabel: () => "", time24: () => "",
          shouldCancelOlderLoad: () => false, cancelOlderLoad: () => {{}},
          autoLoadOlder: () => {{}}, autoLoadNewer: () => {{}},
          bottomThresholdPx: 80, olderCancelPx: 48,
        }});
        const domRuntime = TX.createTranscriptDomRuntime({{
          root, olderWrap, bottomSentinel: bottom, el, ymd: () => "d", dayLabel: () => "d",
          getViewport: () => ({{ scrollTop: chat.scrollTop, clientHeight: chat.clientHeight }}),
          getRenderedRows: rows,
          trimRenderedRowTargets: MRs.trimRenderedRowTargets,
          trimRowsBeforeViewportTargets: MRs.trimRowsBeforeViewportTargets,
          scrollRuntime, defaultWindowRows: 320, afterDecorate: () => {{}},
        }});
        const typingRowRuntime = TX.createTypingRowRuntime({{ root, bottomSentinel: bottom, el, shouldAutoScroll: () => false, scheduleScrollToBottom: () => {{}} }});
        const sessionState = ctx.window.CodoxearSessionState.createSessionState({{ consoleError: () => {{}} }});
        sessionState.set("selected", "sid");
        const projection = ctx.window.CodoxearTranscriptRender.createTypingRowStoreProjection({{
          sessionState, typingRowRuntime,
          isTailAttached: () => Boolean(scrollRuntime.snapshot().renderedAtLiveTail),
        }});
        const doc = {{ createDocumentFragment: () => ({{ fragment: true, children: [], appendChild(child) {{ this.children.push(child); return child; }} }}) }};
        const view = ctx.window.CodoxearTranscriptView.createTranscriptViewController({{
          root, bottomSentinel: bottom, document: doc, el,
          messageRows: {{ safeMakeRow: (event) => ({{ row: node({{ class: `msg-row ${{event.role || "assistant"}}`, dataset: {{ messageId: event.message_id, role: event.role || "assistant", ts: "1" }} }}), bubble: node() }}),
            renderedMessageRows: rows, loadedUserMessageRows: () => [], loadedCopyMessageRows: () => [],
            rowSearchText: () => "", clearChatSearchMarks: () => {{}}, applyChatSearchMarks: () => {{}},
            oldestRenderedHistoryCursor: () => null, firstVisibleMessageRow: (top) => MRs.firstVisibleMessageRow(rows(), top) }},
          transcript: TX, getSelectedSessionId: () => "sid", getTranscriptKey: () => "k",
          getMessageRowDeps: () => ({{}}), afterReplace: () => projection.sync(),
          policyRuntime: {{ domRuntime, scrollRuntime, setOlderState: () => {{}}, getScrollTop: () => chat.scrollTop }},
          renderRuntime: {{ normalizeEvents: (events) => events, consumePendingUserIfMatches: () => false,
            isDuplicateEvent: () => false, isAdjacentAssistantDuplicateEvent: () => false,
            markEventSeen: () => {{}}, markFirstPaint: () => {{}}, restorePendingRows: () => {{}},
            resetRecentEvents: () => {{}}, setOlderState: () => {{}}, firstVisibleMessageRow: () => null,
            getScrollTop: () => chat.scrollTop, getSelectedSessionId: () => "sid",
            domRuntime, scrollRuntime, typingRowRuntime, historySlackRows: 320 }},
        }});
        const page = (start, count) => {{
          const out = [];
          for (let i = 0; i < count; i += 1) out.push({{ role: i % 2 ? "assistant" : "user", message_id: `r${{start + i}}`, text: "x", ts: 1 }});
          return out;
        }};
        view.replaceWith(page(0, 24), {{ cursor: "c0", nextHasMore: true }});
        sessionState.set("running", true);
        const atTail = {{ attached: view.state().renderedAtLiveTail, typing: typingRowRuntime.snapshot().connected, rows: msgRows().length }};
        let detachedAt = null;
        for (let p = 1; p <= 6; p += 1) {{
          view.beginOlderLoad();
          view.prependEvents(page(p * 100, 60), {{ preserveViewport: true, cursor: "c" + p, nextHasMore: true }});
          if (detachedAt === null && !view.state().renderedAtLiveTail) {{
            detachedAt = {{ page: p, rows: msgRows().length, typing: typingRowRuntime.snapshot().connected, lastId: msgRows()[msgRows().length - 1].dataset.messageId }};
          }}
        }}
        const after = {{ attached: view.state().renderedAtLiveTail, typing: typingRowRuntime.snapshot().connected, rows: msgRows().length,
          lastId: msgRows()[msgRows().length - 1].dataset.messageId, typingRowIsLast: rows()[rows().length - 1].class.includes("typing-row") }};
        // The forward page that reaches the log's end re-installs the tail and the
        // in-flight turn comes back as the last row.
        view.beginNewerLoad();
        view.appendNewerEvents([], {{ hasNewer: false, liveCursor: "CUR" }});
        const reattached = {{ attached: view.state().renderedAtLiveTail, typing: typingRowRuntime.snapshot().connected,
          typingRowIsLast: rows()[rows().length - 1].class.includes("typing-row") }};
        process.stdout.write(JSON.stringify({{ atTail, detachedAt, after, reattached }}));
        """
    )
    out = _run(script)
    assert out["atTail"] == {"attached": True, "typing": True, "rows": 24}
    # The window cap (320 rows) discards the newest rows as the reader pages up.
    assert out["detachedAt"]["page"] in (5, 6)
    assert out["detachedAt"]["rows"] == 320
    assert out["detachedAt"]["typing"] is False
    assert out["after"]["attached"] is False
    assert out["after"]["typing"] is False
    assert out["after"]["typingRowIsLast"] is False
    # The row that ends the log is what brings the in-flight turn back.
    assert out["reattached"] == {"attached": True, "typing": True, "typingRowIsLast": True}
