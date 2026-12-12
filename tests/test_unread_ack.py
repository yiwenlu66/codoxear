"""Behavioral contracts for committed live-tail horizon and unread read-ack."""

from __future__ import annotations

import base64
import json
import subprocess
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "codoxear" / "static"


def _run_esm(script: str) -> dict:
    encoded = base64.b64encode(script.encode()).decode()
    bootstrap = f"globalThis.window = {{location: {{href: 'http://localhost/'}}}}; await import('data:text/javascript;base64,{encoded}');"
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", bootstrap],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"node exited {proc.returncode}:\n{proc.stderr}")
    return json.loads(proc.stdout)


def test_transcript_view_owns_committed_horizon_lifecycle() -> None:
    script = textwrap.dedent(
        f"""
        import {{ createTranscriptViewController }} from {json.dumps((STATIC / "app_transcript_view.js").as_uri())};

        let renderedAtLiveTail = true;
        let atBottom = true;
        let selectedSession = "s1";
        let transcriptKey = "thread-1|/tmp/a.jsonl";
        let trimDetachesOnAppend = false;
        let trimDetachesOnPrepend = false;
        const notifications = [];

        const scroll = {{
          snapshot: () => ({{ renderedAtLiveTail }}),
          shouldStickToBottom: () => atBottom,
          enableAutoScroll: () => {{ atBottom = true; }},
          markLiveTail: () => {{ renderedAtLiveTail = true; }},
          scheduleScrollToBottom: () => {{}},
          handleScroll: () => {{}},
        }};
        const root = {{ querySelectorAll: () => [], insertBefore: () => {{}} }};
        const view = createTranscriptViewController({{
          root,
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
          transcript: {{
            createTranscriptRenderRuntime: () => ({{
              appendEvent: () => {{
                if (trimDetachesOnAppend) renderedAtLiveTail = false;
                return true;
              }},
              prependOlderEvents: () => {{
                if (trimDetachesOnPrepend) renderedAtLiveTail = false;
                return true;
              }},
              renderTranscript: () => true,
              renderDetachedTranscriptWindow: () => {{
                renderedAtLiveTail = false;
                return true;
              }},
            }}),
          }},
          getSelectedSessionId: () => selectedSession,
          getTranscriptKey: () => transcriptKey,
          getMessageRowDeps: () => ({{}}),
          policyRuntime: {{ domRuntime: {{}}, scrollRuntime: scroll, setOlderState: () => {{}}, getScrollTop: () => 0 }},
          renderRuntime: {{}},
        }});

        view.subscribeCommittedHorizon((h) => notifications.push(h ? {{ c: h.liveCursor, f: h.finalReplyCursor }} : null));

        // 1. Fresh live tail with historical final_response commits horizon with finalReplyCursor=null (no read-session POST spam).
        view.replaceWith([{{ role: "assistant", message_class: "final_response", text: "historical done" }}], {{ liveCursor: "c1", cursor: "h1", nextHasMore: true }});
        const afterHistoricalTail = view.committedHorizon();

        // 2. Fresh live delta with final_response advances horizon and sets finalReplyCursor="c2".
        view.appendEvents([{{ role: "assistant", message_class: "final_response", text: "done" }}], {{ liveCursor: "c2" }});
        const afterFinalDelta = view.committedHorizon();

        // 2b. Subsequent non-final delta preserves finalReplyCursor="c2" within same scope.
        view.appendEvents([{{ role: "assistant", message_class: "commentary", text: "tool" }}], {{ liveCursor: "c2b" }});
        const afterCommentaryDelta = view.committedHorizon();

        // 3. LOADING_OLDER (while at live tail) queues both events and liveCursor until flush.
        atBottom = false;
        view.observeScroll("handleScroll");
        const beganOlder = view.beginOlderLoad();
        view.appendEvents([{{ role: "assistant", message_class: "final_response", text: "queued final" }}], {{ liveCursor: "c3" }});
        const duringOlderLoad = view.committedHorizon();
        view.prependEvents([{{ role: "user", text: "older" }}], {{ cursor: "h0", nextHasMore: true }});
        const afterPrependFlush = view.committedHorizon();

        // 4. Prepend trimming bottom detaches live tail and clears committed + queued cursor.
        view.beginOlderLoad();
        view.appendEvents([{{ role: "assistant", message_class: "final_response", text: "queued 2" }}], {{ liveCursor: "c4" }});
        trimDetachesOnPrepend = true;
        view.prependEvents([{{ role: "user", text: "older 2" }}], {{ cursor: "h-1", nextHasMore: false }});
        const afterBottomTrimPrepend = view.committedHorizon();
        trimDetachesOnPrepend = false;

        // 5. Detached window clears horizon; append, LOADING_OLDER, and scrollToBottom while detached never mark live or commit!
        view.replaceWith([{{ role: "assistant", message_class: "final_response", text: "ok" }}], {{ liveCursor: "c5" }});
        view.replaceWith([{{ role: "user", text: "window" }}], {{ detached: true, liveCursor: "c6", cursor: "h-win", nextHasMore: true }});
        const afterDetached = view.committedHorizon();
        view.appendEvents([{{ role: "assistant", message_class: "final_response", text: "ignored" }}], {{ liveCursor: "c7" }});
        const afterAppendWhileDetached = view.committedHorizon();
        const beganDetachedOlder = view.beginOlderLoad();
        view.appendEvents([{{ role: "assistant", message_class: "final_response", text: "detached queued?" }}], {{ liveCursor: "c7b" }});
        const detachedScrollResult = view.scrollToBottom({{ force: true }});
        const afterDetachedScrollToBottom = {{
          result: detachedScrollResult,
          renderedAtLiveTail,
          horizon: view.committedHorizon(),
          viewState: view.state().state,
        }};
        view.olderLoadFailed();
        const afterDetachedOlderFailed = {{
          renderedAtLiveTail,
          horizon: view.committedHorizon(),
          viewState: view.state().state,
        }};

        // 6. Cached/empty/loading replacements clear horizon.
        view.replaceWith([{{ role: "assistant", message_class: "final_response", text: "live" }}], {{ liveCursor: "c8" }});
        view.replaceWith([{{ role: "assistant", message_class: "final_response", text: "cached" }}]);
        const afterCachedReplace = view.committedHorizon();

        view.replaceWith([{{ role: "assistant", message_class: "final_response", text: "live2" }}], {{ liveCursor: "c9" }});
        view.replaceWithLoading();
        const afterLoading = view.committedHorizon();

        // 7. Bottom-trimming on append detaches and clears horizon.
        view.replaceWith([{{ role: "assistant", message_class: "final_response", text: "live3" }}], {{ liveCursor: "c10" }});
        trimDetachesOnAppend = true;
        view.appendEvents([{{ role: "assistant", message_class: "final_response", text: "overflow" }}], {{ liveCursor: "c11" }});
        const afterBottomTrimAppend = view.committedHorizon();

        process.stdout.write(JSON.stringify({{
          afterHistoricalTail,
          afterFinalDelta,
          afterCommentaryDelta,
          beganOlder,
          duringOlderLoad,
          afterPrependFlush,
          afterBottomTrimPrepend,
          afterDetached,
          afterAppendWhileDetached,
          beganDetachedOlder,
          afterDetachedScrollToBottom,
          afterDetachedOlderFailed,
          afterCachedReplace,
          afterLoading,
          afterBottomTrimAppend,
          notificationCount: notifications.length,
        }}));
        """
    )
    out = _run_esm(script)
    assert out["afterHistoricalTail"] == {
        "sessionId": "s1",
        "transcriptKey": "thread-1|/tmp/a.jsonl",
        "liveCursor": "c1",
        "finalReplyCursor": None,
    }
    assert out["afterFinalDelta"]["liveCursor"] == "c2"
    assert out["afterFinalDelta"]["finalReplyCursor"] == "c2"
    assert out["afterCommentaryDelta"]["liveCursor"] == "c2b"
    assert out["afterCommentaryDelta"]["finalReplyCursor"] == "c2"
    assert out["beganOlder"] is True
    assert out["duringOlderLoad"]["liveCursor"] == "c2b"
    assert out["duringOlderLoad"]["finalReplyCursor"] == "c2"
    assert out["afterPrependFlush"]["liveCursor"] == "c3"
    assert out["afterPrependFlush"]["finalReplyCursor"] == "c3"
    assert out["afterBottomTrimPrepend"] is None
    assert out["afterDetached"] is None
    assert out["afterAppendWhileDetached"] is None
    assert out["beganDetachedOlder"] is True
    assert out["afterDetachedScrollToBottom"] == {
        "result": False,
        "renderedAtLiveTail": False,
        "horizon": None,
        "viewState": "LOADING_OLDER",
    }
    assert out["afterDetachedOlderFailed"] == {
        "renderedAtLiveTail": False,
        "horizon": None,
        "viewState": "BROWSING",
    }
    assert out["afterCachedReplace"] is None
    assert out["afterLoading"] is None
    assert out["afterBottomTrimAppend"] is None
    assert out["notificationCount"] >= 8


def test_transcript_position_suppresses_live_tail_during_async_anchor_restore() -> None:
    script = textwrap.dedent(
        f"""
        import {{ createTranscriptPositionController }} from {json.dumps((STATIC / "app_transcript_position.js").as_uri())};

        const chat = {{ scrollTop: 0, getBoundingClientRect: () => ({{ top: 100 }}) }};
        const content = {{}};
        let cancelledBottom = 0;
        let autoScroll = true;
        let renderedAtLiveTail = true;
        let nearBottom = false;
        let rows = [
          {{ dataset: {{ messageId: "m-old", historyCursor: "cur-old" }}, getBoundingClientRect: () => ({{ top: 120, bottom: 200 }}) }},
        ];
        let resolveLoad = null;
        let held = false;
        const restoreEvents = [];

        const scrollRuntime = {{
          setScrollTop: (top) => {{ chat.scrollTop = top; }},
          scrollToBottom: () => {{}},
          syncJumpButton: () => {{}},
          snapshot: () => ({{ renderedAtLiveTail, autoScroll }}),
          isNearBottom: () => nearBottom,
          markLiveTail: () => {{ renderedAtLiveTail = true; }},
          enableAutoScroll: () => {{ autoScroll = true; }},
          disableAutoScroll: () => {{ autoScroll = false; }},
          cancelScheduledBottomWrites: () => {{ cancelledBottom += 1; return cancelledBottom; }},
          holdViewport: () => {{ held = true; }},
          writeSeq: () => 0,
          unownedScrollSeq: () => 0,
        }};

        const pos = createTranscriptPositionController({{
          chat,
          content,
          scrollRuntime,
          getSelectedSessionId: () => "s1",
          renderedRows: () => rows,
          resolveAnchorWindow: () => new Promise((resolve) => {{ resolveLoad = resolve; }}),
        }});
        pos.subscribeRestore((snap) => restoreEvents.push(snap.restoringAnchor));

        pos.save("s1");
        // Fresh tail does not contain m-old; restore must enter restoringAnchor synchronously.
        rows = [
          {{ dataset: {{ messageId: "m-new", historyCursor: "cur-new" }}, getBoundingClientRect: () => ({{ top: 100, bottom: 180 }}) }},
        ];
        autoScroll = true;
        pos.restore("s1");
        const duringRestore = {{
          restoringAnchor: pos.snapshot().restoringAnchor,
          autoScroll,
          cancelledBottom,
        }};

        // Resolve async window load -> restoringAnchor clears and notifies.
        await Promise.resolve();
        resolveLoad(false);
        await new Promise((r) => setTimeout(r, 0));
        const afterSettle = pos.snapshot().restoringAnchor;

        // Also verify cancel() clears restoringAnchor immediately.
        pos.restore("s1");
        const duringSecond = pos.snapshot().restoringAnchor;
        pos.cancel();
        const afterCancel = pos.snapshot().restoringAnchor;

        process.stdout.write(JSON.stringify({{
          duringRestore,
          afterSettle,
          duringSecond,
          afterCancel,
          restoreEvents,
        }}));
        """
    )
    out = _run_esm(script)
    assert out["duringRestore"] == {"restoringAnchor": True, "autoScroll": False, "cancelledBottom": 1}
    assert out["afterSettle"] is False
    assert out["duringSecond"] is True
    assert out["afterCancel"] is False
    assert out["restoreEvents"] == [True, False, True, False]


def test_unread_ack_visibility_occlusion_and_live_tail_gates() -> None:
    script = textwrap.dedent(
        f"""
        import {{ createSessionState }} from {json.dumps((STATIC / "app_session_state.js").as_uri())};
        import {{ createSessionCatalog }} from {json.dumps((STATIC / "app_session_catalog.js").as_uri())};
        import {{ createTranscriptScrollRuntime }} from {json.dumps((STATIC / "app_transcript.js").as_uri())};
        import {{ createTranscriptViewController }} from {json.dumps((STATIC / "app_transcript_view.js").as_uri())};
        import {{ createModalPolicyController }} from {json.dumps((STATIC / "app_modal.js").as_uri())};
        import {{ createUnreadAckController }} from {json.dumps((STATIC / "app_unread_ack.js").as_uri())};

        const flush = () => new Promise((r) => setTimeout(r, 0));
        const rafQueue = [];
        const flushRaf = () => {{ while (rafQueue.length) rafQueue.shift()(); }};

        const sessionState = createSessionState();
        const sessionCatalog = createSessionCatalog();
        sessionCatalog.applySnapshot({{
          latestSessions: [
            {{ session_id: "s1", thread_id: "t1", log_path: "/tmp/s1.jsonl", unread_count: 1 }},
            {{ session_id: "ext-1", thread_id: "te1", log_path: "/tmp/e1.jsonl", external: true }},
          ],
        }});
        sessionState.set("selected", "s1");

        const chat = {{ scrollTop: 0, scrollHeight: 2000, clientHeight: 500 }};
        const jumpButton = {{ style: {{ display: "none" }} }};
        const timeChip = {{ style: {{ display: "none" }}, textContent: "" }};
        const scrollRuntime = createTranscriptScrollRuntime({{
          chat,
          jumpButton,
          timeChip,
          requestAnimationFrame: (cb) => rafQueue.push(cb),
          hasSelection: () => Boolean(sessionState.get("selected")),
          isSearchOpen: () => false,
          firstVisibleMessageRow: () => null,
          dayLabel: () => "",
          time24: () => "",
          shouldCancelOlderLoad: () => false,
          cancelOlderLoad: () => {{}},
          autoLoadOlder: () => {{}},
          bottomThresholdPx: 80,
          olderTopTriggerPx: 100,
          olderCancelPx: 200,
        }});

        const activeSlot = {{ state: "bound", key: "t1|/tmp/s1.jsonl", threadId: "t1", logPath: "/tmp/s1.jsonl" }};
        const view = createTranscriptViewController({{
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
          transcript: {{
            createTranscriptRenderRuntime: () => ({{
              appendEvent: () => true,
              prependOlderEvents: () => true,
              renderTranscript: () => true,
              renderDetachedTranscriptWindow: () => {{
                scrollRuntime.disableAutoScroll();
                scrollRuntime.setRenderedAtLiveTail(false);
                return true;
              }},
            }}),
          }},
          getSelectedSessionId: () => sessionState.get("selected"),
          getTranscriptKey: () => activeSlot.key,
          getMessageRowDeps: () => ({{}}),
          policyRuntime: {{ domRuntime: {{}}, scrollRuntime, setOlderState: () => {{}}, getScrollTop: () => chat.scrollTop }},
          renderRuntime: {{}},
        }});

        const appNode = {{ style: {{}}, toggleAttribute: () => {{}}, setAttribute: () => {{}}, removeAttribute: () => {{}} }};
        const imageViewerNode = {{ style: {{ display: "block" }} }};
        const fileViewerNode = {{ style: {{ display: "none" }} }};
        const modalPolicy = createModalPolicyController({{
          app: appNode,
          modalTargets: () => [imageViewerNode, fileViewerNode],
          closeUnattended: () => {{}},
          isUnattendedOpen: () => false,
          closeSearch: () => {{}},
          isSearchOpen: () => false,
          isSidebarOpen: () => false,
          closeSidebar: () => {{}},
          closeFilePicker: () => {{}},
          closeNewSessionMenus: () => {{}},
          closeSessionDependencyMenu: () => {{}},
          el: () => ({{}}),
          iconSvg: () => "",
        }});

        let restoringAnchor = true;
        const restoreListeners = new Set();
        const positionController = {{
          snapshot: () => ({{ restoringAnchor }}),
          subscribeRestore: (fn) => {{ restoreListeners.add(fn); return () => restoreListeners.delete(fn); }},
        }};

        let sidebarCovering = true;
        const sidebarListeners = new Set();
        const subscribeSidebarOpen = (fn) => {{ sidebarListeners.add(fn); return () => sidebarListeners.delete(fn); }};

        const listeners = new Map();
        const addAppEvent = (target, name, fn) => {{
          const key = target === docTarget ? `doc:${{name}}` : `win:${{name}}`;
          if (!listeners.has(key)) listeners.set(key, []);
          listeners.get(key).push(fn);
        }};
        const fire = (key) => {{ for (const fn of listeners.get(key) || []) fn(); }};

        // Intentionally omit hasFocus() / return false to prove document focus is NOT required.
        const docTarget = {{ visibilityState: "hidden", hasFocus: () => false }};
        const winTarget = {{}};
        let offline = true;
        const posts = [];
        let refreshes = 0;

        const ack = createUnreadAckController({{
          sessionState,
          sessionCatalog,
          transcriptView: () => view,
          transcriptScrollRuntime: scrollRuntime,
          transcriptPositionController: positionController,
          activeTranscriptSnapshot: () => activeSlot,
          modalPolicyController: modalPolicy,
          subscribeSidebarOpen,
          isSidebarCoveringTranscript: () => sidebarCovering,
          documentTarget: docTarget,
          windowTarget: winTarget,
          addAppEvent,
          browserOffline: () => offline,
          isAppDisposed: () => false,
          api: async (path, opts) => {{
            posts.push({{ path, body: opts.body }});
            return {{ ok: true, unread_count: 0 }};
          }},
          refreshSessions: async () => {{ refreshes += 1; }},
          handleAuthLoss: () => {{}},
        }});

        // Commit bounded tail with NO final_response (earlier unread final fell off tail).
        view.replaceWith([{{ role: "assistant", message_class: "commentary", text: "tool summary" }}], {{ liveCursor: "cur-1" }});
        await flush();
        const whileAllBlocked = posts.length;

        // Open gates one by one; NONE alone should fire until ALL gates pass!
        docTarget.visibilityState = "visible";
        fire("doc:visibilitychange");
        await flush();
        const afterVisibleOnly = posts.length;

        offline = false;
        fire("win:online");
        await flush();
        const afterOnlineOnly = posts.length;

        imageViewerNode.style.display = "none";
        modalPolicy.afterModalVisibilityChanged();
        await flush();
        const afterModalCloseOnly = posts.length;

        sidebarCovering = false;
        for (const fn of sidebarListeners) fn(false);
        await flush();
        const afterSidebarCloseOnly = posts.length;

        restoringAnchor = false;
        for (const fn of restoreListeners) fn({{ restoringAnchor: false }});
        await flush();
        // Still scrolled at scrollTop=0 of 2000px chat! Must remain blocked until live-tail scroll lands.
        const whileScrolledUp = posts.length;

        // rAF scrollToBottom lands at geometric live tail -> NOW it must ack!
        flushRaf();
        await flush();
        const afterLiveTailLanded = posts.slice();
        const refreshesAfterFirst = refreshes;

        // Covering fileViewer blocks a new final reply; closing it immediately acks!
        fileViewerNode.style.display = "flex";
        modalPolicy.afterModalVisibilityChanged();
        view.appendEvents([{{ role: "assistant", message_class: "final_response", text: "covered reply" }}], {{ liveCursor: "cur-2" }});
        await flush();
        const whileFileViewerOpen = posts.length;

        fileViewerNode.style.display = "none";
        modalPolicy.afterModalVisibilityChanged();
        await flush();
        const afterFileViewerClosed = posts.slice();

        // External session without numeric unread_count does not POST /read.
        sessionState.set("selected", "ext-1");
        activeSlot.key = "te1|/tmp/e1.jsonl";
        activeSlot.threadId = "te1";
        activeSlot.logPath = "/tmp/e1.jsonl";
        view.replaceWith([{{ role: "assistant", message_class: "final_response", text: "ext" }}], {{ liveCursor: "cur-ext" }});
        flushRaf();
        await flush();
        const afterExternal = posts.length;

        ack.dispose();
        process.stdout.write(JSON.stringify({{
          whileAllBlocked,
          afterVisibleOnly,
          afterOnlineOnly,
          afterModalCloseOnly,
          afterSidebarCloseOnly,
          whileScrolledUp,
          afterLiveTailLanded,
          refreshesAfterFirst,
          whileFileViewerOpen,
          afterFileViewerClosed,
          afterExternal,
        }}));
        """
    )
    out = _run_esm(script)
    assert out["whileAllBlocked"] == 0
    assert out["afterVisibleOnly"] == 0
    assert out["afterOnlineOnly"] == 0
    assert out["afterModalCloseOnly"] == 0
    assert out["afterSidebarCloseOnly"] == 0
    assert out["whileScrolledUp"] == 0
    assert out["afterLiveTailLanded"] == [{"path": "/api/sessions/s1/read", "body": {"live_cursor": "cur-1"}}]
    assert out["refreshesAfterFirst"] == 1
    assert out["whileFileViewerOpen"] == 1
    assert out["afterFileViewerClosed"] == [
        {"path": "/api/sessions/s1/read", "body": {"live_cursor": "cur-1"}},
        {"path": "/api/sessions/s1/read", "body": {"live_cursor": "cur-2"}},
    ]
    assert out["afterExternal"] == 2


def test_unread_ack_single_flight_race_refresh_and_error_handling() -> None:
    script = textwrap.dedent(
        f"""
        import {{ createSessionState }} from {json.dumps((STATIC / "app_session_state.js").as_uri())};
        import {{ createSessionCatalog }} from {json.dumps((STATIC / "app_session_catalog.js").as_uri())};
        import {{ createUnreadAckController }} from {json.dumps((STATIC / "app_unread_ack.js").as_uri())};

        const flush = () => new Promise((r) => setTimeout(r, 0));
        const sessionState = createSessionState();
        const sessionCatalog = createSessionCatalog();
        sessionCatalog.applySnapshot({{
          latestSessions: [
            {{ session_id: "alpha", thread_id: "t1", log_path: "/tmp/a.jsonl", unread_count: 1 }},
            {{ session_id: "beta", thread_id: "tb1", log_path: "/tmp/b.jsonl", unread_count: 1 }},
          ],
        }});
        sessionState.set("selected", "alpha");

        let horizon = {{ sessionId: "alpha", transcriptKey: "t1|/tmp/a.jsonl", liveCursor: "c1", finalReplyCursor: "c1" }};
        const horizonListeners = new Set();
        const setHorizon = (next) => {{
          horizon = next;
          for (const fn of horizonListeners) fn(horizon);
        }};
        const activeSlot = {{ state: "bound", key: "t1|/tmp/a.jsonl", threadId: "t1", logPath: "/tmp/a.jsonl" }};

        const listeners = new Map();
        const addAppEvent = (target, name, fn) => {{
          const key = target === docTarget ? `doc:${{name}}` : `win:${{name}}`;
          if (!listeners.has(key)) listeners.set(key, []);
          listeners.get(key).push(fn);
        }};
        const fire = (key) => {{ for (const fn of listeners.get(key) || []) fn(); }};
        const docTarget = {{ visibilityState: "visible" }};
        const winTarget = {{}};
        let offline = false;

        let nextTimerId = 1;
        const timers = new Map();
        const scheduledDelays = [];
        const fakeSetTimeout = (fn, ms) => {{
          const id = nextTimerId++;
          timers.set(id, {{ fn, ms }});
          scheduledDelays.push(ms);
          return id;
        }};
        const fakeClearTimeout = (id) => {{ timers.delete(id); }};
        const fireNextTimer = () => {{
          const entry = timers.entries().next();
          if (entry.done) return false;
          const [id, {{ fn }}] = entry.value;
          timers.delete(id);
          fn();
          return true;
        }};

        const pendingResolvers = [];
        const sent = [];
        let refreshes = 0;
        let authLosses = 0;

        const ack = createUnreadAckController({{
          sessionState,
          sessionCatalog,
          transcriptView: () => ({{
            committedHorizon: () => horizon,
            subscribeCommittedHorizon: (fn) => {{ horizonListeners.add(fn); return () => horizonListeners.delete(fn); }},
          }}),
          transcriptScrollRuntime: {{ isAtLiveTail: () => true, subscribeLiveTail: () => () => {{}} }},
          transcriptPositionController: {{ snapshot: () => ({{ restoringAnchor: false }}), subscribeRestore: () => () => {{}} }},
          activeTranscriptSnapshot: () => activeSlot,
          modalPolicyController: {{ isIsolated: () => false, subscribeVisibility: () => () => {{}} }},
          subscribeSidebarOpen: () => () => {{}},
          isSidebarCoveringTranscript: () => false,
          documentTarget: docTarget,
          windowTarget: winTarget,
          addAppEvent,
          browserOffline: () => offline,
          isAppDisposed: () => false,
          api: (path, opts) => new Promise((resolve, reject) => {{
            sent.push({{ path, cursor: opts.body.live_cursor }});
            pendingResolvers.push({{ resolve, reject }});
          }}),
          refreshSessions: async () => {{ refreshes += 1; }},
          handleAuthLoss: () => {{ authLosses += 1; }},
          setTimeout: fakeSetTimeout,
          clearTimeout: fakeClearTimeout,
          retryDelaysMs: [100, 250],
        }});

        // 1. Trigger c1 and hold POST in flight.
        ack.schedule();
        await flush();
        // While c1 is in flight, server-only second reply bumps catalog unread_count to 2.
        sessionCatalog.applySnapshot({{
          latestSessions: [
            {{ session_id: "alpha", thread_id: "t1", log_path: "/tmp/a.jsonl", unread_count: 2 }},
            {{ session_id: "beta", thread_id: "tb1", log_path: "/tmp/b.jsonl", unread_count: 1 }},
          ],
        }});
        await flush();
        const duringHold = {{
          sent: sent.slice(),
          catalogUnread: sessionCatalog.get("sessionIndex").get("alpha").unread_count,
        }};

        // Release c1 -> 200. Must NOT optimistically write 0; must trigger refreshSessions; must NOT resend c1.
        pendingResolvers.shift().resolve({{ ok: true, unread_count: 1 }});
        await flush();
        const afterC1 = {{
          sent: sent.slice(),
          catalogUnreadStillAuthoritative: sessionCatalog.get("sessionIndex").get("alpha").unread_count,
          refreshes,
        }};

        // 2. Commit c2 -> immediately sends c2. Hold it and commit c3 while in flight -> coalesces to c3!
        setHorizon({{ sessionId: "alpha", transcriptKey: "t1|/tmp/a.jsonl", liveCursor: "c2", finalReplyCursor: "c2" }});
        await flush();
        setHorizon({{ sessionId: "alpha", transcriptKey: "t1|/tmp/a.jsonl", liveCursor: "c3", finalReplyCursor: "c3" }});
        await flush();
        const sentBeforeC2Resolves = sent.length;
        pendingResolvers.shift().resolve({{ ok: true, unread_count: 1 }});
        await flush();
        const sentAfterC2Resolves = sent.slice();

        // 3. 409 on c3 invalidates c3 without looping or auth loss.
        pendingResolvers.shift().reject(Object.assign(new Error("cursor invalid"), {{ status: 409 }}));
        await flush();
        ack.schedule();
        await flush();
        const after409 = {{ sentLen: sent.length, authLosses, timersPending: timers.size }};

        // 4. Failed in-flight coalescing to a DIFFERENT session (alpha 500 while switching to unread beta):
        // beta must be scheduled immediately in finally without any external poll!
        setHorizon({{ sessionId: "alpha", transcriptKey: "t1|/tmp/a.jsonl", liveCursor: "c4", finalReplyCursor: "c4" }});
        await flush();
        sessionState.set("selected", "beta");
        activeSlot.key = "tb1|/tmp/b.jsonl";
        activeSlot.threadId = "tb1";
        activeSlot.logPath = "/tmp/b.jsonl";
        setHorizon({{ sessionId: "beta", transcriptKey: "tb1|/tmp/b.jsonl", liveCursor: "b1", finalReplyCursor: "b1" }});
        await flush();
        const beforeAlphaFail = sent.length;
        pendingResolvers.shift().reject(Object.assign(new Error("alpha 500"), {{ status: 500 }}));
        await flush();
        const afterAlphaFailSwitchedToBeta = {{
          beforeAlphaFail,
          sentLen: sent.length,
          lastSent: sent[sent.length - 1],
          timersPending: timers.size,
        }};

        // 5. Same eligible visible cursor under unchanged 304 polls:
        // beta/b1 fails with 500 -> NO immediate hot-spin even if schedule() is called;
        // bounded backoff timer fires retry #1 (100ms) -> fails -> retry #2 (250ms) -> fails -> stops!
        pendingResolvers.shift().reject(Object.assign(new Error("beta 500 #1"), {{ status: 500 }}));
        await flush();
        const immediateAfterBeta500 = sent.length;
        ack.schedule();
        await flush();
        const afterSpuriousScheduleDuringBackoff = sent.length;
        const retryTimerArmedAfter1 = timers.size;

        fireNextTimer();
        await flush();
        const afterRetry1Fired = sent.length;
        pendingResolvers.shift().reject(Object.assign(new Error("beta 500 #2"), {{ status: 500 }}));
        await flush();
        const retryTimerArmedAfter2 = timers.size;

        fireNextTimer();
        await flush();
        const afterRetry2Fired = sent.length;
        pendingResolvers.shift().reject(Object.assign(new Error("beta 500 #3"), {{ status: 500 }}));
        await flush();
        const timersAfterExhausted = timers.size;
        ack.schedule();
        await flush();
        const sentAfterExhaustedSchedule = sent.length;

        // Going online resets exhausted backoff and allows recovery -> 200!
        fire("win:online");
        await flush();
        const sentAfterOnlineReset = sent.length;
        pendingResolvers.shift().resolve({{ ok: true, unread_count: 0 }});
        await flush();

        // 5b. Pending retry timer is cancelled on visibility hidden / offline / dispose!
        setHorizon({{ sessionId: "beta", transcriptKey: "tb1|/tmp/b.jsonl", liveCursor: "b2", finalReplyCursor: "b2" }});
        await flush();
        pendingResolvers.shift().reject(Object.assign(new Error("beta 500 b2"), {{ status: 500 }}));
        await flush();
        const timerBeforeHide = timers.size;
        docTarget.visibilityState = "hidden";
        fire("doc:visibilitychange");
        const timerAfterHide = timers.size;
        docTarget.visibilityState = "visible";
        fire("doc:visibilitychange");
        await flush();
        const sentAfterVisibleAgain = sent.length;
        pendingResolvers.shift().reject(Object.assign(new Error("beta 500 b2 again"), {{ status: 500 }}));
        await flush();
        offline = true;
        fire("win:offline");
        const timerAfterOffline = timers.size;
        offline = false;
        fire("win:online");
        await flush();
        pendingResolvers.shift().resolve({{ ok: true, unread_count: 0 }});
        await flush();

        // 6. Catalog thread_id mismatch (rebound on server before openSession) blocks stale horizon.
        sessionState.set("selected", "alpha");
        activeSlot.key = "t1|/tmp/a.jsonl";
        activeSlot.threadId = "t1";
        activeSlot.logPath = "/tmp/a.jsonl";
        sessionCatalog.applySnapshot({{
          latestSessions: [
            {{ session_id: "alpha", thread_id: "t2", log_path: "/tmp/a2.jsonl", unread_count: 1 }},
            {{ session_id: "beta", thread_id: "tb1", log_path: "/tmp/b.jsonl", unread_count: 0 }},
          ],
        }});
        setHorizon({{ sessionId: "alpha", transcriptKey: "t1|/tmp/a.jsonl", liveCursor: "c5-stale", finalReplyCursor: "c5-stale" }});
        await flush();
        const afterMismatch = sent.length;

        // 7. 401 invokes handleAuthLoss and does NOT retry; dispose cancels pending timers and stops future POSTs.
        activeSlot.key = "t2|/tmp/a2.jsonl";
        activeSlot.threadId = "t2";
        activeSlot.logPath = "/tmp/a2.jsonl";
        setHorizon({{ sessionId: "alpha", transcriptKey: "t2|/tmp/a2.jsonl", liveCursor: "c6-new", finalReplyCursor: "c6-new" }});
        await flush();
        pendingResolvers.shift().reject(Object.assign(new Error("unauth"), {{ status: 401 }}));
        await flush();
        const after401 = {{ authLosses, timersPending: timers.size }};

        ack.dispose();
        setHorizon({{ sessionId: "alpha", transcriptKey: "t2|/tmp/a2.jsonl", liveCursor: "c7-after-dispose", finalReplyCursor: "c7-after-dispose" }});
        await flush();
        const afterDispose = sent.length;

        process.stdout.write(JSON.stringify({{
          duringHold,
          afterC1,
          sentBeforeC2Resolves,
          sentAfterC2Resolves,
          after409,
          afterAlphaFailSwitchedToBeta,
          immediateAfterBeta500,
          afterSpuriousScheduleDuringBackoff,
          retryTimerArmedAfter1,
          afterRetry1Fired,
          retryTimerArmedAfter2,
          afterRetry2Fired,
          timersAfterExhausted,
          sentAfterExhaustedSchedule,
          sentAfterOnlineReset,
          timerBeforeHide,
          timerAfterHide,
          sentAfterVisibleAgain,
          timerAfterOffline,
          scheduledDelays,
          afterMismatch,
          after401,
          afterDispose,
        }}));
        """
    )
    out = _run_esm(script)
    assert out["duringHold"] == {"sent": [{"path": "/api/sessions/alpha/read", "cursor": "c1"}], "catalogUnread": 2}
    assert out["afterC1"] == {
        "sent": [{"path": "/api/sessions/alpha/read", "cursor": "c1"}],
        "catalogUnreadStillAuthoritative": 2,
        "refreshes": 1,
    }
    assert out["sentBeforeC2Resolves"] == 2
    assert [row["cursor"] for row in out["sentAfterC2Resolves"]] == ["c1", "c2", "c3"]
    assert out["after409"] == {"sentLen": 3, "authLosses": 0, "timersPending": 0}
    assert out["afterAlphaFailSwitchedToBeta"] == {
        "beforeAlphaFail": 4,
        "sentLen": 5,
        "lastSent": {"path": "/api/sessions/beta/read", "cursor": "b1"},
        "timersPending": 0,
    }
    assert out["immediateAfterBeta500"] == 5
    assert out["afterSpuriousScheduleDuringBackoff"] == 5
    assert out["retryTimerArmedAfter1"] == 1
    assert out["afterRetry1Fired"] == 6
    assert out["retryTimerArmedAfter2"] == 1
    assert out["afterRetry2Fired"] == 7
    assert out["timersAfterExhausted"] == 0
    assert out["sentAfterExhaustedSchedule"] == 7
    assert out["sentAfterOnlineReset"] == 8
    assert out["timerBeforeHide"] == 1
    assert out["timerAfterHide"] == 0
    assert out["sentAfterVisibleAgain"] == 10
    assert out["timerAfterOffline"] == 0
    assert out["scheduledDelays"][:2] == [100, 250]
    assert out["afterMismatch"] == 11
    assert out["after401"] == {"authLosses": 1, "timersPending": 0}
    assert out["afterDispose"] == 12


def test_lifecycle_and_message_flow_live_cursor_commit_boundaries() -> None:
    script = textwrap.dedent(
        f"""
        import {{ createSessionState }} from {json.dumps((STATIC / "app_session_state.js").as_uri())};
        import {{ createSessionCatalog }} from {json.dumps((STATIC / "app_session_catalog.js").as_uri())};
        import {{ createSessionLifecycleController }} from {json.dumps((STATIC / "app_session_lifecycle.js").as_uri())};
        import {{ createMessageFlowController }} from {json.dumps((STATIC / "app_message_flow.js").as_uri())};

        const STALE = Symbol("stale");
        const isStale = (obj) => Boolean(obj && obj[STALE]);
        const sessionState = createSessionState();
        const sessionCatalog = createSessionCatalog();
        sessionCatalog.applySnapshot({{
          latestSessions: [{{ session_id: "s1", thread_id: "t1", log_path: "/tmp/s1.jsonl", unread_count: 1 }}],
        }});

        let gen = 0;
        const replaceCalls = [];
        let tailResponse = {{ transcript_state: "bound", thread_id: "t1", log_path: "/tmp/s1.jsonl", live_cursor: "tail-fresh", events: [{{ role: "assistant", message_class: "final_response", text: "hi" }}] }};
        const lifecycle = createSessionLifecycleController({{
          asyncEpoch: {{ currentGeneration: () => gen, nextGeneration: () => ++gen, incrementGeneration: () => ++gen }},
          prepareSessionOpen: () => {{}},
          saveComposerDraft: () => {{}},
          loadComposerDraft: () => {{}},
          closeUnattendedForOtherSession: () => {{}},
          persistSelected: () => {{}},
          removePersistedSelected: () => {{}},
          setSessionHash: () => {{}},
          resetTranscriptForSession: () => {{}},
          clearTranscriptForRemovedSession: () => {{}},
          syncAttachments: () => {{}},
          clearAttachments: () => {{}},
          sessionState,
          resetChatRenderState: () => {{}},
          getSession: (id) => sessionCatalog.get("sessionIndex").get(id),
          isCurrent: (id, g) => sessionState.get("selected") === id && g === gen,
          markClickLoad: () => {{}},
          updateTypingStats: () => {{}},
          beginFileViewerSync: () => false,
          finishFileViewerSync: () => {{}},
          handleFileViewerSessionUnavailable: () => {{}},
          getTailCache: () => null,
          tailCacheMatchesSession: () => false,
          applyCachedTail: () => {{}},
          renderTranscriptLoading: () => {{}},
          renderTranscriptLoadError: () => {{}},
          messageFlow: () => ({{
            beginOpenSessionTailRequest: () => ({{ signal: null }}),
            finishOpenSessionTailRequest: () => {{}},
            isCurrentOpenSessionTailRequest: () => true,
            isOpenSessionTailAbortError: () => false,
            markMessagePollSuccess: () => {{}},
            markMessagePollFailure: () => {{}},
            abortMessagePollRequest: () => {{}},
            clearPollSchedule: () => {{}},
            prepareSessionOpen: () => {{}},
          }}),
          api: async () => tailResponse,
          apiResponseStale: isStale,
          initPageLimit: () => 80,
          handleAuthLoss: () => {{}},
          refreshSessions: async () => [],
          isDisposed: () => false,
          kickPoll: () => {{}},
          messagePollDelayMs: () => 1000,
          updateTranscriptSlot: (_sid, data) => ({{
            previous: {{ state: "bound", key: "t1|/tmp/s1.jsonl" }},
            current: {{ state: data.transcript_state, key: `${{data.thread_id}}|${{data.log_path}}` }},
            ignoredStaleBound: false,
          }}),
          invalidateOlderLoad: () => {{}},
          renderPendingTranscriptSlot: () => {{}},
          applySessionRuntimeFromTail: () => {{}},
          renderSessionTail: () => {{}},
          replaceWith: (events, options) => replaceCalls.push({{ count: events.length, liveCursor: options?.liveCursor ?? null }}),
          openMessageEventSource: () => false,
          isMobile: () => false,
          closeSidebar: () => {{}},
          refreshFileCandidates: async () => {{}},
          isUnattendedOpen: () => false,
          hideUnattendedMenu: () => {{}},
          saveTranscriptPosition: () => {{}},
          restoreTranscriptPosition: () => {{}},
          clearTranscriptPosition: () => {{}},
          setActiveTranscriptPending: () => {{}},
          deleteTranscriptSession: () => {{}},
          dropPendingUserRows: () => {{}},
          sessionIdFromHash: () => "",
          rememberPendingHashSession: () => {{}},
          sessionSelectable: () => true,
          normalizeAgentBackendName: (b) => b,
          providerChoiceToSettings: () => ({{}}),
          sessionCatalog,
          backendSupportsFastForDefaults: () => false,
          setToast: () => {{}},
          confirmAction: async () => true,
          sleep: async () => {{}},
          consoleError: () => {{}},
        }});

        // Fresh initial open passes liveCursor into replaceWith.
        await lifecycle.openSession("s1", {{ useCache: false }});
        // Non-rendering same-session reload must NOT call replaceWith.
        await lifecycle.openSession("s1", {{ useCache: false }});
        // Stale SW tail with forceRender must pass liveCursor: null.
        tailResponse = Object.assign({{ ...tailResponse, live_cursor: "tail-stale" }}, {{ [STALE]: true }});
        await lifecycle.openSession("s1", {{ useCache: false, forceRender: true }});

        // Message flow live delta: fresh passes liveCursor; stale passes null.
        // Also exercise pollMessages fallback when active.liveCursor is missing.
        const appendCalls = [];
        let pollActiveLiveCursor = "tail-fresh";
        let pollTailResponse = {{
          transcript_state: "bound",
          thread_id: "t1",
          log_path: "/tmp/s1.jsonl",
          live_cursor: "poll-fresh",
          events: [{{ role: "assistant", message_class: "final_response", text: "from poll" }}],
        }};
        const flow = createMessageFlowController({{
          currentGeneration: () => gen,
          isAppDisposed: () => false,
          sessionState,
          sessionCatalog,
          sessionLaunchFailed: () => false,
          api: async () => pollTailResponse,
          apiResponseStale: isStale,
          EventSource: null,
          AbortController: globalThis.AbortController,
          resolveAppUrl: (u) => u,
          handleAppAuthLoss: () => {{}},
          refreshSessions: async () => [],
          openSession: async () => {{}},
          clearSelectedSessionAfterRemoval: () => {{}},
          activeTranscriptSnapshot: () => ({{ state: "bound", key: "t1|/tmp/s1.jsonl", logPath: "/tmp/s1.jsonl", liveCursor: pollActiveLiveCursor }}),
          updateSessionTranscriptSlot: () => ({{ current: {{ state: "bound" }}, ignoredStaleBound: false }}),
          renderPendingTranscriptSlot: () => {{}},
          renderSessionTail: () => {{}},
          applySessionRuntimeFromTail: () => {{}},
          resetChatRenderState: () => {{}},
          setAttachCount: () => {{}},
          setLiveCursor: () => {{}},
          appendEvents: (events, options) => appendCalls.push({{ count: events.length, liveCursor: options?.liveCursor ?? null }}),
          appendTailSnapshotEvents: () => {{}},
          initPageLimit: () => 80,
          typingRowRuntime: {{
            snapshot: () => ({{ stats: {{ thinkingTokens: 0 }} }}),
            updateTypingStats: () => {{}},
            resetTypingStats: () => {{}},
            updateActivityPeek: () => {{}},
          }},
          getStagedAttachments: () => [],
          normalizedStagedAttachments: () => [],
          setSelectedSessionPendingAttachment: () => {{}},
          confirmAction: async () => true,
          setToast: () => {{}},
          isTranscriptRenewalCommand: () => false,
          nextLocalEchoId: () => "e1",
          renderedAtLiveTail: () => true,
          attachTail: async () => false,
          getSessionTranscriptSlot: () => null,
          addPendingUser: () => {{}},
          deleteTailCache: () => {{}},
          beginTranscriptRenewal: () => {{}},
          clearLiveCursor: () => {{}},
          invalidateOlderLoad: () => {{}},
          dropPendingUser: () => {{}},
          removePendingUserRow: () => {{}},
          hasPendingForSession: () => false,
          markPendingUserUnconfirmed: () => {{}},
          restoreUndeliveredDraft: () => {{}},
          visibilityState: () => "visible",
          navigatorValue: () => ({{ onLine: true }}),
          setTimeout: () => 1,
          clearTimeout: () => {{}},
          now: () => 1000,
          consoleWarn: () => {{}},
          consoleError: () => {{}},
        }});

        await flow.applyLiveMessageData("s1", gen, {{
          transcript_state: "bound",
          thread_id: "t1",
          log_path: "/tmp/s1.jsonl",
          live_cursor: "live-fresh",
          events: [{{ role: "assistant", message_class: "final_response", text: "fresh" }}],
        }});
        await flow.applyLiveMessageData("s1", gen, Object.assign({{
          transcript_state: "bound",
          thread_id: "t1",
          log_path: "/tmp/s1.jsonl",
          live_cursor: "live-stale",
          events: [{{ role: "assistant", message_class: "final_response", text: "stale" }}],
        }}, {{ [STALE]: true }}));

        pollActiveLiveCursor = null;
        await flow.pollMessages("s1", gen);
        pollTailResponse = Object.assign({{ ...pollTailResponse, live_cursor: "poll-stale" }}, {{ [STALE]: true }});
        await flow.pollMessages("s1", gen);

        process.stdout.write(JSON.stringify({{ replaceCalls, appendCalls }}));
        """
    )
    out = _run_esm(script)
    assert out["replaceCalls"] == [
        {"count": 1, "liveCursor": "tail-fresh"},
        {"count": 1, "liveCursor": None},
    ]
    assert out["appendCalls"] == [
        {"count": 1, "liveCursor": "live-fresh"},
        {"count": 1, "liveCursor": None},
        {"count": 1, "liveCursor": "poll-fresh"},
        {"count": 1, "liveCursor": None},
    ]


def test_same_session_reload_skips_stale_cache_and_appends_unseen_final_before_ack() -> None:
    script = textwrap.dedent(
        f"""
        import {{ createSessionState }} from {json.dumps((STATIC / "app_session_state.js").as_uri())};
        import {{ createSessionCatalog }} from {json.dumps((STATIC / "app_session_catalog.js").as_uri())};
        import {{ createTranscriptScrollRuntime }} from {json.dumps((STATIC / "app_transcript.js").as_uri())};
        import {{ createTranscriptViewController }} from {json.dumps((STATIC / "app_transcript_view.js").as_uri())};
        import {{ createSessionLifecycleController }} from {json.dumps((STATIC / "app_session_lifecycle.js").as_uri())};
        import {{ createUnreadAckController }} from {json.dumps((STATIC / "app_unread_ack.js").as_uri())};

        const flush = () => new Promise((r) => setTimeout(r, 0));
        const sessionState = createSessionState();
        const sessionCatalog = createSessionCatalog();
        sessionCatalog.applySnapshot({{
          latestSessions: [{{ session_id: "s1", thread_id: "t1", log_path: "/tmp/s1.jsonl", unread_count: 0 }}],
        }});

        const chat = {{ scrollTop: 0, scrollHeight: 400, clientHeight: 400 }};
        const scrollRuntime = createTranscriptScrollRuntime({{
          chat,
          jumpButton: {{ style: {{ display: "none" }} }},
          timeChip: {{ style: {{ display: "none" }}, textContent: "" }},
          requestAnimationFrame: (fn) => fn(),
          hasSelection: () => true,
          isSearchOpen: () => false,
          firstVisibleMessageRow: () => null,
          dayLabel: () => "",
          time24: () => "",
          shouldCancelOlderLoad: () => false,
          cancelOlderLoad: () => {{}},
          autoLoadOlder: () => {{}},
        }});

        const renderedTexts = [];
        const seenTexts = new Set();
        const activeSlot = {{ state: "bound", key: "t1|/tmp/s1.jsonl", threadId: "t1", logPath: "/tmp/s1.jsonl", liveCursor: null }};
        const view = createTranscriptViewController({{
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
          transcript: {{
            createTranscriptRenderRuntime: () => ({{
              appendEvent: (ev) => {{
                if (!scrollRuntime.snapshot().renderedAtLiveTail) return false;
                if (seenTexts.has(ev.text)) return false;
                seenTexts.add(ev.text);
                renderedTexts.push(ev.text);
                return true;
              }},
              prependOlderEvents: () => true,
              renderTranscript: (events) => {{
                renderedTexts.length = 0;
                seenTexts.clear();
                for (const ev of events) {{
                  seenTexts.add(ev.text);
                  renderedTexts.push(ev.text);
                }}
                return true;
              }},
              renderDetachedTranscriptWindow: (events) => {{
                scrollRuntime.disableAutoScroll();
                scrollRuntime.setRenderedAtLiveTail(false);
                renderedTexts.length = 0;
                seenTexts.clear();
                for (const ev of events) {{
                  seenTexts.add(ev.text);
                  renderedTexts.push(ev.text);
                }}
                return true;
              }},
            }}),
          }},
          getSelectedSessionId: () => sessionState.get("selected"),
          getTranscriptKey: () => activeSlot.key,
          getMessageRowDeps: () => ({{}}),
          policyRuntime: {{ domRuntime: {{}}, scrollRuntime, setOlderState: () => {{}}, getScrollTop: () => chat.scrollTop }},
          renderRuntime: {{}},
        }});

        const ackPosts = [];
        const ack = createUnreadAckController({{
          sessionState,
          sessionCatalog,
          transcriptView: () => view,
          transcriptScrollRuntime: scrollRuntime,
          transcriptPositionController: {{ snapshot: () => ({{ restoringAnchor: false }}), subscribeRestore: () => () => {{}} }},
          activeTranscriptSnapshot: () => activeSlot,
          modalPolicyController: {{ isIsolated: () => false, subscribeVisibility: () => () => {{}} }},
          subscribeSidebarOpen: () => () => {{}},
          isSidebarCoveringTranscript: () => false,
          documentTarget: {{ visibilityState: "visible" }},
          windowTarget: {{}},
          addAppEvent: () => {{}},
          browserOffline: () => false,
          isAppDisposed: () => false,
          api: async (path, opts) => {{
            ackPosts.push({{ path, cursor: opts.body.live_cursor, renderedAtAck: renderedTexts.slice() }});
            return {{ ok: true, unread_count: 0 }};
          }},
          refreshSessions: async () => {{}},
          handleAuthLoss: () => {{}},
        }});

        let gen = 0;
        let applyCachedTailCalls = 0;
        let tailResponse = {{
          transcript_state: "bound",
          thread_id: "t1",
          log_path: "/tmp/s1.jsonl",
          live_cursor: "CUR_1",
          events: [{{ role: "assistant", message_class: "final_response", text: "R1" }}],
        }};
        const cachedTail = {{
          threadId: "t1",
          logPath: "/tmp/s1.jsonl",
          liveCursor: "CUR_1",
          events: [{{ role: "assistant", message_class: "final_response", text: "R1" }}],
        }};

        const lifecycle = createSessionLifecycleController({{
          asyncEpoch: {{ currentGeneration: () => gen, nextGeneration: () => ++gen, incrementGeneration: () => ++gen }},
          prepareSessionOpen: () => {{}},
          saveComposerDraft: () => {{}},
          loadComposerDraft: () => {{}},
          closeUnattendedForOtherSession: () => {{}},
          persistSelected: () => {{}},
          removePersistedSelected: () => {{}},
          setSessionHash: () => {{}},
          resetTranscriptForSession: () => {{}},
          clearTranscriptForRemovedSession: () => {{}},
          syncAttachments: () => {{}},
          clearAttachments: () => {{}},
          sessionState,
          resetChatRenderState: () => {{}},
          getSession: (id) => sessionCatalog.get("sessionIndex").get(id),
          isCurrent: (id, g) => sessionState.get("selected") === id && g === gen,
          markClickLoad: () => {{}},
          updateTypingStats: () => {{}},
          beginFileViewerSync: () => false,
          finishFileViewerSync: () => {{}},
          handleFileViewerSessionUnavailable: () => {{}},
          getTailCache: () => cachedTail,
          tailCacheMatchesSession: () => true,
          applyCachedTail: () => {{
            applyCachedTailCalls += 1;
            view.replaceWith(cachedTail.events);
          }},
          renderTranscriptLoading: () => {{}},
          renderTranscriptLoadError: () => {{}},
          messageFlow: () => ({{
            beginOpenSessionTailRequest: () => ({{ signal: null }}),
            finishOpenSessionTailRequest: () => {{}},
            isCurrentOpenSessionTailRequest: () => true,
            isOpenSessionTailAbortError: () => false,
            markMessagePollSuccess: () => {{}},
            markMessagePollFailure: () => {{}},
            abortMessagePollRequest: () => {{}},
            clearPollSchedule: () => {{}},
            prepareSessionOpen: () => {{}},
          }}),
          api: async () => tailResponse,
          apiResponseStale: () => false,
          initPageLimit: () => 80,
          handleAuthLoss: () => {{}},
          refreshSessions: async () => [],
          isDisposed: () => false,
          kickPoll: () => {{}},
          messagePollDelayMs: () => 1000,
          updateTranscriptSlot: (_sid, data) => ({{
            previous: {{ state: "bound", key: "t1|/tmp/s1.jsonl" }},
            current: {{ state: data.transcript_state, key: `${{data.thread_id}}|${{data.log_path}}` }},
            ignoredStaleBound: false,
          }}),
          invalidateOlderLoad: () => {{}},
          renderPendingTranscriptSlot: () => {{}},
          applySessionRuntimeFromTail: (_sid, data) => {{ activeSlot.liveCursor = data.live_cursor; }},
          renderSessionTail: () => {{}},
          replaceWith: (events, opts) => view.replaceWith(events, opts),
          appendEvents: (events, opts) => view.appendEvents(events, opts),
          openMessageEventSource: () => false,
          isMobile: () => false,
          closeSidebar: () => {{}},
          refreshFileCandidates: async () => {{}},
          isUnattendedOpen: () => false,
          hideUnattendedMenu: () => {{}},
          saveTranscriptPosition: () => {{}},
          restoreTranscriptPosition: () => {{}},
          clearTranscriptPosition: () => {{}},
          setActiveTranscriptPending: () => {{}},
          deleteTranscriptSession: () => {{}},
          dropPendingUserRows: () => {{}},
          sessionIdFromHash: () => "",
          rememberPendingHashSession: () => {{}},
          sessionSelectable: () => true,
          normalizeAgentBackendName: (b) => b,
          providerChoiceToSettings: () => ({{}}),
          sessionCatalog,
          backendSupportsFastForDefaults: () => false,
          setToast: () => {{}},
          confirmAction: async () => true,
          sleep: async () => {{}},
          consoleError: () => {{}},
        }});

        // 1. Initial select of already-read session (unread_count=0): uses cache once, then fresh replaceWith with historical R1 -> ZERO POST /read!
        await lifecycle.openSession("s1", {{ useCache: true }});
        await flush();
        const afterInitialReadOpen = {{
          applyCachedTailCalls,
          renderedTexts: renderedTexts.slice(),
          ackPosts: ackPosts.slice(),
          horizon: view.committedHorizon(),
        }};

        // 2. Same-session reload (sidebar click, useCache=true) when NO new reply exists:
        // Must skip cachedTail, dedupe R1, and send ZERO POST /read.
        await lifecycle.openSession("s1", {{ useCache: true }});
        await flush();
        const afterSameSessionNoNewReply = {{
          applyCachedTailCalls,
          renderedTexts: renderedTexts.slice(),
          ackPostsLen: ackPosts.length,
        }};

        // 3. Same-session reload (sidebar click, useCache=true) when unseen final R2 exists at CUR_2:
        // Must skip cachedTail, append/dedupe R2 into DOM BEFORE committing CUR_2, then ack CUR_2!
        // (Even before /api/sessions polls unread_count=1, live final R2 sets finalReplyCursor="CUR_2".)
        tailResponse = {{
          transcript_state: "bound",
          thread_id: "t1",
          log_path: "/tmp/s1.jsonl",
          live_cursor: "CUR_2",
          events: [
            {{ role: "assistant", message_class: "final_response", text: "R1" }},
            {{ role: "assistant", message_class: "final_response", text: "R2" }},
          ],
        }};
        await lifecycle.openSession("s1", {{ useCache: true }});
        await flush();
        const afterSameSessionUnseenFinal = {{
          applyCachedTailCalls,
          renderedTexts: renderedTexts.slice(),
          ackPosts: ackPosts.slice(),
        }};

        // 4. Detached same-session reload (useCache=true) + empty SSE heartbeat at CUR_3:
        // Must NOT call applyCachedTail, must NOT mark live, must NOT splice R3, must NOT ack CUR_3!
        view.replaceWith([{{ role: "user", text: "OLD_WIN" }}], {{ detached: true }});
        sessionCatalog.applySnapshot({{
          latestSessions: [{{ session_id: "s1", thread_id: "t1", log_path: "/tmp/s1.jsonl", unread_count: 1 }}],
        }});
        tailResponse = {{
          transcript_state: "bound",
          thread_id: "t1",
          log_path: "/tmp/s1.jsonl",
          live_cursor: "CUR_3",
          events: [
            {{ role: "assistant", message_class: "final_response", text: "R2" }},
            {{ role: "assistant", message_class: "final_response", text: "R3" }},
          ],
        }};
        await lifecycle.openSession("s1", {{ useCache: true }});
        // Simulate SSE immediately emitting an empty heartbeat for CUR_3 after openSession advanced liveCursor.
        view.appendEvents([], {{ liveCursor: "CUR_3" }});
        await flush();
        const afterDetachedSameSessionReload = {{
          applyCachedTailCalls,
          renderedAtLiveTail: scrollRuntime.snapshot().renderedAtLiveTail,
          renderedTexts: renderedTexts.slice(),
          horizon: view.committedHorizon(),
          ackPostsLen: ackPosts.length,
        }};

        ack.dispose();
        process.stdout.write(JSON.stringify({{
          afterInitialReadOpen,
          afterSameSessionNoNewReply,
          afterSameSessionUnseenFinal,
          afterDetachedSameSessionReload,
        }}));
        """
    )
    out = _run_esm(script)
    assert out["afterInitialReadOpen"] == {
        "applyCachedTailCalls": 1,
        "renderedTexts": ["R1"],
        "ackPosts": [],
        "horizon": {
            "sessionId": "s1",
            "transcriptKey": "t1|/tmp/s1.jsonl",
            "liveCursor": "CUR_1",
            "finalReplyCursor": None,
        },
    }
    assert out["afterSameSessionNoNewReply"] == {
        "applyCachedTailCalls": 1,
        "renderedTexts": ["R1"],
        "ackPostsLen": 0,
    }
    assert out["afterSameSessionUnseenFinal"] == {
        "applyCachedTailCalls": 1,
        "renderedTexts": ["R1", "R2"],
        "ackPosts": [{"path": "/api/sessions/s1/read", "cursor": "CUR_2", "renderedAtAck": ["R1", "R2"]}],
    }
    assert out["afterDetachedSameSessionReload"] == {
        "applyCachedTailCalls": 1,
        "renderedAtLiveTail": False,
        "renderedTexts": ["OLD_WIN"],
        "horizon": None,
        "ackPostsLen": 1,
    }


def test_detached_jump_to_latest_holds_and_fails_tail_without_false_ack() -> None:
    script = textwrap.dedent(
        f"""
        import {{ createWiring }} from {json.dumps((STATIC / "app_wiring.js").as_uri())};
        import {{ createSessionState }} from {json.dumps((STATIC / "app_session_state.js").as_uri())};
        import {{ createSessionCatalog }} from {json.dumps((STATIC / "app_session_catalog.js").as_uri())};
        import {{ createTranscriptScrollRuntime }} from {json.dumps((STATIC / "app_transcript.js").as_uri())};
        import {{ createTranscriptViewController }} from {json.dumps((STATIC / "app_transcript_view.js").as_uri())};
        import {{ createMessageHistoryController }} from {json.dumps((STATIC / "app_message_history.js").as_uri())};
        import {{ createSessionLifecycleController }} from {json.dumps((STATIC / "app_session_lifecycle.js").as_uri())};
        import {{ createUnreadAckController }} from {json.dumps((STATIC / "app_unread_ack.js").as_uri())};

        const flush = () => new Promise((r) => setTimeout(r, 0));
        const wiring = createWiring();
        const sessionState = createSessionState();
        const sessionCatalog = createSessionCatalog();
        sessionCatalog.applySnapshot({{
          latestSessions: [{{ session_id: "s1", thread_id: "t1", log_path: "/tmp/s1.jsonl", unread_count: 1 }}],
        }});
        sessionState.set("selected", "s1");

        const chat = {{ scrollTop: 0, scrollHeight: 400, clientHeight: 400 }};
        const scrollRuntime = createTranscriptScrollRuntime({{
          chat,
          jumpButton: {{ style: {{ display: "none" }} }},
          timeChip: {{ style: {{ display: "none" }}, textContent: "" }},
          requestAnimationFrame: (fn) => fn(),
          hasSelection: () => true,
          isSearchOpen: () => false,
          firstVisibleMessageRow: () => null,
          dayLabel: () => "",
          time24: () => "",
          shouldCancelOlderLoad: () => false,
          cancelOlderLoad: () => {{}},
          autoLoadOlder: () => {{}},
        }});

        const renderedTexts = [];
        const activeSlot = {{ state: "bound", key: "t1|/tmp/s1.jsonl", threadId: "t1", logPath: "/tmp/s1.jsonl", liveCursor: "CUR_2" }};
        const view = createTranscriptViewController({{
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
            oldestRenderedHistoryCursor: () => "old-cur",
            firstVisibleMessageRow: () => null,
          }},
          transcript: {{
            createTranscriptRenderRuntime: () => ({{
              appendEvent: (ev) => {{
                if (!scrollRuntime.snapshot().renderedAtLiveTail) return false;
                renderedTexts.push(ev.text);
                return true;
              }},
              prependOlderEvents: () => true,
              renderTranscript: (events) => {{
                renderedTexts.length = 0;
                for (const ev of events) renderedTexts.push(ev.text);
                return true;
              }},
              renderDetachedTranscriptWindow: (events) => {{
                scrollRuntime.disableAutoScroll();
                scrollRuntime.setRenderedAtLiveTail(false);
                renderedTexts.length = 0;
                for (const ev of events) renderedTexts.push(ev.text);
                return true;
              }},
            }}),
          }},
          getSelectedSessionId: () => sessionState.get("selected"),
          getTranscriptKey: () => activeSlot.key,
          getMessageRowDeps: () => ({{}}),
          policyRuntime: {{ domRuntime: {{}}, scrollRuntime, setOlderState: () => {{}}, getScrollTop: () => chat.scrollTop }},
          renderRuntime: {{}},
        }});

        const ackPosts = [];
        const ack = createUnreadAckController({{
          sessionState,
          sessionCatalog,
          transcriptView: () => view,
          transcriptScrollRuntime: scrollRuntime,
          transcriptPositionController: {{ snapshot: () => ({{ restoringAnchor: false }}), subscribeRestore: () => () => {{}} }},
          activeTranscriptSnapshot: () => activeSlot,
          modalPolicyController: {{ isIsolated: () => false, subscribeVisibility: () => () => {{}} }},
          subscribeSidebarOpen: () => () => {{}},
          isSidebarCoveringTranscript: () => false,
          documentTarget: {{ visibilityState: "visible" }},
          windowTarget: {{}},
          addAppEvent: () => {{}},
          browserOffline: () => false,
          isAppDisposed: () => false,
          api: async (path, opts) => {{
            ackPosts.push({{ path, cursor: opts.body.live_cursor, renderedAtAck: renderedTexts.slice() }});
            return {{ ok: true, unread_count: 0 }};
          }},
          refreshSessions: async () => {{}},
          handleAuthLoss: () => {{}},
        }});

        let gen = 0;
        let deferredTail = null;
        let loadErrors = 0;
        let kickPolls = 0;
        const nextTailPromise = () => new Promise((resolve, reject) => {{ deferredTail = {{ resolve, reject }}; }});

        let lifecycle = null;
        const history = createMessageHistoryController({{
          wiring,
          currentGeneration: () => gen,
          sessionCatalog,
          sessionState,
          getSessionLifecycleController: () => lifecycle,
          getSessionRefreshController: () => ({{ refreshSessions: async () => [] }}),
          getSendLifecycleController: () => ({{
            kickPoll: () => {{ kickPolls += 1; }},
            messageFlowController: {{ applyLiveMessageData: async () => {{}}, pollMessages: async () => {{}} }},
          }}),
          transcript: {{
            transcriptSlotRuntime: {{ setLiveCursor: (c) => {{ activeSlot.liveCursor = c; }}, deleteTailCache: () => {{}} }},
            transcriptScrollRuntime: scrollRuntime,
            transcriptView: () => view,
            setOlderState: () => {{}},
            restorePendingUserRowsForSession: () => {{}},
            markClickFirstPaint: () => {{}},
            updateSessionTranscriptSlot: () => ({{ current: {{ state: "bound" }}, previous: {{ state: "bound", key: "t1|/tmp/s1.jsonl" }}, ignoredStaleBound: false }}),
            syncActiveTranscriptSlot: () => activeSlot,
            rememberTailSnapshot: () => {{}},
            updateTypingStatsFromSession: () => {{}},
            clearOlderLoadError: () => {{}},
            showOlderLoadError: () => {{}},
            typingRowRuntime: {{ updateActivityPeek: () => {{}} }},
          }},
          olderWrap: {{ style: {{ display: "none" }} }},
          olderBtn: {{ disabled: false, textContent: "" }},
          olderError: {{ style: {{ display: "none" }} }},
          olderErrorText: {{ textContent: "" }},
          AbortController: globalThis.AbortController,
          performance: {{ now: () => 1000 }},
          OLDER_AUTO_COOLDOWN_MS: 450,
          OLDER_PAGE_LIMIT: 60,
          api: async (path) => (String(path).includes("/messages/tail") ? nextTailPromise() : {{ events: [] }}),
          handleAppAuthLoss: () => {{}},
          sessionLaunchFailed: () => false,
          confirmApp: async () => true,
          setToast: () => {{}},
          codoxearDisplay: {{ recoveryPromptPreview: (t) => t }},
          redactedLaunchErrorText: (t) => t,
          sessionIdFromHash: () => "",
          sessionSelectable: () => true,
        }});

        lifecycle = createSessionLifecycleController({{
          asyncEpoch: {{ currentGeneration: () => gen, nextGeneration: () => ++gen, incrementGeneration: () => ++gen }},
          prepareSessionOpen: () => {{}},
          saveComposerDraft: () => {{}},
          loadComposerDraft: () => {{}},
          closeUnattendedForOtherSession: () => {{}},
          persistSelected: () => {{}},
          removePersistedSelected: () => {{}},
          setSessionHash: () => {{}},
          resetTranscriptForSession: () => {{}},
          clearTranscriptForRemovedSession: () => {{}},
          syncAttachments: () => {{}},
          clearAttachments: () => {{}},
          sessionState,
          resetChatRenderState: () => {{}},
          getSession: (id) => sessionCatalog.get("sessionIndex").get(id),
          isCurrent: (id, g) => sessionState.get("selected") === id && g === gen,
          markClickLoad: () => {{}},
          updateTypingStats: () => {{}},
          beginFileViewerSync: () => false,
          finishFileViewerSync: () => {{}},
          handleFileViewerSessionUnavailable: () => {{}},
          getTailCache: () => null,
          tailCacheMatchesSession: () => false,
          applyCachedTail: () => {{}},
          renderTranscriptLoading: () => {{}},
          renderTranscriptLoadError: () => {{ loadErrors += 1; }},
          messageFlow: () => ({{
            beginOpenSessionTailRequest: () => ({{ signal: null }}),
            finishOpenSessionTailRequest: () => {{}},
            isCurrentOpenSessionTailRequest: () => true,
            isOpenSessionTailAbortError: () => false,
            markMessagePollSuccess: () => {{}},
            markMessagePollFailure: () => {{}},
            abortMessagePollRequest: () => {{}},
            clearPollSchedule: () => {{}},
            prepareSessionOpen: () => {{}},
          }}),
          api: () => nextTailPromise(),
          apiResponseStale: () => false,
          initPageLimit: () => 80,
          handleAuthLoss: () => {{}},
          refreshSessions: async () => [],
          isDisposed: () => false,
          kickPoll: () => {{ kickPolls += 1; }},
          messagePollDelayMs: () => 1000,
          updateTranscriptSlot: (_sid, data) => ({{
            previous: {{ state: "bound", key: "t1|/tmp/s1.jsonl" }},
            current: {{ state: data.transcript_state, key: `${{data.thread_id}}|${{data.log_path}}` }},
            ignoredStaleBound: false,
          }}),
          invalidateOlderLoad: () => history.invalidateOlderLoad(),
          renderPendingTranscriptSlot: () => {{}},
          applySessionRuntimeFromTail: (_sid, data) => {{ activeSlot.liveCursor = data.live_cursor; }},
          renderSessionTail: () => {{}},
          replaceWith: (events, opts) => view.replaceWith(events, opts),
          appendEvents: (events, opts) => view.appendEvents(events, opts),
          openMessageEventSource: () => false,
          isMobile: () => false,
          closeSidebar: () => {{}},
          refreshFileCandidates: async () => {{}},
          isUnattendedOpen: () => false,
          hideUnattendedMenu: () => {{}},
          saveTranscriptPosition: () => {{}},
          restoreTranscriptPosition: () => {{}},
          clearTranscriptPosition: () => {{}},
          setActiveTranscriptPending: () => {{}},
          deleteTranscriptSession: () => {{}},
          dropPendingUserRows: () => {{}},
          sessionIdFromHash: () => "",
          rememberPendingHashSession: () => {{}},
          sessionSelectable: () => true,
          normalizeAgentBackendName: (b) => b,
          providerChoiceToSettings: () => ({{}}),
          sessionCatalog,
          backendSupportsFastForDefaults: () => false,
          setToast: () => {{}},
          confirmAction: async () => true,
          sleep: async () => {{}},
          consoleError: () => {{}},
        }});

        // 1. Mount detached older window and enter LOADING_OLDER; unseen live reply R2 arrives via SSE.
        view.replaceWith([{{ role: "user", text: "OLD_HISTORY" }}], {{ detached: true, cursor: "old-cur", nextHasMore: true }});
        const beganOlder = view.beginOlderLoad();
        view.appendEvents([{{ role: "assistant", message_class: "final_response", text: "R2" }}], {{ liveCursor: "CUR_2" }});

        // 2. Click Jump to latest while /messages/tail is HELD:
        // Must exit LOADING_OLDER -> BROWSING, keep renderedAtLiveTail=false, keep DOM detached, and send ZERO POST /read!
        const jump1 = history.jumpToLatest();
        await flush();
        const whileTailHeld = {{
          beganOlder,
          viewState: view.state().state,
          renderedAtLiveTail: scrollRuntime.snapshot().renderedAtLiveTail,
          renderedTexts: renderedTexts.slice(),
          horizon: view.committedHorizon(),
          ackPostsLen: ackPosts.length,
        }};

        // 3. Fail /messages/tail with HTTP 500 + simulate pollMessages returning empty delta for CUR_2:
        // Detached DOM + error stays mounted; renderedAtLiveTail stays false; ZERO POST /read!
        deferredTail.reject(Object.assign(new Error("tail 500"), {{ status: 500 }}));
        await jump1;
        view.appendEvents([], {{ liveCursor: "CUR_2" }});
        await flush();
        const afterTailFailed = {{
          loadErrors,
          viewState: view.state().state,
          renderedAtLiveTail: scrollRuntime.snapshot().renderedAtLiveTail,
          renderedTexts: renderedTexts.slice(),
          horizon: view.committedHorizon(),
          ackPostsLen: ackPosts.length,
        }};

        // 4. Retry Jump to latest and resolve /messages/tail with fresh [R2] at CUR_2:
        // NOW DOM replaces with live tail, renderedAtLiveTail=true, horizon commits CUR_2, and POST /read fires!
        const jump2 = history.jumpToLatest();
        await flush();
        deferredTail.resolve({{
          transcript_state: "bound",
          thread_id: "t1",
          log_path: "/tmp/s1.jsonl",
          live_cursor: "CUR_2",
          events: [{{ role: "assistant", message_class: "final_response", text: "R2" }}],
        }});
        await jump2;
        await flush();
        const afterTailSucceeded = {{
          viewState: view.state().state,
          renderedAtLiveTail: scrollRuntime.snapshot().renderedAtLiveTail,
          renderedTexts: renderedTexts.slice(),
          horizon: view.committedHorizon(),
          ackPosts: ackPosts.slice(),
        }};

        ack.dispose();
        process.stdout.write(JSON.stringify({{
          whileTailHeld,
          afterTailFailed,
          afterTailSucceeded,
        }}));
        """
    )
    out = _run_esm(script)
    assert out["whileTailHeld"] == {
        "beganOlder": True,
        "viewState": "BROWSING",
        "renderedAtLiveTail": False,
        "renderedTexts": ["OLD_HISTORY"],
        "horizon": None,
        "ackPostsLen": 0,
    }
    assert out["afterTailFailed"] == {
        "loadErrors": 0,
        "viewState": "BROWSING",
        "renderedAtLiveTail": False,
        "renderedTexts": ["OLD_HISTORY"],
        "horizon": None,
        "ackPostsLen": 0,
    }
    assert out["afterTailSucceeded"] == {
        "viewState": "LIVE",
        "renderedAtLiveTail": True,
        "renderedTexts": ["R2"],
        "horizon": {
            "sessionId": "s1",
            "transcriptKey": "t1|/tmp/s1.jsonl",
            "liveCursor": "CUR_2",
            "finalReplyCursor": None,
        },
        "ackPosts": [{"path": "/api/sessions/s1/read", "cursor": "CUR_2", "renderedAtAck": ["R2"]}],
    }


def test_final_reply_cursor_is_scoped_and_ignores_historical_replace_spam() -> None:
    script = textwrap.dedent(
        f"""
        import {{ createSessionState }} from {json.dumps((STATIC / "app_session_state.js").as_uri())};
        import {{ createSessionCatalog }} from {json.dumps((STATIC / "app_session_catalog.js").as_uri())};
        import {{ createTranscriptViewController }} from {json.dumps((STATIC / "app_transcript_view.js").as_uri())};
        import {{ createUnreadAckController }} from {json.dumps((STATIC / "app_unread_ack.js").as_uri())};

        const flush = () => new Promise((r) => setTimeout(r, 0));
        const sessionState = createSessionState();
        const sessionCatalog = createSessionCatalog();
        sessionCatalog.applySnapshot({{
          latestSessions: [
            {{ session_id: "alpha", thread_id: "ta", log_path: "/tmp/a.jsonl", unread_count: 0 }},
            {{ session_id: "beta", thread_id: "tb", log_path: "/tmp/b.jsonl", unread_count: 0 }},
          ],
        }});

        const activeSlot = {{ state: "bound", key: "ta|/tmp/a.jsonl", threadId: "ta", logPath: "/tmp/a.jsonl" }};
        const scroll = {{
          snapshot: () => ({{ renderedAtLiveTail: true }}),
          shouldStickToBottom: () => true,
          enableAutoScroll: () => {{}},
          markLiveTail: () => {{}},
          scheduleScrollToBottom: () => {{}},
          isAtLiveTail: () => true,
          subscribeLiveTail: () => () => {{}},
        }};
        const view = createTranscriptViewController({{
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
          transcript: {{
            createTranscriptRenderRuntime: () => ({{
              appendEvent: () => true,
              prependOlderEvents: () => true,
              renderTranscript: () => true,
              renderDetachedTranscriptWindow: () => true,
            }}),
          }},
          getSelectedSessionId: () => sessionState.get("selected"),
          getTranscriptKey: () => activeSlot.key,
          getMessageRowDeps: () => ({{}}),
          policyRuntime: {{ domRuntime: {{}}, scrollRuntime: scroll, setOlderState: () => {{}}, getScrollTop: () => 0 }},
          renderRuntime: {{}},
        }});

        let modalOpen = false;
        const modalListeners = new Set();
        const sent = [];
        const ack = createUnreadAckController({{
          sessionState,
          sessionCatalog,
          transcriptView: () => view,
          transcriptScrollRuntime: scroll,
          transcriptPositionController: {{ snapshot: () => ({{ restoringAnchor: false }}), subscribeRestore: () => () => {{}} }},
          activeTranscriptSnapshot: () => activeSlot,
          modalPolicyController: {{
            isIsolated: () => modalOpen,
            subscribeVisibility: (fn) => {{ modalListeners.add(fn); return () => modalListeners.delete(fn); }},
          }},
          subscribeSidebarOpen: () => () => {{}},
          isSidebarCoveringTranscript: () => false,
          documentTarget: {{ visibilityState: "visible" }},
          windowTarget: {{}},
          addAppEvent: () => {{}},
          browserOffline: () => false,
          isAppDisposed: () => false,
          api: async (path, opts) => {{
            sent.push({{ path, cursor: opts.body.live_cursor }});
            return {{ ok: true, unread_count: 0 }};
          }},
          refreshSessions: async () => {{}},
          handleAuthLoss: () => {{}},
        }});

        // 1. Open read alpha with historical final_response -> ZERO POST /read.
        sessionState.set("selected", "alpha");
        view.replaceWith([{{ role: "assistant", message_class: "final_response", text: "old alpha" }}], {{ liveCursor: "a1" }});
        await flush();
        const afterAlphaReadOpen = sent.slice();

        // 2. Switch to read beta and receive a LIVE final_response -> POST /read for beta.
        sessionState.set("selected", "beta");
        activeSlot.key = "tb|/tmp/b.jsonl";
        activeSlot.threadId = "tb";
        activeSlot.logPath = "/tmp/b.jsonl";
        view.replaceWith([{{ role: "assistant", message_class: "final_response", text: "old beta" }}], {{ liveCursor: "b1" }});
        await flush();
        const afterBetaReadOpen = sent.slice();
        view.appendEvents([{{ role: "assistant", message_class: "final_response", text: "live beta" }}], {{ liveCursor: "b2" }});
        await flush();
        const afterBetaLiveFinal = sent.slice();

        // 3. Return to read alpha and receive a non-final commentary/tool delta -> must NOT leak beta's final!
        sessionState.set("selected", "alpha");
        activeSlot.key = "ta|/tmp/a.jsonl";
        activeSlot.threadId = "ta";
        activeSlot.logPath = "/tmp/a.jsonl";
        view.replaceWith([{{ role: "assistant", message_class: "final_response", text: "old alpha" }}], {{ liveCursor: "a1" }});
        view.appendEvents([{{ role: "assistant", message_class: "commentary", text: "tool call" }}], {{ liveCursor: "a2" }});
        await flush();
        const afterReturnAlphaToolDelta = sent.slice();

        // 4. Live final while modal open + heartbeat before modal closes -> closing modal still acks latest cursor,
        //    and a subsequent non-final tool delta does NOT re-POST!
        modalOpen = true;
        view.appendEvents([{{ role: "assistant", message_class: "final_response", text: "live alpha" }}], {{ liveCursor: "a3" }});
        view.appendEvents([], {{ liveCursor: "a4" }});
        await flush();
        const whileModalOpen = sent.slice();
        modalOpen = false;
        for (const fn of modalListeners) fn(false);
        await flush();
        const afterModalClosed = sent.slice();
        view.appendEvents([{{ role: "assistant", message_class: "commentary", text: "post-ack tool" }}], {{ liveCursor: "a5" }});
        await flush();
        const afterPostAckTool = sent.slice();

        ack.dispose();
        process.stdout.write(JSON.stringify({{
          afterAlphaReadOpen,
          afterBetaReadOpen,
          afterBetaLiveFinal,
          afterReturnAlphaToolDelta,
          whileModalOpen,
          afterModalClosed,
          afterPostAckTool,
        }}));
        """
    )
    out = _run_esm(script)
    assert out["afterAlphaReadOpen"] == []
    assert out["afterBetaReadOpen"] == []
    assert out["afterBetaLiveFinal"] == [{"path": "/api/sessions/beta/read", "cursor": "b2"}]
    assert out["afterReturnAlphaToolDelta"] == [{"path": "/api/sessions/beta/read", "cursor": "b2"}]
    assert out["whileModalOpen"] == [{"path": "/api/sessions/beta/read", "cursor": "b2"}]
    assert out["afterModalClosed"] == [
        {"path": "/api/sessions/beta/read", "cursor": "b2"},
        {"path": "/api/sessions/alpha/read", "cursor": "a4"},
    ]
    assert out["afterPostAckTool"] == [
        {"path": "/api/sessions/beta/read", "cursor": "b2"},
        {"path": "/api/sessions/alpha/read", "cursor": "a4"},
    ]



def test_unread_ack_switch_acknowledges_the_tail_it_installed() -> None:
    """A switch reads the session; later output waits for the live tail again."""

    script = textwrap.dedent(
        f"""
        import {{ createSessionState }} from {json.dumps((STATIC / "app_session_state.js").as_uri())};
        import {{ createSessionCatalog }} from {json.dumps((STATIC / "app_session_catalog.js").as_uri())};
        import {{ createTranscriptScrollRuntime }} from {json.dumps((STATIC / "app_transcript.js").as_uri())};
        import {{ createTranscriptViewController }} from {json.dumps((STATIC / "app_transcript_view.js").as_uri())};
        import {{ createUnreadAckController }} from {json.dumps((STATIC / "app_unread_ack.js").as_uri())};

        const flush = () => new Promise((r) => setTimeout(r, 0));
        const rafQueue = [];
        const flushRaf = () => {{ while (rafQueue.length) rafQueue.shift()(); }};

        const sessionState = createSessionState();
        const sessionCatalog = createSessionCatalog();
        sessionCatalog.applySnapshot({{
          latestSessions: [
            {{ session_id: "s1", thread_id: "t1", log_path: "/tmp/s1.jsonl", unread_count: 2 }},
            {{ session_id: "s2", thread_id: "t2", log_path: "/tmp/s2.jsonl", unread_count: 0 }},
            {{ session_id: "s3", thread_id: "t3", log_path: "/tmp/s3.jsonl", unread_count: 0 }},
          ],
        }});

        const chat = {{ scrollTop: 0, scrollHeight: 4000, clientHeight: 500 }};
        const jumpButton = {{ style: {{ display: "none" }} }};
        const timeChip = {{ style: {{ display: "none" }}, textContent: "" }};
        const scrollRuntime = createTranscriptScrollRuntime({{
          chat,
          jumpButton,
          timeChip,
          requestAnimationFrame: (cb) => rafQueue.push(cb),
          hasSelection: () => Boolean(sessionState.get("selected")),
          isSearchOpen: () => false,
          firstVisibleMessageRow: () => null,
          dayLabel: () => "",
          time24: () => "",
          shouldCancelOlderLoad: () => false,
          cancelOlderLoad: () => {{}},
          autoLoadOlder: () => {{}},
          bottomThresholdPx: 80,
          olderTopTriggerPx: 100,
          olderCancelPx: 200,
        }});

        const activeSlot = {{ state: "bound", key: null, threadId: null, logPath: null }};
        const view = createTranscriptViewController({{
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
          transcript: {{
            createTranscriptRenderRuntime: () => ({{
              appendEvent: () => true,
              prependOlderEvents: () => true,
              renderTranscript: () => true,
              renderDetachedTranscriptWindow: () => {{
                scrollRuntime.disableAutoScroll();
                scrollRuntime.setRenderedAtLiveTail(false);
                return true;
              }},
            }}),
          }},
          getSelectedSessionId: () => sessionState.get("selected"),
          getTranscriptKey: () => activeSlot.key,
          getMessageRowDeps: () => ({{}}),
          policyRuntime: {{ domRuntime: {{}}, scrollRuntime, setOlderState: () => {{}}, getScrollTop: () => chat.scrollTop }},
          renderRuntime: {{}},
        }});

        const posts = [];
        let refreshes = 0;
        const ack = createUnreadAckController({{
          sessionState,
          sessionCatalog,
          transcriptView: () => view,
          transcriptScrollRuntime: scrollRuntime,
          transcriptPositionController: {{ snapshot: () => ({{ restoringAnchor: false }}), subscribeRestore: () => () => {{}} }},
          activeTranscriptSnapshot: () => activeSlot,
          modalPolicyController: {{ isIsolated: () => false, subscribeVisibility: () => () => {{}} }},
          subscribeSidebarOpen: () => () => {{}},
          isSidebarCoveringTranscript: () => false,
          documentTarget: {{ visibilityState: "visible" }},
          windowTarget: {{}},
          addAppEvent: () => {{}},
          browserOffline: () => false,
          isAppDisposed: () => false,
          api: async (path, opts) => {{
            posts.push({{ path, body: opts.body }});
            return {{ ok: true }};
          }},
          refreshSessions: async () => {{ refreshes += 1; }},
          handleAuthLoss: () => {{}},
        }});

        // 1. Switching into s1 installs its tail and commits that cursor while
        //    the viewport is still above the bottom (a restored reading
        //    position, or any scroll state the switch did not change).
        Object.assign(activeSlot, {{ key: "t1|/tmp/s1.jsonl", threadId: "t1", logPath: "/tmp/s1.jsonl" }});
        sessionState.set("selected", "s1");
        view.replaceWith([{{ role: "assistant", message_class: "final_response", text: "r1" }}], {{ liveCursor: "c1" }});
        await flush();
        const afterSwitch = {{ posts: posts.slice(), refreshes, atTail: scrollRuntime.isAtLiveTail() }};

        // 2. Output arriving afterwards must not ride the switch's permit.
        view.appendEvents([{{ role: "assistant", message_class: "final_response", text: "r2" }}], {{ liveCursor: "c2" }});
        await flush();
        const whileScrolledUp = posts.length;

        // 3. Reaching the bottom acknowledges the rendered horizon.
        flushRaf();
        await flush();
        const afterBottom = {{ posts: posts.slice(), refreshes, atTail: scrollRuntime.isAtLiveTail() }};

        // 4. Switching to an already-read session posts nothing.
        Object.assign(activeSlot, {{ key: "t2|/tmp/s2.jsonl", threadId: "t2", logPath: "/tmp/s2.jsonl" }});
        sessionState.set("selected", "s2");
        view.replaceWith([{{ role: "user", text: "hello" }}], {{ liveCursor: "c3" }});
        await flush();
        const afterReadSwitch = posts.length;

        // 5. A catalog row that lags the switch keeps the switch's own cursor:
        //    the acknowledgement that lands later still names the tail the
        //    switch installed, never a reply that arrived after it.
        chat.scrollTop = 0;
        Object.assign(activeSlot, {{ key: "t3|/tmp/s3.jsonl", threadId: "t3", logPath: "/tmp/s3.jsonl" }});
        sessionState.set("selected", "s3");
        view.replaceWith([{{ role: "user", text: "opening" }}], {{ liveCursor: "c4" }});
        view.appendEvents([{{ role: "assistant", message_class: "final_response", text: "later" }}], {{ liveCursor: "c5" }});
        await flush();
        const beforeRow = posts.length;
        sessionCatalog.applySnapshot({{ latestSessions: [
          {{ session_id: "s1", thread_id: "t1", log_path: "/tmp/s1.jsonl", unread_count: 0 }},
          {{ session_id: "s2", thread_id: "t2", log_path: "/tmp/s2.jsonl", unread_count: 0 }},
          {{ session_id: "s3", thread_id: "t3", log_path: "/tmp/s3.jsonl", unread_count: 1 }},
        ] }});
        await flush();
        const afterLateRow = posts.slice(beforeRow);

        ack.dispose();
        process.stdout.write(JSON.stringify({{ afterSwitch, whileScrolledUp, afterBottom, afterReadSwitch, beforeRow, afterLateRow }}));
        """
    )
    out = _run_esm(script)
    assert out["afterSwitch"] == {
        "posts": [{"path": "/api/sessions/s1/read", "body": {"live_cursor": "c1"}}],
        "refreshes": 1,
        "atTail": False,
    }
    assert out["whileScrolledUp"] == 1
    assert out["afterBottom"] == {
        "posts": [
            {"path": "/api/sessions/s1/read", "body": {"live_cursor": "c1"}},
            {"path": "/api/sessions/s1/read", "body": {"live_cursor": "c2"}},
        ],
        "refreshes": 2,
        "atTail": True,
    }
    assert out["afterReadSwitch"] == 2
    assert out["beforeRow"] == 2
    assert out["afterLateRow"] == [{"path": "/api/sessions/s3/read", "body": {"live_cursor": "c4"}}]
