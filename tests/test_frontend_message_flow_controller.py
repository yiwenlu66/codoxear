from frontend_module_loader import module_path
import json
import subprocess
import tempfile
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_POLLING_JS = module_path("app_polling.js")
APP_TRANSCRIPT_JS = module_path("app_transcript.js")
APP_MESSAGE_FLOW_JS = module_path("app_message_flow.js")
APP_SESSION_CATALOG_JS = module_path("app_session_catalog.js")
APP_SESSION_STATE_JS = module_path("app_session_state.js")


def run_flow(body: str) -> dict:
    sources = [
        APP_POLLING_JS.read_text(encoding="utf-8"),
        APP_TRANSCRIPT_JS.read_text(encoding="utf-8"),
        APP_MESSAGE_FLOW_JS.read_text(encoding="utf-8"),
        APP_SESSION_CATALOG_JS.read_text(encoding="utf-8"),
        APP_SESSION_STATE_JS.read_text(encoding="utf-8"),
    ]
    script = textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{ window: {{}}, console, Date, URL, encodeURIComponent }};
        vm.createContext(ctx);
        {''.join(f'vm.runInContext({json.dumps(source)}, ctx);' for source in sources)}
        const noop = () => {{}};
        function harness(overrides = {{}}) {{
          const state = {{
            selected: "sid", generation: 1, disposed: false, turnOpen: false,
            active: {{ state: "bound", liveCursor: "c1", logPath: "/tmp/log" }},
            session: {{ session_id: "sid", agent_backend: "pi" }}, events: [],
            errors: [], stats: {{ thinking: 0, thinkingTokens: 0, tools: 0 }},
          }};
          const typingRowRuntime = {{
            snapshot: () => ({{ stats: state.stats }}), updateTypingStats: noop,
            updateSubagentGauge: noop, resetTypingStats: noop, updateActivityPeek: noop,
          }};
          const options = {{
            sessionState: (() => {{ const store = ctx.window.CodoxearSessionState.createSessionState({{ consoleError: () => {{}} }}); store.applyRuntime({{ selected: state.selected, turnOpen: state.turnOpen, sending: state.sending }}); return store; }})(),
            sessionCatalog: (() => {{ const catalog = ctx.window.CodoxearSessionCatalog.createSessionCatalog({{ consoleError: () => {{}} }}); catalog.set("latestSessions", [state.session]); return catalog; }})(),
            currentGeneration: () => state.generation,
            isAppDisposed: () => state.disposed, sessionLaunchFailed: () => false,
            api: async () => ({{ events: [], busy: false, queue_len: 0, token: null }}),
            resolveAppUrl: (path) => `http://example.test${{path}}`, handleAppAuthLoss: noop,
            refreshSessions: async () => [], openSession: async () => null, clearSelectedSessionAfterRemoval: noop,
            activeTranscriptSnapshot: () => ({{ ...state.active }}),
            updateSessionTranscriptSlot: () => ({{ ignoredStaleBound: false, current: {{ state: "bound" }} }}),
            renderPendingTranscriptSlot: noop, renderSessionTail: noop, applySessionRuntimeFromTail: noop,
            resetChatRenderState: noop, setAttachCount: noop,
            setLiveCursor: (cursor) => {{ state.active.liveCursor = cursor; }},
            appendEvent: (event) => state.events.push(event), appendTailSnapshotEvents: noop,
            setStatus: noop, setContext: noop, setTyping: noop, setSubagentsRunning: noop,
            updateSessionTitle: noop, initPageLimit: () => 60, typingRowRuntime,
            getCurrentRunning: () => false, setCurrentRunning: noop,
            getStagedAttachments: () => [], normalizedStagedAttachments: () => [],
            setSelectedSessionPendingAttachment: noop, syncSendButtonState: noop, syncAttachButtonState: noop,
            syncQueueSubmitState: noop, syncRecoveryUiForSession: noop, confirmAction: async () => false,
            setToast: (text) => state.errors.push(text), isTranscriptRenewalCommand: () => false,
            nextLocalEchoId: () => 1, renderedAtLiveTail: () => true, clearTranscriptDom: noop,
            attachTail: async () => false,
            clearRenderedTranscriptRange: noop, setOlderState: noop, getSessionTranscriptSlot: () => ({{ epoch: 1 }}),
            addPendingUser: noop, deleteTailCache: noop, beginTranscriptRenewal: noop, clearLiveCursor: noop,
            invalidateOlderLoad: noop, dropPendingUser: noop, removePendingUserRow: noop, hasPendingForSession: () => false, markPendingUserUnconfirmed: noop, restoreUndeliveredDraft: () => false,
            visibilityState: () => "visible", navigatorValue: () => ({{ onLine: true }}),
            EventSource: null, AbortController: null, setTimeout: () => 0, clearTimeout: noop,
            now: () => 1000, consoleWarn: noop, consoleError: noop, ...overrides,
          }};
          return {{ state, options, controller: ctx.window.CodoxearMessageFlow.createMessageFlowController(options) }};
        }}
        {body}
        """
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".js", encoding="utf-8") as script_file:
        script_file.write(script)
        script_file.flush()
        completed = subprocess.run(["node", script_file.name], check=True, capture_output=True, text=True)
    return json.loads(completed.stdout)


def test_commit_unknown_patch_updates_catalog_projection_without_imperative_render_relays() -> None:
    result = run_flow(
        """
        const projectionCalls = [];
        let test;
        test = harness({
          api: async () => { const error = new Error("unknown"); error.obj = { commit_unknown: true }; throw error; },
          refreshSessions: async () => [],
          setTimeout: () => 0,
        });
        test.options.sessionCatalog.subscribe("sessionIndex", () => {
          const session = test.options.sessionCatalog.get("sessionIndex").get("sid");
          projectionCalls.push({ unknown: session.commit_unknown_send, text: session.commit_unknown_send_text });
        });
        test.controller.sendText("possibly sent").then((sent) => process.stdout.write(JSON.stringify({
          sent,
          projectionCalls,
          session: test.options.sessionCatalog.get("sessionIndex").get("sid"),
          toast: test.state.errors[0],
        })));
        """
    )
    assert result["sent"] is False
    assert result["projectionCalls"] == [{"unknown": True, "text": "possibly sent"}]
    assert result["session"]["commit_unknown_send"] is True
    assert result["session"]["commit_unknown_send_text"] == "possibly sent"
    assert result["toast"] == "sending..."


def test_poll_generation_prevents_stale_tick_from_scheduling_another_poll() -> None:
    result = run_flow(
        """
        const timers = [];
        const test = harness({
          setTimeout: (callback, delay) => { const timer = { callback, delay, cleared: false }; timers.push(timer); return timer; },
          clearTimeout: (timer) => { timer.cleared = true; },
          api: async () => { test.state.generation = 2; return { live_cursor: "c2", events: [], busy: false, queue_len: 0, token: null }; },
        });
        test.controller.kickPoll(0);
        Promise.resolve(timers[0].callback()).then(() => process.stdout.write(JSON.stringify({
          timerCount: timers.length, firstDelay: timers[0].delay, staleTimerCleared: timers[0].cleared,
        })));
        """
    )
    assert result == {"timerCount": 1, "firstDelay": 0, "staleTimerCleared": False}


def test_aborted_tail_request_is_distinguished_from_poll_failure() -> None:
    result = run_flow(
        """
        class AbortController { constructor() { this.signal = { aborted: false }; } abort() { this.signal.aborted = true; } }
        const test = harness({ AbortController });
        const request = test.controller.beginOpenSessionTailRequest("sid", 1);
        test.controller.abortOpenSessionTailRequest();
        process.stdout.write(JSON.stringify({
          aborted: request.signal.aborted,
          recognized: test.controller.isOpenSessionTailAbortError(request, { name: "AbortError" }),
          errorStreak: test.controller.snapshot().messagePollErrorStreak,
        }));
        """
    )
    assert result == {"aborted": True, "recognized": True, "errorStreak": 0}



def test_visibility_resume_reuses_inflight_sse_without_a_fallback_poll() -> None:
    result = run_flow(
        """
        const sources = [];
        const timers = [];
        class FakeEventSource {
          constructor(url) { this.url = url; this.listeners = {}; sources.push(this); }
          addEventListener(type, listener) { this.listeners[type] = listener; }
          close() { this.closed = true; }
        }
        const test = harness({
          EventSource: FakeEventSource,
          setTimeout: (callback, delay) => { const timer = { callback, delay }; timers.push(timer); return timer; },
          clearTimeout: noop,
        });
        const opened = test.controller.openMessageEventSource("sid", 1);
        test.controller.resumeLiveDelivery();
        process.stdout.write(JSON.stringify({ opened, streams: sources.length, fallbackTimers: timers.length, snapshot: test.controller.snapshot() }));
        """
    )
    assert result["opened"] is True
    assert result["streams"] == 1
    assert result["fallbackTimers"] == 0
    assert result["snapshot"]["hasEventSource"] is True
    assert result["snapshot"]["messageSseOpen"] is False


def test_sse_reconnect_waits_until_document_is_visible() -> None:
    result = run_flow(
        """
        const sources = [];
        const timers = [];
        let visibility = "visible";
        class FakeEventSource {
          constructor(url) { this.url = url; this.listeners = {}; sources.push(this); }
          addEventListener(type, listener) { this.listeners[type] = listener; }
          close() { this.closed = true; }
        }
        const test = harness({
          visibilityState: () => visibility, EventSource: FakeEventSource,
          setTimeout: (callback, delay) => { const timer = { callback, delay }; timers.push(timer); return timer; },
          clearTimeout: noop,
        });
        test.controller.openMessageEventSource("sid", 1);
        sources[0].onopen();
        sources[0].listeners.error();
        const retry = timers.find((timer) => timer.delay === 6000);
        visibility = "hidden";
        retry.callback();
        const afterHiddenRetry = sources.length;
        visibility = "visible";
        test.controller.resumeLiveDelivery();
        process.stdout.write(JSON.stringify({
          retryDelay: retry.delay, afterHiddenRetry, afterVisibleResume: sources.length,
        }));
        """
    )
    assert result == {"retryDelay": 6000, "afterHiddenRetry": 1, "afterVisibleResume": 2}


def test_send_blocked_while_attachment_upload_in_flight() -> None:
    result = run_flow(
        """
        const apiCalls = [];
        const test = harness({
          hasPendingUploads: () => true,
          api: async (path) => { apiCalls.push(path); return { events: [], busy: false, queue_len: 0, token: null }; },
        });
        test.controller.sendText("hello").then((sent) => process.stdout.write(JSON.stringify({
          sent,
          apiCalls,
          toast: test.state.errors[0],
          sending: test.options.sessionState.get("sending") === true,
        })));
        """
    )
    assert result["sent"] is False
    assert result["apiCalls"] == []
    assert result["toast"] == "wait for the attachment upload to finish"
    assert result["sending"] is not True


def test_pending_attachment_conflict_recovers_from_the_authoritative_list() -> None:
    """A send that 409s on a hidden staged attachment must heal, not dead-end.

    The page counted zero staged files while the server held one, so the only
    path back is to read the server's list, show the chips, and let the user
    decide. The composer text survives every branch.
    """
    result = run_flow(
        """
        const events = [];
        const test = harness({
          api: async (path) => {
            events.push(["api", path]);
            if (path.endsWith("/send")) {
              const error = new Error("send the pending attachment explicitly before submitting other text");
              error.status = 409;
              error.obj = { error: "send the pending attachment explicitly before submitting other text" };
              throw error;
            }
            return { ok: true, attachments: [{ id: "att-9", display_name: "photo.jpg", size: 12, created_ts: 1 }],
              pending_attachment: true, attachments_revision: 4 };
          },
          recoverAttachments: async (sessionId) => {
            events.push(["recover", sessionId]);
            test.options.sessionCatalog.patchSession(sessionId, { attachments_revision: 4, pending_attachment: true,
              staged_attachments: [{ id: "att-9", display_name: "photo.jpg", size: 12, created_ts: 1 }] });
            return [{ id: "att-9", display_name: "photo.jpg", size: 12, created_ts: 1 }];
          },
          discardAttachments: async (sessionId) => { events.push(["discard", sessionId]); return []; },
          chooseAction: async (dialog) => { events.push(["choose", dialog.confirmText, dialog.alternateText, dialog.cancelText]); return "cancel"; },
          setToast: (text) => test.state.errors.push(text),
        });
        test.controller.sendText("what is this chip?").then((sent) => process.stdout.write(JSON.stringify({
          sent, events, toasts: test.state.errors,
          row: { revision: test.options.sessionCatalog.get("sessionIndex").get("sid").attachments_revision,
            pending: test.options.sessionCatalog.get("sessionIndex").get("sid").pending_attachment },
        })));
        """
    )
    assert result["sent"] is False
    assert ["recover", "sid"] in result["events"]
    assert ["choose", "Send with attachment", "Discard attachment", "Cancel"] in result["events"]
    # The authoritative list is installed even though the browser counted zero.
    assert result["row"] == {"revision": 4, "pending": True}
    assert any("staged: photo.jpg" in toast for toast in result["toasts"])


def test_pending_attachment_conflict_send_choice_retries_with_the_attachment() -> None:
    result = run_flow(
        """
        const sends = [];
        // The divergence: this page holds no staged file while the server does.
        let staged = [];
        const test = harness({
          api: async (path, options) => {
            if (path.endsWith("/send")) {
              sends.push(options.body);
              if (sends.length === 1) {
                const error = new Error("send the pending attachment explicitly before submitting other text");
                error.status = 409;
                error.obj = { error: "send the pending attachment explicitly before submitting other text" };
                throw error;
              }
              return { ok: true, queued: false, queue_len: 0, attachments: [], pending_attachment: false, attachments_revision: 5 };
            }
            return { ok: true, attachments: [{ id: "att-9", display_name: "photo.jpg", size: 12, created_ts: 1 }],
              pending_attachment: true, attachments_revision: 4 };
          },
          // Recovery is what installs the chip: the local list grows with the
          // catalog, exactly as the attachments controller does.
          recoverAttachments: async () => {
            staged = [{ id: "att-9", display_name: "photo.jpg", size: 12, created_ts: 1 }];
            test.options.sessionCatalog.patchSession("sid", { attachments_revision: 4, pending_attachment: true,
              staged_attachments: staged });
            return staged;
          },
          discardAttachments: async () => [],
          chooseAction: async () => "confirm",
          getStagedAttachments: () => staged,
          normalizedStagedAttachments: (list) => (list || []).filter((item) => item && item.id),
          setToast: (text) => test.state.errors.push(text),
        });
        test.controller.sendText("what is this chip?").then((sent) => process.stdout.write(JSON.stringify({
          sent, sends, toasts: test.state.errors,
        })));
        """
    )
    assert result["sent"] is True
    assert [body["allow_pending_attachment"] for body in result["sends"]] == [False, True]
    assert [body["text"] for body in result["sends"]] == ["what is this chip?", "what is this chip?"]


def test_pending_attachment_conflict_discard_keeps_the_text_and_sends_nothing() -> None:
    result = run_flow(
        """
        const events = [];
        const test = harness({
          api: async (path) => {
            if (path.endsWith("/send")) {
              const error = new Error("send the pending attachment explicitly before submitting other text");
              error.status = 409;
              error.obj = { error: "send the pending attachment explicitly before submitting other text" };
              throw error;
            }
            return { ok: true, attachments: [{ id: "att-9", display_name: "photo.jpg", size: 12, created_ts: 1 }],
              pending_attachment: true, attachments_revision: 4 };
          },
          recoverAttachments: async () => {
            test.options.sessionCatalog.patchSession("sid", { attachments_revision: 4, pending_attachment: true,
              staged_attachments: [{ id: "att-9", display_name: "photo.jpg", size: 12, created_ts: 1 }] });
            return [{ id: "att-9", display_name: "photo.jpg", size: 12, created_ts: 1 }];
          },
          discardAttachments: async (sessionId) => {
            events.push(["discard", sessionId]);
            test.options.sessionCatalog.patchSession(sessionId, { attachments_revision: 5, pending_attachment: false, staged_attachments: [] });
            return [];
          },
          chooseAction: async () => "alternate",
          setToast: (text) => test.state.errors.push(text),
        });
        test.controller.sendText("keep me").then((sent) => process.stdout.write(JSON.stringify({
          sent, events, toasts: test.state.errors,
          row: { revision: test.options.sessionCatalog.get("sessionIndex").get("sid").attachments_revision,
            pending: test.options.sessionCatalog.get("sessionIndex").get("sid").pending_attachment },
        })));
        """
    )
    assert result["sent"] is False
    assert result["events"] == [["discard", "sid"]]
    assert result["row"] == {"revision": 5, "pending": False}
    assert any("your text is still in the composer" in toast for toast in result["toasts"])
