from __future__ import annotations
from frontend_module_loader import module_path

import json
import os
import subprocess
import tempfile
import textwrap
from pathlib import Path

from codoxear.rollout_chat_batch import _extract_chat_events
from codoxear.session_listing import build_active_session_rows_snapshot
from codoxear.session_model import Session
from codoxear.session_store import SessionStore, SessionStorePaths


ROOT = Path(__file__).resolve().parents[1]
APP_SESSIONS_JS = module_path("app_sessions.js")
APP_TRANSCRIPT_JS = module_path("app_transcript.js")
APP_TRANSCRIPT_RENDER_JS = module_path("app_transcript_render.js")
APP_MESSAGE_FLOW_JS = module_path("app_message_flow.js")
APP_SESSION_CATALOG_JS = module_path("app_session_catalog.js")
APP_SESSION_STATE_JS = module_path("app_session_state.js")
CC_SESSION_ID = "11111111-2222-3333-4444-555555555555"


def _store(tmp_path: Path) -> SessionStore:
    return SessionStore(
        paths=SessionStorePaths(
            aliases=tmp_path / "aliases.json",
            sidebar_meta=tmp_path / "sidebar.json",
            hidden_sessions=tmp_path / "hidden.json",
            files=tmp_path / "files.json",
            queues=tmp_path / "queues.json",
            pending_attachments=tmp_path / "pending.json",
            commit_unknown_sends=tmp_path / "unknown.json",
            recent_cwds=tmp_path / "recent.json",
            unattended=tmp_path / "unattended.json",
        ),
        file_history_max=5,
        recent_cwd_max=5,
        unattended_default_idle_minutes=5,
        unattended_default_max_injections=10,
        clean_alias=lambda value: value if isinstance(value, str) else "",
        clean_priority_offset=lambda value: float(value or 0.0),
        clean_snooze_until=lambda value: float(value) if value not in (None, "", 0) else None,
        clean_dependency_session_id=lambda value: value.strip() if isinstance(value, str) and value.strip() else None,
        clean_recent_cwd=lambda value: value.strip() if isinstance(value, str) and value.strip() else None,
        clean_commit_unknown_send_record=lambda value: value if isinstance(value, dict) else None,
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _run_surface_projection(rows: list[dict]) -> dict:
    sessions_source = APP_SESSIONS_JS.read_text(encoding="utf-8")
    transcript_source = APP_TRANSCRIPT_JS.read_text(encoding="utf-8")
    transcript_render_source = APP_TRANSCRIPT_RENDER_JS.read_text(encoding="utf-8")
    message_flow_source = APP_MESSAGE_FLOW_JS.read_text(encoding="utf-8")
    session_state_source = APP_SESSION_STATE_JS.read_text(encoding="utf-8")
    catalog_source = APP_SESSION_CATALOG_JS.read_text(encoding="utf-8")
    script = textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{
          window: {{
            CodoxearPolling: {{
              messagePollDelayMs: () => 1000,
              normalizeMessagePollKickDelay: ({{ requested }}) => requested,
              browserOffline: () => false,
            }},
          }},
        }};
        vm.createContext(ctx);
        vm.runInContext({json.dumps(transcript_source)}, ctx);
        vm.runInContext({json.dumps(transcript_render_source)}, ctx);
        vm.runInContext({json.dumps(message_flow_source)}, ctx);
        vm.runInContext({json.dumps(session_state_source)}, ctx);
        vm.runInContext({json.dumps(catalog_source)}, ctx);
        vm.runInContext({json.dumps(sessions_source)}, ctx);

        function node(attrs = {{}}, children = []) {{
          const out = {{ ...attrs, children: [], dataset: {{}}, style: {{}}, isConnected: false, parentNode: null, parentElement: null }};
          out.classList = {{ add: (name) => {{ out.class = `${{out.class || ""}} ${{name}}`.trim(); }}, remove: () => {{}} }};
          out.appendChild = (child) => {{
            if (!child) return child;
            out.children.push(child);
            child.parentNode = out;
            child.parentElement = out;
            return child;
          }};
          out.insertBefore = (child, before) => {{
            if (!child) return child;
            const index = out.children.indexOf(before);
            if (index < 0) return out.appendChild(child);
            out.children.splice(index, 0, child);
            child.parentNode = out;
            child.parentElement = out;
            child.isConnected = true;
            return child;
          }};
          out.remove = () => {{
            out.isConnected = false;
            if (out.parentNode) out.parentNode.children = out.parentNode.children.filter((child) => child !== out);
            out.parentNode = null;
            out.parentElement = null;
          }};
          out.addEventListener = () => {{}};
          out.getBoundingClientRect = () => ({{ top: 0, bottom: 0, left: 0, right: 0, width: 0, height: 0 }});
          Object.defineProperty(out, "childElementCount", {{ get: () => out.children.length }});
          Object.defineProperty(out, "innerHTML", {{ set: () => {{ out.children = []; }} }});
          let textValue = "";
          Object.defineProperty(out, "textContent", {{ get: () => textValue, set: (value) => {{ textValue = String(value); if (value === "") out.children = []; }} }});
          for (const child of children) out.appendChild(child);
          return out;
        }}

        const rows = {json.dumps(rows)};
        const wrap = node();
        const empty = node();
        const sidebarSessionState = {{ get: () => null, subscribe: () => () => true }};
        const sidebar = ctx.window.CodoxearSessions.createSessionsController({{
          sessionState: sidebarSessionState, sessionsWrap: wrap,
          sidebarEmptyHint: empty,
          el: (_tag, attrs, children) => node(attrs, children),
          iconSvg: () => "",
          sidebarRenderSignature: () => "reconciliation",
          sidebarSessionEntries: (sessions) => sessions.map((session) => ({{ type: "session", session }})),
          sessionDisplayName: (session) => session.session_id,
          sessionLaunchFailed: () => false,
          sessionLaunchPending: () => false,
          redactedLaunchErrorText: () => "",
          fmtRelativeAge: () => "now",
          sidebarEffortCode: () => "",
          sidebarModelText: () => "",
          baseName: () => "repo",
          sessionIsFast: () => false,
          agentBackendLogoPath: () => "",
          agentBackendDisplayName: () => "backend",
          sessionAgentBackend: (session) => session.agent_backend,
          sessionLaunchIcon: () => "",
          sessionLaunchLabel: () => "",
          confirmAction: async () => false,
          api: async () => ({{}}),
          clearDeletedSessionClientState: () => {{}},
          refreshSessions: async () => [],
          setToast: () => {{}},
          openEditSession: () => {{}},
          duplicateSession: async () => {{}},
          selectSession: async () => {{}},
          setSidebarOpen: () => {{}},
          now: () => 1000,
          performanceNow: () => 0,
        }});
        sidebar.renderSessions(rows, {{ selectedId: "", swipeActions: false }});

        function findText(current, className, found = []) {{
          if (current && current.class === className) found.push(current.text);
          for (const child of (current && current.children) || []) findText(child, className, found);
          return found;
        }}

        const subagentCounts = [];
        const gaugeUpdates = [];
        const subagentDetailUpdates = [];
        const quietRows = [];
        const inlineDetails = [];
        for (const row of rows) {{
          const root = node();
          const bottom = node();
          root.appendChild(bottom);
          bottom.isConnected = true;
          const concreteTypingRuntime = ctx.window.CodoxearTranscript.createTypingRowRuntime({{
            root,
            bottomSentinel: bottom,
            el: (_tag, attrs, children) => node(attrs, children),
            shouldAutoScroll: () => false,
            scheduleScrollToBottom: () => {{}},
          }});
          const typingRowRuntime = {{
            snapshot: concreteTypingRuntime.snapshot,
            updateTypingStats: concreteTypingRuntime.updateTypingStats,
            resetTypingStats: concreteTypingRuntime.resetTypingStats,
            updateActivityPeek: concreteTypingRuntime.updateActivityPeek,
            setVisible: concreteTypingRuntime.setVisible,
            setSubagentVisible: concreteTypingRuntime.setSubagentVisible,
            updateSubagentGauge: (count) => {{
              gaugeUpdates.push(count);
              return concreteTypingRuntime.updateSubagentGauge(count);
            }},
            updateSubagentDetails: (details) => {{
              subagentDetailUpdates.push(Array.isArray(details) ? details.map((detail) => detail && detail.role || null) : []);
              return concreteTypingRuntime.updateSubagentDetails(details);
            }},
          }};
          const noop = () => {{}};
          const sessionState = ctx.window.CodoxearSessionState.createSessionState({{ consoleError: noop }});
          sessionState.subscribe("subagentsRunning", (count) => subagentCounts.push(count));
          const projection = ctx.window.CodoxearTranscriptRender.createTypingRowStoreProjection({{ sessionState, typingRowRuntime }});
          const sessionCatalog = ctx.window.CodoxearSessionCatalog.createSessionCatalog({{ consoleError: noop }});
          sessionCatalog.set("latestSessions", [{{ ...row, session_id: row.session_id || "sid" }}]);
          const flow = ctx.window.CodoxearMessageFlow.createMessageFlowController({{
            sessionState, sessionCatalog,
            getSelected: () => "sid", currentGeneration: () => 1, isAppDisposed: () => false,
            getTurnOpen: () => false, setTurnOpen: noop,
            sessionLaunchFailed: () => false, api: async () => ({{}}), resolveAppUrl: (path) => path,
            handleAppAuthLoss: noop, refreshSessions: async () => [], openSession: async () => null,
            clearSelectedSessionAfterRemoval: noop,
            activeTranscriptSnapshot: () => ({{ state: "bound", liveCursor: "cursor", logPath: "/tmp/log" }}),
            updateSessionTranscriptSlot: () => ({{ ignoredStaleBound: false, current: {{ state: "bound" }} }}),
            renderPendingTranscriptSlot: noop, renderSessionTail: noop, applySessionRuntimeFromTail: noop,
            resetChatRenderState: noop, setAttachCount: noop, setLiveCursor: noop,
            appendEvent: noop, appendTailSnapshotEvents: noop, setStatus: noop, setContext: noop, setTyping: noop,
            setSubagentsRunning: (count) => subagentCounts.push(count),
            updateSessionTitle: noop, initPageLimit: () => 60, typingRowRuntime,
            getSending: () => false, setSending: noop, getCurrentRunning: () => false, setCurrentRunning: noop,
            getStagedAttachments: () => [], normalizedStagedAttachments: () => [], setSelectedSessionPendingAttachment: noop,
            syncSendButtonState: noop, syncAttachButtonState: noop, syncQueueSubmitState: noop, syncRecoveryUiForSession: noop,
            confirmAction: async () => false, setToast: noop, isTranscriptRenewalCommand: () => false,
            nextLocalEchoId: () => 1, renderedAtLiveTail: () => true, clearTranscriptDom: noop,
            attachTail: async () => false,
            clearRenderedTranscriptRange: noop, setOlderState: noop, getSessionTranscriptSlot: () => ({{ epoch: 0 }}),
            addPendingUser: noop, deleteTailCache: noop, beginTranscriptRenewal: noop, clearLiveCursor: noop,
            invalidateOlderLoad: noop, dropPendingUser: noop, removePendingUserRow: noop, hasPendingForSession: () => false, markPendingUserUnconfirmed: noop, restoreUndeliveredDraft: () => false,
            visibilityState: () => "hidden", navigatorValue: () => ({{ onLine: true }}), EventSource: null,
            AbortController: null, setTimeout: () => 0, clearTimeout: noop, now: () => 0,
            consoleWarn: noop, consoleError: noop,
          }});
          flow.updateTypingStatsFromSession(row);
          quietRows.push(root.children[0].children[0].children[0].children[1].textContent);
          inlineDetails.push(findText(root, "subagentDetailLine"));
          projection.dispose();
        }}
        process.stdout.write(JSON.stringify({{
          sidebarMarkers: findText(wrap, "muted subagentMarker"),
          subagentCounts,
          quietRows,
          inlineDetails,
          gaugeUpdates,
          subagentDetailUpdates,
        }}));
        """
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".js", encoding="utf-8") as file:
        file.write(script)
        file.flush()
        proc = subprocess.run(["node", file.name], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_subagent_indicator_reconciles_pi_source_to_every_surface(tmp_path: Path, monkeypatch) -> None:
    pi_root = tmp_path / "pi-runs"
    pi_log = tmp_path / "pi-parent.jsonl"
    pi_notice = {
        "type": "custom_message",
        "customType": "subagent_control_notice",
        "id": "pi-progress-1",
        "timestamp": "2026-08-05T00:00:00Z",
        "content": "Subagent progress update: executor\nRun: pi-live\nUPDATE: inspecting",
    }
    pi_log.write_text(json.dumps(pi_notice) + "\n", encoding="utf-8")
    pi_status = pi_root / "pi-live" / "status.json"
    pi_status.parent.mkdir(parents=True)
    pi_status.write_text(
        json.dumps({"runId": "pi-live", "sessionId": str(pi_log), "state": "running", "startedAt": 1, "pid": os.getpid(), "agent": "executor"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("CODEX_WEB_SUBAGENT_RUNS_ROOT", str(pi_root))

    pi_events, _meta, _flags, _diagnostics = _extract_chat_events(_read_jsonl(pi_log))
    assert pi_events == []
    sessions = [Session("pi", "pi-parent", os.getpid(), 1, "pi", True, 1.0, "/repo", pi_log, tmp_path / "pi.sock")]
    snapshot = build_active_session_rows_snapshot(
        sessions=sessions,
        queues={},
        unattended={},
        aliases={},
        store=_store(tmp_path),
        now_ts=10.0,
        unattended_default_idle_minutes=5,
        unattended_default_max_injections=10,
        clean_unattended_cooldown_minutes=lambda value: int(value),
        clean_unattended_remaining_injections=lambda value, *, allow_zero=False: int(value),
        provider_choice_for_settings=lambda **_kwargs: "",
        resolve_session_cwd=lambda _cwd: Path("/repo"),
        priority_half_life_seconds=100.0,
        priority_bucket_seconds=10.0,
    )
    [row] = snapshot.rows
    assert (row["agent_backend"], row["subagents_running"]) == ("pi", 1)

    surfaces = _run_surface_projection([{key: value for key, value in row.items() if not key.startswith("_")}])
    assert surfaces == {
        "sidebarMarkers": ["▸1"],
        "subagentCounts": [1],
        "quietRows": ["▸1 subagent working"],
        "inlineDetails": [["executor"]],
        "gaugeUpdates": [0, 1],
        "subagentDetailUpdates": [[], ["executor"]],
    }
