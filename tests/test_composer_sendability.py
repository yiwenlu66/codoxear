"""Behavioral coverage for the focused composer, attachment, and queue controllers.

Each assertion runs the shipped controller source in a Node VM.  The harness
models the browser nodes and controller boundaries, so the tests observe button
state and delivery decisions instead of asserting implementation text.
"""

from __future__ import annotations
from frontend_module_loader import module_path

import json
import subprocess
import textwrap
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
COMPOSER_SOURCE = (module_path("app_composer.js")).read_text(encoding="utf-8")
ATTACHMENTS_SOURCE = (module_path("app_attachments.js")).read_text(encoding="utf-8")
QUEUE_SOURCE = (module_path("app_queue.js")).read_text(encoding="utf-8")
MODAL_SOURCE = (module_path("app_modal.js")).read_text(encoding="utf-8")
SESSION_HELPERS_SOURCE = (module_path("app_session_helpers.js")).read_text(encoding="utf-8")
SESSION_CATALOG_SOURCE = (module_path("app_session_catalog.js")).read_text(encoding="utf-8")
SESSION_STATE_SOURCE = (module_path("app_session_state.js")).read_text(encoding="utf-8")


def run_controller_harness() -> dict[str, Any]:
    script = "(async () => {\n" + textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{
          HTMLElement: function HTMLElement() {{}},
          Event: function Event(type, options) {{ this.type = type; this.options = options; }},
          Uint8Array,
          console,
          document: {{ activeElement: null, querySelector: () => null, documentElement: {{}}, body: {{}}, createElement: (tag) => node({{ tagName: String(tag).toUpperCase() }}) }},
          window: {{ innerWidth: 1200, innerHeight: 800, addEventListener() {{}}, removeEventListener() {{}} }},
        }};
        vm.createContext(ctx);
        vm.runInContext({json.dumps(MODAL_SOURCE)}, ctx, {{ filename: "app_modal.js" }});
        vm.runInContext({json.dumps(SESSION_HELPERS_SOURCE)}, ctx, {{ filename: "app_session_helpers.js" }});
        vm.runInContext({json.dumps(SESSION_STATE_SOURCE)}, ctx, {{ filename: "app_session_state.js" }});
        vm.runInContext({json.dumps(SESSION_CATALOG_SOURCE)}, ctx, {{ filename: "app_session_catalog.js" }});
        vm.runInContext({json.dumps(COMPOSER_SOURCE)}, ctx, {{ filename: "app_composer.js" }});
        vm.runInContext({json.dumps(ATTACHMENTS_SOURCE)}, ctx, {{ filename: "app_attachments.js" }});
        vm.runInContext({json.dumps(QUEUE_SOURCE)}, ctx, {{ filename: "app_queue.js" }});

        function node(extra = {{}}) {{
          const listeners = new Map();
          const classes = new Set();
          return {{
            style: {{}}, value: "", textContent: "", title: "", disabled: false,
            scrollHeight: 32, selectionStart: 0, selectionEnd: 0, children: [], attrs: {{}}, files: [],
            classList: {{
              toggle(name, enabled) {{ if (enabled) classes.add(name); else classes.delete(name); }},
              add(name) {{ classes.add(name); }}, remove(name) {{ classes.delete(name); }},
            }},
            addEventListener(type, handler) {{ listeners.set(type, handler); }},
            removeEventListener(type) {{ listeners.delete(type); }},
            emit(type, event = {{}}) {{ return listeners.get(type)?.(event); }},
            setAttribute(name, value) {{ this.attrs[name] = String(value); }},
            getAttribute(name) {{ return this.attrs[name]; }},
            removeAttribute(name) {{ delete this.attrs[name]; }},
            appendChild(child) {{ this.children.push(child); return child; }},
            dispatchEvent(event) {{ return this.emit(event.type, event); }},
            click() {{ this.clicked = true; }},
            focus() {{}}, blur() {{}},
            set innerHTML(value) {{ this.children = []; }}, get innerHTML() {{ return ""; }},
            ...extra,
          }};
        }}
        const noop = () => {{}};

        function composerHarness({{ running = false, attachments = [], catalogAttachments = [], slashCommands = null, restateStore = undefined }} = {{}}) {{
          let submitCount = 0;
          const form = node({{ requestSubmit: () => {{ submitCount += 1; }} }});
          const textarea = node();
          const sendBtn = node();
          const sendChoiceLaterBtn = node();
          const modelPicker = node();
          const calls = [];
          const sessionState = ctx.window.CodoxearSessionState.createSessionState({{ consoleError: noop }});
          sessionState.applyRuntime({{ selected: "sid", running }});
          const sessionCatalog = ctx.window.CodoxearSessionCatalog.createSessionCatalog({{ consoleError: noop }});
          const sessionRow = {{ session_id: "sid", launch_state: "ready", staged_attachments: catalogAttachments }};
          if (slashCommands) sessionRow.slash_commands = slashCommands;
          sessionCatalog.set("latestSessions", [sessionRow]);
          const controller = ctx.window.CodoxearComposer.createComposerController({{
            form, textarea, msgPh: node(), sendBtn, sendChoice: node(), sendChoiceBackdrop: node(),
            sendChoiceNowBtn: node(), sendChoiceLaterBtn, sendChoiceCancelBtn: node(),
            sessionCatalog,
            restateStore,
            sessionLaunchFailed: () => false, sessionState,
            getStagedAttachments: () => attachments, api: async () => ({{}}), setToast: noop,
            setPollFastUntilMs: noop, kickPoll: noop,
            sendText: async (text) => {{ calls.push(["send", text]); return true; }},
            enqueueComposerText: async (text) => {{ calls.push(["queue", text]); return true; }},
            prepareModalOpen: noop, afterModalVisibilityChanged: noop, restoreModalFocus: noop,
            storageGetItem: () => null, storageSetItem: noop, storageRemoveItem: noop,
            requestFrame: (callback) => callback(), getComputedStyle: () => ({{ minHeight: "32px" }}),
            activeElement: () => null, isHTMLElement: () => false,
            modelPicker,
          }});
          return {{ form, textarea, sendBtn, sendChoiceLaterBtn, calls, controller, modelPicker, submitCount: () => submitCount }};
        }}

        const empty = composerHarness();
        await empty.form.onsubmit({{ preventDefault: noop }});

        const text = composerHarness();
        text.textarea.value = "send this";
        text.textarea.emit("input");
        await text.form.onsubmit({{ preventDefault: noop }});

        const attachmentOnly = composerHarness({{ attachments: [{{ id: "a1" }}] }});
        await attachmentOnly.form.onsubmit({{ preventDefault: noop }});

        const catalogAttachmentOnly = composerHarness({{ catalogAttachments: [{{ id: "a1" }}] }});
        await catalogAttachmentOnly.form.onsubmit({{ preventDefault: noop }});

        // A staged restate block is content of its own: the tip quotes the last
        // request and the message is that block, so an empty draft must submit.
        const stagedBlock = {{ requestText: "make the tail fast" }};
        const restateOnly = composerHarness({{ restateStore: {{ get: (id) => (id === "sid" ? stagedBlock : null) }} }});
        await restateOnly.form.onsubmit({{ preventDefault: noop }});

        // The block belongs to its session: it cannot submit another one.
        const restateOtherSession = composerHarness({{ restateStore: {{ get: () => null }} }});
        await restateOtherSession.form.onsubmit({{ preventDefault: noop }});

        const queuedWithAttachment = composerHarness({{ running: true, catalogAttachments: [{{ id: "a1" }}] }});
        await queuedWithAttachment.form.onsubmit({{ preventDefault: noop }});

        const attachBtn = node();
        const attachmentSessionState = ctx.window.CodoxearSessionState.createSessionState({{ consoleError: noop }});
        attachmentSessionState.set("selected", "sid");
        const attachmentSessionCatalog = ctx.window.CodoxearSessionCatalog.createSessionCatalog({{ consoleError: noop }});
        attachmentSessionCatalog.set("latestSessions", [{{ session_id: "sid", launch_state: "ready" }}]);
        const attachmentController = ctx.window.CodoxearAttachments.createAttachmentsController({{
          attachBtn, imgInput: node(), composer: node(), textarea: node(), sessionState: attachmentSessionState,
          sessionCatalog: attachmentSessionCatalog, sessionLaunchFailed: () => false,
          sessionHasUnknownSend: () => false, sessionIsOrphanRecovery: () => false,
          sessionHasOrphanQueueRecovery: () => false, api: async () => ({{}}), setToast: noop,
          handleAppAuthLoss: noop, refreshSessions: async () => {{}}, setPollFastUntilMs: noop, kickPoll: noop,
          resizeComposer: noop, getTray: () => node(), el: () => node(), fmtBytes: (n) => `${{n}} B`,
          safeAttachmentStem: (name) => name, isLikelyHeic: () => false, looksLikeImage: () => false,
          b64FromBytes: () => "", dataTransferHasFiles: () => false,
          extractFilesFromClipboardData: () => [], extractFilesFromDropData: () => [],
          addEventListener: (target, type, handler) => target.addEventListener(type, handler), uploadMaxBytes: 1024,
        }});
        attachmentController.setStagedAttachments([{{ id: "a1", display_name: "report.txt" }}]);
        attachmentController.syncAttachButtonState();

        const queueBtn = node();
        const queueSessionCatalog = ctx.window.CodoxearSessionCatalog.createSessionCatalog({{ consoleError: noop }});
        queueSessionCatalog.set("latestSessions", [{{ session_id: "sid", launch_state: "ready", queue_len: 0 }}]);
        const queueController = ctx.window.CodoxearQueue.createQueueController({{
          queueBackdrop: node(), queueCloseBtn: node(), queueList: node(), queueEmpty: node(), queueViewer: node(), queueBtn,
          sessionState: (() => {{ const store = ctx.window.CodoxearSessionState.createSessionState({{ consoleError: noop }}); store.set("selected", "sid"); return store; }})(),
          sessionCatalog: queueSessionCatalog,
          isAppDisposed: () => false, api: async () => ({{}}), setToast: noop, clearCommitUnknownSend: async () => {{}},
          refreshSessions: async () => {{}}, updateQueueBadge: noop,
          kickPoll: noop, setPollFastUntilMs: noop, handleAppAuthLoss: noop,
          prepareModalOpen: noop, afterModalVisibilityChanged: noop, el: () => node(), iconSvg: () => "",
          recoveryPanelFocusFallback: () => null, confirmAction: async () => true,
          requestFrame: (callback) => callback(), setTimeout: () => 0, clearTimeout: noop,
        }});
        queueController.syncQueueSubmitState();

        const slash = composerHarness({{ slashCommands: [
          {{ name: "reload", description: "Reload the session" }},
          {{ name: "new", description: "Start a new session" }},
        ] }});
        slash.textarea.value = "/reload";
        slash.textarea.emit("input");
        const slashPickerOpen = slash.modelPicker.style.display === "block";
        const keyEvent = (init) => ({{
          key: "Enter", isComposing: false, prevented: false,
          preventDefault() {{ this.prevented = true; }},
          ...init,
        }});
        const metaEnter = keyEvent({{ metaKey: true }});
        slash.textarea.emit("keydown", metaEnter);
        const metaEnterSubmitted = slash.submitCount();
        const metaEnterValue = slash.textarea.value;
        const ctrlEnter = keyEvent({{ ctrlKey: true }});
        slash.textarea.emit("keydown", ctrlEnter);
        const ctrlEnterSubmitted = slash.submitCount();
        const shiftEnter = keyEvent({{ shiftKey: true }});
        slash.textarea.emit("keydown", shiftEnter);
        const shiftEnterSubmitted = slash.submitCount();
        const bareEnter = keyEvent({{}});
        slash.textarea.emit("keydown", bareEnter);
        const bareEnterValue = slash.textarea.value;
        const bareEnterPickerClosed = slash.modelPicker.style.display === "none";

        process.stdout.write(JSON.stringify({{
          empty: {{ disabled: empty.sendBtn.disabled, calls: empty.calls }},
          text: {{ disabled: text.sendBtn.disabled, calls: text.calls }},
          queuedWithAttachment: {{ queueDisabled: queuedWithAttachment.sendChoiceLaterBtn.disabled }},
          attachmentOnly: {{ disabled: attachmentOnly.sendBtn.disabled, calls: attachmentOnly.calls }},
          catalogAttachmentOnly: {{ disabled: catalogAttachmentOnly.sendBtn.disabled, calls: catalogAttachmentOnly.calls }},
          restateOnly: {{ disabled: restateOnly.sendBtn.disabled, calls: restateOnly.calls }},
          restateOtherSession: {{ disabled: restateOtherSession.sendBtn.disabled, calls: restateOtherSession.calls }},
          stagedAttachment: {{ attachDisabled: attachBtn.disabled }},
          emptyQueue: {{ disabled: queueBtn.disabled }},
          slashPicker: {{
            openAfterTyping: slashPickerOpen,
            metaEnter: {{ prevented: metaEnter.prevented, submitted: metaEnterSubmitted, value: metaEnterValue }},
            ctrlEnterSubmitted,
            shiftEnter: {{ prevented: shiftEnter.prevented, submitted: shiftEnterSubmitted }},
            bareEnter: {{ prevented: bareEnter.prevented, value: bareEnterValue, pickerClosed: bareEnterPickerClosed }},
          }},
        }}));
        """
    ) + "\n})().catch((error) => { console.error(error); process.exit(1); });\n"
    completed = subprocess.run(
        ["node", "-"],
        check=True,
        input=script,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def test_empty_draft_cannot_send_even_though_the_composer_stays_editable() -> None:
    result = run_controller_harness()

    assert result["empty"] == {"disabled": False, "calls": []}


def test_text_draft_enables_send_and_reaches_the_send_boundary() -> None:
    result = run_controller_harness()

    assert result["text"] == {"disabled": False, "calls": [["send", "send this"]]}


def test_empty_draft_can_send_a_locally_staged_or_catalog_attachment() -> None:
    result = run_controller_harness()

    assert result["attachmentOnly"] == {"disabled": False, "calls": [["send", ""]]}
    assert result["catalogAttachmentOnly"] == {"disabled": False, "calls": [["send", ""]]}


def test_empty_draft_sends_a_staged_restate_block_for_its_own_session() -> None:
    result = run_controller_harness()

    assert result["restateOnly"] == {"disabled": False, "calls": [["send", ""]]}
    assert result["restateOtherSession"] == {"disabled": False, "calls": []}


def test_staged_attachment_disables_the_send_after_current_choice() -> None:
    result = run_controller_harness()

    assert result["queuedWithAttachment"] == {"queueDisabled": True}


def test_empty_queue_remains_openable_and_staged_attachment_allows_more_files() -> None:
    result = run_controller_harness()

    assert result["emptyQueue"] == {"disabled": False}
    assert result["stagedAttachment"] == {"attachDisabled": False}


def test_open_slash_picker_never_blocks_cmd_or_ctrl_enter_send() -> None:
    result = run_controller_harness()

    picker = result["slashPicker"]
    assert picker["openAfterTyping"] is True
    assert picker["metaEnter"] == {"prevented": True, "submitted": 1, "value": "/reload"}
    assert picker["ctrlEnterSubmitted"] == 2


def test_open_slash_picker_leaves_shift_enter_as_a_plain_newline() -> None:
    result = run_controller_harness()

    assert result["slashPicker"]["shiftEnter"] == {"prevented": False, "submitted": 2}


def test_bare_enter_still_accepts_the_highlighted_slash_command() -> None:
    result = run_controller_harness()

    assert result["slashPicker"]["bareEnter"] == {
        "prevented": True,
        "value": "/reload ",
        "pickerClosed": True,
    }


if __name__ == "__main__":
    raise SystemExit("Run with pytest")
