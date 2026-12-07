"""Behavioral contract: who may move the transcript's "away from the live tail" state,
and what the two tail affordances mean.

`autoScroll` is an intent: only a reader gesture may clear it, so a scroll event
nobody asked for (a phone's soft keyboard clamping the container, its
caret-reveal pan settling) cannot make typing read as "the reader left".

The date chip (`#chatTimeChip`) and the jump button are *geometry*: they report
where the viewport actually is. They used to render the intent, which meant a
viewport left a screen above the bottom by a late layout change still claimed to
be at the live tail and hid the only control that could return to it.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import textwrap

from frontend_module_loader import module_path


ROOT_TRANSCRIPT_JS = module_path("app_transcript.js")


def _run_node(js: str) -> dict:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".js", encoding="utf-8") as script:
        script.write(js)
        script.flush()
        proc = subprocess.run(
            ["node", script.name],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    return json.loads(proc.stdout)


def _harness() -> str:
    source = ROOT_TRANSCRIPT_JS.read_text(encoding="utf-8")
    return textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{ window: {{}} }};
        vm.createContext(ctx);
        vm.runInContext({json.dumps(source)}, ctx);

        // A scroll container whose writes are counted, so "the app wrote a
        // position it already held" is observable.
        function makeChat({{ top, height, client }}) {{
          let value = top;
          const writes = [];
          const chat = {{
            scrollHeight: height,
            clientHeight: client,
            writes,
            get scrollTop() {{ return value; }},
            set scrollTop(next) {{
              const clamped = Math.max(0, Math.min(Number(next) || 0, chat.scrollHeight - chat.clientHeight));
              writes.push(clamped);
              value = clamped;
            }},
            // What the platform does when it moves the viewport itself: no
            // application write, no gesture.
            platformMove(next) {{
              value = Math.max(0, Math.min(Number(next) || 0, chat.scrollHeight - chat.clientHeight));
            }},
            platformResize(nextHeight, nextClient) {{
              chat.scrollHeight = nextHeight;
              if (nextClient !== undefined) chat.clientHeight = nextClient;
              value = Math.max(0, Math.min(value, chat.scrollHeight - chat.clientHeight));
            }},
          }};
          return chat;
        }}

        function makeRuntime(chat) {{
          const rafs = [];
          const jumpButton = {{ style: {{ display: "" }} }};
          const timeChip = {{ style: {{ display: "" }}, textContent: "" }};
          const runtime = ctx.window.CodoxearTranscript.createTranscriptScrollRuntime({{
            chat,
            jumpButton,
            timeChip,
            requestAnimationFrame: (fn) => rafs.push(fn),
            hasSelection: () => true,
            isSearchOpen: () => false,
            firstVisibleMessageRow: () => ({{ dataset: {{ ts: "1794504177" }} }}),
            dayLabel: () => "Day",
            time24: () => "12:34",
            shouldCancelOlderLoad: () => false,
            cancelOlderLoad: () => {{}},
            autoLoadOlder: () => {{}},
            bottomThresholdPx: 80,
            olderTopTriggerPx: 1,
            olderCancelPx: 48,
          }});
          return {{
            runtime,
            rafs,
            chip: () => ({{ display: timeChip.style.display, text: timeChip.textContent }}),
            jump: () => jumpButton.style.display,
          }};
        }}

        const out = {{}};

        // 1. A platform-initiated upward move (keyboard pan / caret reveal)
        //    with no reader gesture must not read as "the reader left the tail".
        {{
          const chat = makeChat({{ top: 900, height: 1000, client: 100 }});
          const h = makeRuntime(chat);
          h.runtime.syncJumpButton();
          chat.platformMove(600);
          h.runtime.handleScroll();
          out.unprompted = {{ snap: h.runtime.snapshot(), chip: h.chip(), jump: h.jump() }};
        }}

        // 2. The same movement after a reader gesture is the reader leaving:
        //    chip and jump button appear once the reader is beyond the window.
        {{
          const chat = makeChat({{ top: 900, height: 1000, client: 100 }});
          const h = makeRuntime(chat);
          h.runtime.syncJumpButton();
          h.runtime.handleWheel({{ deltaY: 120 }});
          chat.platformMove(600);
          h.runtime.handleScroll();
          out.gesture = {{ snap: h.runtime.snapshot(), chip: h.chip(), jump: h.jump() }};
        }}

        // 3. A scroll shortcut and a scrollbar grab tag the same way.
        {{
          const chat = makeChat({{ top: 900, height: 1000, client: 100 }});
          const h = makeRuntime(chat);
          h.runtime.noteUserScroll();
          chat.platformMove(600);
          h.runtime.handleScroll();
          out.tagged = {{ snap: h.runtime.snapshot(), chip: h.chip() }};
        }}

        // 4. A clamp that lands exactly on the (new) tail is not leaving, even
        //    with a gesture in play: the phone's keyboard growing the chat
        //    shrinks the bottom offset and the browser clamps to it.
        {{
          const chat = makeChat({{ top: 900, height: 1000, client: 100 }});
          const h = makeRuntime(chat);
          h.runtime.noteUserScroll();
          chat.platformResize(1000, 400);
          h.runtime.handleScroll();
          out.clamped = {{ snap: h.runtime.snapshot(), chip: h.chip(), jump: h.jump(), top: chat.scrollTop }};
        }}

        // 5. Returning into the window re-attaches with no gesture (momentum
        //    ending at the bottom, a scrollbar release, a clamp back).
        {{
          const chat = makeChat({{ top: 900, height: 1000, client: 100 }});
          const h = makeRuntime(chat);
          h.runtime.handleWheel({{ deltaY: -1 }});
          chat.platformMove(600);
          h.runtime.handleScroll();
          chat.platformMove(860);
          h.runtime.handleScroll();
          out.returned = {{ snap: h.runtime.snapshot(), chip: h.chip() }};
        }}

        // 6. The app asserting the tail ends the reader-attribution window:
        //    after it places the viewport, a platform jiggle is not reader
        //    evidence any more.
        {{
          const chat = makeChat({{ top: 900, height: 1000, client: 100 }});
          const h = makeRuntime(chat);
          h.runtime.noteUserScroll();
          h.runtime.scrollToBottom();
          chat.platformMove(700);
          h.runtime.handleScroll();
          out.reasserted = {{ snap: h.runtime.snapshot(), chip: h.chip(), jump: h.jump() }};
        }}

        // 7. scrollToBottom writes nothing when the viewport already holds the
        //    tail, and still reaches the tail after the content grew.
        {{
          const chat = makeChat({{ top: 900, height: 1000, client: 100 }});
          const h = makeRuntime(chat);
          h.runtime.scrollToBottom();
          const idleWrites = chat.writes.length;
          chat.platformResize(1400, 100);
          h.runtime.scrollToBottom();
          out.writes = {{ idleWrites, afterGrowth: chat.writes.slice(), top: chat.scrollTop }};
        }}

        // 8. A placement takes the viewport: while it holds, automatic policy
        //    cannot write. That is the reported bug — a prev-message placement
        //    followed by a poll-driven bottom write (the composer's auto-grow)
        //    put the reader back at the bottom of the rendered window.
        {{
          const chat = makeChat({{ top: 900, height: 1000, client: 100 }});
          const h = makeRuntime(chat);
          h.runtime.scrollToBottom({{ reason: "attach" }});
          const before = chat.writes.length;
          h.runtime.cancelScheduledBottomWrites();
          h.runtime.holdViewport();
          h.runtime.setScrollTop(300);
          const heldSnap = h.runtime.snapshot();
          const held = h.runtime.isViewportHeld();
          const writesAfterHold = chat.writes.length - before;
          h.runtime.scrollToBottom();
          out.held = {{
            held, heldAutoScroll: heldSnap.autoScroll, writesAfterHold,
            top: chat.scrollTop,
            writesAfterAutomatic: chat.writes.length - before,
          }};
        }}

        // 9. The same write, already queued for the next frame: the hold must be
        //    re-checked when the frame runs, not only when it was scheduled.
        {{
          const chat = makeChat({{ top: 900, height: 1000, client: 100 }});
          const h = makeRuntime(chat);
          h.runtime.scheduleScrollToBottom();
          h.runtime.holdViewport();
          h.runtime.setScrollTop(200);
          const beforeFlush = chat.writes.length;
          while (h.rafs.length) h.rafs.shift()();
          out.queued = {{ top: chat.scrollTop, writesOnFlush: chat.writes.length - beforeFlush }};
        }}

        // 10. Explicit operations still reach the tail while a placement holds,
        //     and the reader's own gesture hands the viewport back.
        {{
          const chat = makeChat({{ top: 900, height: 1000, client: 100 }});
          const h = makeRuntime(chat);
          h.runtime.holdViewport();
          h.runtime.setScrollTop(100);
          h.runtime.scrollToBottom({{ reason: "attach" }});
          const afterAttach = chat.scrollTop;
          h.runtime.holdViewport();
          h.runtime.setScrollTop(100);
          h.runtime.noteUserScroll();
          h.runtime.scrollToBottom();
          out.released = {{
            afterAttach, heldAfterAttach: h.runtime.isViewportHeld(),
            afterGesture: chat.scrollTop, heldAfterGesture: h.runtime.isViewportHeld(),
          }};
        }}

        // 11. One writer for the position: a preserved scroll offset must not
        //     look like a foreign scroll to the placement that owns it.
        {{
          const chat = makeChat({{ top: 400, height: 1000, client: 100 }});
          const h = makeRuntime(chat);
          h.runtime.holdViewport();
          const before = h.runtime.unownedScrollSeq();
          h.runtime.preserveScrollFrom({{ top: 400, height: 1000 }});
          chat.platformResize(1400, 100);
          h.runtime.preserveScrollFrom({{ top: 400, height: 1000 }});
          h.runtime.handleScroll();
          out.preserved = {{ top: chat.scrollTop, unownedDelta: h.runtime.unownedScrollSeq() - before }};
        }}

        process.stdout.write(JSON.stringify(out));
        """
    )


class TestTranscriptScrollIntent:
    def test_only_a_reader_gesture_can_leave_the_live_tail(self) -> None:
        out = _run_node(_harness())

        # Platform movement alone never clears the intent ...
        assert out["unprompted"]["snap"]["autoScroll"] is True
        assert out["unprompted"]["snap"]["renderedAtLiveTail"] is True
        # ... but the affordances report geometry, so a viewport that the
        # platform left 300px above the bottom says so and offers the return,
        # instead of claiming the tail and hiding it.
        assert out["unprompted"]["chip"] == {"display": "inline-flex", "text": "Day · 12:34"}
        assert out["unprompted"]["jump"] == "inline-flex"

        # A wheel spin (or touch drag, or scrollbar grab, or scroll shortcut)
        # still detaches and shows both surfaces.
        assert out["gesture"]["snap"]["autoScroll"] is False
        assert out["gesture"]["chip"]["display"] == "inline-flex"
        assert out["gesture"]["chip"]["text"] == "Day · 12:34"
        assert out["gesture"]["jump"] == "inline-flex"

        assert out["tagged"]["snap"]["autoScroll"] is False
        assert out["tagged"]["chip"]["display"] == "inline-flex"

    def test_tail_clamp_and_return_keep_following(self) -> None:
        out = _run_node(_harness())

        # A clamp lands exactly on the new tail: still following, chip hidden.
        assert out["clamped"]["top"] == 600
        assert out["clamped"]["snap"]["autoScroll"] is True
        assert out["clamped"]["chip"] == {"display": "none", "text": ""}
        assert out["clamped"]["jump"] == "none"

        # Coming back inside the 80px window re-attaches without a gesture.
        assert out["returned"]["snap"]["autoScroll"] is True
        assert out["returned"]["chip"]["display"] == "none"

    def test_app_scroll_write_rearms_nothing_and_is_idempotent(self) -> None:
        out = _run_node(_harness())

        assert out["reasserted"]["snap"]["autoScroll"] is True
        # The app's own write does not clear the intent either; the platform
        # jiggle that follows leaves the viewport 300px above the bottom, and
        # the affordances report that geometry.
        assert out["reasserted"]["chip"] == {"display": "inline-flex", "text": "Day · 12:34"}
        assert out["reasserted"]["jump"] == "inline-flex"

        # Already at the tail: no write at all (the per-keystroke composer
        # auto-grow used to re-issue it on every input).
        assert out["writes"]["idleWrites"] == 0
        assert out["writes"]["afterGrowth"] == [1300]
        assert out["writes"]["top"] == 1300


class TestViewportPlacementHold:
    """A placement owns the viewport; automatic bottom writes cannot take it."""

    def test_placement_holds_the_viewport_against_automatic_bottom_writes(self) -> None:
        out = _run_node(_harness())["held"]

        # The hold is published, and it clears the follow intent.
        assert out["held"] is True
        assert out["heldAutoScroll"] is False
        # The placement's own write lands ...
        assert out["writesAfterHold"] == 1
        assert out["top"] == 300
        # ... and the automatic write a session-list poll triggers is refused, so
        # the reader stays on the row they navigated to.
        assert out["writesAfterAutomatic"] == 1

    def test_a_queued_bottom_write_is_rechecked_when_the_frame_runs(self) -> None:
        out = _run_node(_harness())["queued"]

        assert out["writesOnFlush"] == 0
        assert out["top"] == 200

    def test_explicit_attach_reaches_the_tail_and_a_gesture_hands_it_back(self) -> None:
        out = _run_node(_harness())["released"]

        assert out["afterAttach"] == 900
        assert out["heldAfterAttach"] is False
        assert out["afterGesture"] == 900
        assert out["heldAfterGesture"] is False

    def test_preserved_scroll_offset_uses_the_single_writer(self) -> None:
        out = _run_node(_harness())["preserved"]

        # The compensating write followed the content growth, and its own scroll
        # event is attributable to this module rather than foreign.
        assert out["top"] == 800
        assert out["unownedDelta"] == 0
