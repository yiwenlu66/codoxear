"""Behavioral VM coverage for the image viewer controller.

The real `app_image_viewer.js` runs in Node against a fake DOM (elements,
events, geometry, focus, history, timers) and every case drives it the way a
browser would: a click on a transcript thumbnail, a keydown, a pointer drag, a
session switch. The assertions are about what the viewer then is — open or
closed, which gallery entry, which scale/offset, where focus went, what the
history stack holds — never about how the module is written.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

from frontend_module_loader import STATIC

HARNESS = Path(__file__).resolve().parent / "fixtures" / "image_viewer_dom.js"


def run_suite(suite: list[dict]) -> dict[str, dict]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
        json.dump({"suite": suite}, handle)
        path = handle.name
    try:
        proc = subprocess.run(
            ["node", str(HARNESS), path, STATIC.as_posix()],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        Path(path).unlink(missing_ok=True)
    results = json.loads(proc.stdout)
    failures = [result for result in results if not result["ok"]]
    assert not failures, "\n\n".join(f"{item['name']}: {item['error']}" for item in failures)
    return {result["name"]: result["value"] for result in results}


SCREENSHOT = {"key": "shot", "name": "app-screenshot.png", "url": "/api/sessions/s/file/blob?path=app-screenshot.png", "width": 1800, "height": 1200}
PLOT = {"key": "plot", "name": "latency.png", "url": "/api/sessions/s/file/blob?path=latency.png", "width": 1100, "height": 620}
MARK = {"key": "mark", "name": "mark.png", "url": "/api/sessions/s/file/blob?path=mark.png", "width": 120, "height": 120}
THREE = [SCREENSHOT, PLOT, MARK]

# The fake desktop chrome at 1440x900 with a multi-image gallery, plus the
# viewer's 12px breathing gap: chevrons 12+32 -> 56 per side, top bar 56 -> 68,
# zoom pill 64 from the bottom -> 76. Free area: left 56, top 68, 1328 x 756.
AREA = {"left": 56, "top": 68, "width": 1328, "height": 756}
# The 1800x1200 screenshot is height-limited there: 756 / 1200.
FIT_SHOT = 0.63


def three_images(**harness) -> dict:
    return {"harness": harness, "images": THREE}


def parse_transform(transform: str) -> dict:
    """`translate(Xpx, Ypx) scale(S)` as numbers."""
    match = re.fullmatch(r"translate\((-?[\d.e+-]+)px, (-?[\d.e+-]+)px\) scale\(([\d.e+-]+)\)", transform)
    assert match, transform
    return {"x": float(match.group(1)), "y": float(match.group(2)), "scale": float(match.group(3))}


def image_point(view: dict, x: float, y: float) -> tuple[float, float]:
    """The natural-pixel image point drawn at a stage coordinate."""
    return ((x - view["x"]) / view["scale"], (y - view["y"]) / view["scale"])


def test_thumbnails_are_focusable_buttons_named_after_the_file() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "stamp",
            "steps": ["return [shot, plot, mark].map((node) => ({ role: node.getAttribute('role'), tab: node.getAttribute('tabindex'), label: node.getAttribute('aria-label') }))"],
        },
        {
            "name": "linked",
            "images": [{**PLOT, "key": "linked", "linked": True}],
            "steps": ["return { role: linked.getAttribute('role'), label: linked.getAttribute('aria-label') }"],
        },
    ])
    assert results["stamp"] == [
        {"role": "button", "tab": "0", "label": "View image app-screenshot.png"},
        {"role": "button", "tab": "0", "label": "View image latency.png"},
        {"role": "button", "tab": "0", "label": "View image mark.png"},
    ]
    # An image inside a link keeps the link's behavior.
    assert results["linked"] == {"role": None, "label": None}


def test_click_opens_the_clicked_image_and_fits_it_between_the_chrome() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "open",
            "steps": [
                "api.dispatch(plot, 'click')",
                """const image = stage.querySelector('.imageViewerImage');
                   const rect = stage.querySelector('.imageViewerImage').style;
                   return {
                     display: stage.style.display,
                     status: stage.dataset.status,
                     name: stage.querySelector('.imageViewerName').textContent,
                     count: stage.querySelector('.imageViewerCount').textContent,
                     transform: rect.transform,
                     modal: modalCalls,
                     history: win.history.entries.length,
                   }""",
            ],
        },
    ])
    opened = results["open"]
    assert opened["display"] == "block"
    assert opened["status"] == "ready"
    assert opened["name"] == "latency.png"
    assert opened["count"] == "2 / 3"
    # Opening goes through the shared modal policy exactly once: transient
    # overlays close, then the app is isolated behind the viewer.
    assert opened["modal"] == {"prepare": 1, "changed": 1}
    assert opened["history"] == 1
    # The 1100x620 plot fits the 1328x756 free area, so it opens at 100%,
    # centered in that area (not in the viewport, which would give y = 140).
    assert parse_transform(opened["transform"]) == {
        "x": AREA["left"] + (AREA["width"] - 1100) / 2,
        "y": AREA["top"] + (AREA["height"] - 620) / 2,
        "scale": 1,
    }


def test_a_small_image_opens_at_its_own_size_and_never_upscales() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "small",
            "steps": [
                "api.dispatch(mark, 'click')",
                "const style = stage.querySelector('.imageViewerImage').style; return { width: style.width, height: style.height, transform: style.transform, percent: stage.querySelector('.imageViewerPercent').textContent }",
            ],
        },
        {
            **three_images(),
            "name": "large",
            "steps": [
                "api.dispatch(shot, 'click')",
                "return stage.querySelector('.imageViewerImage').style.transform",
            ],
        },
    ])
    assert results["small"]["width"] == "120px"
    assert results["small"]["percent"] == "100%"
    # Centered in the free area, untouched by zoom.
    assert parse_transform(results["small"]["transform"]) == {
        "x": AREA["left"] + (AREA["width"] - 120) / 2,
        "y": AREA["top"] + (AREA["height"] - 120) / 2,
        "scale": 1,
    }
    # The 1800x1200 screenshot is limited by the 756px of free height and is
    # centered horizontally between the chevrons.
    large = parse_transform(results["large"])
    assert large["scale"] == pytest.approx(FIT_SHOT)
    assert large["x"] == pytest.approx(AREA["left"] + (AREA["width"] - 1800 * FIT_SHOT) / 2)
    assert large["y"] == pytest.approx(AREA["top"])


def test_arrow_keys_walk_the_gallery_in_dom_order_and_wrap() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "walk",
            "steps": [
                "api.dispatch(shot, 'click')",
                "const seen = [stage.querySelector('.imageViewerName').textContent];",
                "press('ArrowRight'); seen.push(stage.querySelector('.imageViewerName').textContent);",
                "press('ArrowRight'); seen.push(stage.querySelector('.imageViewerName').textContent);",
                "press('ArrowRight'); seen.push(stage.querySelector('.imageViewerName').textContent);",
                "press('ArrowLeft'); seen.push(stage.querySelector('.imageViewerName').textContent);",
                "return { seen, count: stage.querySelector('.imageViewerCount').textContent }",
            ],
        },
    ])
    assert results["walk"]["seen"] == ["app-screenshot.png", "latency.png", "mark.png", "app-screenshot.png", "mark.png"]
    assert results["walk"]["count"] == "3 / 3"


def test_a_single_escape_leaves_the_viewer_open_and_its_close_button_closes_it() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "escape",
            "steps": [
                "api.dispatch(plot, 'click')",
                "const focusInViewer = doc.activeElement === stage;",
                "const event = press('Escape');",
                "const afterEscape = { display: stage.style.display, status: stage.dataset.status, history: win.history.entries.length, focus: doc.activeElement === stage };",
                "api.dispatch(stage.querySelector('.imageViewerClose'), 'click');",
                "return { focusInViewer, afterEscape, display: stage.style.display, status: stage.dataset.status, prevented: event.defaultPrevented, focus: doc.activeElement === plot, history: win.history.entries.length }",
            ],
        },
    ])
    closed = results["escape"]
    assert closed["focusInViewer"] is True
    # Escape is consumed (no app shortcut behind the viewer sees it) and
    # dismisses nothing: a modal dialog never exits on a single Escape.
    assert closed["prevented"] is True
    assert closed["afterEscape"] == {"display": "block", "status": "ready", "history": 1, "focus": True}
    assert closed["display"] == "none"
    assert closed["status"] == ""
    assert closed["focus"] is True
    # A UI close pops the entry it pushed: the stack is where it started.
    assert closed["history"] == 0


def test_browser_back_closes_without_popping_a_second_entry() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "back",
            "steps": [
                "api.dispatch(plot, 'click')",
                "const pushed = win.history.entries.length;",
                "win.history.back();",
                "return { pushed, display: stage.style.display, history: win.history.entries.length, focus: doc.activeElement === plot }",
            ],
        },
        {
            **three_images(),
            "name": "reopen-after-self-pop",
            "steps": [
                "api.dispatch(plot, 'click')",
                "api.dispatch(stage.querySelector('.imageViewerClose'), 'click');",
                "api.dispatch(shot, 'click');",
                "return { display: stage.style.display, name: stage.querySelector('.imageViewerName').textContent, history: win.history.entries.length }",
            ],
        },
    ])
    assert results["back"] == {"pushed": 1, "display": "none", "history": 0, "focus": True}
    # Our own close pop must never be mistaken for the reader's back gesture.
    assert results["reopen-after-self-pop"] == {"display": "block", "name": "app-screenshot.png", "history": 1}


def test_a_session_switch_closes_the_viewer_and_leaves_history_alone() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "switch",
            "steps": [
                "api.dispatch(plot, 'click')",
                "sessionState.select('session-b');",
                "return { display: stage.style.display, history: win.history.entries.length, modal: modalCalls.changed }",
            ],
        },
    ])
    # The session's gallery is gone with the transcript; the pushed entry may
    # already have had its hash rewritten, so it is not popped.
    assert results["switch"]["display"] == "none"
    assert results["switch"]["history"] == 1


def test_enter_and_space_open_a_focused_thumbnail() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "keyboard-open",
            "steps": [
                "plot.focus(); const enter = dispatch(plot, 'keydown', { key: 'Enter' });",
                "const afterEnter = stage.style.display;",
                "api.dispatch(stage.querySelector('.imageViewerClose'), 'click');",
                "mark.focus(); dispatch(mark, 'keydown', { key: ' ' });",
                "return { enter: afterEnter, prevented: enter.defaultPrevented, space: stage.style.display, name: stage.querySelector('.imageViewerName').textContent }",
            ],
        },
    ])
    assert results["keyboard-open"] == {"enter": "block", "prevented": True, "space": "block", "name": "mark.png"}


def test_the_zoom_pill_steps_fit_and_actual_size_stay_in_range() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "pill",
            "prelude": "api.dispatch(shot, 'click');",
            "steps": [
                "const zoom = stage.querySelector('.imageViewerZoom');",
                "const percent = () => stage.querySelector('.imageViewerPercent').textContent;",
                "const plus = stage.querySelectorAll('.imageViewerZoom button')[2];",
                "const minus = stage.querySelectorAll('.imageViewerZoom button')[0];",
                "const fitButton = stage.querySelectorAll('.imageViewerZoom button')[3];",
                "const actualButton = stage.querySelectorAll('.imageViewerZoom button')[4];",
                "plus.fireOwn('click', { type: 'click', target: plus });",
                "const stepped = percent();",
                "for (let i = 0; i < 12; i += 1) plus.fireOwn('click', { type: 'click', target: plus });",
                "const ceiling = percent();",
                "actualButton.fireOwn('click', { type: 'click', target: actualButton });",
                "const actual = percent();",
                "minus.fireOwn('click', { type: 'click', target: minus });",
                "const steppedDown = percent();",
                "for (let i = 0; i < 12; i += 1) minus.fireOwn('click', { type: 'click', target: minus });",
                "const floor = percent();",
                "fitButton.fireOwn('click', { type: 'click', target: fitButton });",
                "return { stepped, ceiling, actual, steppedDown, floor, back: percent(), pressed: fitButton.getAttribute('aria-pressed') }",
            ],
        },
    ])
    pill = results["pill"]
    assert pill["stepped"] == "95%"  # 63% x 1.5, rounded.
    assert pill["ceiling"] == "800%"  # max(8, 4 x Fit) with Fit below 1.
    assert pill["actual"] == "100%"
    assert pill["steppedDown"] == "67%"
    assert pill["floor"] == "63%"
    assert pill["back"] == "63%"
    assert pill["pressed"] == "true"


def test_keyboard_zoom_keys() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "keys",
            "prelude": "api.dispatch(shot, 'click');",
            "steps": [
                "const percent = () => stage.querySelector('.imageViewerPercent').textContent;",
                "press('1'); const one = percent();",
                "press('0'); const fit = percent();",
                "press('+'); const plus = percent();",
                "press('-'); const minus = percent();",
                "return { one, fit, plus, minus }",
            ],
        },
    ])
    assert results["keys"] == {"one": "100%", "fit": "63%", "plus": "95%", "minus": "63%"}


def test_ctrl_wheel_zooms_about_the_cursor_and_plain_wheel_pans_when_zoomed() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "wheel",
            "prelude": "api.dispatch(shot, 'click');",
            "steps": [
                """const before = stage.querySelector('.imageViewerImage').style.transform;
                   const zoomEvent = api.dispatch(stage, 'wheel', { ctrlKey: true, clientX: 900, clientY: 400, deltaY: -60 });
                   const zoomed = stage.querySelector('.imageViewerImage').style.transform;
                   const plain = api.dispatch(stage, 'wheel', { clientX: 900, clientY: 400, deltaY: -40 });
                   const panned = stage.querySelector('.imageViewerImage').style.transform;
                   return { before, zoomed, panned, prevented: [zoomEvent.defaultPrevented, plain.defaultPrevented] };""",
            ],
        },
    ])
    wheel = results["wheel"]
    # The stage owns the wheel either way: the page must never zoom or scroll.
    assert wheel["prevented"] == [True, True]
    before, zoomed, panned = (parse_transform(wheel[key]) for key in ("before", "zoomed", "panned"))
    assert zoomed["scale"] == pytest.approx(FIT_SHOT * math.exp(60 * 0.005))
    # Zoomed about the cursor: the image point under (900, 400) stays put.
    assert image_point(zoomed, 900, 400) == pytest.approx(image_point(before, 900, 400))
    # A plain wheel pans the zoomed image by its delta and leaves the scale.
    assert panned == {"x": zoomed["x"], "y": pytest.approx(zoomed["y"] + 40), "scale": zoomed["scale"]}


def test_a_click_on_the_empty_stage_closes_only_at_fit() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "backdrop-fit",
            "steps": [
                "api.dispatch(shot, 'click');",
                # The fitted screenshot spans x 153..1287; (1300, 800) is empty stage.
                "api.dispatch(stage, 'pointerdown', { clientX: 1300, clientY: 800, pointerType: 'mouse', pointerId: 7 });",
                "api.dispatch(stage, 'pointerup', { clientX: 1300, clientY: 800, pointerType: 'mouse', pointerId: 7 });",
                "return stage.style.display",
            ],
        },
        {
            **three_images(),
            "name": "backdrop-zoomed",
            "prelude": "api.dispatch(shot, 'click'); press('1');",
            "steps": [
                "api.dispatch(stage, 'pointerdown', { clientX: 1300, clientY: 800, pointerType: 'mouse', pointerId: 7 });",
                "api.dispatch(stage, 'pointerup', { clientX: 1300, clientY: 800, pointerType: 'mouse', pointerId: 7 });",
                "return stage.style.display",
            ],
        },
        {
            **three_images(),
            "name": "chrome",
            "steps": [
                "api.dispatch(shot, 'click');",
                # A press on the top bar (between its buttons) is not a click on the stage.
                "const bar = stage.querySelector('.imageViewerTop');",
                "api.dispatch(bar, 'pointerdown', { clientX: 400, clientY: 20, pointerType: 'mouse', pointerId: 7 });",
                "api.dispatch(bar, 'pointerup', { clientX: 400, clientY: 20, pointerType: 'mouse', pointerId: 7 });",
                "return stage.style.display",
            ],
        },
        {
            **three_images(),
            "name": "on-image",
            "steps": [
                "api.dispatch(shot, 'click');",
                # Inside the fitted image: not a close (a double-click there zooms).
                "api.dispatch(stage, 'pointerdown', { clientX: 700, clientY: 400, pointerType: 'mouse', pointerId: 7 });",
                "api.dispatch(stage, 'pointerup', { clientX: 700, clientY: 400, pointerType: 'mouse', pointerId: 7 });",
                "return stage.style.display",
            ],
        },
    ])
    assert results["backdrop-fit"] == "none"
    # A missed pan at a zoom level must not throw the reader out.
    assert results["backdrop-zoomed"] == "block"
    assert results["on-image"] == "block"
    assert results["chrome"] == "block"


def test_pointer_drag_pans_a_zoomed_image_and_stops_at_the_edge() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "pan",
            "prelude": "api.dispatch(shot, 'click'); press('1');",
            "steps": [
                """const image = () => stage.querySelector('.imageViewerImage').style.transform;
                   api.dispatch(stage, 'pointerdown', { clientX: 700, clientY: 400, pointerId: 3, pointerType: 'mouse' });
                   api.dispatch(stage, 'pointermove', { clientX: 600, clientY: 300, pointerId: 3, pointerType: 'mouse' });
                   api.dispatch(stage, 'pointerup', { clientX: 600, clientY: 300, pointerId: 3, pointerType: 'mouse' });
                   const panned = image();
                   api.dispatch(stage, 'pointerdown', { clientX: 700, clientY: 400, pointerId: 4, pointerType: 'mouse' });
                   api.dispatch(stage, 'pointermove', { clientX: 4000, clientY: 4000, pointerId: 4, pointerType: 'mouse' });
                   api.dispatch(stage, 'pointerup', { clientX: 4000, clientY: 4000, pointerId: 4, pointerType: 'mouse' });
                   return { panned, clamped: image(), dragging: stage.dataset.dragging };""",
            ],
        },
    ])
    pan = results["pan"]
    # `1` zooms about the free area's center (720, 446): the fitted view
    # (153, 68) @ 0.63 becomes (720 - 567/0.63, 446 - 378/0.63) = (-180, -154).
    # The drag then moves the image by exactly the pointer's (-100, -100).
    assert parse_transform(pan["panned"]) == {"x": -280, "y": -254, "scale": 1}
    # Dragged far past the limit: the image's top-left corner stops exactly at
    # the free area's corner, never opening a gap and never hiding under chrome.
    assert parse_transform(pan["clamped"]) == {"x": AREA["left"], "y": AREA["top"], "scale": 1}
    assert pan["dragging"] == "false"


def test_a_mouse_drag_at_fit_neither_dismisses_nor_pans() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "mouse-fit-drag",
            "steps": [
                "api.dispatch(shot, 'click');",
                "api.dispatch(stage, 'pointerdown', { clientX: 600, clientY: 300, pointerId: 5, pointerType: 'mouse' });",
                "api.dispatch(stage, 'pointermove', { clientX: 600, clientY: 800, pointerId: 5, pointerType: 'mouse' });",
                "api.dispatch(stage, 'pointerup', { clientX: 600, clientY: 800, pointerId: 5, pointerType: 'mouse' });",
                "return { display: stage.style.display, transform: stage.querySelector('.imageViewerImage').style.transform }",
            ],
        },
    ])
    assert results["mouse-fit-drag"]["display"] == "block"
    assert parse_transform(results["mouse-fit-drag"]["transform"]) == {"x": pytest.approx(153), "y": 68, "scale": FIT_SHOT}


PHONE = {"width": 390, "height": 844, "coarse": True}
PHONE_TWO = [
    {**SCREENSHOT, "width": 1800, "height": 1200},
    {**PLOT},
]


def phone(**extra) -> dict:
    return {"harness": {**PHONE, **extra}, "images": PHONE_TWO}


def test_a_finger_pinch_zooms_about_the_fingers_and_updates_the_readout() -> None:
    results = run_suite([
        {
            **phone(),
            "name": "pinch",
            "steps": [
                "api.dispatch(shot, 'click');",
                """const before = stage.querySelector('.imageViewerImage').style.transform;
                   api.dispatch(stage, 'pointerdown', { clientX: 145, clientY: 420, pointerId: 1, pointerType: 'touch' });
                   api.dispatch(stage, 'pointerdown', { clientX: 245, clientY: 420, pointerId: 2, pointerType: 'touch' });
                   api.dispatch(stage, 'pointermove', { clientX: 95, clientY: 420, pointerId: 1, pointerType: 'touch' });
                   api.dispatch(stage, 'pointermove', { clientX: 295, clientY: 420, pointerId: 2, pointerType: 'touch' });
                   const during = stage.querySelector('.imageViewerImage').style.transform;
                   const readout = { text: stage.querySelector('.imageViewerReadout').textContent, visible: stage.querySelector('.imageViewerReadout').dataset.visible };
                   api.dispatch(stage, 'pointerup', { clientX: 95, clientY: 420, pointerId: 1, pointerType: 'touch' });
                   return { before, during, readout, display: stage.style.display, chrome: stage.dataset.chrome };""",
            ],
        },
    ])
    pinch = results["pinch"]
    before_scale = float(pinch["before"].split("scale(")[1].rstrip(")"))
    during_scale = float(pinch["during"].split("scale(")[1].rstrip(")"))
    assert during_scale == pytest.approx(before_scale * 2)
    assert pinch["readout"]["visible"] == "true"
    assert pinch["readout"]["text"] == f"{round(during_scale * 100)}%"
    # A pinch is not a tap: it neither closes the viewer nor toggles chrome.
    assert pinch["display"] == "block"
    assert pinch["chrome"] == "visible"


def test_a_touch_double_tap_zooms_at_the_tap_point_and_a_single_tap_toggles_chrome() -> None:
    results = run_suite([
        {
            **phone(),
            "name": "double-tap",
            "steps": [
                "api.dispatch(shot, 'click');",
                """const tap = (x, y, id) => {
                     api.dispatch(stage, 'pointerdown', { clientX: x, clientY: y, pointerId: id, pointerType: 'touch' });
                     api.dispatch(stage, 'pointerup', { clientX: x, clientY: y, pointerId: id, pointerType: 'touch' });
                   };
                   const fitTransform = stage.querySelector('.imageViewerImage').style.transform;
                   tap(200, 400, 1); advance(120); tap(202, 402, 2);
                   const zoomed = stage.querySelector('.imageViewerImage').style.transform;
                   const percent = stage.querySelector('.imageViewerPercent').textContent;
                   tap(200, 400, 3); advance(120); tap(202, 402, 4);
                   return { fitTransform, zoomed, percent, back: stage.querySelector('.imageViewerImage').style.transform, display: stage.style.display };""",
            ],
        },
        {
            **phone(),
            "name": "single-tap",
            "steps": [
                "api.dispatch(shot, 'click');",
                """api.dispatch(stage, 'pointerdown', { clientX: 200, clientY: 400, pointerId: 1, pointerType: 'touch' });
                   api.dispatch(stage, 'pointerup', { clientX: 200, clientY: 400, pointerId: 1, pointerType: 'touch' });
                   const beforeTimer = stage.dataset.chrome;
                   advance(400);
                   return { beforeTimer, after: stage.dataset.chrome, display: stage.style.display };""",
            ],
        },
    ])
    double = results["double-tap"]
    assert double["display"] == "block"
    # Phone Fit is 390/1800 = 22%, so max(1:1, 2.5 x Fit) is 1:1.
    assert double["percent"] == "100%"
    # Zoomed at the tap point: the image point under the finger stays there.
    fitted, zoomed = parse_transform(double["fitTransform"]), parse_transform(double["zoomed"])
    assert zoomed["scale"] == 1
    assert image_point(zoomed, 202, 402)[0] == pytest.approx(image_point(fitted, 202, 402)[0])
    assert image_point(zoomed, 202, 402)[1] == pytest.approx(image_point(fitted, 202, 402)[1])
    # The second double tap returns to Fit.
    assert double["back"] == double["fitTransform"]
    # A single tap toggles the chrome into immersive, which refits to the stage.
    assert results["single-tap"] == {"beforeTimer": "visible", "after": "immersive", "display": "block"}


def test_dragging_down_at_fit_dismisses_and_fading_follows_the_finger() -> None:
    results = run_suite([
        {
            **phone(),
            "name": "dismiss",
            "steps": [
                "api.dispatch(shot, 'click');",
                """api.dispatch(stage, 'pointerdown', { clientX: 200, clientY: 300, pointerId: 1, pointerType: 'touch' });
                   api.dispatch(stage, 'pointermove', { clientX: 200, clientY: 500, pointerId: 1, pointerType: 'touch' });
                   const midDrag = { display: stage.style.display, fade: stage.querySelector('.imageViewerBackdrop').style.opacity, chrome: stage.style['--image-viewer-chrome-opacity'], transform: stage.querySelector('.imageViewerImage').style.transform };
                   api.dispatch(stage, 'pointerup', { clientX: 200, clientY: 500, pointerId: 1, pointerType: 'touch' });
                   return { midDrag, display: stage.style.display, history: win.history.entries.length };""",
            ],
        },
        {
            **phone(),
            "name": "short-drag",
            "steps": [
                "api.dispatch(shot, 'click');",
                """api.dispatch(stage, 'pointerdown', { clientX: 200, clientY: 300, pointerId: 1, pointerType: 'touch' });
                   api.dispatch(stage, 'pointermove', { clientX: 200, clientY: 360, pointerId: 1, pointerType: 'touch' });
                   advance(600);
                   api.dispatch(stage, 'pointerup', { clientX: 200, clientY: 360, pointerId: 1, pointerType: 'touch' });
                   return { display: stage.style.display, transform: stage.querySelector('.imageViewerImage').style.transform };""",
            ],
        },
    ])
    dismiss = results["dismiss"]
    assert dismiss["midDrag"]["display"] == "block"
    # The stage fades by the drag's share of the viewport height...
    assert float(dismiss["midDrag"]["fade"]) == pytest.approx(1 - 200 / 844)
    assert dismiss["midDrag"]["chrome"] == dismiss["midDrag"]["fade"]
    # ...and the image follows the finger: Fit puts the 390x260 image at
    # y = 68 + (694 - 260) / 2 = 285 in the phone's free area, plus the 200px drag.
    mid = parse_transform(dismiss["midDrag"]["transform"])
    assert (mid["x"], mid["y"]) == (0, pytest.approx(485))
    assert dismiss["display"] == "none"
    assert dismiss["history"] == 0
    # Short of a quarter of the height and too slow to be a flick: snaps back.
    assert results["short-drag"]["display"] == "block"
    assert parse_transform(results["short-drag"]["transform"])["y"] == pytest.approx(285)


def test_a_horizontal_swipe_at_fit_steps_the_gallery() -> None:
    results = run_suite([
        {
            **phone(),
            "name": "swipe",
            "steps": [
                "api.dispatch(shot, 'click');",
                """const swipe = (dx, id) => {
                     api.dispatch(stage, 'pointerdown', { clientX: 250, clientY: 400, pointerId: id, pointerType: 'touch' });
                     api.dispatch(stage, 'pointermove', { clientX: 250 + dx, clientY: 402, pointerId: id, pointerType: 'touch' });
                     api.dispatch(stage, 'pointerup', { clientX: 250 + dx, clientY: 402, pointerId: id, pointerType: 'touch' });
                   };
                   swipe(-120, 1);
                   const next = stage.querySelector('.imageViewerName').textContent;
                   swipe(120, 2);
                   return { next, back: stage.querySelector('.imageViewerName').textContent, display: stage.style.display };""",
            ],
        },
    ])
    assert results["swipe"] == {"next": "latency.png", "back": "app-screenshot.png", "display": "block"}


def test_an_image_still_loading_opens_with_a_status_and_lands_when_it_decodes() -> None:
    results = run_suite([
        {
            "name": "pending",
            "images": [{**PLOT, "key": "pending", "complete": False}],
            "steps": [
                """pending.naturalWidth = 0; pending.naturalHeight = 0; pending.complete = false;
                   api.dispatch(pending, 'click');
                   const loading = { status: stage.dataset.status, text: stage.querySelector('.imageViewerStatus').textContent, visible: stage.style.display };
                   const image = stage.querySelector('.imageViewerImage');
                   image.naturalWidth = 1100; image.naturalHeight = 620;
                   image.onload();
                   return { loading, ready: stage.dataset.status, transform: image.style.transform };""",
            ],
        },
        {
            "name": "failure",
            "images": [{**PLOT, "key": "broken"}],
            "steps": [
                """api.dispatch(broken, 'click');
                   stage.querySelector('.imageViewerImage').onerror();
                   return { status: stage.dataset.status, text: stage.querySelector('.imageViewerStatus').textContent, display: stage.style.display };""",
            ],
        },
    ])
    assert results["pending"]["loading"] == {"status": "loading", "text": "Loading image…", "visible": "block"}
    assert results["pending"]["ready"] == "ready"
    # A single-image gallery has no chevrons, so the free area is the full
    # width: (1440 - 1100) / 2 = 170, and 68 + (756 - 620) / 2 = 136.
    assert parse_transform(results["pending"]["transform"]) == {"x": 170, "y": 136, "scale": 1}
    assert results["failure"] == {"status": "error", "text": "Unable to load image", "display": "block"}


def test_file_actions_follow_the_image_kind() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "local",
            "steps": [
                "api.dispatch(plot, 'click');",
                """const stageNode = stage;
                   const open = stage.querySelector('.imageViewerActions button');
                   const download = stage.querySelectorAll('.imageViewerActions button')[1];
                   const before = { openHidden: open.hidden, downloadHidden: download.hidden };
                   download.fireOwn('click', { type: 'click', target: download });
                   const afterDownload = stageNode.style.display;
                   open.fireOwn('click', { type: 'click', target: open });
                   return { before, afterDownload, display: stageNode.style.display, opened, downloads, focus: doc.activeElement === plot };""",
            ],
        },
        {
            "name": "remote",
            "images": [{"key": "remote", "name": "chart.png", "url": "https://example.com/chart.png", "width": 400, "height": 300, "reference": "https://example.com/chart.png"}],
            "steps": [
                "api.dispatch(remote, 'click');",
                """const open = stage.querySelector('.imageViewerActions button');
                   return { openHidden: open.hidden, actionsHidden: stage.querySelector('.imageViewerActions').hidden, name: stage.querySelector('.imageViewerName').textContent };""",
            ],
        },
    ])
    assert results["local"]["before"] == {"openHidden": False, "downloadHidden": False}
    # Downloading keeps the viewer up; the name is the file's, not the URL's.
    assert results["local"]["afterDownload"] == "block"
    # Opening the file closes the viewer first (focus back on the thumbnail,
    # which the file viewer then records), then hands over the reference.
    assert results["local"]["display"] == "none"
    assert results["local"]["focus"] is True
    assert results["local"]["opened"] == ["./latency.png"]
    assert results["local"]["downloads"] == [{"url": "/api/sessions/s/file/blob?path=latency.png", "name": "latency.png"}]
    # A remote image is not a file the app can read or download same-origin:
    # neither action is offered.
    assert results["remote"] == {"openHidden": True, "actionsHidden": True, "name": "chart.png"}


def test_the_file_viewers_image_opens_as_a_single_image_gallery() -> None:
    results = run_suite([
        {
            "name": "file-image",
            "steps": [
                """const fileImage = el('img', { class: 'fileImage', alt: 'plots/latency.png' });
                   fileImage.src = '/api/sessions/s/file/blob?path=plots/latency.png';
                   fileImage.naturalWidth = 1100; fileImage.naturalHeight = 620;
                   fileImage.complete = true;
                   fileImage.rect = { left: 300, top: 200, width: 550, height: 310 };
                   fileViewer.appendChild(fileImage);
                   controller.stampThumbnails();
                   const role = fileImage.getAttribute('role');
                   api.dispatch(fileImage, 'click');
                   return {
                     display: stage.style.display,
                     name: stage.querySelector('.imageViewerName').textContent,
                     count: stage.querySelector('.imageViewerCount').textContent,
                     openHidden: stage.querySelector('.imageViewerActions button').hidden,
                     navHidden: stage.querySelector('.imageViewerPrevious').hidden,
                     role,
                     path: stage.querySelector('.imageViewerName').title,
                   };""",
            ],
        },
    ])
    # One image, no counter, no chevrons, and no "Open file": it is already
    # the file viewer's file.
    assert results["file-image"] == {
        "display": "block", "name": "latency.png", "count": "", "openHidden": True, "navHidden": True,
        "role": "button", "path": "plots/latency.png",
    }


def test_transcript_shortcuts_and_other_escape_handlers_never_fire_while_open() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "keys",
            "steps": [
                "api.dispatch(shot, 'click');",
                """const seen = [];
                   // The app's shortcut handlers: bubble listeners on the document,
                   // and capture listeners registered after the viewer's.
                   doc.addEventListener('keydown', (event) => seen.push(`bubble:${event.key}`));
                   doc.addEventListener('keydown', (event) => seen.push(`capture:${event.key}`), true);
                   const events = ['j', 'k', 'd', 'u', 'G', 'D', 'N', 'i', '/'].map((key) => press(key));
                   const escape = press('Escape');
                   const afterEscape = stage.style.display;
                   api.dispatch(stage.querySelector('.imageViewerClose'), 'click');
                   return { seen, afterEscape, display: stage.style.display, prevented: events.map((event) => event.defaultPrevented), escapePrevented: escape.defaultPrevented };""",
            ],
        },
        {
            **three_images(),
            "name": "hint-mode",
            "steps": [
                "api.dispatch(shot, 'click');",
                """hints.active = true;
                   press('b');
                   hints.active = false;
                   press('f');
                   return { handled: hints.handled, entered: hints.entered, display: stage.style.display };""",
            ],
        },
        {
            **three_images(),
            "name": "tab",
            "steps": [
                "api.dispatch(shot, 'click');",
                """const tab = press('Tab');
                   const first = doc.activeElement;
                   press('Tab', { shiftKey: true });
                   return {
                     prevented: tab.defaultPrevented,
                     firstInViewer: stage.contains(first) && first.tagName === 'BUTTON',
                     wrapped: doc.activeElement.getAttribute('aria-label'),
                   };""",
            ],
        },
        {
            **three_images(),
            "name": "closed",
            "steps": [
                """const seen = [];
                   doc.addEventListener('keydown', (event) => seen.push(event.key));
                   const event = press('j');
                   return { seen, prevented: event.defaultPrevented };""",
            ],
        },
    ])
    # The transcript's own handlers are on the document; none of them may see a
    # key while the viewer is open.
    # Escape is consumed without exiting the modal (a single Escape dismisses
    # no dialog), and no other Escape handler sees it either; its own close
    # button is what closes the viewer.
    assert results["keys"]["seen"] == []
    assert results["keys"]["afterEscape"] == "block"
    assert results["keys"]["display"] == "none"
    assert results["keys"]["escapePrevented"] is True
    # `j`/`k` pan and are consumed; a key the viewer has no use for keeps its
    # browser default but still never reaches the app.
    assert results["keys"]["prevented"] == [True, True, False, False, False, False, False, False, False]
    # Hint mode gets the keys itself (a non-label key must not fall through to
    # the app's shortcuts), and `f` enters it.
    assert results["hint-mode"]["handled"] == ["b"]
    assert results["hint-mode"]["entered"] == 1
    assert results["hint-mode"]["display"] == "block"
    # Tab is trapped in the viewer: forward lands on its first control, and
    # backward from there wraps to its last.
    assert results["tab"] == {"prevented": True, "firstInViewer": True, "wrapped": "Actual size"}
    # Closed: keys are untouched.
    assert results["closed"] == {"seen": ["j"], "prevented": False}


def test_the_gallery_follows_a_re_render_and_a_removed_image() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "rebind",
            "steps": [
                "api.dispatch(plot, 'click');",
                """const markup = plot.parentNode;
                   markup.removeChild(plot);
                   const replacement = el('img', { alt: 'latency.png', src: '/api/sessions/s/file/blob?path=latency.png' });
                   replacement.dataset.codoxearImageOriginalSrc = './latency.png';
                   replacement.naturalWidth = 1100; replacement.naturalHeight = 620; replacement.complete = true;
                   replacement.rect = { left: 40, top: 200, width: 200, height: 120 };
                   markup.appendChild(replacement);
                   press('ArrowRight');
                   return { display: stage.style.display, name: stage.querySelector('.imageViewerName').textContent, count: stage.querySelector('.imageViewerCount').textContent };""",
            ],
        },
        {
            **three_images(),
            "name": "removed",
            "steps": [
                "api.dispatch(plot, 'click');",
                "plot.remove();",
                "press('ArrowRight');",
                "return { display: stage.style.display, name: stage.querySelector('.imageViewerName').textContent, count: stage.querySelector('.imageViewerCount').textContent }",
            ],
        },
    ])
    # A re-render replaced the node; the same image is found again by URL, so
    # "next" is still the image after it.
    assert results["rebind"] == {"display": "block", "name": "mark.png", "count": "3 / 3"}
    # The image is gone: "next" is the image that took its place.
    assert results["removed"] == {"display": "block", "name": "mark.png", "count": "2 / 2"}


def test_dispose_closes_and_unregisters() -> None:
    results = run_suite([
        {
            **three_images(),
            "name": "dispose",
            "steps": [
                "api.dispatch(plot, 'click');",
                "controller.dispose();",
                """const after = { display: stage.style.display, parent: stage.parentNode, history: win.history.entries.length };
                   sessionState.select('session-zzz');
                   return after;""",
            ],
        },
    ])
    assert results["dispose"] == {"display": "none", "parent": None, "history": 1}
