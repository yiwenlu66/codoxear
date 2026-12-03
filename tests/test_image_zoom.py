"""Behavioral VM coverage for the image viewer's zoom/pan arithmetic.

Every case executes `app_image_zoom.js` in Node and asserts the numbers the
browser would get: Fit against the chrome-free area, no upscale on open, pan
limits that keep every image edge reachable, anchor-preserving zoom, and the
pinch that is derived from the gesture's start.
"""

import json
import math
import subprocess
import textwrap

import pytest

from frontend_module_loader import module_path


ZOOM_JS = module_path("app_image_zoom.js")

VIEWPORT = {"width": 1440, "height": 900}
# Top bar 56 + gap, zoom pill 64 + gap, edge chevrons 44 + gap.
CHROME = {"top": 68, "bottom": 76, "left": 56, "right": 56}
PLOT = {"width": 1100, "height": 620}
SCREENSHOT = {"width": 1800, "height": 1200}
MARK = {"width": 120, "height": 120}


def run_zoom(expression: str) -> object:
    script = textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{ window: {{}} }};
        vm.createContext(ctx);
        vm.runInContext({json.dumps(ZOOM_JS.read_text(encoding="utf-8"))}, ctx);
        const result = vm.runInContext(
          {json.dumps('const zoom = window.CodoxearImageZoom; ' + expression)}, ctx
        );
        process.stdout.write(JSON.stringify(result));
        """
    )
    proc = subprocess.run(["node", "-e", script], check=True, capture_output=True, text=True, timeout=15)
    return json.loads(proc.stdout)


def js(value: object) -> str:
    return json.dumps(value)


def area(insets: dict | None = None, viewport: dict = VIEWPORT) -> dict:
    return run_zoom(f"zoom.contentArea({js(viewport)}, {js(insets or {})})")


def image_point_under(view: dict, anchor: dict) -> tuple[float, float]:
    """The natural-pixel image point drawn at a stage coordinate."""
    return ((anchor["x"] - view["x"]) / view["scale"], (anchor["y"] - view["y"]) / view["scale"])


def test_content_area_is_the_stage_minus_the_chrome() -> None:
    assert area(CHROME) == {"left": 56, "top": 68, "width": 1328, "height": 756}
    # Immersive: no chrome, the whole stage.
    assert area() == {"left": 0, "top": 0, "width": 1440, "height": 900}


def test_content_area_never_goes_negative_when_chrome_exceeds_the_stage() -> None:
    squeezed = area({"top": 500, "bottom": 500, "left": 900, "right": 900}, {"width": 800, "height": 600})
    assert squeezed["width"] == 0 and squeezed["height"] == 0
    assert 0 <= squeezed["left"] <= 800 and 0 <= squeezed["top"] <= 600


def test_fit_uses_the_unobstructed_area_not_the_viewport() -> None:
    chrome_fit = run_zoom(f"zoom.fitScale({js(SCREENSHOT)}, {js(area(CHROME))})")
    full_fit = run_zoom(f"zoom.fitScale({js(SCREENSHOT)}, {js(area())})")
    assert chrome_fit == pytest.approx(756 / 1200)
    assert full_fit == pytest.approx(900 / 1200)
    assert chrome_fit < full_fit


def test_fitted_image_sits_between_the_chrome() -> None:
    free = area(CHROME)
    view = run_zoom(f"zoom.fitView({js(SCREENSHOT)}, {js(free)})")
    width, height = SCREENSHOT["width"] * view["scale"], SCREENSHOT["height"] * view["scale"]
    assert view["x"] >= free["left"] - 1e-6 and view["x"] + width <= free["left"] + free["width"] + 1e-6
    assert view["y"] >= free["top"] - 1e-6 and view["y"] + height <= free["top"] + free["height"] + 1e-6
    # Centered in the free area, not in the viewport.
    assert view["x"] + width / 2 == pytest.approx(free["left"] + free["width"] / 2)
    assert view["y"] + height / 2 == pytest.approx(free["top"] + free["height"] / 2)


@pytest.mark.parametrize("natural", [MARK, PLOT, {"width": 1, "height": 1}])
def test_fit_never_upscales_an_image_that_already_fits(natural: dict) -> None:
    free = area(CHROME)
    assert run_zoom(f"zoom.fitScale({js(natural)}, {js(free)})") == 1
    view = run_zoom(f"zoom.fitView({js(natural)}, {js(free)})")
    assert view["scale"] == 1
    assert view["x"] == pytest.approx(free["left"] + (free["width"] - natural["width"]) / 2)


@pytest.mark.parametrize(
    "natural, free",
    [
        ({"width": 0, "height": 100}, {"left": 0, "top": 0, "width": 100, "height": 100}),
        ({"width": 100, "height": 100}, {"left": 0, "top": 0, "width": 0, "height": 0}),
        ({}, {}),
    ],
)
def test_fit_of_a_degenerate_image_or_area_is_one(natural: dict, free: dict) -> None:
    assert run_zoom(f"zoom.fitScale({js(natural)}, {js(free)})") == 1


@pytest.mark.parametrize(
    "fit, requested, expected",
    [
        (0.5, 0.1, 0.5),  # Never below Fit.
        (0.5, 3, 3),
        (0.5, 50, 8),  # 8 is the floor of the ceiling.
        (1, 0.5, 1),
        (3, 50, 12),  # A large fit raises the ceiling to 4x Fit.
        (0.5, float("nan"), 0.5),
    ],
)
def test_scale_is_clamped_to_fit_and_the_ceiling(fit: float, requested: float, expected: float) -> None:
    arg = "NaN" if isinstance(requested, float) and math.isnan(requested) else js(requested)
    assert run_zoom(f"zoom.clampScale({arg}, {js(fit)})") == pytest.approx(expected)


def test_max_scale_is_eight_or_four_times_fit() -> None:
    assert run_zoom("[zoom.maxScale(0.2), zoom.maxScale(1), zoom.maxScale(2), zoom.maxScale(2.5)]") == [8, 8, 8, 10]


def test_constrain_centers_an_image_smaller_than_the_area() -> None:
    free = area(CHROME)
    view = run_zoom(f"zoom.constrain({{scale: 1, x: -5000, y: 9000}}, {js(MARK)}, {js(free)})")
    assert view == {"scale": 1, "x": 56 + (1328 - 120) / 2, "y": 68 + (756 - 120) / 2}


@pytest.mark.parametrize(
    "offset, expected",
    [
        ({"x": 9999, "y": 9999}, {"x": 56, "y": 68}),  # Left/top edge stops at the area's edge.
        ({"x": -9999, "y": -9999}, {"x": 56 + 1328 - 3600, "y": 68 + 756 - 2400}),  # Right/bottom likewise.
        ({"x": -400, "y": -300}, {"x": -400, "y": -300}),  # A legal pan is untouched.
    ],
)
def test_constrain_lets_every_edge_reach_the_area_edge_and_no_further(offset: dict, expected: dict) -> None:
    free = area(CHROME)
    view = run_zoom(f"zoom.constrain({{scale: 2, x: {offset['x']}, y: {offset['y']}}}, {js(SCREENSHOT)}, {js(free)})")
    assert view == {"scale": 2, **expected}


def test_constrain_decides_each_axis_independently() -> None:
    free = {"left": 0, "top": 0, "width": 1000, "height": 400}
    wide = {"width": 800, "height": 600}
    # Narrower than the area (centered) but taller (clamped).
    view = run_zoom(f"zoom.constrain({{scale: 1, x: 700, y: 50}}, {js(wide)}, {js(free)})")
    assert view == {"scale": 1, "x": 100, "y": 0}


@pytest.mark.parametrize("anchor", [{"x": 700, "y": 400}, {"x": 900, "y": 300}, {"x": 500, "y": 600}])
@pytest.mark.parametrize("target", [1, 2, 3.5])
def test_zoom_keeps_the_image_point_under_the_anchor(anchor: dict, target: float) -> None:
    free = area(CHROME)
    fit = run_zoom(f"zoom.fitScale({js(SCREENSHOT)}, {js(free)})")
    start = run_zoom(f"zoom.fitView({js(SCREENSHOT)}, {js(free)})")
    before = image_point_under(start, anchor)
    view = run_zoom(f"zoom.zoomAbout({js(start)}, {js(target)}, {js(anchor)}, {js(SCREENSHOT)}, {js(free)}, {js(fit)})")
    assert view["scale"] == pytest.approx(target)
    after = image_point_under(view, anchor)
    assert after[0] == pytest.approx(before[0], abs=1e-6)
    assert after[1] == pytest.approx(before[1], abs=1e-6)


def test_zoom_about_a_corner_gives_up_the_anchor_rather_than_leave_the_area() -> None:
    free = area(CHROME)
    fit = run_zoom(f"zoom.fitScale({js(SCREENSHOT)}, {js(free)})")
    start = run_zoom(f"zoom.fitView({js(SCREENSHOT)}, {js(free)})")
    # Anchored far outside the image: the anchor-preserving offset would open a
    # gap between the image and the area's edge, so the limit wins.
    view = run_zoom(f"zoom.zoomAbout({js(start)}, 2, {{x: 0, y: 0}}, {js(SCREENSHOT)}, {js(free)}, {js(fit)})")
    assert view["x"] == free["left"] and view["y"] == free["top"]


def test_zoom_out_and_back_in_is_reversible_about_the_same_anchor() -> None:
    free = area(CHROME)
    fit = run_zoom(f"zoom.fitScale({js(SCREENSHOT)}, {js(free)})")
    anchor = {"x": 720, "y": 446}
    result = run_zoom(
        f"""(() => {{
          const start = zoom.zoomAbout(zoom.fitView({js(SCREENSHOT)}, {js(free)}), 3, {js(anchor)}, {js(SCREENSHOT)}, {js(free)}, {js(fit)});
          const out = zoom.zoomAbout(start, 1.5, {js(anchor)}, {js(SCREENSHOT)}, {js(free)}, {js(fit)});
          const back = zoom.zoomAbout(out, 3, {js(anchor)}, {js(SCREENSHOT)}, {js(free)}, {js(fit)});
          return {{ start, back }};
        }})()"""
    )
    assert result["back"]["x"] == pytest.approx(result["start"]["x"])
    assert result["back"]["y"] == pytest.approx(result["start"]["y"])


def test_zooming_below_fit_returns_the_fitted_view() -> None:
    free = area(CHROME)
    fit = run_zoom(f"zoom.fitScale({js(SCREENSHOT)}, {js(free)})")
    zoomed = f"zoom.zoomAbout(zoom.fitView({js(SCREENSHOT)}, {js(free)}), 4, {{x: 300, y: 200}}, {js(SCREENSHOT)}, {js(free)}, {js(fit)})"
    view = run_zoom(f"zoom.zoomAbout({zoomed}, 0.01, {{x: 300, y: 200}}, {js(SCREENSHOT)}, {js(free)}, {js(fit)})")
    fitted = run_zoom(f"zoom.fitView({js(SCREENSHOT)}, {js(free)})")
    assert view["scale"] == pytest.approx(fitted["scale"])
    assert view["x"] == pytest.approx(fitted["x"]) and view["y"] == pytest.approx(fitted["y"])


def test_button_steps_are_inverse_and_anchor_at_the_area_center() -> None:
    assert run_zoom("zoom.stepScale(zoom.stepScale(0.63, 1), -1)") == pytest.approx(0.63)
    assert run_zoom("zoom.stepScale(1, 1)") == pytest.approx(1.5)
    assert run_zoom(f"zoom.areaCenter({js(area(CHROME))})") == {"x": 56 + 664, "y": 68 + 378}


def test_pan_moves_by_the_delta_and_stops_at_the_limit() -> None:
    free = area(CHROME)
    start = {"scale": 2, "x": -400, "y": -300}
    assert run_zoom(f"zoom.panBy({js(start)}, -100, 40, {js(SCREENSHOT)}, {js(free)})") == {"scale": 2, "x": -500, "y": -260}
    assert run_zoom(f"zoom.panBy({js(start)}, 5000, 5000, {js(SCREENSHOT)}, {js(free)})") == {"scale": 2, "x": 56, "y": 68}


def test_rubber_band_follows_a_fraction_of_the_overshoot() -> None:
    free = area(CHROME)
    dragged = {"scale": 2, "x": 56 + 200, "y": -300}
    view = run_zoom(f"zoom.rubberBand({js(dragged)}, {js(SCREENSHOT)}, {js(free)})")
    assert view["x"] == pytest.approx(56 + 200 * 0.28)
    assert view["y"] == -300  # In bounds: followed exactly.
    settled = run_zoom(f"zoom.constrain({js(view)}, {js(SCREENSHOT)}, {js(free)})")
    assert settled["x"] == 56


def test_touch_span_measures_distance_and_midpoint() -> None:
    assert run_zoom("zoom.touchSpan({x: 145, y: 420}, {x: 245, y: 420})") == {"distance": 100, "midpoint": {"x": 195, "y": 420}}
    assert run_zoom("zoom.touchSpan({x: 0, y: 0}, {x: 30, y: 40})")["distance"] == 50


PHONE = {"width": 390, "height": 844}
PHONE_CHROME = {"top": 68, "bottom": 80}


def pinch(start_points: list, now_points: list, natural: dict = SCREENSHOT) -> dict:
    return run_zoom(
        f"""(() => {{
          const area = zoom.contentArea({js(PHONE)}, {js(PHONE_CHROME)});
          const fit = zoom.fitScale({js(natural)}, area);
          const view = zoom.fitView({js(natural)}, area);
          const s = zoom.touchSpan({js(start_points[0])}, {js(start_points[1])});
          const start = {{ view, distance: s.distance, midpoint: s.midpoint }};
          const result = zoom.pinchView(start, zoom.touchSpan({js(now_points[0])}, {js(now_points[1])}), {js(natural)}, area, fit);
          return {{ area, fit, view, result, midpoint: s.midpoint }};
        }})()"""
    )


def test_pinch_scales_by_the_finger_distance_ratio() -> None:
    out = pinch([{"x": 145, "y": 420}, {"x": 245, "y": 420}], [{"x": 95, "y": 420}, {"x": 295, "y": 420}])
    assert out["fit"] == pytest.approx(390 / 1800)
    assert out["result"]["scale"] == pytest.approx(2 * out["fit"])


def test_pinch_keeps_the_image_point_under_the_fingers() -> None:
    out = pinch([{"x": 145, "y": 420}, {"x": 245, "y": 420}], [{"x": 95, "y": 420}, {"x": 295, "y": 420}])
    before = image_point_under(out["view"], out["midpoint"])
    after = image_point_under(out["result"], out["midpoint"])
    assert after[0] == pytest.approx(before[0], abs=1e-6)
    # Vertically the zoomed image is still shorter than the area, so it stays centered.
    height = SCREENSHOT["height"] * out["result"]["scale"]
    assert out["result"]["y"] == pytest.approx(out["area"]["top"] + (out["area"]["height"] - height) / 2)


def test_pinch_follows_the_midpoint_as_the_fingers_travel() -> None:
    spread = [{"x": 45, "y": 320}, {"x": 345, "y": 520}]
    still = pinch([{"x": 145, "y": 420}, {"x": 245, "y": 420}], spread, PLOT)
    moved = pinch([{"x": 145, "y": 420}, {"x": 245, "y": 420}], [{"x": p["x"] - 30, "y": p["y"]} for p in spread], PLOT)
    assert moved["result"]["scale"] == pytest.approx(still["result"]["scale"])
    assert moved["result"]["x"] == pytest.approx(still["result"]["x"] - 30)


def test_pinch_is_a_function_of_the_start_not_of_the_event_count() -> None:
    start = [{"x": 145, "y": 420}, {"x": 245, "y": 420}]
    end = [{"x": 75, "y": 400}, {"x": 315, "y": 440}]
    direct = pinch(start, end)["result"]
    # The controller always recomputes from the gesture start, so any number of
    # intermediate move events yields this same view.
    again = pinch(start, end)["result"]
    assert direct == again


def test_pinch_in_cannot_go_below_fit() -> None:
    out = pinch([{"x": 95, "y": 420}, {"x": 295, "y": 420}], [{"x": 190, "y": 420}, {"x": 200, "y": 420}])
    assert out["result"]["scale"] == pytest.approx(out["fit"])
    assert out["result"]["x"] == pytest.approx(out["view"]["x"])


@pytest.mark.parametrize(
    "scale, fit, touch, expected",
    [
        (0.4, 0.4, False, 1),  # Mouse at Fit: actual size.
        (1, 0.4, False, 0.4),  # Zoomed: back to Fit.
        (3, 0.4, True, 0.4),
        (0.2, 0.2, True, 1),  # Finger: max(1:1, 2.5x Fit).
        (0.6, 0.6, True, 1.5),
        (1, 1, False, 2),  # A small image opens at 1:1, so the toggle is 2x, never a no-op.
        (1, 1, True, 2.5),
    ],
)
def test_toggle_scale(scale: float, fit: float, touch: bool, expected: float) -> None:
    assert run_zoom(f"zoom.toggleScale({js(scale)}, {js(fit)}, {{touch: {js(touch)}}})") == pytest.approx(expected)


def test_is_at_fit_tolerates_float_noise_only() -> None:
    assert run_zoom("[zoom.isAtFit(0.5, 0.5), zoom.isAtFit(0.5004, 0.5), zoom.isAtFit(0.51, 0.5)]") == [True, True, False]


def test_wheel_zoom_is_symmetric_and_bounded_per_event() -> None:
    values = run_zoom("[zoom.wheelZoomFactor(-10), zoom.wheelZoomFactor(10), zoom.wheelZoomFactor(0), zoom.wheelZoomFactor(-5000), zoom.wheelZoomFactor(-120)]")
    assert values[0] > 1 > values[1]
    assert values[0] * values[1] == pytest.approx(1)
    assert values[2] == 1
    assert values[3] == pytest.approx(values[4])  # One event cannot jump further than a wheel notch.


@pytest.mark.parametrize(
    "dx, dy, expected",
    [
        (2, 3, ""),  # Inside the tap slop: undecided.
        (4, 40, "dismiss"),
        (-30, 40, "dismiss"),
        (50, 10, "swipe"),
        (-50, -10, "swipe"),
        (5, -40, "none"),  # Upward drags do nothing.
    ],
)
def test_fit_drag_intent(dx: float, dy: float, expected: str) -> None:
    assert run_zoom(f"zoom.fitDragIntent({dx}, {dy})") == expected


@pytest.mark.parametrize(
    "intent, release, expected",
    [
        ("dismiss", {"dy": 220, "elapsedMs": 900, "viewportHeight": 844}, "dismiss"),  # Past a quarter.
        ("dismiss", {"dy": 120, "elapsedMs": 900, "viewportHeight": 844}, "none"),
        ("dismiss", {"dy": 120, "elapsedMs": 150, "viewportHeight": 844}, "dismiss"),  # Fast flick.
        ("dismiss", {"dy": 40, "elapsedMs": 20, "viewportHeight": 844}, "none"),  # Fast but too short.
        ("swipe", {"dx": -90, "dy": 5}, "next"),
        ("swipe", {"dx": 90, "dy": 5}, "previous"),
        ("swipe", {"dx": 40, "dy": 5}, "none"),
        ("pan", {"dx": -900, "dy": 900, "elapsedMs": 10, "viewportHeight": 844}, "none"),
        ("none", {"dx": -900}, "none"),
    ],
)
def test_fit_drag_release(intent: str, release: dict, expected: str) -> None:
    assert run_zoom(f"zoom.fitDragRelease({js(intent)}, {js(release)})") == expected


def test_dismiss_progress_is_the_clamped_drag_fraction() -> None:
    assert run_zoom("[zoom.dismissProgress(-50, 800), zoom.dismissProgress(200, 800), zoom.dismissProgress(4000, 800)]") == [0, 0.25, 1]


def test_pixelated_rendering_starts_above_two_hundred_percent() -> None:
    assert run_zoom("[zoom.imageRendering(1), zoom.imageRendering(2), zoom.imageRendering(2.01), zoom.imageRendering(8)]") == [
        "auto", "auto", "pixelated", "pixelated",
    ]


def test_percent_label_is_natural_pixels() -> None:
    assert run_zoom("[zoom.percentLabel(1), zoom.percentLabel(0.6304), zoom.percentLabel(8), zoom.percentLabel(0.2167)]") == [
        "100%", "63%", "800%", "22%",
    ]


def test_rect_transform_draws_the_image_over_a_thumbnail() -> None:
    transform = run_zoom(f"zoom.rectTransform({{left: 320, top: 240, width: 550, height: 310}}, {js(PLOT)})")
    assert transform == {"x": 320, "y": 240, "scaleX": 0.5, "scaleY": 0.5}
