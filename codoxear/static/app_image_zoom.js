/**
 * Pure geometry for the image viewer (`app_image_viewer.js`).
 *
 * Units. `scale` is CSS px per natural image px, so 1 is "100%" — one image
 * pixel per CSS pixel — and the readout is a statement about the image, not
 * about the window. A view is `{scale, x, y}`: the image is laid out at its
 * natural size with `transform-origin: 0 0` and
 * `transform: translate(x, y) scale(scale)`, so `(x, y)` is the stage position
 * of the image's top-left corner.
 *
 * Area. Fit and pan limits are computed against the *unobstructed* part of the
 * stage — what is left between the top bar, the zoom pill / phone bottom bar
 * and the edge prev/next buttons — never against the whole viewport. Fitting to
 * the viewport put the zoom pill on top of the image's bottom edge, and
 * clamping to it let a zoomed image keep its edges under the chrome for good.
 *
 * Everything here is DOM-free: the controller measures, this module decides.
 */

const MAX_SCALE_FLOOR = 8;
const MAX_SCALE_FIT_MULTIPLE = 4;
const BUTTON_ZOOM_STEP = 1.5;
const PIXELATED_ABOVE_SCALE = 2;
const TOUCH_TOGGLE_FIT_MULTIPLE = 2.5;
const FIT_EPSILON = 0.001;
const RUBBER_BAND_RESISTANCE = 0.28;
const TAP_SLOP_PX = 6;
const SWIPE_DISTANCE_PX = 60;
const DISMISS_DISTANCE_RATIO = 0.25;
const DISMISS_FLICK_DISTANCE_PX = 60;
const DISMISS_FLICK_PX_PER_MS = 0.6;
const WHEEL_ZOOM_RATE = 0.005;
const WHEEL_DELTA_LIMIT = 120;

function finite(value, fallback = 0) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function positive(value, fallback) {
  const number = Number(value);
  return Number.isFinite(number) && number > 0 ? number : fallback;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

/** The stage rectangle left over once the chrome's insets are removed. */
function contentArea(viewport, insets = {}) {
  const width = positive(viewport && viewport.width, 0);
  const height = positive(viewport && viewport.height, 0);
  const left = clamp(finite(insets.left), 0, width);
  const top = clamp(finite(insets.top), 0, height);
  const right = clamp(finite(insets.right), 0, width - left);
  const bottom = clamp(finite(insets.bottom), 0, height - top);
  return { left, top, width: width - left - right, height: height - top - bottom };
}

/**
 * The scale at which the whole image is visible inside `area`, capped at 1:
 * a small image opens at its own size instead of being enlarged into a blur.
 */
function fitScale(natural, area) {
  const width = positive(natural && natural.width, 0);
  const height = positive(natural && natural.height, 0);
  const areaWidth = positive(area && area.width, 0);
  const areaHeight = positive(area && area.height, 0);
  if (!width || !height || !areaWidth || !areaHeight) return 1;
  return Math.min(1, areaWidth / width, areaHeight / height);
}

function maxScale(fit) {
  return Math.max(MAX_SCALE_FLOOR, MAX_SCALE_FIT_MULTIPLE * positive(fit, 1));
}

/** Zoom never goes below Fit (there is nothing to see there) or above the cap. */
function clampScale(scale, fit) {
  const floor = positive(fit, 1);
  return clamp(positive(scale, floor), floor, maxScale(floor));
}

function isAtFit(scale, fit) {
  return positive(scale, 1) <= positive(fit, 1) + FIT_EPSILON;
}

function constrainAxis(offset, imageSize, areaStart, areaSize) {
  // Smaller than the area: there is nothing to pan, so the axis is centered.
  if (imageSize <= areaSize) return areaStart + (areaSize - imageSize) / 2;
  // Larger: either edge may be brought exactly to the area's edge, no further.
  return clamp(offset, areaStart + areaSize - imageSize, areaStart);
}

/** The nearest view whose image lies legally inside `area` at the same scale. */
function constrain(view, natural, area) {
  const scale = positive(view && view.scale, 1);
  return {
    scale,
    x: constrainAxis(finite(view && view.x), positive(natural && natural.width, 0) * scale, finite(area && area.left), positive(area && area.width, 0)),
    y: constrainAxis(finite(view && view.y), positive(natural && natural.height, 0) * scale, finite(area && area.top), positive(area && area.height, 0)),
  };
}

/** The view an image opens with: Fit, centered in the unobstructed area. */
function fitView(natural, area) {
  return constrain({ scale: fitScale(natural, area), x: 0, y: 0 }, natural, area);
}

/**
 * Zoom to `nextScale` keeping the image point under `anchor` (stage
 * coordinates) where it is. This is the one zoom primitive: buttons and keys
 * anchor at the area's center, the wheel and double-click at the cursor, a
 * pinch at the fingers' midpoint.
 */
function zoomAbout(view, nextScale, anchor, natural, area, fit) {
  const scale = positive(view && view.scale, 1);
  const next = clampScale(nextScale, fit);
  const ratio = next / scale;
  const anchorX = finite(anchor && anchor.x);
  const anchorY = finite(anchor && anchor.y);
  return constrain({
    scale: next,
    x: anchorX - (anchorX - finite(view && view.x)) * ratio,
    y: anchorY - (anchorY - finite(view && view.y)) * ratio,
  }, natural, area);
}

function areaCenter(area) {
  return {
    x: finite(area && area.left) + positive(area && area.width, 0) / 2,
    y: finite(area && area.top) + positive(area && area.height, 0) / 2,
  };
}

function panBy(view, dx, dy, natural, area) {
  return constrain({ scale: view.scale, x: finite(view.x) + finite(dx), y: finite(view.y) + finite(dy) }, natural, area);
}

/**
 * A finger drag past a pan limit moves the image by a fraction of the
 * overshoot instead of stopping dead; the caller settles it with `constrain`
 * on release.
 */
function rubberBand(view, natural, area, resistance = RUBBER_BAND_RESISTANCE) {
  const legal = constrain(view, natural, area);
  return {
    scale: legal.scale,
    x: legal.x + (finite(view.x) - legal.x) * resistance,
    y: legal.y + (finite(view.y) - legal.y) * resistance,
  };
}

function touchSpan(first, second) {
  return {
    distance: Math.hypot(finite(second.x) - finite(first.x), finite(second.y) - finite(first.y)),
    midpoint: { x: (finite(first.x) + finite(second.x)) / 2, y: (finite(first.y) + finite(second.y)) / 2 },
  };
}

/**
 * A two-finger pinch, always derived from the gesture's *start*: scale by the
 * change in finger distance about the starting midpoint, then follow the
 * midpoint's own travel. Recomputing from the start (rather than accumulating
 * per event) keeps the image point under the fingers fixed however many move
 * events arrive.
 */
function pinchView(start, span, natural, area, fit) {
  const startDistance = positive(start && start.distance, 0);
  if (!startDistance) return constrain(start.view, natural, area);
  const zoomed = zoomAbout(start.view, start.view.scale * (positive(span.distance, startDistance) / startDistance), start.midpoint, natural, area, fit);
  return panBy(zoomed, finite(span.midpoint.x) - finite(start.midpoint.x), finite(span.midpoint.y) - finite(start.midpoint.y), natural, area);
}

/**
 * Where a double-click / double-tap / readout click goes: back to Fit when
 * zoomed; otherwise to 1:1 with a mouse and to max(1:1, 2.5×Fit) with a finger
 * (a phone's Fit is small enough that 1:1 alone is often barely a zoom). An
 * image that already opens at 1:1 has no "1:1" to go to, so it takes 2×
 * instead of leaving the gesture dead.
 */
function toggleScale(scale, fit, { touch = false } = {}) {
  const floor = positive(fit, 1);
  if (!isAtFit(scale, floor)) return floor;
  if (touch) return Math.max(1, TOUCH_TOGGLE_FIT_MULTIPLE * floor);
  return floor < 1 - FIT_EPSILON ? 1 : 2 * floor;
}

function stepScale(scale, direction) {
  return direction < 0 ? positive(scale, 1) / BUTTON_ZOOM_STEP : positive(scale, 1) * BUTTON_ZOOM_STEP;
}

/** ctrl/⌘+wheel and trackpad pinch: exponential, bounded per event so one mouse notch is not a jump. */
function wheelZoomFactor(deltaY) {
  return Math.exp(-clamp(finite(deltaY), -WHEEL_DELTA_LIMIT, WHEEL_DELTA_LIMIT) * WHEEL_ZOOM_RATE);
}

/**
 * What a one-finger drag at Fit is doing, decided once it leaves the tap
 * slop: mostly-downward is a dismiss, mostly-horizontal is a gallery swipe,
 * anything else (an upward drag) is nothing.
 */
function fitDragIntent(dx, dy) {
  if (Math.hypot(finite(dx), finite(dy)) <= TAP_SLOP_PX) return "";
  if (finite(dy) > 0 && Math.abs(dy) > Math.abs(dx)) return "dismiss";
  if (Math.abs(dx) > Math.abs(dy)) return "swipe";
  return "none";
}

function dismissProgress(dy, viewportHeight) {
  return clamp(finite(dy) / positive(viewportHeight, 1), 0, 1);
}

/** The outcome of releasing a one-finger drag at Fit. */
function fitDragRelease(intent, { dx = 0, dy = 0, elapsedMs = 0, viewportHeight = 0 } = {}) {
  if (intent === "dismiss") {
    const far = dy > positive(viewportHeight, Infinity) * DISMISS_DISTANCE_RATIO;
    const flicked = dy > DISMISS_FLICK_DISTANCE_PX && dy / positive(elapsedMs, 1) > DISMISS_FLICK_PX_PER_MS;
    return far || flicked ? "dismiss" : "none";
  }
  if (intent === "swipe" && Math.abs(dx) > SWIPE_DISTANCE_PX) return dx < 0 ? "next" : "previous";
  return "none";
}

/** Above 200% the pixels are the subject (screenshots), so they stay crisp. */
function imageRendering(scale) {
  return positive(scale, 1) > PIXELATED_ABOVE_SCALE ? "pixelated" : "auto";
}

function percentLabel(scale) {
  return `${Math.round(positive(scale, 1) * 100)}%`;
}

/**
 * The view that draws the image exactly over `rect` (an on-screen thumbnail),
 * for the open/close morph. Non-uniform so a thumbnail whose box does not
 * share the image's aspect ratio still lines up.
 */
function rectTransform(rect, natural) {
  const width = positive(natural && natural.width, 1);
  const height = positive(natural && natural.height, 1);
  return {
    x: finite(rect && rect.left),
    y: finite(rect && rect.top),
    scaleX: positive(rect && rect.width, width) / width,
    scaleY: positive(rect && rect.height, height) / height,
  };
}

export {
  BUTTON_ZOOM_STEP,
  FIT_EPSILON,
  TAP_SLOP_PX,
  areaCenter,
  clampScale,
  constrain,
  contentArea,
  dismissProgress,
  fitDragIntent,
  fitDragRelease,
  fitScale,
  fitView,
  imageRendering,
  isAtFit,
  maxScale,
  panBy,
  percentLabel,
  pinchView,
  rectTransform,
  rubberBand,
  stepScale,
  toggleScale,
  touchSpan,
  wheelZoomFactor,
  zoomAbout,
};
