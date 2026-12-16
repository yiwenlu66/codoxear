"""Sidebar resize geometry and controller behavior in the frontend's Node VM."""

import subprocess

import pytest

from frontend_module_loader import module_path


HARNESS = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const vmWindow = {};
vm.runInNewContext(fs.readFileSync(process.argv[1], 'utf8'), { window: vmWindow });
const resize = vmWindow.CodoxearSidebarResize;
const key = 'codexweb.sidebarWidth';
const RESIZE_MEDIA = '(min-width: 881px) and (hover: hover) and (pointer: fine)';

function target() {
  const listeners = new Map();
  const attrs = new Map();
  return {
    listeners, attrs,
    addEventListener(type, fn) { listeners.set(type, fn); },
    removeEventListener(type, fn) { assert.equal(listeners.get(type), fn); listeners.delete(type); },
    setAttribute(name, value) { attrs.set(name, value); },
    removeAttribute(name) { attrs.delete(name); },
    fire(type, detail) {
      const event = { type, pointerId: 1, button: 0, isPrimary: true,
        preventDefault() { this.prevented = true; }, stopPropagation() {}, ...detail };
      listeners.get(type)?.(event);
      return event;
    },
  };
}

function fixture({ width = 1280, stored = null, collapsed = false, pointerFine = true, media = true } = {}) {
  const handle = target(), win = target(), doc = target();
  win.innerWidth = width;
  const mq = {
    matches: pointerFine, listeners: new Set(),
    addEventListener(type, fn) { assert.equal(type, 'change'); mq.listeners.add(fn); },
    removeEventListener(type, fn) { mq.listeners.delete(fn); },
    fire() { for (const fn of [...mq.listeners]) fn(); },
  };
  if (media) win.matchMedia = (query) => { assert.equal(query, RESIZE_MEDIA); return mq; };
  const classes = new Set(collapsed ? ['sidebar-collapsed'] : []);
  const styles = new Map();
  const captures = new Set();
  doc.body = { classList: { add: c => classes.add(c), remove: c => classes.delete(c), contains: c => classes.has(c) } };
  doc.documentElement = { ...target(), style: {
    setProperty: (prop, value) => styles.set(prop, value), removeProperty: prop => styles.delete(prop),
  } };
  handle.setPointerCapture = id => captures.add(id);
  handle.hasPointerCapture = id => captures.has(id);
  handle.releasePointerCapture = id => captures.delete(id);
  const notifications = [], writes = [];
  const cssWidth = () => styles.get('--sidebar-user-w') ?? null;
  const widthNow = () => Number(handle.attrs.get('aria-valuenow'));
  let collapseListener;
  const controller = resize.createSidebarResizeController({
    sidebarResizer: handle, documentTarget: doc, windowTarget: win,
    subscribeSidebarCollapsed(fn) { collapseListener = fn; return () => { collapseListener = null; }; },
    storageGetItem(k) { assert.equal(k, key); return stored; },
    storageSetItem(k, value) { assert.equal(k, key); stored = value; writes.push(value); },
    storageRemoveItem(k) { assert.equal(k, key); stored = null; writes.push(null); },
    onWidthChange() { notifications.push([cssWidth(), widthNow()]); },
  });
  return {
    handle, win, doc, classes, captures, controller, notifications, writes, cssWidth, widthNow, mq,
    saved: () => stored, subscribed: () => Boolean(collapseListener),
    setFine(next) { mq.matches = next; mq.fire(); },
    down: (clientX = widthNow(), event = {}) => handle.fire('pointerdown', { clientX, ...event }),
    move: (clientX, event = {}) => win.fire('pointermove', { clientX, ...event }),
    up: () => win.fire('pointerup'),
    press: (key, shiftKey = false) => handle.fire('keydown', { key, shiftKey }),
    collapse(next) {
      if (next) classes.add('sidebar-collapsed'); else classes.delete('sidebar-collapsed');
      collapseListener?.(next);
    },
    viewport(width) { win.innerWidth = width; win.fire('resize'); },
  };
}
"""


def run_js(scenario: str) -> None:
    result = subprocess.run(
        ["node", "-e", HARNESS + scenario, str(module_path("app_sidebar_resize.js"))],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_geometry_and_stored_width_parsing() -> None:
    run_js("""
    assert.deepEqual([881, 900, 1039, 1040, 1440].map(resize.maxWidth), [561, 580, 719, 720, 720]);
    assert.equal(resize.clampWidth(42, 1280), 300);
    assert.equal(resize.clampWidth(500.6, 1280), 501);
    assert.equal(resize.clampWidth(800, 881), 561);
    for (const [raw, expected] of [['300', 300], [' 380.6 ', 381], ['720', 720],
      [null, null], [' ', null], ['299', null], ['160', null], ['721', null], ['470px', null],
      ['4e2', null], ['0x200', null], ['Infinity', null]]) {
      assert.equal(resize.parseStoredWidth(raw), expected, String(raw));
    }
    """)


def test_startup_notifies_only_when_a_stored_width_is_restored() -> None:
    run_js("""
    const plain = fixture({ stored: null });
    assert.deepEqual(plain.notifications, []);
    assert.equal(plain.cssWidth(), null);
    assert.equal(plain.widthNow(), 380);
    plain.press('End');
    assert.equal(plain.widthNow(), 720);
    assert.deepEqual(plain.notifications, [['720px', 720]]);

    const restored = fixture({ stored: '400' });
    assert.deepEqual(restored.notifications, [['400px', 400]]);
    """)


def test_keyboard_steps_limits_reset() -> None:
    run_js("""
    const f = fixture();
    assert.equal(f.widthNow(), 380);
    assert.equal(f.handle.attrs.get('aria-valuemin'), '300');
    assert.equal(f.handle.attrs.get('aria-valuemax'), '720');
    assert.equal(f.press('Tab').prevented, undefined);
    for (const [key, shift, width] of [['ArrowRight', false, 396], ['ArrowLeft', true, 348],
      ['ArrowLeft', true, 300], ['ArrowLeft', false, 300], ['ArrowLeft', true, 300],
      ['Home', false, 300], ['End', false, 720]]) {
      assert.equal(f.press(key, shift).prevented, true);
      assert.equal(f.widthNow(), width);
      assert.equal(f.saved(), String(width));
    }
    for (const key of ['Enter', '0', 'Backspace']) {
      f.press('End'); f.press(key);
      assert.equal(f.saved(), null);
      assert.equal(f.cssWidth(), null);
      assert.equal(f.widthNow(), 380);
    }
    """)


def test_drag_previews_then_commits_once_and_click_does_not_write() -> None:
    run_js("""
    const f = fixture({ stored: '400' });
    f.down(402); f.up();
    assert.deepEqual(f.writes, []);
    f.down(402, { button: 2 }); f.move(500); f.up();
    f.down(402, { isPrimary: false }); f.move(500); f.up();
    assert.deepEqual(f.writes, []);
    assert.equal(f.down(402).prevented, true);
    assert.equal(f.classes.has('sidebar-resizing'), true);
    assert.equal(f.captures.has(1), true);
    assert.equal(f.handle.attrs.get('data-dragging'), 'true');
    f.move(600, { pointerId: 2 });
    assert.equal(f.widthNow(), 400);
    f.move(522);
    assert.equal(f.cssWidth(), '520px');
    assert.equal(f.saved(), '400');
    f.up();
    assert.deepEqual(f.writes, ['520']);
    assert.deepEqual(f.notifications, [['400px', 400], ['520px', 520]]);
    assert.equal(f.classes.has('sidebar-resizing'), false);
    assert.equal(f.handle.attrs.has('data-dragging'), false);
    assert.equal(f.captures.size, 0);
    """)


def test_touch_pointer_is_ignored_even_on_desktop() -> None:
    run_js("""
    const f = fixture({ stored: '400' });
    assert.equal(f.down(402, { pointerType: 'touch' }).prevented, undefined);
    assert.equal(f.classes.has('sidebar-resizing'), false);
    assert.equal(f.captures.size, 0);
    f.move(600);
    assert.equal(f.cssWidth(), '400px');
    f.up();
    assert.deepEqual(f.writes, []);
    assert.deepEqual(f.notifications, [['400px', 400]]);
    """)


@pytest.mark.parametrize("cancel", [
    "f.doc.fire('keydown', { key: 'Escape' })",
    "f.win.fire('pointercancel')",
    "f.handle.fire('lostpointercapture')",
    "f.win.fire('blur')",
    "f.collapse(true)",
    "f.setFine(false)",
])
def test_interrupted_drag_restores_preference(cancel: str) -> None:
    run_js("""
    const f = fixture({ stored: '400' });
    f.down(); f.move(240);
    assert.equal(f.cssWidth(), '300px');
    """ + cancel + """;
    f.up();
    assert.equal(f.classes.has('sidebar-resizing'), false);
    assert.equal(f.handle.attrs.has('data-dragging'), false);
    assert.equal(f.captures.size, 0);
    assert.equal(f.cssWidth(), '400px');
    assert.deepEqual(f.writes, []);
    f.collapse(false); f.viewport(1280); f.setFine(true);
    assert.equal(f.widthNow(), 400);
    """)


def test_media_change_to_coarse_cancels_active_drag() -> None:
    run_js("""
    const f = fixture({ stored: '400' });
    assert.equal(f.down().prevented, true);
    f.move(600);
    assert.equal(f.cssWidth(), '600px');
    assert.equal(f.classes.has('sidebar-resizing'), true);
    f.setFine(false);
    assert.equal(f.classes.has('sidebar-resizing'), false);
    assert.equal(f.handle.attrs.has('data-dragging'), false);
    assert.equal(f.captures.size, 0);
    assert.equal(f.cssWidth(), '400px');
    assert.deepEqual(f.writes, []);
    f.up();
    assert.deepEqual(f.writes, []);
    """)


def test_coarse_pointer_fixture_disables_every_gesture() -> None:
    run_js("""
    const coarse = fixture({ stored: '400', pointerFine: false });
    assert.deepEqual(coarse.notifications, []);
    assert.equal(coarse.widthNow(), 400);
    assert.equal(coarse.handle.fire('dblclick').prevented, undefined);
    assert.equal(coarse.press('End').prevented, undefined);
    assert.equal(coarse.down().prevented, undefined);
    assert.deepEqual(coarse.writes, []);
    assert.equal(coarse.classes.has('sidebar-resizing'), false);
    """)


def test_without_matchmedia_the_viewport_fallback_gates_resizing() -> None:
    run_js("""
    const f = fixture({ stored: '400', media: false });
    assert.equal(f.press('End').prevented, true);
    assert.equal(f.widthNow(), 720);
    f.viewport(880);
    assert.equal(f.press('End').prevented, undefined);
    f.viewport(881);
    assert.equal(f.press('Home').prevented, true);
    assert.equal(f.widthNow(), 300);
    assert.equal(f.saved(), '300');
    """)


def test_double_click_reset_only_when_resize_is_possible() -> None:
    run_js("""
    const f = fixture({ stored: '400', collapsed: true });
    assert.equal(f.handle.fire('dblclick').prevented, undefined);
    assert.equal(f.press('End').prevented, undefined);
    assert.equal(f.down().prevented, undefined);
    assert.deepEqual(f.writes, []);
    f.collapse(false);
    f.setFine(false);
    assert.equal(f.handle.fire('dblclick').prevented, undefined);
    assert.equal(f.press('End').prevented, undefined);
    assert.equal(f.down().prevented, undefined);
    assert.deepEqual(f.writes, []);
    f.setFine(true);
    assert.equal(f.handle.fire('dblclick').prevented, true);
    assert.equal(f.cssWidth(), null);
    assert.equal(f.widthNow(), 380);
    assert.deepEqual(f.writes, [null]);
    """)


def test_viewport_clamp_does_not_rewrite_preference() -> None:
    run_js("""
    const f = fixture({ stored: '720' });
    f.viewport(881);
    assert.equal(f.widthNow(), 561);
    assert.equal(f.handle.attrs.get('aria-valuemax'), '561');
    f.down(); f.move(600); f.up();
    f.press('ArrowRight');
    assert.deepEqual(f.writes, []);
    assert.equal(f.cssWidth(), '720px');
    f.viewport(1280);
    assert.equal(f.widthNow(), 720);
    assert.deepEqual(f.notifications, [['720px', 720], ['720px', 561], ['720px', 720]]);
    """)


def test_dispose_detaches_events_collapse_subscription_and_dom_state() -> None:
    run_js("""
    const f = fixture({ stored: '300' });
    assert.equal(f.mq.listeners.size, 1);
    f.down(); f.move(180);
    assert.equal(f.cssWidth(), '300px');
    assert.equal(f.subscribed(), true);
    f.controller.dispose();
    assert.equal(f.win.listeners.size + f.doc.listeners.size + f.handle.listeners.size, 0);
    assert.equal(f.mq.listeners.size, 0);
    assert.equal(f.subscribed(), false);
    assert.equal(f.classes.has('sidebar-resizing'), false);
    assert.equal(f.handle.attrs.has('data-dragging'), false);
    assert.equal(f.captures.size, 0);
    assert.equal(f.cssWidth(), null);
    assert.deepEqual(f.writes, []);
    """)
