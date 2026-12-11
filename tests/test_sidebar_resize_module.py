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

function fixture({ width = 1280, stored = null, collapsed = false } = {}) {
  const handle = target(), win = target(), doc = target();
  win.innerWidth = width;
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
  const density = () => doc.documentElement.attrs.get('data-sidebar-density') ?? null;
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
    handle, win, doc, classes, captures, controller, notifications, writes, cssWidth, widthNow, density,
    saved: () => stored, subscribed: () => Boolean(collapseListener),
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
    assert.equal(resize.clampWidth(42, 1280), 160);
    assert.equal(resize.clampWidth(500.6, 1280), 501);
    assert.equal(resize.clampWidth(800, 881), 561);
    for (const [raw, expected] of [['160', 160], [' 380.6 ', 381], ['720', 720],
      [null, null], [' ', null], ['159', null], ['721', null], ['470px', null],
      ['4e2', null], ['0x200', null], ['Infinity', null]]) {
      assert.equal(resize.parseStoredWidth(raw), expected, String(raw));
    }
    assert.deepEqual([160, 199, 200, 259, 260, 299, 300, 720].map(resize.densityForWidth),
      ['ultranarrow', 'ultranarrow', 'narrow', 'narrow', 'compact', 'compact', '', '']);
    """)


def test_keyboard_steps_limits_reset_and_density() -> None:
    run_js("""
    const f = fixture();
    assert.equal(f.widthNow(), 380);
    assert.equal(f.handle.attrs.get('aria-valuemin'), '160');
    assert.equal(f.handle.attrs.get('aria-valuemax'), '720');
    assert.equal(f.press('Tab').prevented, undefined);
    for (const [key, shift, width, density] of [['ArrowRight', false, 396, null],
      ['ArrowLeft', true, 348, null], ['ArrowLeft', true, 300, null], ['ArrowLeft', false, 284, 'compact'],
      ['ArrowLeft', true, 236, 'narrow'], ['Home', false, 160, 'ultranarrow'], ['End', false, 720, null]]) {
      assert.equal(f.press(key, shift).prevented, true);
      assert.equal(f.widthNow(), width);
      assert.equal(f.saved(), String(width));
      assert.equal(f.density(), density);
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
    assert.deepEqual(f.notifications, [['400px', 400]]);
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


@pytest.mark.parametrize("cancel", [
    "f.doc.fire('keydown', { key: 'Escape' })",
    "f.win.fire('pointercancel')",
    "f.handle.fire('lostpointercapture')",
    "f.win.fire('blur')",
    "f.collapse(true)",
    "f.viewport(880)",
])
def test_interrupted_drag_restores_preference(cancel: str) -> None:
    run_js("""
    const f = fixture({ stored: '400' });
    f.down(); f.move(240);
    assert.equal(f.density(), 'narrow');
    assert.equal(f.cssWidth(), '240px');
    """ + cancel + """;
    f.up();
    assert.equal(f.classes.has('sidebar-resizing'), false);
    assert.equal(f.handle.attrs.has('data-dragging'), false);
    assert.equal(f.captures.size, 0);
    assert.equal(f.cssWidth(), '400px');
    assert.equal(f.density(), null);
    assert.deepEqual(f.writes, []);
    f.collapse(false); f.viewport(1280);
    assert.equal(f.widthNow(), 400);
    """)


def test_double_click_reset_only_on_open_desktop() -> None:
    run_js("""
    const f = fixture({ stored: '260', collapsed: true });
    assert.equal(f.handle.fire('dblclick').prevented, undefined);
    assert.equal(f.press('End').prevented, undefined);
    assert.equal(f.down().prevented, undefined);
    f.collapse(false); f.viewport(880);
    assert.equal(f.handle.fire('dblclick').prevented, undefined);
    assert.deepEqual(f.writes, []);
    f.viewport(881);
    assert.equal(f.density(), 'compact');
    assert.equal(f.handle.fire('dblclick').prevented, true);
    assert.equal(f.density(), null);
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
    const f = fixture({ stored: '240' });
    assert.equal(f.win.listeners.has('storage'), false);
    f.down(); f.move(180);
    assert.equal(f.density(), 'ultranarrow');
    assert.equal(f.subscribed(), true);
    f.controller.dispose();
    assert.equal(f.win.listeners.size + f.doc.listeners.size + f.handle.listeners.size, 0);
    assert.equal(f.subscribed(), false);
    assert.equal(f.classes.has('sidebar-resizing'), false);
    assert.equal(f.handle.attrs.has('data-dragging'), false);
    assert.equal(f.captures.size, 0);
    assert.equal(f.cssWidth(), null);
    assert.equal(f.density(), null);
    assert.deepEqual(f.writes, []);
    """)
