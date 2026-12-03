#!/usr/bin/env python3
"""Real-browser geometry verification for the composer's draft-comment pill.

Run via scripts/docker_review_pill_geometry_verify.sh.

The pill shares `.stagedAttachmentChip` with staged attachments, so it inherits
the composer chrome's 32px visual height. A coarse pointer must not inflate that
box: the 44px touch target belongs to an invisible hit lane, exactly as the
in-flight attachment cancel control already does it. This driver measures the
same composer row twice (fine pointer, then Chromium's coarse-pointer Blink
setting) with getBoundingClientRect plus elementFromPoint hit testing, and
compares the pill against a staged attachment chip measured in the same row.

--expect fixed     pill matches the attachment chip's 32px geometry on both
                   pointers while both controls still reach 44px by hit lane
--expect baseline  reproduce the pre-fix coarse-only 44px pill
"""
import argparse
import http.cookiejar
import io
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--port', type=int, required=True)
p.add_argument('--artifacts', required=True)
p.add_argument('--session', required=True)
p.add_argument('--expect', choices=['fixed', 'baseline'], default='fixed')
a = p.parse_args()
assert a.port != 8743
base = f'http://127.0.0.1:{a.port}'
art = Path(a.artifacts)
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
report = {}

SESSION = 'activity-peek'
PASSWORD = 'pill-verify-password'
VIEWPORT = (393, 852)

# The pill's box, its two controls' visual boxes and their real clickable
# extents (walked one pixel at a time with elementFromPoint, so a clipped or
# covered lane is reported as clipped), plus the staged attachment chip in the
# same row and the pill's own store-driven label.
MEASURE = r'''(() => {
  const settle = (el) => el && el.getAnimations && el.getAnimations().forEach((an) => { try { an.finish(); } catch (_) {} });
  document.querySelectorAll('.stagedAttachmentChip').forEach(settle);
  const rect = (el) => {
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return { x: +r.left.toFixed(2), y: +r.top.toFixed(2), w: +r.width.toFixed(2), h: +r.height.toFixed(2),
             bottom: +r.bottom.toFixed(2), right: +r.right.toFixed(2) };
  };
  const owns = (el, x, y) => {
    const hit = document.elementFromPoint(x, y);
    return !!hit && (hit === el || el.contains(hit));
  };
  const hitExtent = (el, at) => {
    if (!el) return null;
    const r = el.getBoundingClientRect();
    const cx = at ? at.x : Math.round(r.left + r.width / 2);
    const cy = at ? at.y : Math.round(r.top + r.height / 2);
    if (!owns(el, cx, cy)) {
      const hit = document.elementFromPoint(cx, cy);
      return { ok: false, center: hit ? hit.tagName + '.' + (typeof hit.className === 'string' ? hit.className : '') : null };
    }
    let l = 0, rr = 0, u = 0, d = 0;
    while (l < 80 && owns(el, cx - l - 1, cy)) l += 1;
    while (rr < 80 && owns(el, cx + rr + 1, cy)) rr += 1;
    while (u < 80 && owns(el, cx, cy - u - 1)) u += 1;
    while (d < 80 && owns(el, cx, cy + d + 1)) d += 1;
    return { ok: true, w: l + rr + 1, h: u + d + 1, left: l, right: rr, up: u, down: d };
  };
  const parseInset = (value) => {
    const parts = String(value).trim().split(/\s+/).map((part) => parseFloat(part));
    if (parts.length === 1) return { top: parts[0], right: parts[0], bottom: parts[0], left: parts[0] };
    if (parts.length === 2) return { top: parts[0], right: parts[1], bottom: parts[0], left: parts[1] };
    if (parts.length === 3) return { top: parts[0], right: parts[1], bottom: parts[2], left: parts[1] };
    return { top: parts[0], right: parts[1], bottom: parts[2], left: parts[3] };
  };
  const lane = (el) => {
    if (!el) return null;
    const cs = getComputedStyle(el, '::after');
    if (cs.content === 'none' || cs.content === 'normal') return null;
    const inset = parseInset(cs.inset);
    const r = el.getBoundingClientRect();
    return { inset, w: +(r.width - inset.left - inset.right).toFixed(2), h: +(r.height - inset.top - inset.bottom).toFixed(2) };
  };
  const trigger = document.querySelector('#pcReviewBtn');
  const pill = document.querySelector('.pcReviewPill');
  const remove = pill ? pill.querySelector('.stagedAttachmentRemove') : null;
  const chip = document.querySelector('#stagedAttachments .stagedAttachmentChip:not(.pcReviewPill)');
  const chipRemove = chip ? chip.querySelector('.stagedAttachmentRemove') : null;
  const textarea = document.querySelector('.composer textarea');
  const composer = document.querySelector('.composer');
  const pcs = pill ? getComputedStyle(pill) : null;
  const label = trigger ? trigger.querySelector('span') : null;
  const icon = trigger ? trigger.querySelector('svg') : null;
  // The dead zone a reader sees: label end to remove glyph, and the remove
  // button's visual box inside its own lane.
  const labelBox = label ? rect(label) : null;
  const removeBox = rect(remove);
  return {
    viewport: { w: innerWidth, h: innerHeight, coarse: matchMedia('(pointer: coarse)').matches,
                narrow: matchMedia('(max-width: 880px)').matches, dpr: devicePixelRatio },
    composer: { rect: rect(composer), height: composer ? +composer.getBoundingClientRect().height.toFixed(2) : null },
    entryRow: { rect: rect(textarea) },
    pill: pill ? {
      rect: rect(pill),
      text: pill.textContent.trim(),
      computed: { height: pcs.height, fontSize: pcs.fontSize, paddingInline: pcs.paddingInline,
                  borderRadius: pcs.borderRadius, background: pcs.backgroundColor, border: pcs.borderTopWidth },
      label: labelBox ? { text: label.textContent, fontSize: getComputedStyle(label).fontSize, rect: labelBox } : null,
      icon: icon ? rect(icon) : null,
      labelToRemoveGap: labelBox && removeBox ? +(removeBox.x - labelBox.right).toFixed(2) : null,
    } : null,
    trigger: trigger ? {
      rect: rect(trigger), lane: lane(trigger), hit: hitExtent(trigger),
      computed: { height: getComputedStyle(trigger).height, fontSize: getComputedStyle(trigger).fontSize },
    } : null,
    remove: remove ? {
      rect: removeBox, lane: lane(remove), hit: hitExtent(remove),
      // Every pixel in the lane's own vertical band that the remove does not
      // own, named by whoever does: a sibling control's lane is a legitimate
      // claimant, an inert surface would be a lane that silently stops.
      contested: (() => {
        const l = lane(remove);
        const r = remove.getBoundingClientRect();
        if (!l) return null;
        const cx = Math.round(r.left + r.width / 2);
        const top = Math.round(r.top + l.inset.top);
        const bottom = Math.round(r.bottom - l.inset.bottom);
        const out = [];
        for (let y = top; y <= bottom; y += 1) {
          if (owns(remove, cx, y)) continue;
          const hit = document.elementFromPoint(cx, y);
          out.push([y, hit ? (hit.id || hit.tagName + '.' + (typeof hit.className === 'string' ? hit.className : '')) : null]);
        }
        return { cx, top, bottom, unowned: out.length, owners: Array.from(new Set(out.map(([, o]) => o))), rows: out };
      })(),
      hitAtLaneLeft: (() => {
        const l = lane(remove);
        const r = remove.getBoundingClientRect();
        if (!l) return null;
        return hitExtent(remove, { x: Math.round(r.left + l.inset.left + 3), y: Math.round(r.top + r.height / 2) });
      })(),
      glyph: remove.textContent, fontSize: getComputedStyle(remove).fontSize,
    } : null,
    attachmentChip: chip ? {
      rect: rect(chip), text: chip.textContent.trim(),
      computed: { height: getComputedStyle(chip).height, fontSize: getComputedStyle(chip).fontSize },
      remove: chipRemove ? { rect: rect(chipRemove), lane: lane(chipRemove), hit: hitExtent(chipRemove) } : null,
    } : null,
    tray: (() => {
      const tray = document.querySelector('#stagedAttachments');
      if (!tray) return null;
      return { rect: rect(tray), height: +tray.getBoundingClientRect().height.toFixed(2),
               children: Array.from(tray.querySelectorAll('.stagedAttachmentChip')).map((c) => rect(c)) };
    })(),
  };
})()'''


# The coarse-pointer emulation is a browser launch flag (Chromium's Blink
# setting, the same signal `(pointer: coarse)` reads), so the mobile pass needs
# its own browser session; agent-browser's device emulation alone reports a fine
# pointer here.
BROWSER = {"session": a.session, "coarse": False}
COARSE_ARGS = "--blink-settings=primaryPointerType=2"


def use_coarse(enable):
    BROWSER["session"] = f"{a.session}-coarse" if enable else a.session
    BROWSER["coarse"] = enable


def ab(*args):
    env = dict(os.environ)
    if BROWSER["coarse"]:
        env["AGENT_BROWSER_ARGS"] = COARSE_ARGS
    r = subprocess.run(['agent-browser', '--session', BROWSER["session"], *args],
                       capture_output=True, text=True, timeout=90, env=env)
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)
    return r.stdout


def js(code):
    return json.loads(ab('eval', code, '--json'))['data'].get('result')


def http_login():
    http('/api/login', {'password': PASSWORD})


def http(path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with opener.open(req, timeout=40) as r:
        return json.loads(r.read())


def wait(fn, seconds=40, what='condition'):
    until = time.monotonic() + seconds
    value = None
    while time.monotonic() < until:
        value = fn()
        if value:
            return value
        time.sleep(.3)
    raise AssertionError(f'timed out waiting for {what}: last={value}')


def check(name, value):
    report[name] = value
    (art / 'report.json').write_text(json.dumps(report, indent=2))
    print(name, json.dumps(value), flush=True)


def measure():
    return js(MEASURE)


def require(condition, message, detail):
    if not condition:
        raise AssertionError(f'{message}: {json.dumps(detail)}')


SEED_COMMENTS = r'''(() => {
  const items = [
    { id: 'c1', sessionId: 'activity-peek', source: 'transcript', path: null, displayPath: null,
      kind: 'message', anchor: {}, quote: 'the first quoted passage', location: null,
      comment: 'first comment', createdAt: 1, order: 1 },
    { id: 'c2', sessionId: 'activity-peek', source: 'transcript', path: null, displayPath: null,
      kind: 'message', anchor: {}, quote: 'the second quoted passage', location: null,
      comment: 'second comment', createdAt: 2, order: 2 },
  ];
  localStorage.setItem('codoxear.reviewComments.v1', JSON.stringify({ items, seq: 2 }));
  return items.length;
})()'''


def login_and_select():
    wait(lambda: js('Boolean(document.querySelector("#pw") || document.querySelector("#sessions .session"))'), 40, 'boot')
    if js('Boolean(document.querySelector("#pw"))'):
        ab('fill', '#pw', PASSWORD)
        ab('click', '#loginBtn')
    wait(lambda: js('Boolean(document.querySelector("#sessions .session"))'), 40, 'session list')
    if js('Boolean(document.querySelector("#attachBtn") && document.querySelector("#attachBtn").disabled)'):
        ab('click', '#sessions .session')
    wait(lambda: js('!document.querySelector("#attachBtn").disabled'), 40, 'attach button ready')


def png_bytes():
    buf = io.BytesIO()
    Image.new('RGB', (16, 16), (180, 40, 40)).save(buf, 'PNG')
    return buf.getvalue()


def stage_attachment(name='pill-fixture.png'):
    """One real staged attachment, so the pill is measured beside the chip the
    composer already ships."""
    path = art / name
    path.write_bytes(png_bytes())
    ab('upload', '#imgInput', str(path))
    wait(lambda: js("document.querySelectorAll('#stagedAttachments .stagedAttachmentChip:not(.pcReviewPill)').length === 1"),
         40, 'staged attachment chip')


def clear_attachments():
    """Staged attachments are server-side session state: both passes share them."""
    http(f'/api/sessions/{SESSION}/attachments/clear', {})
    wait(lambda: js("document.querySelectorAll('#stagedAttachments .stagedAttachmentChip:not(.pcReviewPill)').length === 0"),
         40, 'attachments cleared')


def crop(label, shot):
    path = art / shot
    img = Image.open(path)
    scale = img.width / js('innerWidth')
    row = measure()['tray']['rect'] if measure()['tray'] else None
    if not row:
        return
    pad = 14
    crop_box = (max(0, int((row['x'] - pad) * scale)), max(0, int((row['y'] - pad) * scale)),
                min(img.width, int((row['right'] + pad) * scale)),
                min(img.height, int((row['bottom'] + pad) * scale)))
    cut = img.crop(crop_box)
    cut = cut.resize((cut.width * 3, cut.height * 3), Image.LANCZOS)
    cut.save(art / f'{label}-tray-crop.png')


def scenario(label, coarse):
    use_coarse(coarse)
    ab('open', base)
    js('localStorage.clear()')
    ab('reload')
    login_and_select()
    ab('set', 'viewport', str(VIEWPORT[0]), str(VIEWPORT[1]))
    js(SEED_COMMENTS)
    ab('reload')
    login_and_select()
    wait(lambda: js("Boolean(document.querySelector('.pcReviewPill') && !document.querySelector('.pcReviewPill').hidden)"),
         30, 'review pill visible')
    clear_attachments()
    # The state the pill is usually seen in: comments staged, no attachment.
    ab('screenshot', str(art / f'{label}-alone.png'))
    stage_attachment()
    wait(lambda: js("document.querySelectorAll('#stagedAttachments .stagedAttachmentChip').length === 2"),
         30, 'pill beside the staged chip')
    view = measure()
    ab('screenshot', str(art / f'{label}.png'))
    crop(label, f'{label}.png')
    if coarse and a.expect == 'fixed':
        view['taps'] = tap_checks(view)
    check(label, view)
    return view


def tap(x, y):
    """A real pointer press/release at a viewport point (no selector)."""
    ab('mouse', 'move', str(round(x)), str(round(y)))
    ab('mouse', 'down')
    ab('mouse', 'up')


def tap_checks(view):
    """The lanes are only worth their geometry if they act: a tap in the lane
    above the pill's visual box must reach each control."""
    out = {}
    pill = view['pill']['rect']
    trigger = view['trigger']['rect']
    remove = view['remove']['rect']
    lane_left = view['remove']['lane']['inset']['left']

    # Above the pill's top edge (the lane, not the visual box): open the panel.
    tap(trigger['x'] + trigger['w'] / 2, pill['y'] - 6)
    out['triggerLaneOpensPanel'] = wait(lambda: js("Boolean(document.querySelector('.pcPanel'))"), 10,
                                        'review panel from the trigger lane')
    ab('press', 'Escape')
    wait(lambda: js("!document.querySelector('.pcPanel')"), 10, 'review panel closed')

    # Above the pill's top edge, over the cancel lane's left half: discard.
    tap(remove['x'] + lane_left + 4, pill['y'] - 6)
    out['cancelLaneDiscards'] = wait(
        lambda: js("Boolean(document.querySelector('#toast .pcToastUndo')) && "
                   "document.querySelector('.pcReviewPill').hidden"), 10, 'discard from the cancel lane')
    out['toast'] = js("document.querySelector('#toast') ? document.querySelector('#toast').textContent : null")
    ab('click', '#toast .pcToastUndo')
    out['undoRestores'] = wait(
        lambda: js("!document.querySelector('.pcReviewPill').hidden && "
                   "document.querySelector('#pcReviewBtn span').textContent === '2 comments'"), 10,
        'drafts restored')
    return out


def main():
    http_login()
    fine = scenario('fine-393', coarse=False)
    coarse = scenario('coarse-393', coarse=True)

    if a.expect == 'baseline':
        require(coarse['viewport']['coarse'], 'coarse emulation did not take effect', coarse['viewport'])
        require(coarse['pill']['rect']['h'] > coarse['attachmentChip']['rect']['h'] + 8,
                'baseline should show a coarse pill much taller than the attachment chip',
                {'pill': coarse['pill']['rect'], 'chip': coarse['attachmentChip']['rect']})
        return

    # 1. The visual box is the composer chrome on every pointer, and identical
    #    to the staged attachment chip in the same row.
    for view in (fine, coarse):
        require(view['viewport']['w'] == VIEWPORT[0], 'viewport was not applied', view['viewport'])
        require(abs(view['pill']['rect']['h'] - view['attachmentChip']['rect']['h']) <= 0.5,
                'pill height must match the attachment chip', {'pill': view['pill']['rect'],
                                                               'chip': view['attachmentChip']['rect']})
        require(abs(view['pill']['rect']['h'] - 32) <= 0.5, 'pill must keep the 32px chrome height',
                view['pill']['rect'])
        # Same single-line row: both chips share a top edge.
        require(abs(view['pill']['rect']['y'] - view['attachmentChip']['rect']['y']) <= 0.5,
                'pill and attachment chip must sit on one row',
                {'pill': view['pill']['rect'], 'chip': view['attachmentChip']['rect']})

    # 2. Both controls reach the 44px touch target through their hit lanes,
    #    never by growing their visual box.
    touch = coarse['remove']
    require(touch['rect']['w'] <= 18.5 and touch['rect']['h'] <= 18.5,
            'coarse remove control must keep the 18px visual box', touch['rect'])
    require(touch['lane']['w'] >= 44 and touch['lane']['h'] >= 44,
            'coarse remove lane must be declared 44px on both axes', touch['lane'])
    require(touch['hitAtLaneLeft']['w'] >= 44 and touch['hitAtLaneLeft']['h'] >= 44,
            'coarse remove control must own a 44px square inside its lane', touch['hitAtLaneLeft'])
    require(touch['hit']['w'] >= 44, 'coarse remove control must reach 44px across', touch['hit'])
    require(coarse['trigger']['lane']['w'] >= 44 and coarse['trigger']['lane']['h'] >= 44,
            'coarse pill trigger lane must be declared 44px on both axes', coarse['trigger']['lane'])
    require(coarse['trigger']['hit']['h'] >= 44 and coarse['trigger']['hit']['w'] >= 44,
            'coarse pill trigger must own its whole lane', coarse['trigger']['hit'])

    # 3. Where another control's own lane reaches into the pill's row (the Send
    #    button's 44px lane starts 6px above the entry row), the overlap belongs
    #    to that control and to nothing inert: a lane must never end on a
    #    surface that does nothing, only on a sibling that paints later.
    contested = touch['contested']
    require(set(contested['owners']) <= {'sendBtn'},
            'coarse remove lane must lose pixels only to the Send button', contested)
    require(touch['hit']['h'] + contested['unowned'] >= 44,
            'coarse remove lane must be 44px tall as declared', {'hit': touch['hit'], 'contested': contested})

    # 4. The lane never covers the composer's entry row below it.
    for view in (fine, coarse):
        for name in ('trigger', 'remove'):
            r = view[name]
            if not r['lane']:
                continue
            box = r['rect']
            lane_bottom = box['y'] + box['h'] - r['lane']['inset']['bottom']
            require(lane_bottom <= view['entryRow']['rect']['y'],
                    f'{name} lane must end above the composer entry row',
                    {'laneBottom': round(lane_bottom, 2), 'entryTop': view['entryRow']['rect']['y']})

    # 5. Both lanes act, not just measure: a tap above the pill's visual box
    #    opens the panel (trigger) and discards the drafts (cancel).
    for name, ok in coarse['taps'].items():
        if name == 'toast':
            continue
        require(ok, f'coarse {name} must be true', coarse['taps'])

    # 6. The contents are single-line and inside the pill on both pointers.
    for view in (fine, coarse):
        for part in ('label', 'icon'):
            box = view['pill'][part]['rect'] if part == 'label' else view['pill']['icon']
            require(box['y'] >= view['pill']['rect']['y'] - 0.5 and box['bottom'] <= view['pill']['rect']['bottom'] + 0.5,
                    f'pill {part} must stay inside the pill', {'part': box, 'pill': view['pill']['rect']})

    check('verdict', {'fine': {'pill': fine['pill']['rect'], 'chip': fine['attachmentChip']['rect']},
                      'coarse': {'pill': coarse['pill']['rect'], 'chip': coarse['attachmentChip']['rect'],
                                 'removeHit': coarse['remove']['hit'], 'triggerHit': coarse['trigger']['hit']}})


main()
