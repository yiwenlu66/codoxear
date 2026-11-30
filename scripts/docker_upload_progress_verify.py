#!/usr/bin/env python3
"""Throttled upload progress + pending-attachment 409 recovery, in Docker.

Run via docker_upload_progress_verify.sh. Everything is observed through the
production UI and HTTP resources behind a fault proxy; the broker is a fixture
that only acknowledges confirmed sends, so no provider credentials are needed.

Scenarios
1. progress    — a 3 MB body at ~600 KB/s must paint rising byte progress, then
                 `confirming`, then the authoritative staged chip.
2. refusal     — Send during the transfer refuses, names the transfer and its
                 progress, and marks the chip.
3. divergence  — a held catalog hides a staged attachment from the page; Send
                 409s, the page re-reads the authoritative list, and the
                 recovery dialog sends with it (and, second time, discards it
                 while the text survives).
4. regression  — the attachment envelope is replaced and the server restarts
                 (a deploy); the FIRST upload afterwards must still show its chip
                 and send, which is the root-cause proof (pre-fix it took eight).
"""
import argparse
import http.cookiejar
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

p = argparse.ArgumentParser()
p.add_argument('--port', type=int, required=True)
p.add_argument('--container', required=True)
p.add_argument('--artifacts', required=True)
p.add_argument('--session', required=True)
a = p.parse_args()
assert a.port != 8743
base = f'http://127.0.0.1:{a.port}'
art = Path(a.artifacts)
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
report = {}


def http(path, body=None, raw=None, headers=None, timeout=60):
    h = {'Content-Type': 'application/json'}
    data = None if body is None else json.dumps(body).encode()
    if raw is not None:
        data, h = raw, {'Content-Type': 'application/octet-stream'}
    h.update(headers or {})
    req = urllib.request.Request(base + path, data=data, headers=h)
    try:
        with opener.open(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {'status': e.code, **json.loads(e.read() or b'{}')}


def ab(*args, timeout=90):
    r = subprocess.run(['agent-browser', '--session', a.session, *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)
    return r.stdout


def js(code):
    return json.loads(ab('eval', code, '--json'))['data']['result']


def wait(fn, seconds=30, step=.2, what=''):
    until = time.monotonic() + seconds
    value = None
    while time.monotonic() < until:
        value = fn()
        if value:
            return value
        time.sleep(step)
    raise AssertionError(f'timed out: {what} last={value}')


def chips():
    return js('Array.from(document.querySelectorAll("#stagedAttachments .stagedAttachmentChip:not(.pcReviewPill)")).map(e=>({text:e.textContent, pending:e.dataset.pending||null, phase:e.dataset.phase||null, progress:e.dataset.progress||null, attention:e.dataset.attention||null}))')


def upload_state():
    return js('(() => { const c = document.querySelector("#stagedAttachments [data-pending]"); if (!c) return null; return {phase: c.dataset.phase||"", progress: c.dataset.progress||"", attention: c.dataset.attention||"", fill: c.style.getPropertyValue("--upload-progress") || "", label: (c.querySelector(".stagedAttachmentPhase")||{}).textContent||""}; })()')


def toast():
    return js('document.querySelector("#toast").textContent')


def resource(sid='activity-peek'):
    return http(f'/api/sessions/{sid}/attachments')


def fault(**kw):
    return http('/__fault', kw) if kw else http('/__fault')


def dexec(cmd):
    return subprocess.run(['docker', 'exec', a.container, 'sh', '-c', cmd], capture_output=True, text=True).stdout


def sends():
    out = dexec('cat "$HOME/broker-sends.jsonl" 2>/dev/null || true')
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def check(name, value):
    report[name] = value
    (art / 'run' / 'report.json').write_text(json.dumps(report, indent=2))
    print(name, json.dumps(value)[:600], flush=True)


def screenshot(name):
    ab('screenshot', str(art / name))
    return str(art / name)


def make_file(name, size):
    path = Path(a.artifacts) / 'run' / name
    if not path.exists() or path.stat().st_size != size:
        path.write_bytes(bytes((index * 37) % 251 for index in range(size)))
    return str(path)


def pick(path):
    ab('upload', '#imgInput', path)


def select(sid):
    ab('click', f'#sessions .session[data-session-id="{sid}"]')
    wait(lambda: js('!document.querySelector("#attachBtn").disabled'), what='attach enabled')


def login():
    http('/api/login', {'password': 'upload-verify-password'})
    ab('open', base)
    time.sleep(1)
    if js('Boolean(document.querySelector("#pw"))'):
        ab('fill', '#pw', 'upload-verify-password')
        ab('click', '#loginBtn')
    wait(lambda: js('Boolean(document.querySelector("#sessions .session"))'), what='sessions')
    select('activity-peek')
    wait(lambda: js('Boolean(navigator.serviceWorker.controller)'), what='service worker')


def clear_attachments(sid='activity-peek'):
    """Empty the server list AND the tray.

    A staged chip left in the tray is a counted attachment: the send below would
    then look like it already knew about the staged file and never produce the
    409 this verification is about.
    """
    http(f'/api/sessions/{sid}/attachments/clear', {})
    wait(lambda: not chips(), seconds=25, what='empty tray')


# ── 1. Throttled upload: measured byte progress ────────────────────────────────
# The body must be larger than the sender's socket buffers, or the browser hands
# the whole file to the kernel at once and correctly reports 100%: loopback
# autotunes sndbuf to megabytes, so a few MB reads as an instant upload.
login()
big = make_file('photo.bin', 12_000_000)
fault(upload_bps=500_000, delay_upload=0)
before = len(resource()['attachments'])
# The chip's complete phase trail, recorded in the page: the `confirming` window
# is the few milliseconds between the last request byte and the server's reply,
# which polling from outside can legitimately miss.
js("""(() => {
  window.__phaseTrail = [];
  const tray = document.querySelector('#stagedAttachments');
  const note = () => {
    const chip = tray.querySelector('[data-pending]');
    const label = chip ? `${chip.dataset.phase || ''}:${chip.dataset.progress || ''}:${(chip.querySelector('.stagedAttachmentPhase') || {}).textContent || ''}` : 'gone';
    if (window.__phaseTrail[window.__phaseTrail.length - 1] !== label) window.__phaseTrail.push(label);
  };
  new MutationObserver(note).observe(tray, { subtree: true, childList: true, attributes: true, characterData: true });
  window.__phaseSeconds = [];
  window.__phaseTimer = setInterval(() => { note(); }, 40);
  return true;
})()""")
pick(big)
samples = []
shot = False
t0 = time.monotonic()
while time.monotonic() - t0 < 90:
    state = upload_state()
    if not state:
        break
    samples.append({'t': round(time.monotonic() - t0, 2), **state})
    if not shot and state.get('progress') and int(state['progress']) >= 25:
        shot = True
        screenshot('progress-light.png')
        assert js('document.documentElement.scrollWidth <= window.innerWidth + 1')
        # Narrow phone viewport keeps the chip readable.
        ab('set', 'viewport', '390', '844')
        ab('set', 'media', 'light')
        time.sleep(.4)
        screenshot('progress-phone.png')
        assert js('document.documentElement.scrollWidth <= window.innerWidth + 1')
        ab('set', 'viewport', '1280', '900')
        ab('set', 'media', 'dark')
        time.sleep(.6)
        screenshot('progress-dark.png')
        ab('set', 'media', 'light')
    time.sleep(.2)
assert shot, samples
wait(lambda: len(resource()['attachments']) == before + 1, what='server commit')
wait(lambda: len([c for c in chips() if not c['pending']]) == 1, what='staged chip')
values = [int(sample['progress']) for sample in samples if sample.get('progress')]
assert len(values) >= 3, values
assert values == sorted(values), values
assert values[-1] > values[0], values
trail = js('window.__phaseTrail')
assert any(entry.startswith('confirming') for entry in trail), trail
uploading = [entry for entry in trail if entry.startswith('uploading:') and not entry.startswith('uploading:100')]
assert len(uploading) >= 4, trail
# Percentages rise monotonically through the transfer and never exceed 100.
percents = [int(entry.split(':')[1]) for entry in trail if entry.startswith('uploading:') and entry.split(':')[1]]
assert percents == sorted(percents), percents
assert percents[0] == 0, percents          # the chip renders at 0 before the first sample
assert 0 < percents[1] < 90, percents      # and moves while the body drains
assert percents[-1] == 100, percents
check('progress', {'trail': trail, 'distinct': sorted(set(values)),
                   'shots': ['progress-light.png', 'progress-phone.png', 'progress-dark.png']})
clear_attachments()

# ── 2. Send refused during the transfer, tied to the progress ─────────────────
fault(upload_bps=500_000)
before = len(resource()['attachments'])
pick(big)
wait(lambda: upload_state() and upload_state().get('progress'), what='progress visible')
ab('fill', '#msg', 'look at this photo')
ab('click', '#sendBtn')
time.sleep(.6)
refusal = toast()
chip_attention = upload_state()
screenshot('refusal.png')
assert 'wait for the attachment upload to finish' in refusal, refusal
assert 'photo.bin' in refusal and '%' in refusal, refusal
assert chip_attention and chip_attention.get('attention') == '1', chip_attention
assert js('document.querySelector("#msg").value') == 'look at this photo'
check('refusal', {'toast': refusal, 'chip': chip_attention})
ab('fill', '#msg', '')
wait(lambda: len(resource()['attachments']) == before + 1, seconds=40, what='commit after refusal')
clear_attachments()

# ── 3. Forced divergence: the 409 recovery dialog ────────────────────────────
fault(upload_bps=0)
# Hold the catalog at its current (empty) answer, then stage a file behind the
# page's back: the browser cannot learn about it, which is the divergence the
# 409 reports.
http('/api/sessions')
fault(stale_catalog=True)
http('/api/sessions', {})
http('/api/sessions')  # prime the proxy's held copy
http('/api/sessions/activity-peek/inject_file', raw=open(big, 'rb').read(),
     headers={'X-Codoxear-Upload-Id': str(uuid.uuid4()), 'X-Codoxear-Filename': 'hidden.jpg'})
wait(lambda: len(resource()['attachments']) == 1, what='server staged')
js('fetch("/api/sessions",{cache:"no-store"}).then(r=>r.json()).then(()=>0)')
pre = {
    'page_listing': js('fetch("/api/sessions",{cache:"no-store"}).then(r=>r.json()).then(v=>{const s=v.sessions.find(x=>x.session_id==="activity-peek");return s?{n:(s.staged_attachments||[]).length,pending:!!s.pending_attachment,rev:s.attachments_revision}:null})'),
    'tray': chips(),
    'server': {k: resource()[k] for k in ('pending_attachment', 'attachments_revision')},
    'server_n': len(resource()['attachments']),
}
check('divergence_state', pre)
ab('fill', '#msg', 'what is this chip?')
ab('click', '#sendBtn')
try:
    wait(lambda: js('document.querySelector("#appConfirm").style.display === "flex"'), seconds=25, what='recovery dialog')
except AssertionError:
    print('DIALOG MISSED', json.dumps({
        'toast': toast(),
        'dialog': js('document.querySelector("#appConfirm").style.display'),
        'composer': js('document.querySelector("#msg").value'),
        'sends': len(sends()),
        'resource': len(resource()['attachments']),
        'errors': ab('errors')[-1500:],
        'console': ab('console')[-1500:],
    }), flush=True)
    raise
dialog = js('({title: document.querySelector("#appConfirmTitle").textContent, message: document.querySelector("#appConfirmMessage").textContent, buttons: Array.from(document.querySelectorAll("#appConfirm .sendChoiceActions button")).filter(b=>b.style.display !== "none" && !b.hidden).map(b=>b.textContent), alternateHidden: document.querySelector("#appConfirmAlternateBtn").hidden, composer: document.querySelector("#msg").value})')
screenshot('recovery-dialog.png')
assert 'staged attachment' in dialog['title'], dialog
assert 'discard the files' in dialog['message'], dialog
assert dialog['buttons'] == ['Send with attachment', 'Discard attachment', 'Cancel'], dialog
assert dialog['composer'] == 'what is this chip?', dialog
check('divergence_dialog', dialog)
sends_before = len(sends())
ab('click', '#appConfirmConfirmBtn')
wait(lambda: len(sends()) == sends_before + 1, seconds=30, what='recovered send')
wait(lambda: any(s.get('text', '').find('what is this chip?') >= 0 for s in sends()), what='send text')
assert js('document.querySelector("#msg").value') == ''
sent = [s for s in sends() if 'what is this chip?' in s.get('text', '')][-1]
assert 'hidden.jpg' in sent['text'], sent
check('divergence_send_with_attachment', {'text': sent['text'], 'toast': toast()})
# Second divergence, choosing discard: the text stays, the list empties.
stop_wait = fault(stale_catalog=False)
http('/api/sessions/activity-peek/attachments/clear', {})
fault(stale_catalog=True)
http('/api/sessions')
http('/api/sessions/activity-peek/inject_file', raw=open(big, 'rb').read(),
     headers={'X-Codoxear-Upload-Id': str(uuid.uuid4()), 'X-Codoxear-Filename': 'hidden2.jpg'})
wait(lambda: len(resource()['attachments']) == 1, what='server staged again')
ab('fill', '#msg', 'keep this text')
ab('click', '#sendBtn')
wait(lambda: js('document.querySelector("#appConfirm").style.display === "flex"'), seconds=25, what='recovery dialog 2')
ab('click', '#appConfirmAlternateBtn')
wait(lambda: not resource()['attachments'], seconds=25, what='discard applied')
time.sleep(.5)
check('divergence_discard', {'toast': toast(), 'composer': js('document.querySelector("#msg").value'),
                             'server': len(resource()['attachments'])})
assert js('document.querySelector("#msg").value') == 'keep this text'
fault(stale_catalog=False)
ab('fill', '#msg', '')
clear_attachments()

# ── 4. Root cause: a replaced envelope + restart must not regress revisions ──
for index in range(4):
    http('/api/sessions/activity-peek/inject_file', raw=open(big, 'rb').read(),
         headers={'X-Codoxear-Upload-Id': str(uuid.uuid4()), 'X-Codoxear-Filename': f'seed{index}.jpg'})
http('/api/sessions/activity-peek/send', {'text': 'seed', 'allow_pending_attachment': True})
prior = resource()['attachments_revision']
wait(lambda: js('(JSON.parse(localStorage.getItem("codoxear.attachment-resources.v1")||"[]").filter(r=>r.session_id==="activity-peek")[0]||{}).attachments_revision === %d' % prior), what='browser acknowledged revision')
# What a host test run used to do by accident, then a deploy-style restart.
dexec('touch /tmp/server.hold; kill "$(cat /tmp/server.pid)"')
wait(lambda: subprocess.run(['curl', '-s', '-o', '/dev/null', '-m', '2', f'{base}/api/me']).returncode != 0, seconds=20, what='server down')
dexec('printf \'%s\' \'{"version": 2, "sessions": {"s1": {"revision": 0, "pending": false, "uploads": {}, "attachments": []}}}\' > "$HOME/.local/share/codoxear/staged_attachments.json"')
dexec('rm -f /tmp/server.hold')
time.sleep(1)
wait(lambda: subprocess.run(['curl', '-s', '-o', '/dev/null', '-w', '%{http_code}', '-m', '2', f'{base}/api/me'], capture_output=True, text=True).stdout.strip() in ('200', '401'), seconds=40, what='server up')
http('/api/login', {'password': 'upload-verify-password'})
ab('reload')
time.sleep(2)
if js('Boolean(document.querySelector("#pw"))'):
    ab('fill', '#pw', 'upload-verify-password')
    ab('click', '#loginBtn')
    wait(lambda: js('Boolean(document.querySelector("#sessions .session"))'), what='sessions after restart')
select('activity-peek')
restarted = resource()['attachments_revision']
assert restarted > prior, {'prior': prior, 'restarted': restarted}
sends_before = len(sends())
pick(big)
wait(lambda: len([c for c in chips() if not c['pending']]) == 1, seconds=30, what='first upload chip after restart')
first_upload = chips()
ab('fill', '#msg', 'first try after restart')
ab('click', '#sendBtn')
wait(lambda: len(sends()) == sends_before + 1, seconds=30, what='first send after restart')
assert toast().startswith('sent'), toast()
check('restart_regression', {'prior_revision': prior, 'restarted_revision': restarted,
                             'first_upload_chip': first_upload, 'toast': toast()})
clear_attachments()

# The only command the broker may see besides confirmed sends is the session
# name projection (a `name` command, never a prompt). A prompt would mean the UI
# sent something this verification did not ask for.
mutations = [json.loads(line) for line in dexec('cat "$HOME/broker-mutations.jsonl" 2>/dev/null || true').splitlines() if line.strip()]
disallowed = [entry for entry in mutations if entry.get('cmd') != 'name']
assert not disallowed, disallowed
check('broker_mutations', {'total': len(mutations), 'commands': sorted({entry.get('cmd') for entry in mutations})})
print('PASS upload progress, refusal, 409 recovery, and restart regression', flush=True)
sys.exit(0)
