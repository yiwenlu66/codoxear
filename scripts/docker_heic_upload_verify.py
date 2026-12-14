#!/usr/bin/env python3
"""Real-browser verification that a HEIC attachment uploads as-is.

Run via scripts/docker_heic_upload_verify.sh, which owns the container, the
snapshot and the rebuilt browser bundle. Assertions use the production UI and
the server's own attachment resource; the file bytes are hashed back out of the
container rather than trusted from a response.
"""
import argparse
import base64
import hashlib
import http.cookiejar
import json
from pathlib import Path
import subprocess
import time
import urllib.request

p = argparse.ArgumentParser()
p.add_argument('--port', type=int, required=True)
p.add_argument('--container', required=True)
p.add_argument('--artifacts', required=True)
p.add_argument('--session', required=True)
p.add_argument('--fixture', required=True)
p.add_argument('--attach-cap', type=int, required=True)
a = p.parse_args()
assert a.port != 8743
base = f'http://127.0.0.1:{a.port}'
art = Path(a.artifacts)
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
report = {}
SESSION = 'activity-peek'
# A 1x1 PNG: the browser can decode it, so its thumbnail must stay.
PNG_1X1 = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==')


def http(path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with opener.open(req, timeout=30) as r:
        return json.loads(r.read())


def ab(*args):
    r = subprocess.run(['agent-browser', '--session', a.session, *args], capture_output=True, text=True, timeout=45)
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)
    return r.stdout


def js(code):
    return json.loads(ab('eval', code, '--json'))['data']['result']


def wait(fn, seconds=25):
    until = time.monotonic() + seconds
    value = None
    while time.monotonic() < until:
        value = fn()
        if value:
            return value
        time.sleep(.4)
    raise AssertionError(f'timed out: last={value}')


def chips():
    return js('Array.from(document.querySelectorAll("#stagedFiles .stagedAttachmentChip")).map(e=>({'
              'text:(e.textContent||"").trim(),pending:e.dataset.pending||null,failed:e.dataset.failed||null,'
              'thumbs:e.querySelectorAll("img.stagedAttachmentThumb").length}))')


def attachments():
    return http(f'/api/sessions/{SESSION}/attachments')['attachments']


def check(name, value):
    report[name] = value
    (art / 'report.json').write_text(json.dumps(report, indent=2))
    print(name, json.dumps(value), flush=True)


def choose(path):
    # Observe the real paperclip activation, then hand the file to the same
    # production input the user's picker fills.
    js('''(() => {
      window.__heicPicker = [];
      if (window.__heicPickerInstalled) return true;
      window.__heicPickerInstalled = true;
      document.addEventListener("click", event => {
        const target = event.target.closest?.("#attachBtn, #imgInput");
        if (target) window.__heicPicker.push({id: target.id, trusted: event.isTrusted});
      }, true);
      return true;
    })()''')
    ab('click', '#attachBtn')
    activation = js('window.__heicPicker')
    assert activation == [{'id': 'attachBtn', 'trusted': True}, {'id': 'imgInput', 'trusted': False}], activation
    ab('upload', '#imgInput', str(path))


http('/api/login', {'password': 'heic-verify-password'})
ab('open', base)
ab('fill', '#pw', 'heic-verify-password')
ab('click', '#loginBtn')
wait(lambda: js('Boolean(document.querySelector("#sessions .session"))'))
ab('click', '#sessions .session')
wait(lambda: js('!document.querySelector("#attachBtn").disabled'))
# Record every chip state the UI paints, so an internal "compressing" phase
# cannot hide behind a successful upload.
js('''(() => {
  window.__heicChipStates = [];
  const seen = new Set();
  const tray = document.querySelector("#stagedFiles");
  const record = () => {
    for (const chip of tray.querySelectorAll(".stagedAttachmentChip")) {
      const state = {
        phase: chip.getAttribute("data-phase") || "",
        failed: chip.dataset.failed || null,
        text: (chip.textContent || "").trim(),
      };
      const key = JSON.stringify(state);
      if (seen.has(key)) return;
      seen.add(key);
      window.__heicChipStates.push(state);
    }
  };
  new MutationObserver(record).observe(tray, {subtree: true, childList: true, attributes: true, characterData: true});
  record();
  return true;
})()''')

# 1. The real HEIC, under the cap: it must reach the server unchanged.
fixture = Path(a.fixture)
heic_bytes = fixture.read_bytes()
assert heic_bytes[4:8] == b'ftyp' and heic_bytes[8:12] in (b'heix', b'heic', b'mif1'), heic_bytes[:12]
heic_digest = hashlib.sha256(heic_bytes).hexdigest()
choose(fixture)
wait(lambda: len(attachments()) == 1)
wait(lambda: len(chips()) == 1 and not chips()[0]['pending'])
staged = attachments()[0]
assert staged['display_name'] == 'photo.HEIC', staged
assert staged['size'] == len(heic_bytes), staged
heic_chip = chips()[0]
assert heic_chip['failed'] is None, heic_chip
assert heic_chip['thumbs'] == 0, heic_chip
assert 'photo.HEIC' in heic_chip['text'], heic_chip
states = js('window.__heicChipStates')
assert not [s for s in states if 'compressing' in s['phase'] or 'compressing' in s['text']], states
assert not [s for s in states if 'Invalid encoded image' in s['text']], states
check('heic_upload', {'attachment': staged, 'chip': heic_chip, 'chip_states': states})

# 2. A decodable image in the same chip still shows its thumbnail, so the
#    absent HEIC thumbnail is the browser's verdict and not a blanket rule.
png_path = art / 'dot.png'
png_path.write_bytes(PNG_1X1)
choose(png_path)
wait(lambda: len(attachments()) == 2)
wait(lambda: len(chips()) == 2 and not any(c['pending'] for c in chips()))
thumb_chips = chips()
assert any(c['text'].startswith('dot.png') and c['thumbs'] == 1 for c in thumb_chips), thumb_chips
assert any(c['text'].startswith('photo.HEIC') and c['thumbs'] == 0 for c in thumb_chips), thumb_chips
check('png_thumbnail_kept', {'chips': chips()})

# 3. A HEIC past the cap: the size limit is the blocker, and it is what the
#    chip reports — never a decode error the user cannot act on.
over_path = art / 'IMG_3389.HEIC'
over_path.write_bytes(heic_bytes + b'\0' * (a.attach_cap + 512 - len(heic_bytes)))
choose(over_path)
failed = wait(lambda: next((c for c in chips() if c['failed'] == '1'), None))
assert 'file too large' in failed['text'], failed
assert '128 KB' in failed['text'], failed
assert 'Invalid encoded image' not in failed['text'], failed
assert 'decode' not in failed['text'].lower(), failed
assert failed['thumbs'] == 0, failed
assert len(attachments()) == 2, attachments()
check('over_cap_size_refusal', {'chip': failed, 'attachments': attachments()})
ab('screenshot', str(art / 'heic-staged.png'))

# 4. The bytes on disk are the original file's, not a re-encoding.
server_files = subprocess.check_output(
    ['docker', 'exec', a.container, 'sh', '-c',
     'find "$HOME/.local/share/codoxear/uploads" -type f -exec sha256sum {} \\;'], text=True)
assert heic_digest in server_files, server_files
assert hashlib.sha256(PNG_1X1).hexdigest() in server_files, server_files
log = subprocess.check_output(
    ['docker', 'exec', a.container, 'sh', '-c',
     'cat "$HOME/broker-mutations.jsonl" 2>/dev/null || true'], text=True)
# The server's own session-name projection is not a prompt: only a send or an
# inject would be one, and staging must never produce one.
mutations = [json.loads(line) for line in log.splitlines() if line.strip()]
assert not [m for m in mutations if m.get('cmd') != 'name'], mutations
check('bytes_unchanged', {'server_hashes': server_files, 'non_name_mutations': 0})
print('PASS heic uploads as-is (no conversion, no broken thumb, size cap named)', flush=True)
