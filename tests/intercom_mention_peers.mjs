// Container-only long-lived intercom peers for the mention-completion verifier.
//
// Registers real peers against the container's real pi-intercom broker: a
// package-client (pi-intercom/broker/client.ts) Pi-shaped peer, a raw
// non-Codoxear client, duplicate/blank/whitespace-named peers, a peer whose name
// collides with a fixture file, two peers whose exact identity is the selected
// Pi session (thread id / pid) so self exclusion is exercised, and a real
// OarIntercom peer from codoxear/oar_bridge/oar-intercom.mjs.
//
// It then writes `$HOME/intercom-peers.json` (readiness + identity record for the
// host verifier) and stays alive, recording every message delivered to any peer
// in `$HOME/intercom-peer-received.jsonl` so the verifier can prove that picking
// a mention target sends nothing.
import { appendFileSync, existsSync, readdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';

const home = homedir();
const packageRoot = process.env.PI_INTERCOM_TEST_PACKAGE || '/workspace/pi-intercom-package';
const { IntercomClient } = await import(pathToFileURL(join(packageRoot, 'broker/client.ts')));
const { OarIntercom } = await import(new URL('../codoxear/oar_bridge/oar-intercom.mjs', import.meta.url).href);

const fixture = join(home, 'path-completion-fixture');
const brokerSocket = join(home, '.pi/agent/intercom/broker.sock');
const receivedFile = join(home, 'intercom-peer-received.jsonl');
const readyFile = join(home, 'intercom-peers.json');

function record(entry) {
  appendFileSync(receivedFile, `${JSON.stringify({ ...entry, ts: Date.now() })}\n`);
}

async function until(label, attempt, ms = 30000) {
  const deadline = Date.now() + ms;
  do {
    try {
      const value = await attempt();
      if (value) return value;
    } catch {
      // keep polling until the deadline
    }
    await delay(50);
  } while (Date.now() < deadline);
  throw new Error(`Timed out: ${label}`);
}

function selectedSidecar() {
  const dir = join(home, '.local/share/codoxear/socks');
  if (!existsSync(dir)) return null;
  for (const name of readdirSync(dir).filter((entry) => entry.endsWith('.json'))) {
    try {
      const meta = JSON.parse(readFileSync(join(dir, name), 'utf8'));
      if (typeof meta?.session_id === 'string' && meta.session_id
        && Number.isInteger(meta.codex_pid) && meta.codex_pid > 0
        && typeof meta.log_path === 'string' && meta.log_path) {
        return meta;
      }
    } catch {
      // not a readable sidecar yet
    }
  }
  return null;
}

const sidecar = await until('selected Pi sidecar for self exclusion', () => selectedSidecar(), 60000);
const threadId = sidecar.session_id;
const piPid = sidecar.codex_pid;

const now = Date.now();
const base = (overrides = {}) => ({
  cwd: fixture,
  model: 'anthropic/claude-sonnet-4-5',
  pid: process.pid,
  startedAt: now,
  lastActivity: now,
  status: 'idle',
  ...overrides,
});

const clients = [];
async function packagePeer(key, session, sessionId) {
  const client = new IntercomClient();
  client.on('message', (from, message) => record({ peer: key, from: from?.id, fromName: from?.name, text: message?.content?.text, messageId: message?.id }));
  client.on('error', () => {});
  await client.connect(session, sessionId);
  const row = { key, id: client.sessionId, name: session.name ?? null, cwd: session.cwd, model: session.model, pid: session.pid, status: session.status ?? null };
  clients.push({ key, client, session });
  return row;
}

const rows = {};
rows.pi_shaped = await packagePeer('pi_shaped', base({ name: 'orion-peer', model: 'anthropic/claude-opus-4-5' }));
rows.external = await packagePeer('external', base({ name: 'terminal-cli', cwd: '/tmp/external-cli', model: 'external-cli/model', status: 'busy' }));
rows.twin_a = await packagePeer('twin_a', base({ name: 'twin-agent' }));
rows.twin_b = await packagePeer('twin_b', base({ name: 'TWIN-AGENT' }));
// Blank name: no `name` field at all, so the broker reports it unnamed.
rows.blank = await packagePeer('blank', base({ model: 'blank-name-model' }));
rows.spaced = await packagePeer('spaced', base({ name: 'spaced agent', model: 'spaced-name-model' }));
rows.homonym = await packagePeer('homonym', base({ name: 'plain.txt', model: 'homonym-model' }));
// Directory/file-system homonym: files stay first, so Enter on `@sub` must take
// the `subdir/` directory row, not this peer.
rows.subdir_peer = await packagePeer('subdir_peer', base({ name: 'subdir', model: 'directory-homonym-model' }));
// Exact selected identity: id == Pi thread id, and pid == Pi process id.
rows.self_thread = await packagePeer('self_thread', base({ name: 'self-thread-peer' }), threadId);
rows.self_pid = await packagePeer('self_pid', base({ name: 'self-pid-peer', pid: piPid }));

const oar = await OarIntercom.create({
  cwd: fixture,
  name: 'oar-partner',
  initialModel: 'antigravity/gemini-3-pro',
  runtimeId: 'antigravity',
  socketPath: brokerSocket,
  askTimeoutMs: 5000,
});
oar.bind({
  deliver: async (formattedText, options) => {
    record({ peer: 'oar_partner', via: 'oar-deliver', text: formattedText, options });
    return { landed: 'accepted', result: { requestId: 'peer-stub' } };
  },
});
await until('OarIntercom peer registered', () => oar.client.isConnected(), 30000);
rows.oar_partner = { key: 'oar_partner', id: oar.client.sessionId, name: 'oar-partner', cwd: fixture, model: 'antigravity/gemini-3-pro', pid: process.pid, status: 'idle' };

const expectedIds = Object.values(rows).map((row) => row.id);
const snapshot = await until('all intercom peers visible in the broker listing', async () => {
  const sessions = await clients[0].client.listSessions();
  return expectedIds.every((id) => sessions.some((session) => session.id === id)) ? sessions : null;
}, 30000);

const payload = {
  thread_id: threadId,
  pi_pid: piPid,
  expected_ids: expectedIds,
  peers: rows,
  order: Object.keys(rows),
  broker_snapshot: snapshot.map((session) => ({ id: session.id, name: session.name ?? null, cwd: session.cwd, model: session.model, pid: session.pid, status: session.status ?? null })),
};
const tmp = `${readyFile}.tmp`;
writeFileSync(tmp, `${JSON.stringify(payload, null, 2)}\n`);
renameSync(tmp, readyFile);
console.log(`peers ready: ${expectedIds.length} registered, thread=${threadId} pi_pid=${piPid}`);

// Keep the event loop alive for the whole verifier run. Container teardown is
// the signal; no timers or cleanup races with the running server.
setInterval(() => {}, 1 << 30);
process.on('SIGTERM', () => { void oar.dispose().finally(() => process.exit(0)); });
