// Container-only scenario driven over authenticated HTTP and the Pi broker socket.
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';

const { IntercomClient } = await import(pathToFileURL(join(process.env.PI_INTERCOM_TEST_PACKAGE, 'broker/client.ts')));
const origin = `http://127.0.0.1:${process.env.CODEX_WEB_PORT}`;
const cwd = '/tmp/ws/oar-intercom';
const results = '/tmp/results';
const runtimeTmp = '/tmp/oar-e2e';
const tracePath = join(results, 'mock-intercom.jsonl');
const brokerPath = join(homedir(), '.pi/agent/intercom/broker.sock');
const registration = { name: 'pi-peer', cwd, model: 'pi-protocol-peer', pid: process.pid,
  startedAt: Date.now(), lastActivity: Date.now(), status: 'idle' };
const peer = new IntercomClient();
const received = [];
peer.on('message', (from, message) => received.push({ from, message }));
let cookie;

function artifact(name, value) {
  writeFileSync(join(results, `${name}.json`), JSON.stringify(value, null, 2) + '\n');
  return value;
}
async function until(label, attempt, ms = 10000) {
  const deadline = Date.now() + ms;
  do {
    const result = await attempt();
    if (result) return result;
    await delay(50);
  } while (Date.now() < deadline);
  throw new Error(`Timed out: ${label}`);
}
async function request(path, body) {
  const headers = cookie ? { Cookie: cookie } : {};
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  return fetch(origin + path, { headers, signal: AbortSignal.timeout(5000),
    ...(body === undefined ? {} : { method: 'POST', body: JSON.stringify(body) }) });
}
async function api(path, data, evidence) {
  const response = await request(path, data);
  const raw = await response.text();
  assert.equal(response.status, 200, `${path}: ${raw}`);
  const value = JSON.parse(raw);
  if (evidence) artifact(evidence, value);
  return value;
}
const rows = async () => (await api('/api/sessions')).sessions.filter(row => row.agent_backend === 'oar');
const route = ({ row }, suffix) => `/api/sessions/${encodeURIComponent(row.session_id)}/${suffix}`;
const command = args => `__intercom__ ${JSON.stringify(args)}`;
const prompt = async (session, text) => {
  const result = await api(route(session, 'send'), { text });
  assert.equal(result.ok, true, JSON.stringify(result));
};
const messageEvents = async session => (await api(route(session, 'messages/tail?limit=100'))).events;
const idle = session => until(`${session.broker.name} idle`, async () => (await peer.listSessions())
  .some(s => s.id === session.broker.id && s.status === 'idle'));

function sockets() {
  return readdirSync(runtimeTmp).filter(name => name.startsWith('oar-ic-'))
    .map(dir => join(runtimeTmp, dir, 'rpc.sock')).filter(path => existsSync(path) && statSync(path).isSocket());
}
function traces() {
  if (!existsSync(tracePath)) return [];
  const entries = readFileSync(tracePath, 'utf8').trim().split('\n').filter(Boolean).map(line => JSON.parse(line));
  assert.deepEqual(entries.filter(entry => entry.kind === 'error'), [], 'runtime MCP invocation failed');
  return entries;
}
async function toolResult(session, args) {
  const event = await until(`${session.broker.name} ${JSON.stringify(args)}`, () => traces().find(entry =>
    entry.kind === 'tool' && entry.pid === session.broker.pid && JSON.stringify(entry.args) === JSON.stringify(args)));
  const text = event.result.content.map(part => part.text).join('\n');
  assert.notEqual(event.result.isError, true, text);
  return { ...event.result, text };
}
async function tool(session, args) {
  await idle(session);
  await prompt(session, command(args));
  return toolResult(session, args);
}
async function launch(label, defaultName) {
  const before = new Set(sockets());
  const opened = await api('/api/sessions', { agent_backend: 'oar', oar_runtime: 'antigravity', cwd }, `launch-${label}`);
  assert.equal(opened.ok, true);
  const hostPid = opened.broker_pid ?? opened.launch_attempt?.broker_pid;
  assert.ok(Number.isInteger(hostPid) && hostPid > 1, JSON.stringify(opened));
  const row = await until(`${label} OAR discovery and default projection`, async () => (await rows()).find(r =>
    r.broker_pid === hostPid && r.alias === defaultName && r.thread_id !== r.session_id));
  assert.equal(row.session_name_control, true);
  assert.equal(row.display_name, defaultName);
  assert.match(readFileSync(`/proc/${hostPid}/cmdline`, 'utf8'), /codoxear\.oar_host/);
  const broker = await until(`${label} broker default ${defaultName}`, async () =>
    (await peer.listSessions()).find(s => s.name === defaultName && s.cwd === cwd));
  const fresh = sockets().filter(path => !before.has(path));
  assert.equal(fresh.length, 1, JSON.stringify(fresh));
  const rpc = fresh[0];
  assert.equal(statSync(rpc).mode & 0o777, 0o600);
  return { row, broker, rpc };
}
async function deleteSession(session, label) {
  // Codoxear's live-session deletion route is POST /delete, not HTTP DELETE.
  const response = await api(route(session, 'delete'), {}, `delete-${label}`);
  assert.equal(response.ok, true);
  await until(`delete ${label}: unregister and unlink`, async () =>
    !(await peer.listSessions()).some(s => s.id === session.broker.id) &&
    !existsSync(session.rpc) && !existsSync(dirname(session.rpc)));
  assert.ok(!(await rows()).some(r => r.session_id === session.row.session_id), 'deleted row still listed');
}

try {
  mkdirSync(cwd, { recursive: true });
  await until('server HTTP readiness (unauthenticated 401)', async () => {
    const response = await request('/api/me').catch(() => null);
    if (!response) return false;
    await response.text();
    return response.status === 401;
  });
  const login = await request('/api/login', { password: process.env.CODEX_WEB_PASSWORD });
  assert.equal(login.status, 200);
  assert.equal((await login.json()).ok, true);
  cookie = login.headers.getSetCookie().find(value => value.startsWith('codoxear_auth='))?.split(';')[0];
  assert.ok(cookie);
  assert.deepEqual(await rows(), []);

  await until('Pi broker socket', () => existsSync(brokerPath) && statSync(brokerPath).isSocket());
  await peer.connect(registration);
  assert.deepEqual((await peer.listSessions()).map(s => s.name), ['pi-peer']);

  const a = await launch('a', 'oar-intercom');
  const b = await launch('b', 'oar-intercom-2');
  assert.notEqual(a.row.thread_id, b.row.thread_id);
  assert.notEqual(a.broker.id, b.broker.id);
  artifact('sessions-default', await rows());
  artifact('broker-default', await peer.listSessions());
  artifact('rpc-before', { a: a.rpc, b: b.rpc });
  console.log('PASS: two HTTP-launched OAR hosts project default names to the real Pi broker');

  for (const [session, name] of [[a, 'alpha-oar'], [b, 'beta-oar']]) {
    const result = await api(route(session, 'rename'), { name }, `rename-${name}`);
    assert.equal(result.alias, name);
    assert.equal(result.name_propagation?.ok, true, JSON.stringify(result));
    // Deliberately do not poll: the very first broker list after the HTTP ack
    // must see the updated name on the same registered session ID.
    const immediate = artifact(`broker-immediate-${name}`, await peer.listSessions());
    assert.equal(immediate.find(s => s.id === session.broker.id)?.name, name);
    session.broker.name = name;
  }
  console.log('PASS: both rename acknowledgements match the very next broker listing');

  const list = await tool(a, { action: 'list' });
  assert.match(list.text, /beta-oar/);
  assert.match(list.text, /pi-peer/);
  console.log('PASS: OAR MCP list sees beta-oar and pi-peer');

  const human = 'Earlier human request typed into session B.';
  await prompt(b, human);
  const humanEvent = await until('B human message', async () => (await messageEvents(b))
    .find(event => event.role === 'user' && event.text === human));
  assert.notEqual(humanEvent.agent_internal_delivery, true);
  await idle(b);
  const humanBefore = await api(route(b, 'messages/last-user'), undefined, 'last-user-b-before-send');
  assert.equal(humanBefore.message?.text, human);

  const plain = { action: 'send', to: 'beta-oar', message: 'Plain notification from A for B.' };
  assert.equal((await tool(a, plain)).details.delivered, true);
  const incoming = await until('B inbound notification transcript', async () => (await messageEvents(b))
    .find(event => event.role === 'user' && event.text?.includes(plain.message)));
  assert.match(incoming.text, /From alpha-oar/);
  assert.equal(incoming.agent_internal_delivery, true);
  const delivery = traces().find(entry => entry.kind === 'deliver' && entry.pid === b.broker.pid && entry.input === incoming.text);
  assert.deepEqual(delivery?.options.origin, { kind: 'notification', source: 'intercom' });
  assert.equal(delivery.options.when, 'after_turn');
  const transcript = artifact('messages-b-after-send', await messageEvents(b));
  const newest = transcript.filter(event => event.role === 'user').at(-1);
  // The runtime emits both turn_started and the acknowledged user_message;
  // their projected message IDs can differ while representing one input.
  assert.equal(newest?.text, incoming.text, 'notification is B’s newest user-role input');
  assert.equal(newest.agent_internal_delivery, true);
  const lastUser = await api(route(b, 'messages/last-user'), undefined, 'last-user-b-after-send');
  assert.deepEqual(lastUser.message, humanBefore.message);
  console.log('PASS: A→B send invokes session.deliver, enters B transcript, and last-user returns the human prompt');

  const answerB = { action: 'reply', message: '42 from B' };
  const questionA = { action: 'ask', to: 'beta-oar', message: `Question from A\n${command(answerB)}` };
  assert.match((await tool(a, questionA)).text, /Reply from beta-oar[\s\S]*42 from B/);
  const bReply = await toolResult(b, answerB);
  assert.equal(bReply.details.delivered, true);
  assert.ok(bReply.details.replyTo);
  console.log('PASS: OAR↔OAR ask/reply resolves the in-flight MCP call with a correlated reply');

  const answerPi = { action: 'reply', message: 'Reply from OAR to Pi question' };
  const piQuestion = await peer.send('beta-oar', { expectsReply: true, text: `Question from pi-peer\n${command(answerPi)}` });
  assert.equal(piQuestion.delivered, true, piQuestion.reason);
  const piReply = await until('Pi receives B correlated reply', () => received.find(item => item.message.replyTo === piQuestion.id));
  assert.equal(piReply.from.id, b.broker.id);
  assert.equal(piReply.message.content.text, answerPi.message);
  await toolResult(b, answerPi);

  const aToPi = { action: 'send', to: 'pi-peer', message: 'Plain notification from OAR to Pi.' };
  assert.equal((await tool(a, aToPi)).details.delivered, true);
  const piPlain = await until('Pi receives A send', () => received.find(item => item.message.content.text === aToPi.message));
  assert.equal(piPlain.from.id, a.broker.id);
  assert.ok(!piPlain.message.expectsReply);

  await idle(a);
  const aQuestion = { action: 'ask', to: 'pi-peer', message: 'Question from OAR to Pi' };
  await prompt(a, command(aQuestion));
  const piInbound = await until('Pi receives A ask', () => received.find(item => item.message.content.text === aQuestion.message));
  assert.equal(piInbound.from.id, a.broker.id);
  assert.equal(piInbound.message.expectsReply, true);
  const piAnswer = await peer.send(piInbound.from.id, { text: 'Reply from Pi to OAR question', replyTo: piInbound.message.id });
  assert.equal(piAnswer.delivered, true, piAnswer.reason);
  assert.match((await toolResult(a, aQuestion)).text, /Reply from pi-peer[\s\S]*Reply from Pi to OAR question/);
  console.log('PASS: mixed Pi↔OAR send and ask/reply work against the real Pi client and broker');

  await idle(b);
  const plainAnswer = { action: 'reply', message: 'Reply from OAR to Pi plain send' };
  assert.equal((await peer.send('beta-oar', { expectsReply: false, text: `Plain Pi send\n${command(plainAnswer)}` })).delivered, true);
  const plainResult = await toolResult(b, plainAnswer);
  assert.equal(plainResult.details.delivered, true);
  assert.equal(Object.hasOwn(plainResult.details, 'replyTo'), false);
  const unthreaded = await until('Pi receives unthreaded reply', () => received.find(item => item.message.id === plainResult.details.messageId));
  assert.equal(unthreaded.from.id, b.broker.id);
  assert.equal(unthreaded.message.content.text, plainAnswer.message);
  assert.equal(Object.hasOwn(unthreaded.message, 'replyTo'), false);
  artifact('pi-wire-messages', received);
  console.log('PASS: reply to a plain send reaches Pi without replyTo');

  await idle(a);
  await deleteSession(a, 'a');
  assert.ok(existsSync(b.rpc), 'A disposal removed the other RPC endpoint');
  assert.ok((await peer.listSessions()).some(row => row.id === b.broker.id));
  await idle(b);
  await deleteSession(b, 'b');
  assert.deepEqual(sockets(), []);
  assert.deepEqual(readdirSync(runtimeTmp).filter(name => name.startsWith('oar-ic-')), []);
  const final = artifact('broker-after-delete', await peer.listSessions());
  assert.deepEqual(final.map(s => s.name), ['pi-peer']);
  artifact('sessions-after-delete', await rows());
  console.log('PASS: HTTP deletion unregisters both OAR hosts and removes the private RPC sockets and directories');
} finally {
  await peer.disconnect();
}
