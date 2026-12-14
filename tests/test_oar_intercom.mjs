import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:net';
import { mkdtempSync, rmSync, existsSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { IntercomClient, frameReader, MAX_FRAME_BYTES, brokerSocketPath } from '../codoxear/oar_bridge/intercom-client.mjs';
import { OarIntercom, ReplyTracker, INTERCOM_ORIGIN, intercomEnabled } from '../codoxear/oar_bridge/oar-intercom.mjs';

const bridgePath = fileURLToPath(new URL('../codoxear/oar_bridge/oar-bridge.mjs', import.meta.url));
const loaderPath = fileURLToPath(new URL('./mock_oar_loader.mjs', import.meta.url));
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function until(predicate, description = 'condition', timeout = 6000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) { const value = await predicate(); if (value) return value; await sleep(10); }
  throw new Error(`Timed out: ${description}`);
}
function directory(t) {
  const dir = mkdtempSync(join(tmpdir(), 'oar-test-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}
// Independent protocol peer. Uses the real broker's registration/list/presence,
// delivery receipts, reply-edge checks and mutual-ask rules; no production framing.
async function broker(t, socketPath) {
  const sessions = new Map(), sockets = new Set(), edges = new Map(), requests = [];
  let connections = 0;
  function write(socket, message) {
    const payload = Buffer.from(JSON.stringify(message)), header = Buffer.alloc(4);
    header.writeUInt32BE(payload.length);
    // Fragment the header and include multibyte payloads in ordinary traffic.
    socket.write(header.subarray(0, 2)); socket.write(Buffer.concat([header.subarray(2), payload]));
  }
  const server = createServer(socket => {
    connections += 1; sockets.add(socket);
    let id, buffer = Buffer.alloc(0);
    socket.on('error', () => {});
    socket.on('close', () => {
      sockets.delete(socket); sessions.delete(id);
      for (const [key, edge] of edges) if (edge.from === id || edge.to === id) edges.delete(key);
    });
    socket.on('data', chunk => {
      buffer = Buffer.concat([buffer, chunk]);
      while (buffer.length >= 4 && buffer.length >= buffer.readUInt32BE(0) + 4) {
        const n = buffer.readUInt32BE(0), request = JSON.parse(buffer.subarray(4, n + 4));
        buffer = buffer.subarray(n + 4); requests.push(request);
        if (request.type === 'register') {
          assert.equal(typeof request.session.cwd, 'string'); assert.equal(typeof request.session.model, 'string');
          assert.equal(typeof request.session.pid, 'number'); assert.equal(typeof request.session.startedAt, 'number');
          id = request.sessionId ?? randomUUID();
          sessions.set(id, { socket, info: { ...request.session, id } });
          write(socket, { type: 'registered', sessionId: id, features: ['extension-bus-v1'] });
        } else if (request.type === 'list') write(socket, { type: 'sessions', requestId: request.requestId, sessions: [...sessions.values()].map(s => s.info) });
        else if (request.type === 'presence') Object.assign(sessions.get(id).info, Object.fromEntries(Object.entries(request).filter(([key]) => key !== 'type')), { lastActivity: Date.now() });
        else if (request.type === 'unregister') sessions.delete(id);
        else if (request.type === 'cancel_ask') { if (edges.get(request.messageId)?.from === id) edges.delete(request.messageId); }
        else if (request.type === 'send') {
          const message = request.message;
          const targets = [...sessions.values()].filter(s => s.info.id === request.to || s.info.name?.toLowerCase() === request.to.toLowerCase());
          let reason;
          const target = targets[0], replyEdge = message.replyTo ? edges.get(message.replyTo) : null;
          if (!targets.length) reason = 'Session not found';
          else if (targets.length > 1) reason = 'Multiple sessions named';
          else if (message.replyTo && (!replyEdge || replyEdge.to !== id || replyEdge.from !== target.info.id)) reason = 'Reply target does not match a pending ask';
          else if (message.expectsReply && [...edges.entries()].some(([key, edge]) => key !== message.replyTo && edge.from === target.info.id && edge.to === id)) reason = 'Mutual ask refused: target session is already waiting for a reply from this session.';
          if (reason) write(socket, { type: 'delivery_failed', messageId: message.id, reason });
          else {
            if (message.expectsReply) edges.set(message.id, { from: id, to: target.info.id });
            write(target.socket, { type: 'message', from: sessions.get(id).info, message });
            if (message.replyTo) edges.delete(message.replyTo);
            write(socket, { type: 'delivered', messageId: message.id });
          }
        }
      }
    });
  });
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(socketPath, resolve); });
  let stopped = false;
  async function stop() {
    if (stopped) return; stopped = true;
    for (const socket of sockets) socket.destroy();
    await new Promise(resolve => server.close(resolve));
  }
  t.after(stop);
  return { sessions, requests, edges, stop, get connections() { return connections; } };
}
function processPeer(t, command, args, env = {}) {
  const child = spawn(command, args, { stdio: ['pipe', 'pipe', 'pipe'], env: { ...process.env, ...env } });
  const messages = []; let buffer = '', stderr = '';
  child.stdin.on('error', () => {});
  child.stdout.setEncoding('utf8');
  child.stdout.on('data', chunk => {
    buffer += chunk;
    let newline;
    while ((newline = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, newline); buffer = buffer.slice(newline + 1);
      messages.push(JSON.parse(line)); // Any stdout logging fails the test, not just the assertion.
    }
  });
  child.stderr.setEncoding('utf8'); child.stderr.on('data', chunk => { stderr += chunk; });
  const exited = new Promise(resolve => child.once('close', (code, signal) => resolve({ code, signal })));
  t.after(async () => { if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL'); await exited; assert.equal(buffer, ''); });
  const send = value => child.stdin.write(JSON.stringify(value) + '\n');
  const wait = predicate => until(() => messages.find(predicate), `process response; stderr=${stderr}`);
  return { child, messages, send, wait, exited, stderr: () => stderr };
}
async function bridge(t, socketPath, name, runtime = 'antigravity', cwd = '/project', extraEnv = {}, options = {}) {
  const peer = processPeer(t, process.execPath, ['--experimental-loader', loaderPath, bridgePath], {
    CODOXEAR_OAR_INTERCOM_SOCKET: socketPath, CODOXEAR_OAR_INTERCOM_NO_SPAWN: '1', MOCK_OAR_USER_MESSAGE: '1', ...extraEnv,
  });
  peer.send({ t: 'open', runtime, cwd, name, options });
  assert.equal((await peer.wait(m => ['ready', 'open_failed'].includes(m.t))).t, 'ready');
  peer.options = await until(() => {
    const line = peer.stderr().split('\n').find(line => line.startsWith('mock session options: '));
    return line && JSON.parse(line.slice('mock session options: '.length));
  });
  peer.mcpServer = peer.options.mcpServers?.find(server => server.name === 'intercom');
  peer.dispose = async () => { peer.send({ t: 'dispose' }); assert.equal((await peer.exited).code, 0); };
  return peer;
}
async function mcp(t, descriptor) {
  const peer = processPeer(t, descriptor.command, descriptor.args);
  let seq = 0;
  peer.request = (method, params) => {
    const id = ++seq;
    peer.send({ jsonrpc: '2.0', id, method, params });
    return { id, response: peer.wait(m => m.id === id) };
  };
  peer.call = async args => {
    const response = await peer.request('tools/call', { name: 'intercom', arguments: args }).response;
    assert.equal(response.jsonrpc, '2.0'); assert.equal(response.error, undefined, JSON.stringify(response));
    return response.result;
  };
  const initialized = await peer.request('initialize', { protocolVersion: '2025-03-26' }).response;
  assert.equal(initialized.result.protocolVersion, '2025-03-26');
  peer.send({ jsonrpc: '2.0', method: 'notifications/initialized' });
  return peer;
}
async function piPeer(t, socketPath, name = 'Pi peer') {
  const received = [];
  const client = new IntercomClient({ socketPath, session: { name, cwd: '/project', model: 'pi-model', pid: process.pid, startedAt: Date.now(), lastActivity: Date.now(), status: 'idle' },
    onMessage: (from, message) => received.push({ from, message }) });
  t.after(() => client.close()); await client.connect();
  return { client, received };
}
const text = output => output.content.map(part => part.text).join('\n');

test('two real bridge processes discover, send, ask/reply via real MCP stdio without waking the asker', async t => {
  const path = join(directory(t), 'broker.sock'), b = await broker(t, path);
  const a = await bridge(t, path, 'OAR A'), other = await bridge(t, path, 'OAR B', 'dsh');
  await until(() => b.sessions.size === 2);
  const am = await mcp(t, a.mcpServer), bm = await mcp(t, other.mcpServer);
  assert.match(text(await am.call({ action: 'list' })), /OAR B/);
  assert.match(text(await bm.call({ action: 'list-cwd', cwd: '.' })), /OAR A/);
  assert.match(text(await am.call({ action: 'list-cwd', cwd: '../elsewhere' })), /1 peer there/);
  for (const p of [a, other]) {
    assert.deepEqual(Object.keys(p.mcpServer).sort(), ['args', 'command', 'name']);
    assert.ok(Buffer.byteLength(p.mcpServer.args.at(-1)) < 100);
    assert.equal(statSync(p.mcpServer.args.at(-1)).mode & 0o777, 0o600);
    assert.equal(statSync(join(p.mcpServer.args.at(-1), '..')).mode & 0o777, 0o700);
  }
  const sent = await am.call({ action: 'send', to: 'oar b', message: 'Hello 世界', attachments: [{ type: 'snippet', name: 'code.js', content: 'x();', language: 'js' }] });
  assert.equal(sent.details.delivered, true);
  const event = await other.wait(m => m.body?.kind === 'turn_started' && m.body.input?.includes('Hello 世界'));
  assert.deepEqual(event.origin, INTERCOM_ORIGIN);
  const user = await other.wait(m => m.body?.kind === 'user_message' && m.body.input?.includes('Hello 世界'));
  assert.deepEqual(user.origin, INTERCOM_ORIGIN);
  assert.match(event.body.input, /OAR A \([a-z0-9-]{8}\).*\/project/s);
  assert.match(event.body.input, /~~~js\nx\(\);\n~~~/);
  const delivery = JSON.parse(other.stderr().split('\n').find(line => line.startsWith('mock delivery: ')).slice('mock delivery: '.length));
  assert.equal(delivery.options.when, 'after_turn'); assert.deepEqual(delivery.options.origin, INTERCOM_ORIGIN);
  const baseline = a.messages.filter(m => m.body?.kind === 'turn_started').length;
  const waiting = am.call({ action: 'ask', to: 'OAR B', message: 'What is the result?' });
  await other.wait(m => m.body?.kind === 'turn_started' && m.body.input?.includes('What is the result?'));
  assert.match(text(await bm.call({ action: 'pending' })), /What is the result/);
  assert.equal((await bm.call({ action: 'reply', message: '42' })).details.delivered, true);
  assert.match(text(await waiting), /Reply from OAR B.*42/s);
  assert.equal(a.messages.filter(m => m.body?.kind === 'turn_started').length, baseline);
  assert.match(text(await bm.call({ action: 'pending' })), /No unresolved/);
  assert.ok(b.requests.some(r => r.message?.expectsReply === true));
  const aSock = a.mcpServer.args.at(-1), bSock = other.mcpServer.args.at(-1);
  await a.dispose(); await other.dispose();
  await until(() => b.sessions.size === 0);
  assert.equal(existsSync(aSock), false); assert.equal(existsSync(join(aSock, '..')), false); assert.equal(existsSync(bSock), false);
});

test('Pi peer and OAR exchange messages and asks; prefixes, self guard, mutual asks, pending and status', async t => {
  const path = join(directory(t), 'broker.sock'), b = await broker(t, path);
  const oar = await bridge(t, path, 'OAR'), m = await mcp(t, oar.mcpServer), pi = await piPeer(t, path);
  await until(() => b.sessions.size === 2);
  const oarId = [...b.sessions.values()].find(s => s.info.name === 'OAR').info.id;
  assert.match(text(await m.call({ action: 'status' })), /Connected: Yes.*Active sessions: 2/s);
  assert.equal((await m.call({ action: 'send', to: pi.client.sessionId.slice(0, 8), message: 'outbound' })).details.delivered, true);
  await until(() => pi.received.some(r => r.message.content.text === 'outbound'));
  const own = await m.call({ action: 'send', to: oarId.slice(0, 8), message: 'self' });
  assert.equal(own.isError, true); assert.match(text(own), /Cannot message the current session/);
  assert.equal((await pi.client.send(oarId, { text: 'inbound Pi update' })).delivered, true);
  await oar.wait(r => r.body?.kind === 'turn_started' && r.body.input?.includes('inbound Pi update'));
  const question = randomUUID();
  await pi.client.send(oarId, { messageId: question, text: 'Pi question', expectsReply: true });
  const turn = await oar.wait(r => r.body?.kind === 'turn_started' && r.body.input?.includes('Pi question'));
  assert.match(turn.body.input, /To reply, use the intercom tool: intercom\(\{ action: "reply", message: "\.\.\." \}\)/);
  assert.match(text(await m.call({ action: 'pending' })), /Pi question/);
  const refused = await m.call({ action: 'ask', to: 'Pi peer', message: 'mutual?' });
  assert.equal(refused.isError, true); assert.match(text(refused), /Mutual ask refused/);
  const reply = await m.call({ action: 'reply', to: pi.client.sessionId.slice(0, 8), replyTo: question, message: 'OAR answer', attachments: [{ type: 'context', name: 'facts', content: 'yes' }] });
  assert.equal(reply.details.replyTo, question);
  const received = await until(() => pi.received.find(r => r.message.replyTo === question));
  assert.equal(received.message.content.text, 'OAR answer'); assert.equal(received.message.content.attachments[0].name, 'facts');
  const baseline = oar.messages.filter(r => r.body?.kind === 'turn_started').length;
  const asking = m.call({ action: 'ask', to: pi.client.sessionId.slice(0, 8), message: 'OAR question' });
  const ask = await until(() => pi.received.find(r => r.message.content.text === 'OAR question'));
  await pi.client.send(oarId, { text: 'Pi answer', replyTo: ask.message.id, attachments: [{ type: 'file', name: 'notes', content: 'contents' }] });
  assert.match(text(await asking), /Pi answer.*📎 notes.*contents/s);
  assert.equal(oar.messages.filter(r => r.body?.kind === 'turn_started').length, baseline);
  await oar.dispose();
});

test('set_name updates and clears broker presence; folds push live status, model and context', async t => {
  const path = join(directory(t), 'broker.sock'), b = await broker(t, path);
  const p = await bridge(t, path, 'Original', 'codex', '/project', {}, { model: 'selected-model' });
  const info = await until(() => [...b.sessions.values()][0]?.info);
  assert.equal(info.model, 'selected-model');
  for (const [seq, name] of [[11, 'Renamed'], [12, '']]) {
    p.send({ t: 'set_name', seq, name });
    assert.deepEqual(await p.wait(r => r.reqSeq === seq), { t: 'control', reqSeq: seq, outcome: 'accepted', seq: 0 });
    await until(() => info.name === name);
  }
  p.send({ t: 'prompt', seq: 13, text: '__hold__' });
  await until(() => info.status === 'busy');
  p.send({ t: 'abort', seq: 14 }); await p.wait(r => r.reqSeq === 14);
  await until(() => info.status === 'idle');
  p.send({ t: 'prompt', seq: 15, text: 'normal human prompt' });
  await p.wait(r => r.body?.kind === 'turn_ended' && r.body.outcome.kind === 'completed');
  await until(() => info.contextPct === 10 && info.contextTokens === 100 && info.contextWindow === 1000);
  assert.equal(p.messages.find(r => r.body?.input === 'normal human prompt').origin, undefined);
  await p.dispose();
});

test('open and ordinary prompts survive unavailable broker; later startup and restart reconnect', async t => {
  const path = join(directory(t), 'broker.sock');
  const p = await bridge(t, path, 'Survivor'), m = await mcp(t, p.mcpServer);
  assert.equal((await m.call({ action: 'list' })).isError, true);
  p.send({ t: 'prompt', seq: 1, text: 'works without broker' });
  assert.equal((await p.wait(r => r.reqSeq === 1)).outcome, 'accepted');
  await p.wait(r => r.body?.kind === 'turn_ended');
  assert.equal(p.messages.some(r => r.fatal || r.t === 'open_failed'), false);
  const first = await broker(t, path);
  await until(() => first.sessions.size === 1);
  const id = [...first.sessions.keys()][0];
  assert.match(text(await m.call({ action: 'list' })), /Survivor/);
  await first.stop();
  const second = await broker(t, path);
  await until(() => second.sessions.has(id));
  assert.match(text(await m.call({ action: 'status' })), /Connected: Yes/);
  await p.dispose();
});

for (const value of ['0', 'false', 'OFF', ' No ']) test(`opt-out ${JSON.stringify(value)} attaches no server and never connects`, async t => {
  const path = join(directory(t), 'broker.sock'), b = await broker(t, path);
  const p = await bridge(t, path, 'Disabled', 'antigravity', '/project', { CODOXEAR_OAR_INTERCOM: value });
  assert.equal(p.mcpServer, undefined); assert.equal(b.connections, 0);
  p.send({ t: 'set_name', seq: 1, name: 'still accepted' });
  assert.equal((await p.wait(r => r.reqSeq === 1)).outcome, 'accepted');
  await p.dispose(); assert.equal(b.connections, 0);
});

for (const runtime of ['antigravity', 'claude', 'codex', 'codebuddy', 'dsh', 'grok', 'kimi', 'opencode', 'qoder', 'qwen']) {
  test(`${runtime} gets credential-free stdio MCP, preserving existing servers`, async t => {
    const path = join(directory(t), 'broker.sock'), b = await broker(t, path);
    const existing = { name: 'other', command: '/other', args: ['one'] };
    const p = await bridge(t, path, runtime, runtime, '/project', {}, { mcpServers: [existing] });
    assert.deepEqual(p.options.mcpServers[0], existing); assert.equal(p.options.mcpServers.length, 2);
    assert.deepEqual(Object.keys(p.mcpServer).sort(), ['args', 'command', 'name']);
    await until(() => b.sessions.size === 1);
    const m = await mcp(t, p.mcpServer);
    assert.match(text(await m.call({ action: 'status' })), /Connected: Yes/);
    await p.dispose();
  });
}

test('existing intercom MCP name is not duplicated', async t => {
  const path = join(directory(t), 'broker.sock'), b = await broker(t, path);
  const own = { name: 'intercom', command: '/custom', args: ['custom'] };
  const p = await bridge(t, path, 'Own', 'qwen', '/project', {}, { mcpServers: [own] });
  assert.deepEqual(p.options.mcpServers, [own]); await until(() => b.sessions.size === 1); await p.dispose();
});

test('list_models and auth_status never register intercom or attach local RPC', async t => {
  const path = join(directory(t), 'broker.sock'), b = await broker(t, path);
  const p = processPeer(t, process.execPath, ['--experimental-loader', loaderPath, bridgePath], { CODOXEAR_OAR_INTERCOM_SOCKET: path, CODOXEAR_OAR_INTERCOM_NO_SPAWN: '1' });
  for (const [command, response] of [['list_models', 'models'], ['auth_status', 'auth']]) {
    p.send({ t: command, runtime: 'dsh' }); await p.wait(r => r.t === response);
  }
  p.send({ t: 'dispose' }); assert.equal((await p.exited).code, 0); assert.equal(b.connections, 0);
});

test('MCP initialization/schema/ping/parse errors, cancellation and EOF clean up blocked ask', async t => {
  const path = join(directory(t), 'broker.sock'), b = await broker(t, path);
  const p = await bridge(t, path, 'Caller'), pi = await piPeer(t, path), m = await mcp(t, p.mcpServer);
  const fallback = await m.request('initialize', {}).response; assert.equal(fallback.result.protocolVersion, '2024-11-05');
  assert.deepEqual((await m.request('ping').response).result, {});
  const tool = (await m.request('tools/list').response).result.tools[0];
  assert.equal(tool.name, 'intercom'); assert.deepEqual(tool.inputSchema.required, ['action']);
  assert.deepEqual(tool.inputSchema.properties.action.enum, ['list', 'list-cwd', 'send', 'ask', 'reply', 'pending', 'status']);
  assert.deepEqual(Object.keys(tool.inputSchema.properties).sort(), ['action', 'attachments', 'cwd', 'message', 'replyTo', 'to']);
  assert.match(tool.description, /reply.*message/s);
  assert.equal((await m.request('nonexistent').response).error.code, -32601);
  assert.equal((await m.request('tools/call', { name: 'missing' }).response).error.code, -32602);
  m.child.stdin.write('{bad}\n'); assert.equal((await m.wait(r => r.id === null)).error.code, -32700);
  const question = m.request('tools/call', { name: 'intercom', arguments: { action: 'ask', to: 'Pi peer', message: 'cancel me' } });
  await until(() => pi.received.some(r => r.message.content.text === 'cancel me'));
  m.send({ jsonrpc: '2.0', method: 'notifications/cancelled', params: { requestId: question.id } });
  assert.equal((await question.response).error.code, -32800);
  await until(() => b.edges.size === 0);
  m.send({ jsonrpc: '2.0', id: 9999, method: 'tools/call', params: { name: 'intercom', arguments: { action: 'ask', to: 'Pi peer', message: 'EOF cancels' } } });
  await until(() => pi.received.some(r => r.message.content.text === 'EOF cancels'));
  m.child.stdin.end(); assert.equal((await m.exited).code, 0);
  await until(() => b.edges.size === 0);
  await p.dispose();
});

test('ask timeout and second concurrent ask preserve first waiter; spoofed reply cannot settle it', async t => {
  const path = join(directory(t), 'broker.sock'), b = await broker(t, path);
  const delivered = [], fake = { deliver: async (input, options) => { delivered.push({ input, options }); return { inputId: options.inputId }; } };
  const host = await OarIntercom.create({ cwd: '/project', name: 'Caller', runtimeId: 'codex', socketPath: path, askTimeoutMs: 200 });
  t.after(() => host.dispose()); host.bind(fake); await host.client.connect();
  const pi = await piPeer(t, path), spoofer = await piPeer(t, path, 'Other');
  const pending = host.call({ action: 'ask', to: pi.client.sessionId, message: 'first' });
  const ask = await until(() => pi.received.find(r => r.message.content.text === 'first'));
  const duplicate = await host.call({ action: 'ask', to: pi.client.sessionId, message: 'second' });
  assert.match(text(duplicate), /Already waiting/);
  await host.receive({ id: spoofer.client.sessionId, name: 'Other', cwd: '/elsewhere' }, {
    id: randomUUID(), timestamp: Date.now(), replyTo: ask.message.id, content: { text: 'wrong sender' },
  });
  assert.equal(delivered.length, 1); assert.ok(host.waiter);
  assert.match(text(await pending), /timed out/); await until(() => b.edges.size === 0);
  assert.equal((await host.call({ action: 'send', to: pi.client.sessionId, message: 'still works' })).details.delivered, true);
});

test('busy after_turn queues origin-tagged input until current human turn ends', async t => {
  const path = join(directory(t), 'broker.sock'); await broker(t, path);
  const p = await bridge(t, path, 'Busy'), pi = await piPeer(t, path);
  const sessions = await pi.client.listSessions(), id = sessions.find(s => s.name === 'Busy').id;
  p.send({ t: 'prompt', seq: 1, text: '__hold__' }); await p.wait(r => r.reqSeq === 1);
  await pi.client.send(id, { text: 'wait until idle' });
  await until(() => p.stderr().includes('mock delivery: '));
  assert.equal(p.messages.filter(r => r.body?.kind === 'turn_started').length, 1);
  p.send({ t: 'abort', seq: 2 }); await p.wait(r => r.reqSeq === 2);
  const turn = await p.wait(r => r.body?.kind === 'turn_started' && r.body.input?.includes('wait until idle'));
  assert.deepEqual(turn.origin, INTERCOM_ORIGIN); await p.dispose();
});

test('fallback prompt works without deliver; root origin tracks IDs and excludes child/human turns', async t => {
  const path = join(directory(t), 'broker.sock'); await broker(t, path);
  const p = await bridge(t, path, 'Fallback', 'kimi', '/project', { MOCK_OAR_NO_DELIVER: '1' }), pi = await piPeer(t, path);
  const id = (await pi.client.listSessions()).find(s => s.name === 'Fallback').id;
  await pi.client.send(id, { text: 'fallback notification' });
  assert.deepEqual((await p.wait(r => r.body?.kind === 'turn_started')).origin, INTERCOM_ORIGIN);
  await p.wait(r => r.body?.kind === 'turn_ended');
  assert.equal(p.messages.find(r => r.agentPath?.length).origin, undefined);
  await p.dispose();
});

test('ReplyTracker mirrors pending expiration, turn context, disambiguation and cleanup', () => {
  const tracker = new ReplyTracker(100), from = { id: 'peer', name: 'Peer' };
  const first = tracker.recordIncomingMessage(from, { id: 'one', expectsReply: true }, 100);
  tracker.recordIncomingMessage(from, { id: 'two', expectsReply: true }, 110);
  assert.throws(() => tracker.resolveReplyTarget({}, 120), /Multiple pending/);
  assert.throws(() => tracker.resolveReplyTarget({ to: 'Peer' }, 120), /Multiple pending/);
  assert.throws(() => tracker.resolveReplyTarget({ replyTo: 'one', to: 'Other' }, 120), /not from/);
  tracker.queueTurnContext(first); tracker.beginTurn(120);
  assert.equal(tracker.resolveReplyTarget({}, 120).message.id, 'one');
  tracker.endTurn(); tracker.markReplied('one');
  assert.equal(tracker.resolveReplyTarget({ to: 'pEeR' }, 130).message.id, 'two');
  assert.deepEqual(tracker.listPending(211), []);
  assert.throws(() => tracker.resolveReplyTarget({ replyTo: 'one' }, 220), /No pending ask/);
  tracker.reset(); assert.throws(() => tracker.resolveReplyTarget({}), /No active intercom/);
});

test('framing handles arbitrary UTF-8 splits, multiple frames and rejects oversize/invalid frames', () => {
  const messages = [], errors = [], read = frameReader(m => messages.push(m), e => errors.push(e));
  function frame(message) { const payload = Buffer.from(JSON.stringify(message)), header = Buffer.alloc(4); header.writeUInt32BE(payload.length); return Buffer.concat([header, payload]); }
  const all = Buffer.concat([frame({ text: '世界' }), frame({ type: 'registered', sessionId: 'abc' })]);
  for (const byte of all) read(Buffer.from([byte]));
  assert.deepEqual(messages, [{ text: '世界' }, { type: 'registered', sessionId: 'abc' }]);
  const oversized = Buffer.alloc(4); oversized.writeUInt32BE(MAX_FRAME_BYTES + 1); read(oversized);
  read(Buffer.from([0, 0, 0, 1, 123])); assert.equal(errors.length, 2);
  assert.equal(intercomEnabled({}), true);
  assert.equal(brokerSocketPath({ PI_CODING_AGENT_DIR: 'relative-agent' }), join(process.cwd(), 'relative-agent/intercom/broker.sock'));
  assert.equal(brokerSocketPath({ CODOXEAR_OAR_INTERCOM_SOCKET: ' /custom/broker.sock ' }), '/custom/broker.sock');
});

// Optional compatibility gate against the installed, unmodified TypeScript broker.
// Set PI_INTERCOM_TEST_PACKAGE to its package root inside the Docker sandbox.
async function realBrokerSocket(t) {
  const dir = directory(t), agent = join(dir, 'agent');
  const realBroker = join(process.env.PI_INTERCOM_TEST_PACKAGE, 'broker/broker.ts');
  const child = spawn(process.execPath, ['--experimental-transform-types', realBroker], {
    env: { ...process.env, PI_CODING_AGENT_DIR: agent }, stdio: ['ignore', 'ignore', 'pipe'],
  });
  let stderr = ''; child.stderr.on('data', chunk => { stderr += chunk; });
  const exited = new Promise(resolve => child.once('close', resolve));
  t.after(async () => { if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL'); await exited; });
  const path = join(agent, 'intercom/broker.sock');
  await until(() => existsSync(path) || (child.exitCode !== null && assert.fail(stderr)), 'real broker socket');
  return path;
}

test('unmodified pi-intercom broker accepts OAR registration, send and ask/reply wire traffic', {
  skip: !process.env.PI_INTERCOM_TEST_PACKAGE,
}, async t => {
  const path = await realBrokerSocket(t);
  const oar = await bridge(t, path, 'Real-wire OAR'), pi = await piPeer(t, path), m = await mcp(t, oar.mcpServer);
  assert.match(text(await m.call({ action: 'list' })), /Pi peer/);
  const id = (await pi.client.listSessions()).find(s => s.name === 'Real-wire OAR').id;
  const asking = m.call({ action: 'ask', to: 'Pi peer', message: 'real question' });
  const ask = await until(() => pi.received.find(r => r.message.content.text === 'real question'));
  assert.equal((await pi.client.send(id, { text: 'real answer', replyTo: ask.message.id })).delivered, true);
  assert.match(text(await asking), /real answer/);
  assert.equal(oar.messages.filter(r => r.body?.kind === 'turn_started').length, 0);
  await pi.client.send(id, { text: 'real inbound' });
  assert.deepEqual((await oar.wait(r => r.body?.kind === 'turn_started')).origin, INTERCOM_ORIGIN);
  await oar.dispose(); pi.client.close();
});

test('reply during a plain send turn omits replyTo on the real pi-intercom broker', {
  skip: !process.env.PI_INTERCOM_TEST_PACKAGE,
}, async t => {
  const path = await realBrokerSocket(t), pi = await piPeer(t, path);
  const oar = await OarIntercom.create({ cwd: '/project', name: 'Plain-reply OAR', runtimeId: 'codex', socketPath: path });
  t.after(() => oar.dispose());
  let delivered;
  oar.bind({ async deliver(input, { inputId }) {
    // Start a real intercom delivery context and keep the turn open until the MCP call returns.
    delivered = input;
    assert.deepEqual(oar.onEvent({ kind: 'turn_started', inputId, input }), INTERCOM_ORIGIN);
    return { landed: 'prompted', inputId };
  } });
  const m = await mcp(t, oar.mcpServer);
  assert.match(text(await m.call({ action: 'status' })), /Connected: Yes/);
  const { id } = (await pi.client.listSessions()).find(s => s.name === 'Plain-reply OAR');
  assert.equal((await pi.client.send(id, { text: 'Plain update', expectsReply: false })).delivered, true);
  await until(() => delivered?.includes('Plain update'), 'plain send wakes OAR');

  const reply = await m.call({ action: 'reply', message: 'Plain update acknowledged' });
  assert.equal(reply.details.delivered, true, text(reply));
  assert.equal(Object.hasOwn(reply.details, 'replyTo'), false);
  const received = await until(() => pi.received.find(r => r.message.id === reply.details.messageId), 'reply reaches Pi');
  assert.equal(received.from.id, id);
  assert.equal(received.message.content.text, 'Plain update acknowledged');
  assert.equal(Object.hasOwn(received.message, 'replyTo'), false);
  oar.onEvent({ kind: 'turn_ended' });
});

test('delivery matches inputId, returned inputId and requestId without over-tagging unrelated root events', async t => {
  const host = await OarIntercom.create({ cwd: '/project', runtimeId: 'codex', socketPath: join(directory(t), 'missing.sock') });
  t.after(() => host.dispose());
  host.session = { deliver: async (_input, options) => ({ landed: 'queued', inputId: 'returned-id', result: { requestId: 'returned-request' } }) };
  await host.receive({ id: 'peer-123456789', name: 'Peer', cwd: '/other' }, {
    id: 'incoming', timestamp: Date.now(), expectsReply: true, content: { text: 'queued' },
  });
  const entry = [...host.deliveries.values()][0];
  assert.deepEqual(host.onEvent({ kind: 'user_message', inputId: entry.inputId }, []), INTERCOM_ORIGIN);
  assert.deepEqual(host.onEvent({ kind: 'user_message', inputId: 'returned-id' }, []), INTERCOM_ORIGIN);
  assert.deepEqual(host.onEvent({ kind: 'turn_started', requestId: 'returned-request' }, []), INTERCOM_ORIGIN);
  assert.equal(host.replies.resolveReplyTarget({}).message.id, 'incoming');
  assert.equal(host.onEvent({ kind: 'turn_started', requestId: 'returned-request' }, ['child']), undefined);
  assert.equal(host.onEvent({ kind: 'turn_started', input: 'a human request' }, []), undefined);
  host.onEvent({ kind: 'turn_ended' }, []);
});

test('context-only changes update presence and null clears stale context after compaction', async t => {
  const path = join(directory(t), 'broker.sock'), b = await broker(t, path);
  let context = { tokens: 30, contextWindow: 100, percent: 30 };
  const host = await OarIntercom.create({ cwd: '/project', runtimeId: 'qwen', socketPath: path });
  t.after(() => host.dispose());
  host.bind({ contextUsage: () => ({ value: context }) }); await host.client.connect();
  const info = b.sessions.get(host.client.sessionId).info;
  host.updateFold('usage', { total: null }); await until(() => info.contextPct === 30);
  const n = b.requests.filter(r => r.type === 'presence').length;
  host.updateFold('usage', { total: null }); await sleep(20);
  assert.equal(b.requests.filter(r => r.type === 'presence').length, n, 'unchanged folds must not flood the broker');
  context = { ...context, tokens: 50, percent: 50 };
  host.updateFold('usage', { total: null }); await until(() => info.contextPct === 50);
  context = null; host.updateFold('usage', { total: null });
  await until(() => info.contextPct === null && info.contextTokens === null && info.contextWindow === null);
});

test('intercom setup failure and malformed broker traffic never turn into bridge fatal errors', async t => {
  const dir = directory(t), path = join(dir, 'broker.sock');
  const sockets = new Set();
  const server = createServer(socket => {
    sockets.add(socket); socket.on('error', () => {}); socket.on('close', () => sockets.delete(socket));
    socket.once('data', () => { const header = Buffer.alloc(4); header.writeUInt32BE(MAX_FRAME_BYTES + 1); socket.write(header); });
  });
  await new Promise(resolve => server.listen(path, resolve));
  t.after(async () => { for (const s of sockets) s.destroy(); await new Promise(resolve => server.close(resolve)); });
  const p = await bridge(t, path, 'Bad broker');
  await until(() => p.stderr().includes('frame exceeds'));
  p.send({ t: 'prompt', seq: 1, text: 'human work continues' });
  assert.equal((await p.wait(r => r.reqSeq === 1)).outcome, 'accepted');
  await p.wait(r => r.body?.kind === 'turn_ended');
  assert.equal(p.messages.some(r => r.fatal), false); await p.dispose();
  const setupFailure = await bridge(t, path, 'No local socket', 'dsh', '/project', { TMPDIR: join(dir, 'does-not-exist') });
  assert.equal(setupFailure.mcpServer, undefined);
  assert.match(setupFailure.stderr(), /OAR intercom setup:/);
  setupFailure.send({ t: 'prompt', seq: 1, text: 'setup is isolated' });
  assert.equal((await setupFailure.wait(r => r.reqSeq === 1)).outcome, 'accepted'); await setupFailure.dispose();
});

test('disconnect during ask returns a tool error, and MCP signals exit without hanging', async t => {
  const path = join(directory(t), 'broker.sock'), b = await broker(t, path);
  const p = await bridge(t, path, 'Asker'), m = await mcp(t, p.mcpServer), pi = await piPeer(t, path);
  const waiting = m.call({ action: 'ask', to: 'Pi peer', message: 'broker will restart' });
  await until(() => pi.received.some(r => r.message.content.text === 'broker will restart'));
  await b.stop(); assert.match(text(await waiting), /broker disconnected/);
  m.child.kill('SIGTERM'); assert.equal((await m.exited).code, 0); await p.dispose();
});
