import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const bridge = fileURLToPath(new URL('../codoxear/oar_bridge/oar-bridge.mjs', import.meta.url));
const loader = fileURLToPath(new URL('./mock_oar_loader.mjs', import.meta.url));
const sleep = milliseconds => new Promise(resolve => setTimeout(resolve, milliseconds));
function start(t, env = {}) {
  const child = spawn(process.execPath, ['--experimental-loader', loader, bridge], {
    stdio: ['pipe', 'pipe', 'pipe'], env: { ...process.env, CODOXEAR_OAR_INTERCOM: '0', CODOXEAR_OAR_INTERCOM_NO_SPAWN: '1', ...env },
  });
  const messages = [], invalid = [];
  let buffer = '', stderr = '';
  child.stdin.on('error', () => {}); // Oversize/fatal tests may close stdin during writes.
  child.stdout.setEncoding('utf8');
  child.stdout.on('data', chunk => {
    buffer += chunk;
    let newline;
    while ((newline = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, newline);
      buffer = buffer.slice(newline + 1);
      try { messages.push(JSON.parse(line)); } catch { invalid.push(line); }
    }
  });
  child.stderr.on('data', chunk => { stderr += chunk; });
  const exited = new Promise(resolve => child.on('close', (code, signal) => resolve({ code, signal })));
  t.after(async () => {
    if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL');
    await exited;
    assert.deepEqual(invalid, [], 'stdout contained non-protocol logging');
    assert.equal(buffer, '', 'stdout ended with a truncated line');
  });
  async function wait(predicate) {
    const deadline = Date.now() + 4000;
    while (Date.now() < deadline) {
      const result = messages.find(predicate);
      if (result) return result;
      if (child.exitCode !== null) break;
      await sleep(5);
    }
    throw new Error(`missing expected message; ${JSON.stringify(messages)}; stderr=${stderr}`);
  }
  function send(message) { child.stdin.write(JSON.stringify(message) + '\n'); }
  async function open(options = {}, sessionId = null, cwd = '/mock-workspace', runtime = 'antigravity') {
    send({ t: 'open', runtime, cwd, sessionId, options });
    return wait(message => message.t === 'ready' || message.t === 'open_failed');
  }
  return { child, messages, send, wait, open, exited, stderr: () => stderr };
}

test('open/filter/resume, complete bodies and changed folds, models/auth and dispose', { timeout: 8000 }, async t => {
  const b = start(t);
  const refused = Object.fromEntries(['goals', 'endTurnProcessesOnAbort', 'userConfiguration', 'additionalDirectories',
    'outputSchema', 'name', 'serviceTier', 'systemPrompt', 'disallowedTools', 'mcpServerCredentials'].map(key => [key, 'strip-me']));
  const ready = await b.open({ ...refused, model: 'chosen', effort: 'high' }, 'resumed-id');
  assert.equal(b.messages[0].t, 'ready');
  assert.equal(ready.sessionId, 'resumed-id');
  assert.equal(Object.keys(ready.refusedOptions).length, 10);
  assert.equal((await b.wait(m => m.t === 'status')).status.kind, 'idle');
  assert.equal((await b.wait(m => m.t === 'model')).model, 'chosen');
  assert.equal((await b.wait(m => m.t === 'effort')).effort, 'high');
  assert.equal(b.messages.filter(m => m.t === 'usage').length, 0);
  b.send({ t: 'prompt', seq: 81, text: 'hello 世界', inputId: 'input-81' });
  const control = await b.wait(m => m.t === 'control' && m.reqSeq === 81);
  assert.equal(control.outcome, 'accepted');
  assert.equal(typeof control.seq, 'number');
  assert.equal(typeof control.requestId, 'string');
  await b.wait(m => m.t === 'status' && m.status.lastTurnOutcome?.kind === 'completed');
  assert.ok(b.messages.some(m => m.t === 'status' && m.status.kind === 'running' && m.status.sinceSeq));
  assert.ok(b.messages.some(m => m.body?.kind === 'turn_started')); // ControlEventBody survives.
  assert.ok(b.messages.some(m => m.body?.kind === 'turn_active' && m.body.inputId === 'input-81'));
  const events = b.messages.filter(m => m.t === 'event');
  for (const event of events) assert.deepEqual(Object.keys(event).sort(), ['agentPath', 'body', 'seq', 't']);
  assert.ok(events.every(e => !('sessionId' in e.body) && !('receivedAt' in e.body)));
  assert.deepEqual(events.find(e => e.agentPath.length).agentPath, ['child']);
  assert.equal(events.find(e => e.body.kind === 'tool_call_started').body.callId,
    events.find(e => e.body.kind === 'tool_call_ended').body.callId);
  const usages = b.messages.filter(m => m.t === 'usage');
  assert.equal(usages.length, 1, 'unrelated seq changes must not repeat usage');
  assert.deepEqual(usages[0].total, { input: 100, output: 20, cacheRead: 30, reasoning: 4 });
  b.send({ t: 'list_models' }); b.send({ t: 'auth_status' });
  assert.equal((await b.wait(m => m.t === 'models')).models[0].id, 'mock-model');
  assert.deepEqual(await b.wait(m => m.t === 'auth'), { t: 'auth', status: 'logged_in', account: 'mock@example.invalid' });
  b.send({ t: 'dispose' });
  assert.deepEqual(await b.exited, { code: 0, signal: null });
  assert.deepEqual(b.messages.at(-1), { t: 'exit', code: 0 });
  assert.ok(b.messages.some(m => m.body?.kind === 'exited'));
  assert.match(b.stderr(), /mock disposed/);
  assert.match(b.stderr(), /stripping refused option name/);
});

test('busy rejection and abort keep request correlation', { timeout: 8000 }, async t => {
  const b = start(t); await b.open();
  b.send({ t: 'prompt', seq: 1, text: '__hold__', inputId: 'hold' });
  assert.equal((await b.wait(m => m.reqSeq === 1)).outcome, 'accepted');
  b.send({ t: 'prompt', seq: 2, text: 'second' });
  const rejected = await b.wait(m => m.reqSeq === 2);
  assert.equal(rejected.outcome, 'rejected'); assert.equal(rejected.code, 'busy');
  b.send({ t: 'abort', seq: 3 });
  assert.equal((await b.wait(m => m.reqSeq === 3)).outcome, 'accepted');
  await b.wait(m => m.t === 'status' && m.status.lastTurnOutcome?.kind === 'aborted');
  b.send({ t: 'abort', seq: 4 });
  assert.equal((await b.wait(m => m.reqSeq === 4)).code, 'no_active_turn');
  b.send({ t: 'dispose' }); assert.equal((await b.exited).code, 0);
});

for (const [name, options, resume, cwd, code] of [
  ['auth failure', {}, null, '/auth-failure', 'auth_error'],
  ['missing resume', {}, 'missing', '/mock-workspace', 'session_not_found'],
  ['unsupported effort', { effort: 'bad' }, null, '/mock-workspace', 'unsupported_option'],
]) test(name + ' emits open_failed then exits 1', { timeout: 8000 }, async t => {
  const b = start(t);
  const result = await b.open(options, resume, cwd);
  assert.equal(result.t, 'open_failed'); assert.equal(result.code, code);
  assert.equal((await b.exited).code, 1);
  assert.equal(b.messages.length, 1);
});

for (const text of ['__throw__', '__uncaught__', '__unhandled__']) {
  test(text + ' emits fatal oar_error and exits 1', { timeout: 8000 }, async t => {
    const b = start(t); await b.open(); b.send({ t: 'prompt', seq: 1, text });
    const error = await b.wait(m => m.t === 'error');
    assert.equal(error.code, 'oar_error'); assert.equal(error.fatal, true);
    assert.equal((await b.exited).code, 1);
  });
}

test('split UTF-8 NDJSON and SIGTERM disposal', { timeout: 8000 }, async t => {
  const b = start(t); await b.open();
  const command = Buffer.from(JSON.stringify({ t: 'prompt', seq: 9, text: '世界', inputId: 'unicode' }) + '\n');
  const split = command.indexOf(Buffer.from('世')) + 1;
  b.child.stdin.write(command.subarray(0, split));
  await sleep(10); b.child.stdin.write(command.subarray(split));
  await b.wait(m => m.reqSeq === 9);
  assert.equal(b.messages.find(m => m.body?.kind === 'turn_started').body.input, '世界');
  b.child.kill('SIGTERM');
  assert.equal((await b.exited).code, 0);
  assert.equal(b.messages.at(-1).t, 'exit');
  assert.match(b.stderr(), /mock disposed/);
});

test('oversize input is bounded and emits line_too_large', { timeout: 8000 }, async t => {
  const b = start(t);
  b.child.stdin.write('x'.repeat(4 * 1024 * 1024 + 1));
  assert.equal((await b.wait(m => m.t === 'error')).code, 'line_too_large');
  assert.equal((await b.exited).code, 1);
});

test('malformed NDJSON is fatal, not stdout noise', { timeout: 8000 }, async t => {
  const b = start(t); b.child.stdin.write('{broken}\n');
  assert.equal((await b.wait(m => m.t === 'error')).code, 'oar_error');
  assert.equal((await b.exited).code, 1);
});

for (const runtime of ['antigravity', 'claude', 'codex', 'codebuddy', 'dsh', 'grok', 'kimi', 'opencode', 'qoder', 'qwen']) {
  test(`${runtime} loads only its submodule lazily and supports a turn`, { timeout: 8000 }, async t => {
    const b = start(t);
    await sleep(150);
    assert.doesNotMatch(b.stderr(), /mock runtime import:/, 'must not import any runtime at startup');
    assert.equal((await b.open({}, null, '/mock-workspace', runtime)).t, 'ready');
    assert.match(b.stderr(), new RegExp(`mock runtime import: ${runtime}`));
    assert.equal((b.stderr().match(/mock runtime import:/g) || []).length, 1);
    b.send({ t: 'prompt', seq: 1, text: 'hello' });
    assert.equal((await b.wait(m => m.reqSeq === 1)).outcome, 'accepted');
    await b.wait(m => m.t === 'status' && m.status.lastTurnOutcome?.kind === 'completed');
    b.send({ t: 'dispose' });
    assert.equal((await b.exited).code, 0);
  });
}

for (const command of ['list_models', 'auth_status']) {
  test(`${command} can select a runtime before open`, async t => {
    const b = start(t);
    b.send({ t: command, runtime: 'codex' });
    await b.wait(m => m.t === (command === 'list_models' ? 'models' : 'auth'));
    assert.match(b.stderr(), /mock runtime import: codex/);
    assert.equal((await b.open({}, null, '/mock-workspace', 'codex')).t, 'ready');
    b.send({ t: 'dispose' });
    assert.equal((await b.exited).code, 0);
  });
}

for (const runtime of ['unknown', 'pi', 'toString', '__proto__']) {
  test(`reject unsupported runtime ${runtime} without importing OAR`, async t => {
    const b = start(t);
    const response = await b.open({}, null, '/mock-workspace', runtime);
    assert.equal(response.t, 'open_failed');
    assert.equal(response.code, 'unsupported_runtime');
    assert.equal((await b.exited).code, 1);
    assert.doesNotMatch(b.stderr(), /mock runtime import:/);
  });
}

for (const command of ['list_models', 'auth_status']) {
  test(`${command} rejects an unknown runtime cleanly`, async t => {
    const b = start(t);
    b.send({ t: command, runtime: 'unknown' });
    assert.equal((await b.wait(m => m.t === 'open_failed')).code, 'unsupported_runtime');
    assert.equal((await b.exited).code, 1);
  });
}

test('list_models forwards cwd and timeoutMs without losing model fields', async t => {
  const b = start(t);
  b.send({ t: 'list_models', runtime: 'antigravity', cwd: '/tmp/model-project', timeoutMs: 4321 });
  const response = await b.wait(m => m.t === 'models');
  assert.equal(response.runtime, 'antigravity');
  assert.equal(response.kind, 'ok');
  assert.equal(response.models[0].id, 'mock-model');
  assert.equal(response.models[0].requestedCwd, '/tmp/model-project');
  assert.equal(response.models[0].requestedTimeoutMs, 4321);
  b.send({ t: 'dispose' });
  assert.equal((await b.exited).code, 0);
});

test('list_models drains asynchronous discovery before stdin EOF closes the bridge', async t => {
  const b = start(t);
  b.send({ t: 'list_models', runtime: 'antigravity', cwd: '/tmp/model-project' });
  b.child.stdin.end();
  const response = await b.wait(m => m.t === 'models');
  assert.equal(response.kind, 'ok');
  assert.equal(response.models[0].requestedCwd, '/tmp/model-project');
  assert.equal((await b.exited).code, 0);
  assert.deepEqual(b.messages.map(m => m.t), ['models', 'exit']);
});

test('list_models reports unavailable installation without a fatal bridge error', async t => {
  const b = start(t, { MOCK_OAR_UNAVAILABLE: 'codex' });
  b.send({ t: 'list_models', runtime: 'codex' });
  assert.deepEqual(await b.wait(m => m.t === 'models'), {
    t: 'models', runtime: 'codex', kind: 'unavailable', detail: 'mock runtime is not installed', models: [],
  });
  b.send({ t: 'dispose' });
  assert.equal((await b.exited).code, 0);
});

test('list_models reports unauthenticated without a fatal bridge error', async t => {
  const b = start(t);
  b.send({ t: 'list_models', runtime: 'antigravity', cwd: '/mock-unauthenticated' });
  assert.deepEqual(await b.wait(m => m.t === 'models'), {
    t: 'models', runtime: 'antigravity', kind: 'unauthenticated', detail: 'mock sign-in required', models: [],
  });
  b.send({ t: 'dispose' });
  assert.equal((await b.exited).code, 0);
});

test('list_models reports runtime and capability unsupported results', async t => {
  const unsupported = start(t);
  unsupported.send({ t: 'list_models', runtime: 'antigravity', cwd: '/mock-unsupported' });
  assert.deepEqual(await unsupported.wait(m => m.t === 'models'), {
    t: 'models', runtime: 'antigravity', kind: 'unsupported', reason: 'mock listing unsupported', models: [],
  });
  unsupported.send({ t: 'dispose' });
  assert.equal((await unsupported.exited).code, 0);

  const missing = start(t, { MOCK_OAR_NO_LIST_MODELS: 'qwen' });
  missing.send({ t: 'list_models', runtime: 'qwen' });
  assert.deepEqual(await missing.wait(m => m.t === 'models'), {
    t: 'models', runtime: 'qwen', kind: 'unsupported', reason: 'runtime does not list models', models: [],
  });
  missing.send({ t: 'dispose' });
  assert.equal((await missing.exited).code, 0);
});

test('set_name has a stable accepted control envelope even when intercom is disabled', async t => {
  const b = start(t); await b.open();
  for (const [seq, name] of [[20, 'renamed'], [21, '']]) {
    b.send({ t: 'set_name', seq, name });
    assert.deepEqual(await b.wait(m => m.reqSeq === seq), { t: 'control', reqSeq: seq, outcome: 'accepted', seq: 0 });
  }
  b.send({ t: 'dispose' }); assert.equal((await b.exited).code, 0);
  const options = JSON.parse(b.stderr().split('\n').find(line => line.startsWith('mock session options: ')).slice('mock session options: '.length));
  assert.equal(options.mcpServers, undefined);
});

for (const command of [{ t: 'set_name', seq: 1, name: 5 }, { t: 'set_name', seq: 1.2, name: 'name' },
  { t: 'set_name', seq: Number.MAX_SAFE_INTEGER + 1, name: 'name' }]) {
  test(`set_name validates name and safe sequence: ${JSON.stringify(command)}`, async t => {
    const b = start(t); await b.open(); b.send(command);
    assert.equal((await b.wait(m => m.t === 'error')).fatal, true);
    assert.equal((await b.exited).code, 1);
  });
}
