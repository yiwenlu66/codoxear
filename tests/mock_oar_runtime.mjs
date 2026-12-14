import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { driveIntercom, traceIntercom } from './mock_oar_intercom_driver.mjs';
const runtimeId = new URL(import.meta.url).searchParams.get('runtime');
console.log(`mock runtime import: ${runtimeId}`);
const refusedSessionOptions = Object.fromEntries([
  'goals', 'endTurnProcessesOnAbort', 'userConfiguration', 'additionalDirectories', 'outputSchema',
  'name', 'serviceTier', 'systemPrompt', 'disallowedTools', 'mcpServerCredentials',
].map(key => [key, `mock refuses ${key}`]));

const mockRuntime = {
  refusedSessionOptions,
  async installation({ env }) {
    if (runtimeId === 'antigravity') assert.ok(env.OAR_ANTIGRAVITY_BIN);
    else assert.deepEqual(env, { ...process.env }, 'other probes must receive the unchanged environment');
    assert.equal(env.HOME, process.env.HOME);
    if (process.env.MOCK_OAR_UNAVAILABLE === runtimeId) return { kind: 'unavailable', reason: 'mock runtime is not installed' };
    return { kind: 'available', via: 'executable', command: `/mock/${runtimeId}`, version: '1.5.28' };
  },
  async listModels(installation, options = {}) {
    assert.equal(installation.command, `/mock/${runtimeId}`);
    if (options.cwd === '/mock-unauthenticated') return { kind: 'unauthenticated', detail: 'mock sign-in required' };
    if (options.cwd === '/mock-unsupported') return { kind: 'unsupported', reason: 'mock listing unsupported' };
    return { kind: 'ok', models: [{ id: 'mock-model', displayName: 'Mock', effortLevels: ['high'],
      requestedCwd: options.cwd ?? null, requestedTimeoutMs: options.timeoutMs ?? null }] };
  },
  async authStatus() { return { kind: 'logged_in', account: { email: 'mock@example.invalid' } }; },
  async session(installation, options) {
    assert.equal(installation.command, `/mock/${runtimeId}`);
    for (const key of Object.keys(refusedSessionOptions)) assert.ok(!Object.hasOwn(options, key), `refused ${key} leaked`);
    if (options.cwd === '/auth-failure') throw Object.assign(new Error('Authentication required'), { failure: 'auth' });
    if (options.resume === 'missing') throw Object.assign(new Error('No such session'), { name: 'SessionNotFoundError' });
    if (options.effort === 'bad') throw Object.assign(new Error('bad effort'), { name: 'UnsupportedOptionError', option: 'effort' });
    console.log(`mock session options: ${JSON.stringify(options)}`);
    let observer, seq = 0, status = { kind: 'idle' }, total = null, timer, disposed = false;
    const deliveries = [];
    function drainDelivery() {
      if (disposed || status.kind === 'running' || !deliveries.length) return;
      const { text, options } = deliveries.shift();
      void mockSession.prompt(text, options);
    }
    const sessionId = options.resume ?? (process.env.MOCK_OAR_INTERCOM_TRACE ? randomUUID() : 'mock-session');
    function event(body, agentPath = []) {
      observer?.({ ...body, seq: ++seq, agentPath, sessionId, receivedAt: 1000 + seq, spanId: 'native-span' });
    }
    function outcome(kind, requestSeq, more = {}) {
      return { kind, seq: requestSeq, requestId: `request-${requestSeq}`, ...more };
    }
    const mockSession = {
      id: sessionId, capabilities: { queue: { durable: false }, attribution: 'opaque', images: false },
      events(callback, configuration) {
        assert.deepEqual(configuration, { coalesceText: true });
        observer = callback;
        return () => { observer = undefined; };
      },
      status() { return { value: status, seq }; },
      usage() { return { value: { total }, seq }; },
      contextUsage() { return { value: total ? { tokens: 100, contextWindow: 1000, percent: 10 } : null, seq }; },
      model() { return { value: options.model ?? 'mock-model', seq }; },
      effort() { return { value: options.effort ?? 'high', seq }; },
      async prompt(text, { inputId }) {
        if (text === '__throw__') throw new Error('mock prompt transport failure');
        const requestSeq = ++seq;
        if (status.kind === 'running') return outcome('rejected', requestSeq, { code: 'busy', reason: 'turn in progress' });
        if (text === '__reject__') return outcome('rejected', requestSeq, { code: 'unsupported', reason: 'mock input refusal' });
        status = { kind: 'running', sinceSeq: requestSeq, requestId: `request-${requestSeq}`, phase: 'waiting_model', inputId };
        event({ kind: 'turn_started', requestId: `request-${requestSeq}`, input: text });
        if (process.env.MOCK_OAR_USER_MESSAGE) event({ kind: 'user_message', requestId: `request-${requestSeq}`, inputId, input: text, evidence: 'acknowledged' });
        event({ kind: 'turn_active', inputId });
        if (text === '__uncaught__') setTimeout(() => { throw new Error('mock uncaught'); }, 10);
        else if (text === '__unhandled__') setTimeout(() => { void Promise.reject(new Error('mock unhandled')); }, 10);
        else if (text !== '__hold__') timer = setTimeout(async () => {
          let toolText;
          if (process.env.MOCK_OAR_INTERCOM_TRACE) {
            try {
              toolText = await driveIntercom(text, options.mcpServers?.find(server => server.name === 'intercom'));
            } catch (error) {
              traceIntercom({ kind: 'error', pid: process.pid, input: text, error: String(error) });
              toolText = String(error);
            }
          }
          if (disposed) return;
          event({ kind: 'text_delta', text: toolText ?? 'hello 世界' });
          event({ kind: 'tool_call_started', callId: 'tc-1', tool: 'shell', input: 'echo oar-e2e-ok' });
          event({ kind: 'tool_call_ended', callId: 'tc-1', content: [{ type: 'text', text: 'oar-e2e-ok\n' }], result: 'ok', exitCode: 0 });
          total = { input: 100, output: 20, cacheRead: 30, reasoning: 4 };
          event({ kind: 'usage', usage: { tokens: total } });
          event({ kind: 'text_delta', text: 'oar-e2e-ok' }, ['child']);
          status = { kind: 'idle', lastTurnOutcome: { kind: 'completed' } };
          event({ kind: 'turn_ended', outcome: { kind: 'completed' } });
          queueMicrotask(drainDelivery);
        }, 40);
        return outcome('accepted', requestSeq);
      },
      async deliver(text, options) {
        console.log(`mock delivery: ${JSON.stringify({ text, options })}`);
        assert.equal(options.when, 'after_turn');
        assert.deepEqual(options.origin, { kind: 'notification', source: 'intercom' });
        if (process.env.MOCK_OAR_INTERCOM_TRACE) traceIntercom({ kind: 'deliver', pid: process.pid, input: text, options });
        if (status.kind === 'running') {
          deliveries.push({ text, options });
          return { landed: 'queued', inputId: options.inputId, result: { kind: 'accepted', requestId: `queued-${seq}` } };
        }
        // prompt emits turn_started before this promise returns its requestId.
        const result = await mockSession.prompt(text, options);
        return { landed: 'prompted', inputId: options.inputId, result };
      },
      async abort() {
        const requestSeq = ++seq;
        if (status.kind !== 'running') return outcome('rejected', requestSeq, { code: 'no_active_turn', reason: 'idle' });
        clearTimeout(timer);
        status = { kind: 'idle', lastTurnOutcome: { kind: 'aborted' } };
        event({ kind: 'turn_ended', outcome: { kind: 'aborted' } });
        queueMicrotask(drainDelivery);
        return outcome('accepted', requestSeq);
      },
      async dispose() {
        disposed = true;
        deliveries.length = 0;
        clearTimeout(timer);
        event({ kind: 'exited', code: 0 });
        console.log('mock disposed');
      },
    };
    if (process.env.MOCK_OAR_NO_DELIVER) delete mockSession.deliver;
    return mockSession;
  },
};

function runtimeFor(id) {
  const selected = { ...mockRuntime, async installation(options) {
    assert.equal(runtimeId, id, 'bridge must select the matching named export');
    return mockRuntime.installation(options);
  } };
  if (process.env.MOCK_OAR_NO_LIST_MODELS === id) delete selected.listModels;
  return selected;
}
export const antigravityRuntime = runtimeFor('antigravity');
export const claudeRuntime = runtimeFor('claude');
export const codexRuntime = runtimeFor('codex');
export const codebuddyRuntime = runtimeFor('codebuddy');
export const dshRuntime = runtimeFor('dsh');
export const grokRuntime = runtimeFor('grok');
export const kimiRuntime = runtimeFor('kimi');
export const opencodeRuntime = runtimeFor('opencode');
export const qoderRuntime = runtimeFor('qoder');
export const qwenRuntime = runtimeFor('qwen');
