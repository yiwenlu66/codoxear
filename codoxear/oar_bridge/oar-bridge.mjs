#!/usr/bin/env node
// Stdout is exclusively BRIDGE_PROTOCOL.md NDJSON. Never import the OAR root.
import { Console } from 'node:console';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { OarIntercom, intercomEnabled } from './oar-intercom.mjs';

console = new Console({ stdout: process.stderr, stderr: process.stderr });
const MAX_LINE = 4 * 1024 * 1024;
const RUNTIMES = {
  antigravity: { module: '@botiverse/oar/runtimes/antigravity', exportName: 'antigravityRuntime' },
  claude: { module: '@botiverse/oar/runtimes/claude', exportName: 'claudeRuntime' },
  codex: { module: '@botiverse/oar/runtimes/codex', exportName: 'codexRuntime' },
  codebuddy: { module: '@botiverse/oar/runtimes/codebuddy', exportName: 'codebuddyRuntime' },
  dsh: { module: '@botiverse/oar/runtimes/dsh', exportName: 'dshRuntime' },
  grok: { module: '@botiverse/oar/runtimes/grok', exportName: 'grokRuntime' },
  kimi: { module: '@botiverse/oar/runtimes/kimi', exportName: 'kimiRuntime' },
  opencode: { module: '@botiverse/oar/runtimes/opencode', exportName: 'opencodeRuntime' },
  qoder: { module: '@botiverse/oar/runtimes/qoder', exportName: 'qoderRuntime' },
  qwen: { module: '@botiverse/oar/runtimes/qwen', exportName: 'qwenRuntime' },
};
let runtimeId, runtime, installation, session, opening, closing, intercom;
function intercomHook(callback) {
  try { return callback(); }
  catch (error) { console.error(`OAR intercom: ${error.message ?? error}`); }
}
let failed = false;
let unsubscribe;
let inputEnded = false;
let pendingCommands = 0;
const folds = new Map();

function emit(message) {
  const line = JSON.stringify(message);
  if (Buffer.byteLength(line) > MAX_LINE) throw new Error('outbound protocol line exceeds 4 MiB');
  process.stdout.write(line + '\n');
}

function flush() {
  return new Promise((resolve, reject) => process.stdout.write('', error => error ? reject(error) : resolve()));
}

async function close(code = 0) {
  if (closing) return closing;
  closing = (async () => {
    // OAR owns its native process tree; retain the event subscription through disposal.
    const timer = setTimeout(() => {
      console.error('OAR disposal exceeded 10 seconds');
      process.exit(1);
    }, 10_000);
    try {
      if (opening) await opening;
      try { await intercom?.dispose(); } catch (error) { console.error(`OAR intercom cleanup: ${error.message ?? error}`); }
      if (session) await session.dispose();
      unsubscribe?.();
      if (!failed && code === 0) emit({ t: 'exit', code: 0 });
      await flush();
      clearTimeout(timer);
      process.exit(code);
    } catch (error) {
      if (!failed) emit({ t: 'error', code: 'oar_error', message: String(error.message ?? error), fatal: true });
      console.error(error);
      await flush().catch(() => {});
      process.exit(1);
    }
  })();
  return closing;
}

async function fatal(error, code = 'oar_error') {
  if (failed) return;
  failed = true;
  console.error(error);
  emit(error.code === 'unsupported_runtime'
    ? { t: 'open_failed', code: error.code, message: error.message }
    : { t: 'error', code, message: String(error.message ?? error), fatal: true });
  await close(1);
}

process.on('uncaughtException', error => { void fatal(error); });
process.on('unhandledRejection', error => { void fatal(error); });
process.on('SIGTERM', () => { void close(); });
process.on('SIGINT', () => { void close(); });
process.stdout.on('error', error => { console.error(error); void close(1); });

function checkFolds() {
  for (const name of ['status', 'usage', 'model', 'effort']) {
    const { value, seq } = session[name]();
    const serialized = JSON.stringify(value);
    // Context usage has its own fold; token totals need not change when it does.
    if (name === 'usage') intercomHook(() => intercom?.updateFold(name, value));
    if (folds.get(name) === serialized) continue;
    folds.set(name, serialized);
    if (name !== 'usage') intercomHook(() => intercom?.updateFold(name, value));
    if (name === 'usage') {
      // No fabricated zeros, null totals, or casing changes.
      if (value.total !== null) emit({ t: 'usage', total: value.total, seq });
    } else if (value !== null) {
      emit({ t: name, [name]: value, seq });
    }
  }
}

async function loadRuntime(id) {
  if (!Object.hasOwn(RUNTIMES, id)) {
    throw Object.assign(new Error(`unsupported OAR runtime: ${id}`), { code: 'unsupported_runtime' });
  }
  if (runtime && runtimeId === id) return;
  if (session) throw new Error('cannot change runtime on an open session');
  const entry = RUNTIMES[id];
  const mod = await import(entry.module);
  runtime = mod[entry.exportName];
  runtimeId = id;
  installation = undefined;
}

async function probe(id = runtimeId) {
  if (id !== runtimeId) await loadRuntime(id);
  if (installation) return installation;
  const env = { ...process.env };
  if (runtimeId === 'antigravity') env.OAR_ANTIGRAVITY_BIN ??= join(homedir(), '.local/bin/agy');
  installation = await runtime.installation({ env });
  return installation;
}

function availableInstallation(found) {
  if (found.kind !== 'available') throw new Error(found.reason ?? `${runtimeId} is not installed`);
  return found;
}

function openFailure(error) {
  const message = String(error.message ?? error);
  const code = error.name === 'UnsupportedOptionError' ? 'unsupported_option'
    : error.name === 'SessionNotFoundError' ? 'session_not_found'
    : error.failure === 'auth' || /auth|log.?in|sign.?in|credential|oauth|unauthorized/i.test(message) ? 'auth_error' : 'unknown';
  return { t: 'open_failed', code, ...(error.option ? { option: error.option } : {}), message };
}

async function open(command) {
  try {
    await loadRuntime(command.runtime);
    if (typeof command.cwd !== 'string' || !command.cwd) throw new Error('cwd required');
    const options = { ...command.options, cwd: command.cwd };
    if (command.sessionId != null) options.resume = command.sessionId;
    for (const key of Object.keys(runtime.refusedSessionOptions ?? {})) {
      if (Object.hasOwn(options, key)) {
        console.error(`OAR: stripping refused option ${key}`);
        delete options[key];
      }
    }
    const found = availableInstallation(await probe());
    if (intercomEnabled()) {
      try {
        intercom = await OarIntercom.create({ cwd: command.cwd, name: command.name,
          initialModel: options.model, runtimeId });
        if (!options.mcpServers?.some(server => server.name === 'intercom')) {
          options.mcpServers = [...(options.mcpServers ?? []), intercom.mcpServer];
        }
      } catch (error) { console.error(`OAR intercom setup: ${error.message ?? error}`); }
    }
    session = await runtime.session(found, options);
    emit({ t: 'ready', sessionId: session.id, capabilities: session.capabilities,
      refusedOptions: runtime.refusedSessionOptions ?? {} });
    unsubscribe = session.events(event => {
      try {
        // Event is flat; only its envelope moves outside body. ControlEventBody is retained too.
        const { seq, agentPath, sessionId, receivedAt, spanId, elided, ...body } = event;
        const origin = intercomHook(() => intercom?.onEvent(body, agentPath));
        emit({ t: 'event', seq, agentPath, body, ...(origin ? { origin } : {}) });
        checkFolds();
      } catch (error) { void fatal(error); }
    }, { coalesceText: true });
    intercomHook(() => intercom?.bind(session));
    checkFolds(); // An idle session must become ready even without a further native event.
  } catch (error) {
    failed = true;
    console.error(error);
    emit(error.code === 'unsupported_runtime'
      ? { t: 'open_failed', code: error.code, message: error.message } : openFailure(error));
    await flush();
    // session() owns cleanup on failed open. If subscription setup failed, close our opened session.
    try { await intercom?.dispose(); } catch (failure) { console.error(`OAR intercom cleanup: ${failure.message ?? failure}`); }
    if (session) await session.dispose();
    process.exit(1);
  }
}

async function dispatch(command) {
  if (!command || typeof command !== 'object' || Array.isArray(command)) throw new Error('command must be an object');
  if (command.t === 'open') {
    if (opening || session || closing) throw new Error('open is allowed once');
    opening = open(command);
    return opening;
  }
  if (command.t === 'dispose') return close();
  if (closing || failed) throw new Error('bridge is closing');
  if (opening) await opening;
  if (command.t === 'list_models' || command.t === 'auth_status') {
    if (command.runtime !== undefined) await loadRuntime(command.runtime);
    if (!runtime) throw new Error('runtime required before open');
  }
  if (command.t === 'list_models') {
    const inst = await probe(runtimeId);
    if (inst.kind !== 'available') {
      return emit({ t: 'models', runtime: runtimeId, kind: 'unavailable',
        detail: inst.reason ?? `${runtimeId} is not installed`, models: [] });
    }
    if (typeof runtime.listModels !== 'function') {
      return emit({ t: 'models', runtime: runtimeId, kind: 'unsupported',
        reason: 'runtime does not list models', models: [] });
    }
    const timeoutMs = command.timeoutMs === undefined ? 15_000 : command.timeoutMs;
    if (typeof timeoutMs !== 'number' || !Number.isFinite(timeoutMs) || timeoutMs <= 0) {
      throw new Error('timeoutMs must be a positive number');
    }
    const result = await runtime.listModels(inst, {
      ...(typeof command.cwd === 'string' && command.cwd ? { cwd: command.cwd } : {}),
      timeoutMs,
    });
    if (result.kind === 'ok') return emit({ t: 'models', runtime: runtimeId, kind: 'ok', models: result.models });
    if (result.kind === 'unauthenticated') {
      return emit({ t: 'models', runtime: runtimeId, kind: 'unauthenticated', detail: result.detail ?? '', models: [] });
    }
    if (result.kind === 'unsupported') {
      return emit({ t: 'models', runtime: runtimeId, kind: 'unsupported', reason: result.reason ?? '', models: [] });
    }
    throw new Error(`list_models ${result.kind}: ${result.detail ?? result.reason ?? ''}`);
  }
  if (command.t === 'auth_status') {
    const result = await runtime.authStatus(availableInstallation(await probe()));
    return emit({ t: 'auth', status: result.kind, ...(result.account?.email ? { account: result.account.email } : {}) });
  }
  if (!session) throw new Error('session not open');
  if (!['prompt', 'abort', 'set_name'].includes(command.t)) throw new Error(`unknown command: ${command.t}`);
  if (!Number.isSafeInteger(command.seq)) throw new Error('control seq must be an integer');
  if (command.t === 'set_name') {
    if (typeof command.name !== 'string') throw new Error('control name must be a string');
    intercomHook(() => intercom?.setName(command.name));
    return emit({ t: 'control', reqSeq: command.seq, outcome: 'accepted', seq: 0 });
  }
  if (command.t === 'prompt' && typeof command.text !== 'string') throw new Error('prompt text required');
  const result = command.t === 'prompt'
    ? await session.prompt(command.text, { inputId: command.inputId })
    : await session.abort();
  emit({ t: 'control', reqSeq: command.seq, outcome: result.kind, seq: result.seq, requestId: result.requestId,
    ...(result.kind === 'rejected' ? { code: result.code, reason: result.reason } : {}) });
  checkFolds();
}

function closeWhenDrained() {
  if (inputEnded && pendingCommands === 0) void close();
}

function runDispatch(command) {
  pendingCommands += 1;
  void dispatch(command).catch(error => fatal(error)).finally(() => {
    pendingCommands -= 1;
    closeWhenDrained();
  });
}

try {
  let pending = Buffer.alloc(0);
  process.stdin.on('data', chunk => {
    if (failed || closing) return;
    pending = Buffer.concat([pending, chunk]);
    let newline;
    while ((newline = pending.indexOf(10)) >= 0) {
      if (newline > MAX_LINE) { void fatal(new Error('input line exceeds 4 MiB'), 'line_too_large'); return; }
      const line = pending.subarray(0, newline);
      pending = pending.subarray(newline + 1);
      try { runDispatch(JSON.parse(line.toString('utf8'))); }
      catch (error) { void fatal(error); return; }
    }
    if (pending.length > MAX_LINE) void fatal(new Error('input line exceeds 4 MiB'), 'line_too_large');
  });
  process.stdin.on('end', () => {
    inputEnded = true;
    if (pending.length) void fatal(new Error('unterminated NDJSON line'));
    else closeWhenDrained();
  });
} catch (error) { await fatal(error); }
