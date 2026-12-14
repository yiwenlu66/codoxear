#!/usr/bin/env node
// Stdout is MCP JSON-RPC only. No SDK required, and no MCP env/headers credentials.
import { createConnection } from 'node:net';

const socketPath = process.argv[process.argv.indexOf('--sock') + 1];
const MAX_LINE = 4 * 1024 * 1024;
const tool = {
  name: 'intercom',
  description: `Communicate with local Pi and OAR sessions on this machine. Target by name, full session ID, or the short ID prefix shown by list; prefer IDs for duplicate names.
intercom({ action: "list" }) lists active sessions; { action: "list-cwd", cwd: "." } lists peers in the current directory (cwd may be absolute or relative).
{ action: "send", to: "name-or-id", message: "..." } sends an update.
{ action: "ask", to: "name-or-id", message: "..." } sends a question and WAITS for the reply. Do not use ask when the other session is already waiting for you; reply instead.
Inbound intercom messages arrive as notifications with sender details. To answer, call intercom({ action: "reply", message: "..." }); it replies to the active or single pending message. Use to and/or replyTo to disambiguate multiple inbound asks. Reply promptly to messages requesting a reply.
{ action: "pending" } lists unresolved inbound asks. { action: "status" } checks connectivity. Attachments carry type (file/snippet/context), name, content, and optional language.`,
  inputSchema: {
    type: 'object', required: ['action'], properties: {
      action: { type: 'string', enum: ['list', 'list-cwd', 'send', 'ask', 'reply', 'pending', 'status'] },
      to: { type: 'string', description: 'Target name, full session ID, or leading ID prefix; also disambiguates reply.' },
      message: { type: 'string', description: 'Message for send, ask, or reply.' },
      attachments: { type: 'array', items: { type: 'object', required: ['type', 'name', 'content'], properties: {
        type: { type: 'string', enum: ['file', 'snippet', 'context'] }, name: { type: 'string' },
        content: { type: 'string' }, language: { type: 'string' },
      } } },
      replyTo: { type: 'string', description: 'Message ID for threading or replying to an ask.' },
      cwd: { type: 'string', description: 'list-cwd filter, relative to the current session cwd; defaults to current cwd.' },
    },
  },
};
let socket, connecting, rpcBuffer = '', stdinBuffer = '', stopped = false;
const pending = new Map();
function emit(message) { if (!stopped) process.stdout.write(JSON.stringify({ jsonrpc: '2.0', ...message }) + '\n'); }
function error(id, code, message) { emit({ id, error: { code, message } }); }
function failPending(message) {
  for (const id of pending.keys()) emit({ id, result: { content: [{ type: 'text', text: message }], isError: true } });
  pending.clear();
}
function connect() {
  if (socket && !socket.destroyed && !socket.connecting) return Promise.resolve();
  if (connecting) return connecting;
  connecting = new Promise((resolve, reject) => {
    if (!socketPath || process.argv.indexOf('--sock') < 0) { reject(new Error('--sock is required')); return; }
    const current = socket = createConnection(socketPath);
    current.setEncoding('utf8');
    const timer = setTimeout(() => current.destroy(new Error('Intercom RPC connection timed out')), 3000);
    timer.unref();
    current.on('connect', () => { clearTimeout(timer); resolve(); });
    current.on('error', failure => { clearTimeout(timer); reject(failure); console.error(`Intercom MCP: ${failure.message}`); });
    current.on('close', () => { clearTimeout(timer); reject(new Error('Intercom RPC disconnected')); rpcBuffer = ''; failPending('Intercom RPC disconnected'); });
    current.on('data', chunk => {
      rpcBuffer += chunk;
      let newline;
      while ((newline = rpcBuffer.indexOf('\n')) >= 0) {
        if (Buffer.byteLength(rpcBuffer.slice(0, newline)) > MAX_LINE) { current.destroy(new Error('RPC line too large')); return; }
        const line = rpcBuffer.slice(0, newline); rpcBuffer = rpcBuffer.slice(newline + 1);
        try {
          const response = JSON.parse(line);
          if (!pending.has(response.id)) continue;
          pending.delete(response.id);
          if (response.error) error(response.id, -32603, response.error);
          else emit({ id: response.id, result: response.result });
        } catch (failure) { current.destroy(failure); return; }
      }
      if (Buffer.byteLength(rpcBuffer) > MAX_LINE) current.destroy(new Error('RPC line too large'));
    });
  }).finally(() => { connecting = undefined; });
  return connecting;
}
async function handle(request) {
  const id = request?.id;
  const hasId = request && Object.hasOwn(request, 'id');
  if (!request || request.jsonrpc !== '2.0' || typeof request.method !== 'string') {
    error(id ?? null, -32600, 'Invalid JSON-RPC request'); return;
  }
  if (request.method === 'notifications/cancelled') {
    const target = request.params?.requestId;
    const state = pending.get(target);
    if (state) {
      state.cancelled = true;
      if (socket && !socket.destroyed && !socket.connecting) socket.write(JSON.stringify({ cancel: target }) + '\n');
      pending.delete(target);
      error(target, -32800, 'Cancelled');
    }
    return;
  }
  if (!hasId) return;
  switch (request.method) {
    case 'initialize':
      emit({ id, result: { protocolVersion: typeof request.params?.protocolVersion === 'string'
        ? request.params.protocolVersion : '2024-11-05', capabilities: { tools: {} },
      serverInfo: { name: 'codoxear-intercom', version: '1.0.0' } } }); return;
    case 'ping': emit({ id, result: {} }); return;
    case 'tools/list': emit({ id, result: { tools: [tool] } }); return;
    case 'tools/call': {
      if (request.params?.name !== 'intercom') { error(id, -32602, 'Unknown tool'); return; }
      if (pending.has(id)) { error(id, -32600, 'Duplicate request id'); return; }
      const state = { cancelled: false };
      pending.set(id, state);
      try {
        await connect();
        if (state.cancelled || stopped || !pending.has(id)) return;
        const line = JSON.stringify({ id, params: request.params.arguments ?? {} });
        if (Buffer.byteLength(line) > MAX_LINE) throw new Error('Intercom request too large');
        socket.write(line + '\n');
      } catch (failure) {
        if (pending.delete(id)) emit({ id, result: { content: [{ type: 'text', text: `Intercom unavailable: ${failure.message}` }], isError: true } });
      }
      return;
    }
    default: error(id, -32601, `Unknown method: ${request.method}`);
  }
}
function shutdown() {
  stopped = true;
  socket?.destroy();
  process.stdin.destroy();
}
process.on('SIGTERM', shutdown);
process.on('SIGINT', shutdown);
process.stdout.on('error', shutdown);
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => {
  stdinBuffer += chunk;
  let newline;
  while ((newline = stdinBuffer.indexOf('\n')) >= 0) {
    const line = stdinBuffer.slice(0, newline); stdinBuffer = stdinBuffer.slice(newline + 1);
    if (Buffer.byteLength(line) > MAX_LINE) { error(null, -32600, 'MCP line too large'); shutdown(); return; }
    if (!line.trim()) continue;
    try { void handle(JSON.parse(line)).catch(failure => error(null, -32603, failure.message)); }
    catch { error(null, -32700, 'Parse error'); }
  }
  if (Buffer.byteLength(stdinBuffer) > MAX_LINE) { error(null, -32600, 'MCP line too large'); shutdown(); }
});
process.stdin.on('end', shutdown);
process.stdin.on('error', failure => { console.error(failure.message); shutdown(); });
