import { createServer } from 'node:net';
import { mkdtempSync, chmodSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { randomUUID } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { IntercomClient } from './intercom-client.mjs';

export const INTERCOM_ORIGIN = Object.freeze({ kind: 'notification', source: 'intercom' });
export function intercomEnabled(env = process.env) {
  return !['0', 'false', 'off', 'no'].includes(env.CODOXEAR_OAR_INTERCOM?.trim().toLowerCase());
}
const warning = error => console.error(`OAR intercom: ${error.message ?? error}`);
const result = (text, details = {}) => ({ content: [{ type: 'text', text }], details,
  ...(details.error || details.delivered === false ? { isError: true } : {}) });
const matchesSender = (context, to) => context.from.id === to || context.from.name?.toLowerCase() === to.toLowerCase();

// Same turn-context and pending-ask rules as pi-intercom/reply-tracker.ts.
export class ReplyTracker {
  constructor(timeout = 120_000) { this.timeout = timeout; this.pending = new Map(); this.turns = []; this.current = null; }
  recordIncomingMessage(from, message, receivedAt = Date.now()) {
    const context = { from, message, receivedAt };
    if (message.expectsReply) this.pending.set(message.id, context);
    return context;
  }
  queueTurnContext(context) { this.turns.push(context); }
  beginTurn(now = Date.now()) { this.prune(now); this.current = this.turns.shift() ?? null; }
  endTurn() { this.current = null; }
  reset() { this.pending.clear(); this.turns.length = 0; this.current = null; }
  prune(now) {
    for (const [id, context] of this.pending) if (now - context.receivedAt > this.timeout) this.markReplied(id);
  }
  markReplied(id) {
    this.pending.delete(id);
    this.turns = this.turns.filter(context => context.message.id !== id);
    if (this.current?.message.id === id) this.current = null;
  }
  listPending(now = Date.now()) { this.prune(now); return [...this.pending.values()].sort((a, b) => a.receivedAt - b.receivedAt); }
  resolveReplyTarget({ to, replyTo }, now = Date.now()) {
    this.prune(now);
    if (replyTo) {
      const target = this.pending.get(replyTo);
      if (!target) throw new Error(`No pending ask with message ID "${replyTo}"`);
      if (to && !matchesSender(target, to)) throw new Error(`Pending ask "${replyTo}" is not from "${to}"`);
      return target;
    }
    const pending = [...this.pending.values()];
    if (to) {
      const matches = pending.filter(context => matchesSender(context, to));
      if (matches.length === 1) return matches[0];
      if (matches.length > 1) throw new Error(`Multiple pending asks from "${to}" — use replyTo.`);
      throw new Error(`No pending ask from "${to}"`);
    }
    if (this.current) return this.current;
    if (pending.length === 1) return pending[0];
    if (!pending.length) throw new Error('No active intercom context to reply to');
    throw new Error('Multiple pending asks — specify `to`');
  }
}
export function formatAttachments(attachments = []) {
  return attachments.map(att => `\n\n---\n📎 ${att.name}\n${att.language ? `~~~${att.language}\n${att.content}\n~~~` : att.content}`).join('');
}
export function formatInbound(from, message) {
  const sender = `${from.name || 'Unnamed session'} (${from.id.slice(0, 8)})`;
  const hint = message.expectsReply
    ? '\n\nTo reply, use the intercom tool: intercom({ action: "reply", message: "..." })' : '';
  return `**📨 From ${sender}** (${from.cwd})${hint}\n\n${message.content.text}${formatAttachments(message.content.attachments)}`;
}
function tokenCount(tokens) {
  if (tokens < 1000) return String(Math.max(0, Math.round(tokens)));
  const k = tokens / 1000;
  return `${k >= 100 ? Math.round(k) : k.toFixed(1).replace(/\.0$/, '')}k`;
}
function listRow(session, cwd, self) {
  const tags = [self ? 'self' : session.cwd === cwd ? 'same cwd' : undefined, session.status].filter(Boolean);
  let context = typeof session.contextPct === 'number' ? ` · ${session.contextPct}% ctx` : '';
  if (context && typeof session.contextTokens === 'number' && session.contextWindow > 0) {
    context += ` (${tokenCount(session.contextTokens)}/${tokenCount(session.contextWindow)})`;
  }
  return `• ${session.name || 'Unnamed session'} (${session.id.slice(0, 8)}) — ${session.cwd} (${session.model}${context})${tags.length ? ` [${tags.join(', ')}]` : ''}`;
}
function validateParams(params) {
  if (!params || typeof params !== 'object' || Array.isArray(params)) throw new Error('Intercom arguments must be an object');
  if (!['list', 'list-cwd', 'send', 'ask', 'reply', 'pending', 'status'].includes(params.action)) throw new Error(`Unknown action: ${params.action}`);
  for (const key of ['to', 'message', 'replyTo', 'cwd']) {
    if (params[key] !== undefined && typeof params[key] !== 'string') throw new Error(`${key} must be a string`);
  }
  if (params.attachments !== undefined && (!Array.isArray(params.attachments) || params.attachments.some(att => !att
    || !['file', 'snippet', 'context'].includes(att.type) || typeof att.name !== 'string' || typeof att.content !== 'string'
    || (att.language !== undefined && typeof att.language !== 'string')))) throw new Error('Invalid attachments');
}

export class OarIntercom {
  static async create(options) {
    const intercom = new OarIntercom(options);
    try { await intercom.listen(); return intercom; }
    catch (error) { await intercom.dispose(); throw error; }
  }
  constructor({ cwd, name, initialModel, runtimeId, socketPath, askTimeoutMs }) {
    const configured = Number(process.env.CODOXEAR_OAR_INTERCOM_ASK_TIMEOUT_MS);
    this.askTimeoutMs = askTimeoutMs ?? (Number.isFinite(configured) && configured > 0 ? configured : 120_000);
    this.cwd = cwd;
    this.replies = new ReplyTracker(this.askTimeoutMs);
    this.deliveries = new Map();
    this.sockets = new Set();
    this.client = new IntercomClient({ socketPath,
      session: { cwd, model: initialModel || runtimeId, pid: process.pid, startedAt: Date.now(), lastActivity: Date.now(),
        status: 'idle', ...(typeof name === 'string' ? { name } : {}) },
      onMessage: (from, message) => { void this.receive(from, message).catch(warning); },
      onDisconnect: () => this.waiter?.reject(new Error('Intercom broker disconnected while waiting for reply')),
    });
  }
  async listen() {
    // A long TMPDIR must not push a local endpoint past sun_path's 108 bytes.
    const base = Buffer.byteLength(tmpdir()) < 60 ? tmpdir() : '/tmp';
    this.dir = mkdtempSync(join(base, 'oar-ic-'));
    chmodSync(this.dir, 0o700);
    this.rpcSockPath = join(this.dir, 'rpc.sock');
    this.server = createServer(socket => this.accept(socket));
    await new Promise((resolve, reject) => {
      this.server.once('error', reject);
      this.server.listen(this.rpcSockPath, () => { this.server.removeListener('error', reject); resolve(); });
    });
    chmodSync(this.rpcSockPath, 0o600);
    this.server.on('error', warning);
    this.mcpServer = { name: 'intercom', command: process.execPath,
      args: [fileURLToPath(new URL('./intercom-mcp-stdio.mjs', import.meta.url)), '--sock', this.rpcSockPath] };
  }
  bind(session) { this.session = session; this.client.start(); }
  setName(name) { this.client.updatePresence({ name }); }
  updateFold(name, value) {
    if (name === 'status' && ['running', 'idle'].includes(value?.kind)) this.client.updatePresence({ status: value.kind === 'running' ? 'busy' : 'idle' });
    if (name === 'model' && typeof value === 'string') this.client.updatePresence({ model: value });
    if (name === 'usage') {
      const context = typeof this.session?.contextUsage === 'function'
        ? this.session.contextUsage().value : value?.contextUsage;
      if (context !== undefined && JSON.stringify(context) !== this.lastContext) {
        this.lastContext = JSON.stringify(context);
        const patch = {};
        for (const [source, target] of [['tokens', 'contextTokens'], ['contextWindow', 'contextWindow'], ['percent', 'contextPct']]) {
          const field = context === null ? null : context[source];
          if (field === null || Number.isFinite(field)) patch[target] = field;
        }
        if (Object.keys(patch).length) this.client.updatePresence(patch);
      }
    }
  }
  // Called before bridge emission. Delivery identity is installed BEFORE deliver(),
  // since native events may fire synchronously, before its promise returns a requestId.
  onEvent(body, agentPath) {
    if (agentPath?.length) return;
    if (body.kind === 'turn_ended') {
      this.replies.endTurn();
      if (this.activeDelivery) this.deliveries.delete(this.activeDelivery.inputId);
      this.activeDelivery = undefined;
      return;
    }
    if (!['turn_started', 'user_message'].includes(body.kind)) return;
    const matched = [...this.deliveries.values()].find(entry => (body.inputId && (body.inputId === entry.inputId || body.inputId === entry.deliveredInputId))
      || (body.requestId && entry.requestId === body.requestId)
      || (typeof body.input === 'string' && body.input === entry.formattedText));
    if (body.kind === 'turn_started') {
      if (matched) {
        if (body.requestId) matched.requestId = body.requestId;
        this.activeDelivery = matched;
        this.replies.queueTurnContext(matched.context);
      } else this.activeDelivery = undefined;
      this.replies.beginTurn();
    }
    return matched ? INTERCOM_ORIGIN : undefined;
  }
  async receive(from, message) {
    if (this.disposed) return;
    if (this.waiter && message.replyTo === this.waiter.id
      && (from.id === this.waiter.to || from.name?.toLowerCase() === this.waiter.to.toLowerCase())) {
      this.waiter.resolve(message);
      return; // A reply to a blocked tool call must never wake an extra OAR turn.
    }
    const context = this.replies.recordIncomingMessage(from, message);
    const inputId = randomUUID(), formattedText = formatInbound(from, message);
    const entry = { inputId, formattedText, context };
    this.deliveries.set(inputId, entry);
    try {
      const delivered = typeof this.session.deliver === 'function'
        ? await this.session.deliver(formattedText, { when: 'after_turn', inputId, origin: INTERCOM_ORIGIN })
        : await this.session.prompt(formattedText, { inputId });
      const control = delivered?.result ?? delivered;
      if (delivered?.landed === 'rejected' || delivered?.kind === 'rejected' || control?.kind === 'rejected') {
        this.deliveries.delete(inputId);
        throw new Error(`intercom input rejected: ${control.reason ?? control.code ?? 'unknown'}`);
      }
      entry.requestId ??= control?.requestId;
      if (delivered?.inputId) entry.deliveredInputId = delivered.inputId;
    } catch (error) { this.deliveries.delete(inputId); throw error; }
  }
  async target(to) {
    const sessions = await this.client.listSessions();
    const exact = sessions.find(session => session.id === to);
    if (exact) return exact.id;
    const names = sessions.filter(session => session.name?.toLowerCase() === to.toLowerCase());
    if (names.length > 1) throw new Error(`Multiple sessions named "${to}" — use a session ID.`);
    if (names.length) return names[0].id;
    const prefixes = sessions.filter(session => session.id.startsWith(to));
    if (prefixes.length > 1) throw new Error(`Multiple sessions match ID prefix "${to}" — use a longer prefix.`);
    return prefixes[0]?.id ?? to;
  }
  waitForReply(to, id, signal) {
    if (this.waiter) throw new Error('Already waiting for a reply');
    if (signal?.aborted) throw new Error('Cancelled');
    return new Promise((resolve, reject) => {
      const finish = (error, message) => {
        clearTimeout(timer); signal?.removeEventListener('abort', abort);
        if (this.waiter?.id === id) this.waiter = undefined;
        if (error) {
          try { this.client.cancelAsk(id); } catch (failure) { warning(failure); }
          reject(error);
        } else resolve(message);
      };
      const abort = () => finish(new Error('Cancelled'));
      const timer = setTimeout(() => finish(new Error(`Intercom ask timed out after ${this.askTimeoutMs} ms`)), this.askTimeoutMs);
      timer.unref();
      this.waiter = { id, to, resolve: message => finish(null, message), reject: error => finish(error) };
      signal?.addEventListener('abort', abort, { once: true });
    });
  }
  async call(params, signal) {
    let replyPromise, ownedWaiter;
    try {
      validateParams(params);
      if (this.disposed) throw new Error('Intercom is closed');
      const { action, message, attachments, replyTo, cwd } = params;
      if (signal?.aborted) throw new Error('Cancelled');
      await this.client.connect(); // A tool call retries immediately, regardless of backoff.
      if (action === 'pending') {
        const pending = this.replies.listPending();
        return result(pending.length ? `**Pending asks:**\n${pending.map(({ from, message, receivedAt }) =>
          `- ${from.name || from.id} · ${message.id} · ${Math.max(0, Math.floor((Date.now() - receivedAt) / 1000))}s ago · ${message.content.text.replace(/\s+/g, ' ').slice(0, 80)}`).join('\n')}`
          : 'No unresolved inbound asks.');
      }
      if (['list', 'list-cwd', 'status'].includes(action)) {
        const sessions = await this.client.listSessions(), self = sessions.find(session => session.id === this.client.sessionId);
        if (action === 'status') return result(`**Intercom Status:**\nConnected: Yes\nSession ID: ${this.client.sessionId}\nActive sessions: ${sessions.length}`);
        if (!self) throw new Error('Current session is missing from intercom session list.');
        const filterCwd = resolve(self.cwd, cwd || '.');
        const peers = sessions.filter(session => session.id !== self.id && (action !== 'list-cwd' || resolve(session.cwd) === filterCwd));
        let empty = action === 'list' ? 'No other sessions connected.' : 'No other sessions in this directory.';
        const here = sessions.filter(session => session.id !== self.id && resolve(session.cwd) === resolve(self.cwd)).length;
        if (!peers.length && action === 'list-cwd' && filterCwd !== resolve(self.cwd) && here) {
          empty += ` Your session's cwd is ${self.cwd} (${here} peer${here === 1 ? '' : 's'} there) — call list-cwd without a cwd argument to list them.`;
        }
        return result(`**Current session:**\n${listRow(self, self.cwd, true)}\n\n**Other sessions${action === 'list-cwd' ? ` (cwd: ${filterCwd})` : ''}:**\n${peers.length ? peers.map(peer => listRow(peer, self.cwd, false)).join('\n') : empty}`);
      }
      if (!message || (action !== 'reply' && !params.to)) throw new Error(action === 'reply' ? "Missing 'message' parameter" : "Missing 'to' or 'message' parameter");
      let to = params.to ? await this.target(params.to) : undefined;
      let target;
      if (action === 'reply') { target = this.replies.resolveReplyTarget({ to, replyTo }); to = target.from.id; }
      if (to === this.client.sessionId) throw new Error('Cannot message the current session');
      if (signal?.aborted) throw new Error('Cancelled');
      const id = randomUUID();
      if (action === 'ask') {
        replyPromise = this.waitForReply(to, id, signal);
        ownedWaiter = this.waiter;
        replyPromise.catch(() => {});
      }
      const effectiveReplyTo = replyTo ?? (target?.message.expectsReply ? target.message.id : undefined);
      const sent = await this.client.send(to, { messageId: id, text: message, attachments,
        replyTo: effectiveReplyTo, expectsReply: action === 'ask' });
      if (!sent.delivered) {
        if (target && sent.reason === 'Session not found') this.replies.markReplied(target.message.id);
        throw new Error(`Message to "${params.to ?? target?.from.name ?? to}" was not delivered: ${sent.reason ?? 'Session disconnected'}`);
      }
      if (replyTo || target) this.replies.markReplied(target?.message.id ?? replyTo);
      if (replyPromise) {
        // Cancellation may have raced the broker acknowledgement after the send.
        if (signal?.aborted || this.waiter !== ownedWaiter) this.client.cancelAsk(id);
        const reply = await replyPromise;
        return result(`**Reply from ${params.to}:**\n${reply.content.text}${formatAttachments(reply.content.attachments)}`);
      }
      return result(`${action === 'reply' ? 'Reply' : 'Message'} sent to ${params.to ?? target?.from.name ?? to}`,
        { messageId: sent.id, delivered: true, ...(effectiveReplyTo ? { replyTo: effectiveReplyTo } : {}) });
    } catch (error) {
      // A second concurrent ask must not cancel the first one's waiter.
      if (ownedWaiter && this.waiter === ownedWaiter) ownedWaiter.reject(error);
      if (replyPromise) await replyPromise.catch(() => {});
      return result(error.message ?? String(error), { error: true });
    }
  }
  accept(socket) {
    this.sockets.add(socket);
    const calls = new Map();
    let buffer = '';
    socket.setEncoding('utf8');
    socket.on('error', warning);
    socket.on('close', () => { this.sockets.delete(socket); for (const controller of calls.values()) controller.abort(); });
    socket.on('data', chunk => {
      buffer += chunk;
      let newline;
      while ((newline = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, newline); buffer = buffer.slice(newline + 1);
        if (Buffer.byteLength(line) > 4 * 1024 * 1024) { socket.destroy(); return; }
        try {
          const request = JSON.parse(line);
          if (Object.hasOwn(request, 'cancel')) { calls.get(request.cancel)?.abort(); continue; }
          if (!['string', 'number'].includes(typeof request.id) || calls.has(request.id)) throw new Error('Invalid or duplicate RPC id');
          const controller = new AbortController();
          calls.set(request.id, controller);
          void this.call(request.params, controller.signal).then(result => {
            if (!socket.destroyed) socket.write(JSON.stringify({ id: request.id, result }) + '\n');
          }).catch(warning).finally(() => calls.delete(request.id));
        } catch (error) { warning(error); socket.destroy(); return; }
      }
      if (Buffer.byteLength(buffer) > 4 * 1024 * 1024) socket.destroy();
    });
  }
  async dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.waiter?.reject(new Error('Intercom is closed'));
    this.replies.reset(); this.deliveries.clear();
    for (const socket of this.sockets) socket.destroy();
    try { await this.client.unregister(); } catch (error) { warning(error); }
    this.client.close();
    if (this.server?.listening) await new Promise(resolve => this.server.close(resolve));
    if (this.dir) rmSync(this.dir, { recursive: true, force: true });
  }
}
