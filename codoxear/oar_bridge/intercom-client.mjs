// pi-intercom's wire protocol, deliberately independent of its npm/TypeScript loader.
import { createConnection } from 'node:net';
import { existsSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';

export const MAX_FRAME_BYTES = 1024 * 1024;
export function brokerSocketPath(env = process.env) {
  const agentDir = env.PI_CODING_AGENT_DIR?.trim();
  return env.CODOXEAR_OAR_INTERCOM_SOCKET?.trim()
    || join(agentDir ? resolve(agentDir) : join(homedir(), '.pi/agent'), 'intercom', 'broker.sock');
}
export function writeFrame(socket, message) {
  const payload = Buffer.from(JSON.stringify(message), 'utf8');
  if (payload.length > MAX_FRAME_BYTES) throw new Error('Intercom frame exceeds 1 MiB');
  const header = Buffer.alloc(4);
  header.writeUInt32BE(payload.length);
  socket.write(Buffer.concat([header, payload]));
}
export function frameReader(onMessage, onError) {
  let buffer = Buffer.alloc(0);
  return chunk => {
    buffer = Buffer.concat([buffer, chunk]);
    try {
      while (buffer.length >= 4) {
        const size = buffer.readUInt32BE(0);
        if (size > MAX_FRAME_BYTES) throw new Error('Intercom frame exceeds 1 MiB');
        if (buffer.length < size + 4) return;
        const payload = buffer.subarray(4, size + 4);
        buffer = buffer.subarray(size + 4);
        onMessage(JSON.parse(payload.toString('utf8')));
      }
    } catch (error) { buffer = Buffer.alloc(0); onError(error); }
  };
}

export class IntercomClient {
  constructor({ session, socketPath = brokerSocketPath(), onMessage = () => {}, onDisconnect = () => {} }) {
    this.registration = { ...session };
    this.socketPath = socketPath;
    this.onMessage = onMessage;
    this.onDisconnect = onDisconnect;
    this.sessionId = randomUUID();
    this.pending = new Map();
    this.connected = false;
    this.closed = false;
    this.delay = 100;
  }
  isConnected() { return this.connected; }
  start() { void this.connect().catch(error => console.error(`OAR intercom: ${error.message}`)); }
  scheduleReconnect() {
    if (this.closed || this.retry) return;
    this.retry = setTimeout(() => {
      this.retry = undefined;
      void this.connect().catch(() => {});
    }, this.delay);
    this.retry.unref();
    this.delay = Math.min(this.delay * 2, 5000);
  }
  // Only the real package's own broker may be spawned, and only at its own socket.
  // Custom socket paths are connect-only: a broker must never shadow another endpoint.
  async maybeSpawnBroker() {
    if (process.env.CODOXEAR_OAR_INTERCOM_NO_SPAWN !== undefined
      || process.env.CODOXEAR_OAR_INTERCOM_SOCKET?.trim()
      || Date.now() - (this.lastSpawn ?? 0) < 30_000 || this.closed) return false;
    const broker = process.env.PI_INTERCOM_BROKER_PATH?.trim()
      || join(homedir(), '.npm-global/lib/node_modules/pi-intercom/broker/broker.ts');
    const tsx = join(dirname(dirname(broker)), 'node_modules/.bin/tsx');
    if (!existsSync(broker) || !existsSync(tsx)) return false;
    this.lastSpawn = Date.now();
    try {
      const child = spawn(tsx, [broker], { detached: true, stdio: 'ignore' });
      child.on('error', error => console.error(`OAR intercom broker spawn: ${error.message}`));
      child.unref();
      return true;
    } catch (error) { console.error(`OAR intercom broker spawn: ${error.message}`); return false; }
  }
  async connect() {
    if (this.closed) throw new Error('Intercom is closed');
    if (this.connected) return;
    if (this.connecting) return this.connecting;
    clearTimeout(this.retry); this.retry = undefined;
    this.connecting = (async () => {
      try { await this.connectOnce(); }
      catch (error) {
        if (!await this.maybeSpawnBroker()) throw error;
        // tsx startup can take a moment; bounded and never on the session-open path.
        for (let attempt = 0; attempt < 10; attempt += 1) {
          await new Promise(resolve => { const timer = setTimeout(resolve, 100); timer.unref(); });
          try { await this.connectOnce(); return; } catch (next) { error = next; }
          if (this.closed) break;
        }
        throw error;
      }
    })().catch(error => {
      this.scheduleReconnect();
      throw new Error(`Intercom not connected at ${this.socketPath}: ${error.message}. Start a Pi session with pi-intercom or its broker.`);
    }).finally(() => { this.connecting = undefined; });
    return this.connecting;
  }
  connectOnce() {
    if (this.closed) return Promise.reject(new Error('Intercom is closed'));
    return new Promise((resolve, reject) => {
      const socket = createConnection(this.socketPath);
      this.socket = socket;
      let registered = false, settled = false;
      const finish = error => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (error) { reject(error); socket.destroy(); } else resolve();
      };
      const timer = setTimeout(() => finish(new Error('broker registration timed out')), 1000);
      timer.unref();
      socket.on('connect', () => {
        try { writeFrame(socket, { type: 'register', session: this.registration, sessionId: this.sessionId }); }
        catch (error) { finish(error); }
      });
      socket.on('data', frameReader(message => {
        if (message.type === 'registered') {
          if (typeof message.sessionId !== 'string') throw new Error('invalid broker registration');
          registered = this.connected = true;
          this.sessionId = message.sessionId;
          this.delay = 100;
          // Older brokers ignore context fields in registration, but accept presence.
          this.updatePresence(this.registration);
          finish();
        } else if (message.type === 'sessions') this.settle(`list:${message.requestId}`, message.sessions);
        else if (message.type === 'delivered' || message.type === 'delivery_failed') {
          this.settle(`send:${message.messageId}`, { id: message.messageId,
            delivered: message.type === 'delivered', ...(message.reason ? { reason: message.reason } : {}) });
        } else if (message.type === 'error') {
          const error = new Error(message.error);
          if (!registered) finish(error);
          else { this.rejectPending(error); console.error(`OAR intercom broker: ${message.error}`); }
        } else if (message.type === 'message') {
          try { this.onMessage(message.from, message.message); }
          catch (error) { console.error(`OAR intercom inbound: ${error.message}`); }
        }
      }, error => { console.error(`OAR intercom protocol: ${error.message}`); finish(error); socket.destroy(); }));
      socket.on('error', error => finish(error));
      socket.on('close', () => {
        finish(new Error('broker disconnected'));
        if (this.socket !== socket) return;
        this.connected = false;
        this.rejectPending(new Error('Intercom broker disconnected'));
        if (registered) {
          try { this.onDisconnect(); } catch (error) { console.error(`OAR intercom disconnect: ${error.message}`); }
        }
        this.scheduleReconnect();
      });
    });
  }
  settle(key, result, error) {
    const waiter = this.pending.get(key);
    if (!waiter) return;
    this.pending.delete(key); clearTimeout(waiter.timer);
    if (error) waiter.reject(error); else waiter.resolve(result);
  }
  rejectPending(error) { for (const key of this.pending.keys()) this.settle(key, null, error); }
  request(key, message) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => this.settle(key, null, new Error('Intercom broker response timed out')), 5000);
      timer.unref();
      this.pending.set(key, { resolve, reject, timer });
      try { writeFrame(this.socket, message); }
      catch (error) { this.settle(key, null, error); }
    });
  }
  async listSessions() {
    await this.connect();
    const requestId = randomUUID();
    return this.request(`list:${requestId}`, { type: 'list', requestId });
  }
  async send(to, { messageId = randomUUID(), text, attachments, replyTo, expectsReply }) {
    await this.connect();
    return this.request(`send:${messageId}`, { type: 'send', to, message: {
      id: messageId, timestamp: Date.now(), content: { text, ...(attachments ? { attachments } : {}) },
      ...(replyTo ? { replyTo } : {}), ...(expectsReply ? { expectsReply: true } : {}),
    } });
  }
  cancelAsk(messageId) {
    if (this.connected) writeFrame(this.socket, { type: 'cancel_ask', messageId });
  }
  updatePresence(patch) {
    const allowed = {};
    for (const key of ['name', 'status', 'model', 'contextPct', 'contextTokens', 'contextWindow']) {
      if (patch[key] !== undefined) allowed[key] = patch[key];
    }
    Object.assign(this.registration, allowed, { lastActivity: Date.now() });
    if (this.connected) writeFrame(this.socket, { type: 'presence', ...allowed });
  }
  async unregister() {
    this.closed = true;
    clearTimeout(this.retry);
    if (!this.connected) return;
    writeFrame(this.socket, { type: 'unregister' });
    this.connected = false;
    await new Promise(resolve => {
      const timer = setTimeout(resolve, 250);
      timer.unref();
      this.socket.end(() => { clearTimeout(timer); resolve(); });
    });
  }
  close() {
    this.closed = true;
    clearTimeout(this.retry);
    this.socket?.destroy();
    this.connected = false;
    this.rejectPending(new Error('Intercom is closed'));
  }
}
