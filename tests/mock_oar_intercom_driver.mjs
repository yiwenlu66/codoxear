// Test runtime only. A prompt's final line may be a deterministic MCP tool call.
// The bridge remains responsible for selecting the intercom context and routing.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

const marker = '__intercom__ ';
export function traceIntercom(event) {
  appendFileSync(process.env.MOCK_OAR_INTERCOM_TRACE, JSON.stringify(event) + '\n');
}

export async function driveIntercom(input, descriptor) {
  const line = input.split('\n').at(-1);
  if (!line.startsWith(marker)) return;
  const args = JSON.parse(line.slice(marker.length));
  assert.equal(descriptor?.name, 'intercom');
  const child = spawn(descriptor.command, descriptor.args, {
    env: { ...process.env, NODE_OPTIONS: '' }, // MCP itself needs no OAR loader.
    stdio: ['pipe', 'pipe', 'inherit'],
  });
  const lines = createInterface({ input: child.stdout });
  const timer = setTimeout(() => child.kill('SIGKILL'), 8000);
  child.stdin.on('error', () => {}); // The child exit or exhausted iterator is checked below.
  const send = (method, params, id) => child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n');
  try {
    send('initialize', { protocolVersion: '2025-03-26' }, 1);
    for await (const raw of lines) {
      const response = JSON.parse(raw);
      assert.equal(response.jsonrpc, '2.0');
      assert.equal(response.error, undefined, raw);
      if (response.id === 1) {
        assert.equal(response.result?.serverInfo?.name, 'codoxear-intercom');
        send('notifications/initialized');
        send('tools/call', { name: 'intercom', arguments: args }, 2);
      } else {
        assert.equal(response.id, 2);
        traceIntercom({ kind: 'tool', pid: process.pid, input, args, result: response.result });
        return response.result.content.map(part => part.text).join('\n');
      }
    }
    throw new Error('real intercom MCP stdio closed without a tool result');
  } finally {
    clearTimeout(timer);
    child.stdin.end();
    lines.close();
  }
}
