import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, chmodSync, existsSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { runCli } from '../src/harness.mjs';

const alive = (pid) => { try { process.kill(pid, 0); return !readFileSync(`/proc/${pid}/stat`, 'utf8').split(') ')[1].startsWith('Z'); } catch { return false; } };

test('stopping an agent kills everything it started, not only the CLI', { skip: !existsSync('/proc/self/environ') }, async () => {
  const d = mkdtempSync(join(tmpdir(), 'ratchet-reap-'));
  const bin = join(d, 'fake-agent');
  // a "harness" that starts a detached background job (like a dev server or a test run) and a nested shell, then waits
  writeFileSync(bin, `#!/bin/sh\nsetsid sleep 300 & echo $! > ${d}/bg\nsh -c 'sleep 300 & echo $! > ${d}/nested; wait' &\nsleep 300\n`);
  chmodSync(bin, 0o755);
  const ac = new AbortController();
  const done = runCli({ harness: 'opencode', account: { bin }, env: {}, cwd: d, prompt: 'x', mode: 'yolo', onLog: () => {}, signal: ac.signal });
  const until = async (fn) => { for (let i = 0; i < 100 && !fn(); i++) await new Promise((r) => setTimeout(r, 50)); };
  await until(() => existsSync(join(d, 'bg')) && existsSync(join(d, 'nested')));
  const pids = ['bg', 'nested'].map((f) => Number(readFileSync(join(d, f), 'utf8')));
  assert.ok(pids.every(alive), 'background jobs are running');
  ac.abort();
  await done;
  await until(() => !pids.some(alive));
  assert.ok(!pids.some(alive), 'every process the agent started is gone');
});
