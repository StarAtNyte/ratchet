import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, chmodSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { runCli, tidyCmd, toolLine } from '../src/harness.mjs';

test('commands read as typed: no shell wrapper, no cd into the workspace, relative paths', () => {
  const cwd = '/w/proj';
  assert.equal(tidyCmd(`/bin/bash -lc "sed -n '1,40p' docs/a.md"`, cwd), "sed -n '1,40p' docs/a.md");
  assert.equal(tidyCmd(`/bin/bash -lc 'pytest -q && echo ok'`, cwd), 'pytest -q && echo ok');
  assert.equal(toolLine('Bash', { command: `cd ${cwd}; ls src` }, cwd), 'ls src');
  assert.equal(toolLine('Read', { file_path: `${cwd}/src/k.py` }, cwd), 'Read src/k.py');
  assert.equal(toolLine('mcp__memory__memory_read', { path: 'x.md' }, cwd), 'memory: memory read x.md');
});

test('plain-text output is logged as paragraphs, and a code block stays one entry', async () => {
  const d = mkdtempSync(join(tmpdir(), 'ratchet-logs-'));
  const bin = join(d, 'fake');
  writeFileSync(bin, "#!/bin/sh\ncat <<'OUT'\nI will plan this.\nIn two lines.\n\n```json\n{\n  \"a\": 1,\n\n  \"b\": 2\n}\n```\nDone.\nOUT\n");
  chmodSync(bin, 0o755);
  const logs = [];
  const res = await runCli({ harness: 'opencode', account: { bin }, env: {}, cwd: d, prompt: 'x', mode: 'yolo', onLog: (l) => logs.push(l) });
  assert.ok(res.ok);
  const texts = logs.filter((l) => l.kind === 'text').map((l) => l.text);
  assert.deepEqual(texts, ['I will plan this.\nIn two lines.', '```json\n{\n  "a": 1,\n\n  "b": 2\n}\n```', 'Done.']);
});

test('tokens are counted while an agent works, once per message, not only when it ends', async () => {
  const d = mkdtempSync(join(tmpdir(), 'ratchet-tok-'));
  const bin = join(d, 'claude');
  const a = (id, n) => JSON.stringify({ type: 'assistant', message: { id, usage: { input_tokens: n, output_tokens: 10 }, content: [{ type: 'text', text: 'hi' }] } });
  writeFileSync(bin, `#!/bin/sh\ncat <<'OUT'\n${a('m1', 100)}\n${a('m1', 100)}\n${a('m2', 50)}\n${JSON.stringify({ type: 'result', result: 'done', usage: { input_tokens: 150, output_tokens: 20 } })}\nOUT\n`);
  chmodSync(bin, 0o755);
  const logs = [];
  const res = await runCli({ harness: 'claude', account: { bin }, env: {}, cwd: d, prompt: 'x', mode: 'yolo', onLog: (l) => logs.push(l) });
  assert.ok(res.ok);
  assert.deepEqual(logs.filter((l) => l.kind === 'tokens').map((l) => l.n), [110, 60]);
});
