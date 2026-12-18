import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, chmodSync } from 'node:fs';
import { tmpdir, homedir } from 'node:os';
import { join } from 'node:path';
import { detect, sameDir } from '../src/detect.mjs';

const exe = (p, body) => { writeFileSync(p, body); chmodSync(p, 0o755); };

test('detects the plain CLIs by default; wrappers and extra folders on request or from a local list', () => {
  const root = mkdtempSync(join(tmpdir(), 'ratchet-detect-'));
  const bin = join(root, 'bin'); const extra = join(root, 'extra'); const home = join(root, 'home');
  for (const d of [bin, extra, home]) mkdirSync(d);
  exe(join(bin, 'claude'), '#!/bin/sh\necho real\n');
  exe(join(bin, 'claude2'), `#!/bin/sh\nexec env CLAUDE_CONFIG_DIR="${root}/c2" ${bin}/claude "$@"\n`);
  exe(join(bin, 'codex'), '#!/bin/sh\n');
  exe(join(extra, 'opencode'), '#!/bin/sh\n');
  exe(join(bin, 'claudette-tool'), '#!/bin/sh\n'); // not a harness
  mkdirSync(join(home, '.codex-account-2')); writeFileSync(join(home, '.codex-account-2', 'auth.json'), '{}');
  mkdirSync(join(home, '.codex-empty'));
  const old = process.env.PATH; process.env.PATH = bin;
  try {
    // by default only the plain CLIs
    const plain = detect({ dirs: [bin, extra], home, config: {} });
    assert.deepEqual(plain.map((c) => c.harness).sort(), ['claude', 'codex', 'opencode']);
    assert.ok(plain.every((c) => !c.configDir), 'no extra profiles on their own');
    // a local list replaces the default
    const mine = detect({ dirs: [bin, extra], home, config: { accounts: [{ harness: 'claude', configDir: `${root}/c2` }, { harness: 'codex' }] } });
    assert.deepEqual(mine.map((c) => [c.harness, c.configDir]), [['claude', `${root}/c2`], ['codex', null]]);
    const found = detect({ dirs: [bin, extra], home, config: { all: true } });
    const has = (h, dir) => found.find((c) => c.harness === h && sameDir(h, c.configDir, dir));
    assert.ok(has('claude', null));
    assert.ok(has('claude', `${root}/c2`), 'wrapper resolves to its config folder');
    assert.equal(has('claude', `${root}/c2`).label, 'claude2');
    assert.ok(has('codex', join(home, '.codex-account-2')));
    assert.equal(has('codex', join(home, '.codex-account-2')).signedIn, true);
    assert.ok(!has('codex', join(home, '.codex-empty')), 'folders with no login or config are skipped');
    assert.equal(has('opencode', null).bin, join(extra, 'opencode'), 'binaries outside PATH keep their path');
    assert.equal(found.filter((c) => c.harness === 'claude').length, 2);
  } finally { process.env.PATH = old; }
});

test('the default folder and no folder are the same login', () => {
  assert.ok(sameDir('claude', null, join(homedir(), '.claude')));
  assert.ok(!sameDir('claude', null, join(homedir(), '.claude-2')));
});
