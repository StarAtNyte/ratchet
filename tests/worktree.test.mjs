import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';
import * as wt from '../src/worktree.mjs';

process.env.RATCHET_HOME = mkdtempSync(join(tmpdir(), 'ratchet-wt-home-'));
const ID = { ...process.env, GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@t', GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@t' };
function repo() {
  const d = mkdtempSync(join(tmpdir(), 'ratchet-wt-'));
  const g = (...a) => execFileSync('git', ['-C', d, ...a], { env: ID, stdio: 'pipe' });
  g('init', '-q'); writeFileSync(join(d, 'a.py'), 'one\ntwo\nthree\nfour\nfive\nsix\nseven\n'); writeFileSync(join(d, 'b.py'), 'b\n');
  g('add', '-A'); g('commit', '-qm', 'init');
  return d;
}

test('a worktree starts from the workspace as it is, uncommitted and untracked work included', () => {
  const d = repo();
  writeFileSync(join(d, 'b.py'), 'b changed\n'); writeFileSync(join(d, 'new.txt'), 'untracked\n');
  assert.ok(wt.isRepo(d));
  const t = wt.open(d, 'r1-T1');
  assert.equal(readFileSync(join(t.path, 'b.py'), 'utf8'), 'b changed\n');
  assert.equal(readFileSync(join(t.path, 'new.txt'), 'utf8'), 'untracked\n');
  assert.equal(execFileSync('git', ['-C', d, 'status', '--porcelain'], { encoding: 'utf8' }).includes('A '), false, 'the workspace index is untouched');
  wt.close(d, t.path); assert.ok(!existsSync(t.path));
});

test('accepted changes merge in; parallel edits to one file merge three-way; true conflicts leave the workspace alone', async () => {
  const d = repo();
  const t1 = wt.open(d, 'r-T1'); const t2 = wt.open(d, 'r-T2'); const t3 = wt.open(d, 'r-T3');
  writeFileSync(join(t1.path, 'a.py'), 'ONE\ntwo\nthree\nfour\nfive\nsix\nseven\n'); writeFileSync(join(t1.path, 'c.py'), 'c\n');
  writeFileSync(join(t2.path, 'a.py'), 'one\ntwo\nthree\nfour\nfive\nsix\nSEVEN\n');
  writeFileSync(join(t3.path, 'a.py'), 'uno\ntwo\nthree\nfour\nfive\nsix\nseven\n');
  const m1 = await wt.merge(d, t1.path, t1.base);
  assert.ok(m1.ok); assert.deepEqual(m1.files.sort(), ['a.py', 'c.py']);
  const m2 = await wt.merge(d, t2.path, t2.base);
  assert.ok(m2.ok, m2.conflict);
  assert.equal(readFileSync(join(d, 'a.py'), 'utf8'), 'ONE\ntwo\nthree\nfour\nfive\nsix\nSEVEN\n');
  const before = readFileSync(join(d, 'a.py'), 'utf8');
  const m3 = await wt.merge(d, t3.path, t3.base);
  assert.equal(m3.ok, false);
  assert.equal(readFileSync(join(d, 'a.py'), 'utf8'), before, 'no conflict markers in the workspace');
  assert.equal(execFileSync('git', ['-C', d, 'diff', '--cached', '--name-only'], { encoding: 'utf8' }).trim(), '', 'nothing staged');
  for (const t of [t1, t2, t3]) wt.close(d, t.path);
});
