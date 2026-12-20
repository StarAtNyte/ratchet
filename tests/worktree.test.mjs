import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, readFileSync, existsSync, mkdirSync, lstatSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';
import * as wt from '../src/worktree.mjs';

process.env.RATCHET_HOME = mkdtempSync(join(tmpdir(), 'ratchet-wt-home-'));
const ID = { ...process.env, GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@t', GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@t' };
function folder() {
  const d = mkdtempSync(join(tmpdir(), 'ratchet-wt-'));
  writeFileSync(join(d, 'a.py'), 'one\ntwo\nthree\nfour\nfive\nsix\nseven\n'); writeFileSync(join(d, 'b.py'), 'b\n');
  return d;
}
function repo() {
  const d = folder();
  const g = (...a) => execFileSync('git', ['-C', d, ...a], { env: ID, stdio: 'pipe' });
  g('init', '-q'); g('add', '-A'); g('commit', '-qm', 'init');
  return d;
}

test('a copy starts from the workspace as it is, uncommitted and untracked work included', () => {
  const d = repo();
  writeFileSync(join(d, 'b.py'), 'b changed\n'); writeFileSync(join(d, 'new.txt'), 'untracked\n');
  const r = wt.repoFor(d);
  assert.equal(r.shadow, false);
  const t = wt.open(r, 'r1-T1');
  assert.equal(readFileSync(join(t.path, 'b.py'), 'utf8'), 'b changed\n');
  assert.equal(readFileSync(join(t.path, 'new.txt'), 'utf8'), 'untracked\n');
  assert.equal(execFileSync('git', ['-C', d, 'status', '--porcelain'], { encoding: 'utf8' }).includes('A '), false, 'the workspace index is untouched');
  wt.close(r, t.path); assert.ok(!existsSync(t.path));
});

for (const kind of ['git repository', 'plain folder']) {
  test(`${kind}: accepted changes merge in; edits to one file merge three-way; true conflicts leave the workspace alone`, async () => {
    const d = kind === 'plain folder' ? folder() : repo();
    const r = wt.repoFor(d);
    assert.equal(r.shadow, kind === 'plain folder');
    const t1 = wt.open(r, 'r-T1'); const t2 = wt.open(r, 'r-T2'); const t3 = wt.open(r, 'r-T3');
    writeFileSync(join(t1.path, 'a.py'), 'ONE\ntwo\nthree\nfour\nfive\nsix\nseven\n'); writeFileSync(join(t1.path, 'c.py'), 'c\n');
    writeFileSync(join(t2.path, 'a.py'), 'one\ntwo\nthree\nfour\nfive\nsix\nSEVEN\n');
    writeFileSync(join(t3.path, 'a.py'), 'uno\ntwo\nthree\nfour\nfive\nsix\nseven\n');
    const m1 = await wt.merge(r, t1);
    assert.ok(m1.ok); assert.deepEqual(m1.files.sort(), ['a.py', 'c.py']);
    const m2 = await wt.merge(r, t2);
    assert.ok(m2.ok, m2.conflict);
    assert.equal(readFileSync(join(d, 'a.py'), 'utf8'), 'ONE\ntwo\nthree\nfour\nfive\nsix\nSEVEN\n');
    const before = readFileSync(join(d, 'a.py'), 'utf8');
    const m3 = await wt.merge(r, t3);
    assert.equal(m3.ok, false);
    assert.equal(readFileSync(join(d, 'a.py'), 'utf8'), before, 'no conflict markers in the workspace');
    for (const t of [t1, t2, t3]) wt.close(r, t.path);
    if (kind === 'plain folder') assert.ok(!existsSync(join(d, '.git')), 'nothing written into a plain folder');
  });
}

test('big data is linked into each copy, not copied, and never shows up as a change', async () => {
  const d = folder();
  mkdirSync(join(d, 'data')); for (let i = 0; i < 3100; i++) writeFileSync(join(d, 'data', `s${i}.txt`), 'x');
  writeFileSync(join(d, 'big.npz'), Buffer.alloc(6 * 1024 * 1024));
  mkdirSync(join(d, '.venv')); writeFileSync(join(d, '.venv', 'py'), 'venv');
  const r = wt.repoFor(d);
  const t = wt.open(r, 'r-T9');
  for (const p of ['data', 'big.npz', '.venv']) assert.ok(lstatSync(join(t.path, p)).isSymbolicLink(), `${p} is a link`);
  assert.equal(readFileSync(join(t.path, 'data', 's7.txt'), 'utf8'), 'x');
  writeFileSync(join(t.path, 'new.py'), 'n\n');
  assert.deepEqual(wt.changedFiles(t), ['new.py']);
  const m = await wt.merge(r, t);
  assert.ok(m.ok); assert.deepEqual(m.files, ['new.py']);
  assert.ok(existsSync(join(d, 'data', 's7.txt')) && existsSync(join(d, 'big.npz')), 'closing a copy never touches the real data');
  wt.close(r, t.path);
  assert.ok(existsSync(join(d, 'data', 's7.txt')) && existsSync(join(d, 'big.npz')));
});
