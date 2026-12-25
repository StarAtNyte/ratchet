import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

process.env.NO_COLOR = '1';
const { plain, wrap, parseGoal, parseTeam, State, show } = await import('../src/cli.mjs');
const BIN = fileURLToPath(new URL('../bin/ratchet.mjs', import.meta.url));

test('model text cannot drive the terminal', () => {
  assert.equal(plain('a\x1b[2Jb\x1b]0;title\x07c\rd\x9be\n\tf'), 'abcde\n\tf');
  assert.equal(wrap('one two three four', 12), '  one two\n  three four');
  assert.equal(wrap('* a long list item', 14), '  - a long\n    list item');
});

test('goal options come before the goal; a role takes harnesses and models', () => {
  assert.deepEqual(parseGoal(['-m', 'build', '--quick', '--budget', '5', 'make', 'it', '-m', 'fast']), { mode: 'build', size: 'quick', independence: 'full', budget: 5, goal: 'make it -m fast' });
  assert.throws(() => parseGoal(['--budget', 'x', 'goal']), /USD/);
  const cur = { accounts: ['claude-1'], harnesses: ['claude'], harness: 'claude', models: { claude: 'opus' } };
  assert.deepEqual(parseTeam(cur, 'openrouter:a/b:free,claude'), { accounts: [], harnesses: ['openrouter', 'claude'], harness: 'any', models: { claude: 'opus', openrouter: 'a/b:free' } });
  assert.deepEqual(parseTeam(cur, 'any').harnesses, []);
});

test('questions show numbered answers; routine ticket moves stay quiet', () => {
  const st = new State(); const ev = (e) => show(e, st.apply(e), st);
  ev({ kind: 'org.start', runId: 'r', goal: 'g' });
  assert.match(ev({ kind: 'org.chat', runId: 'r', entry: { from: 'director', text: '', needs: { question: 'Which one?', options: ['A', 'B'] } } }), /Needs you.*\n {2}Which one\?\n {2}1 {2}A\n {2}2 {2}B/);
  const t = (status) => ev({ kind: 'org.ticket', runId: 'r', ticket: { id: 'T1', title: 'x', status } });
  assert.equal(t('working'), null); assert.match(t('accepted'), /accepted +x +T1/); assert.equal(t('accepted'), null);
});

test('ratchet run works on its own server and exits when the goal is done', { timeout: 110000 }, async () => {
  const home = mkdtempSync(join(tmpdir(), 'ratchet-cli-')); const ws = mkdtempSync(join(tmpdir(), 'ratchet-cliws-'));
  writeFileSync(join(home, 'detect.json'), '{"accounts":[]}');
  const env = { ...process.env, RATCHET_HOME: home }; const port = String(20000 + (process.pid % 20000));
  const go = (...a) => new Promise((ok) => { const p = spawn(process.execPath, [BIN, ...a, '--port', port], { cwd: ws, env, stdio: ['ignore', 'pipe', 'pipe'] }); let out = ''; p.stdout.on('data', (d) => { out += d; }); p.stderr.on('data', (d) => { out += d; }); p.on('close', (code) => ok({ code, out })); });
  try {
    const bare = await go('cli', '--mock'); assert.equal(bare.code, 1); assert.match(bare.out, /not an interactive terminal/);
    const [r, team] = await Promise.all([go('run', '--mock', '--quick', 'speed up the parser'), go('team', 'reviewer', 'codex')]);
    assert.equal(r.code, 0, r.out); assert.match(r.out, /Lead/); assert.match(r.out, /Finished/);
    assert.equal(team.code, 0, team.out); assert.match(team.out, /Reviewer +codex/);
    const link = new URL(readFileSync(join(home, 'url'), 'utf8').trim());
    const history = async (q) => { // read the stream up to `ready`
      const ac = new AbortController(); const res = await fetch(`${link.origin}/api/events?t=${link.searchParams.get('t')}${q}`, { signal: ac.signal }); let buf = '';
      for await (const c of res.body.pipeThrough(new TextDecoderStream())) { buf += c; if (/"kind":"ready"/.test(buf)) break; }
      ac.abort(); return buf.split('\n').filter((l) => l.startsWith('data: ')).map((l) => JSON.parse(l.slice(6)));
    };
    const [full, lite] = await Promise.all([history(''), history('&lite=1')]);
    const past = full.filter((m) => m.kind === 'batch').flatMap((m) => m.events); const less = lite.filter((m) => m.kind === 'batch').flatMap((m) => m.events);
    assert.ok(past.some((e) => e.kind === 'agent.log')); assert.ok(!less.some((e) => e.kind === 'agent.log')); assert.ok(less.some((e) => e.kind === 'org.start'));
    const key = await go('models', 'add', 'openai', '--key', 'sk-abc'); assert.equal(key.code, 1); assert.match(key.out, /shell history/);
    assert.equal((await go('no-such-folder')).code, 1);
  } finally { await go('stop'); }
});
