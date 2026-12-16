import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, readdirSync, writeFileSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { relGain, noiseOf, codeSize, verdictOf, Optimizer } from '../src/optimizer.mjs';
import { Archive } from '../src/archive.mjs';
import { AccountPool } from '../src/accounts.mjs';
import { Swarm } from '../src/swarm.mjs';

test('noise, gain, size and verdict helpers', () => {
  assert.equal(relGain(90, 100, 'min'), 0.1);
  assert.equal(relGain(110, 100, 'max'), 0.1);
  assert.ok(relGain(NaN, 100, 'min') === -Infinity);
  assert.equal(noiseOf([100]), 0);
  assert.ok(Math.abs(noiseOf([99, 100, 101]) - 0.01) < 1e-12);
  assert.equal(codeSize('# c\n\nx = 1\n  // y\nz()\n'), 2);
  assert.equal(verdictOf(true, 0.05, 0.01), 'supported');
  assert.equal(verdictOf(true, 0.005, 0.01), 'unresolved');
  assert.equal(verdictOf(true, -0.05, 0.01), 'contradicted');
  assert.equal(verdictOf(false, 1, 0.01), 'contradicted');
});

test('archive: an explicit acceptance (simpler, equal score) becomes champion; a refusal never does', () => {
  const a = new Archive({ direction: 'min', islands: 1 });
  assert.ok(a.add({ id: 'base', ok: true, score: 10, island: 0, family: 'b' }));
  assert.ok(!a.add({ id: 'x', ok: true, score: 5, island: 0, family: 'f', accepted: false }), 'audit or noise refusal holds even when better');
  assert.ok(a.add({ id: 'y', ok: true, score: 10, island: 0, family: 'f', accepted: true }), 'caller-accepted tie (simpler code) wins');
  assert.equal(a.champion.id, 'y');
});

test('mock optimise run: noise margin, confirmation runs, audits, experiment folders and report', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'ratchet-opt-mock-'));
  writeFileSync(join(dir, 'ratchet.json'), JSON.stringify({ objective: 'faster', parallel: 3, maxIterations: 12, baselineRuns: 3, confirmRuns: 2, reflectEvery: 4 }));
  const events = []; const emit = (e) => events.push(e);
  const pool = new AccountPool(emit, { mock: true });
  const swarm = new Swarm({ pool, emit, settings: { dir, mode: 'yolo', mock: true, slots: 8, workers: 6, agentTimeoutMin: 5, runAgentBudget: 200 } });
  const opt = new Optimizer(swarm);
  const run = await opt.start();
  for (let i = 0; i < 300 && run.status === 'running'; i++) await new Promise((r) => setTimeout(r, 100));
  assert.equal(run.status, 'done');
  const o = opt.last;
  assert.ok(o.noise > 0 && o.margin >= o.noise, 'noise measured from repeated baseline runs');
  const base = o.archive.entries.find((e) => e.id === 'base');
  assert.equal(base.scores.length, 3);
  for (const e of o.archive.entries.filter((x) => x.champion && x.id !== 'base')) {
    assert.ok(e.scores.length >= 3, `${e.id} was confirmed with repeat runs`);
    assert.notEqual(e.audit?.verdict, 'suspect', 'a suspect audit never becomes champion');
  }
  const xs = readdirSync(join(o.optDir, 'experiments'));
  assert.equal(xs.length, 12, 'one experiment folder per candidate');
  const rep = JSON.parse(readFileSync(join(o.optDir, 'experiments', xs[0], 'report.json'), 'utf8'));
  assert.ok(['supported', 'contradicted', 'unresolved'].includes(rep.verdict));
  assert.match(readFileSync(join(o.optDir, 'results.tsv'), 'utf8').split('\n')[0], /verdict/);
  assert.ok(events.some((e) => e.kind === 'agent.start' && e.role === 'audit') || !o.archive.entries.some((e) => e.status === 'keep' || e.status === 'audit-rejected'), 'audits ran for would-be champions');
  assert.match(run.report, /run-to-run noise/);
  assert.match(run.report, /hypotheses: \d+ supported/);
  assert.ok(o.reflections >= 1 && readFileSync(join(o.optDir, 'insights.md'), 'utf8').includes('Untried'), 'lessons distilled into insights.md');
});
