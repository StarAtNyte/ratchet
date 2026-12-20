import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

process.env.RATCHET_HOME = mkdtempSync(join(tmpdir(), 'ratchet-home-'));
const { AccountPool } = await import('../src/accounts.mjs');
const { Swarm } = await import('../src/swarm.mjs');
const { effortFor } = await import('../src/org.mjs');

const until = async (fn, ms = 20000) => { const end = Date.now() + ms; while (!fn()) { if (Date.now() > end) throw new Error('timeout'); await new Promise((r) => setTimeout(r, 25)); } };
function setup(extra = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'ratchet-res-'));
  const events = [];
  const pool = new AccountPool((e) => events.push(e), { mock: true });
  const swarm = new Swarm({ pool, emit: (e) => events.push(e), settings: { dir, mode: 'yolo', mock: true, slots: 8, workers: 6, agentTimeoutMin: 5, runAgentBudget: 200, ...extra } });
  const run = swarm.newRun('resilience', 'research');
  return { swarm, pool, run, events };
}
const job = (swarm, run, id, marker, extra = {}) => swarm.agent(run, { id, role: 'worker', title: id, pref: 'any', prompt: `[[MOCK:${marker}]] ${id}`, ...extra });

test('an agent that stops partway hands its work to the next one', async () => {
  const { swarm, run, events } = setup();
  const res = await job(swarm, run, 'h1', 'crash', { handoverExtra: () => 'Files already in the ticket folder: notes.md' });
  assert.equal(res.ok, true);
  assert.match(res.text, /continued from the handover/);
  const h = events.find((e) => e.kind === 'agent.handover');
  assert.ok(h && h.steps === 2, 'the two steps it took are handed over');
});

test('a model the provider rejects is remembered and another one is used, said in the agent log, not the chat', async () => {
  const { swarm, run, events, pool } = setup();
  const res = await job(swarm, run, 'm1', 'model', { pref: 'codex', allow: pool.list().filter((a) => a.harness === 'codex').slice(0, 1).map((a) => a.id) });
  assert.equal(res.ok, true);
  assert.match(res.text, /model gpt-6\.3-astra/);
  const acct = pool.list().find((a) => a.harness === 'codex');
  assert.ok(acct.badModels?.has(''), 'the default model is marked rejected for that account');
  assert.equal(events.filter((e) => e.kind === 'notice').length, 0);
  assert.ok(events.some((e) => e.kind === 'agent.log' && /cannot use model/.test(e.text ?? '')));
});

test('a stalled agent is stopped by the watchdog and the task moves on', async () => {
  const { swarm, run, events } = setup({ stallMin: 0.04 });
  const res = await job(swarm, run, 's1', 'stall');
  assert.equal(res.ok, true);
  assert.ok(events.some((e) => e.kind === 'agent.log' && /stalled: no activity/.test(e.text ?? '')));
  assert.match(res.text, /continued from the handover/);
});

test('a brief rate limit throttles the account instead of benching it for the quota window', async () => {
  const { swarm, run, pool } = setup();
  const res = await job(swarm, run, 'r1', 'rate');
  assert.equal(res.ok, true);
  const hit = pool.list().find((a) => a.slotCapUntil > Date.now());
  assert.ok(hit, 'one account runs fewer agents for a while');
  assert.ok(hit.limitedUntil < Date.now() + 120_000, 'cool-down is short, not the 30-minute quota guess');
});

test('effort starts from difficulty and climbs one level per rework', () => {
  assert.equal(effortFor('low', 1), 'low');
  assert.equal(effortFor('medium', 1), 'medium');
  assert.equal(effortFor('medium', 2), 'high');
  assert.equal(effortFor('high', 3), 'xhigh');
  assert.equal(effortFor('low', 1, 'high'), 'high', 'a role setting is the starting point');
});

test('hand over from the page: a running agent stops and another account continues with its work', async () => {
  const { swarm, run, events } = setup({ stallMin: 60 });
  const p = swarm.agent(run, { id: 'H1', role: 'researcher', title: 'h', prompt: '[[MOCK:stall]] hand over test' });
  await until(() => run.agents.get('H1')?.kick);
  const first = run.agents.get('H1').account;
  swarm.kick(run.id, 'H1');
  const res = await p;
  assert.ok(res.ok);
  assert.match(res.text, /continued from the handover/);
  assert.ok(events.some((e) => e.kind === 'agent.handover' && e.agentId === 'H1' && e.from === first));
});
