import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync, existsSync, mkdirSync, readFileSync, realpathSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

process.env.RATCHET_HOME = mkdtempSync(join(tmpdir(), 'ratchet-home-'));
const { AccountPool } = await import('../src/accounts.mjs');
const { Swarm } = await import('../src/swarm.mjs');
const { Org, gateReview, normalizeRoster } = await import('../src/org.mjs');

function setup() {
  const dir = mkdtempSync(join(tmpdir(), 'ratchet-org-'));
  const events = [];
  const emit = (e) => events.push(e);
  const pool = new AccountPool(emit, { mock: true });
  const swarm = new Swarm({ pool, emit, settings: { dir, mode: 'yolo', mock: true, slots: 8, workers: 6, agentTimeoutMin: 5, runAgentBudget: 200 } });
  const org = new Org(swarm);
  return { dir, events, pool, swarm, org };
}
const until = async (fn, ms = 60000) => { const end = Date.now() + ms; while (!fn()) { if (Date.now() > end) throw new Error('timeout'); await new Promise((r) => setTimeout(r, 50)); } };

test('a review only accepts when every criterion is met', () => {
  assert.equal(gateReview({ verdict: 'accept', criteria: [{ n: 1, met: true }, { n: 2, met: false }] }, 2).verdict, 'revise');
  assert.equal(gateReview({ verdict: 'accept', criteria: [{ n: 1, met: true }] }, 2).verdict, 'revise', 'unscored criteria are not met');
  assert.equal(gateReview({ verdict: 'accept', criteria: [{ n: 1, met: true, anchor: 'a.py:3' }, { n: 2, met: true, anchor: 'https://x.org' }] }, 2).verdict, 'accept');
  assert.equal(gateReview(null, 1).verdict, 'revise');
  assert.equal(gateReview({ verdict: 'reject', criteria: [] }, 1).verdict, 'reject');
});

test('roster is clamped and unknown accounts dropped', () => {
  const r = normalizeRoster({ roles: { director: { accounts: ['claude-1', 'ghost', '../x'] } }, limits: { rework: 99, tickets: -3 } }, ['claude-1']);
  assert.deepEqual(r.roles.director.accounts, ['claude-1']);
  assert.equal(r.limits.rework, 5);
  assert.equal(r.limits.tickets, 1);
  assert.equal(r.roles.engineer.harness, 'codex');
});

test('an org run plans, works tickets through review and reports', async () => {
  const { org, swarm, events, dir } = setup();
  org.saveRoster({ roles: { director: { accounts: ['claude-1'] }, reviewer: { accounts: ['codex-1', 'antigravity-1'] } }, limits: { workstreams: 2, tickets: 3, rework: 1, waves: 1, cycles: 1, parallel: 3 } });
  const run = org.start({ goal: 'make softmax faster', mode: 'research' });
  await until(() => run.status !== 'running');
  assert.equal(run.status, 'done');
  const tickets = [...run.org.tickets.values()];
  assert.ok(tickets.length >= 2);
  for (const t of tickets) assert.ok(['accepted', 'rejected', 'dropped', 'failed', 'blocked'].includes(t.status), `${t.id} ended ${t.status}`);
  for (const t of tickets) assert.ok(t.attempts.length <= 2 + (t.extra ?? 0), 'rework is capped');
  // the director ran only on its roster account; reviewers never on the author's harness when another exists
  assert.ok([...run.agents.values()].filter((a) => a.role === 'director').every((a) => a.account === 'claude-1'));
  for (const t of tickets) for (const a of t.attempts) if (a.review) assert.ok(['codex-1', 'antigravity-1'].includes(a.review.account));
  for (const t of tickets) for (const a of t.attempts) if (a.review) assert.notEqual(a.review.harness, a.harness, `${t.id}: reviewed by its own model family`);
  assert.ok(events.some((e) => e.kind === 'run.report'));
  assert.ok(run.org.chat.some((c) => c.from === 'director' && c.report));
  rmSync(dir, { recursive: true, force: true });
});

test('plan approval waits for the user and a chat note revises the plan', async () => {
  const { org, events, dir } = setup();
  org.saveRoster({ limits: { workstreams: 1, tickets: 1, rework: 0, waves: 1, cycles: 1, parallel: 1 } });
  const run = org.start({ goal: 'g', independence: 'plan' });
  await until(() => run.org.gate);
  await org.say(run.id, 'smaller please');
  await until(() => events.filter((e) => e.kind === 'org.approval' && e.pending).length === 2);
  await until(() => run.org.gate);
  org.approve(run.id, { ok: true });
  await until(() => run.status !== 'running');
  assert.equal(run.status, 'done');
  assert.equal(run.agents.has('plan1.2'), true, 'the plan was redone after the note');
  rmSync(dir, { recursive: true, force: true });
});

test('stopping a run waiting for approval ends it', async () => {
  const { org, swarm, dir } = setup();
  const run = org.start({ goal: 'g', independence: 'plan' });
  await until(() => run.org.gate);
  swarm.stop(run.id);
  await until(() => run.status !== 'running');
  assert.equal(run.status, 'stopped');
  rmSync(dir, { recursive: true, force: true });
});

test('without a roster, reviewers still come from another model family', async () => {
  const { org, dir } = setup();
  org.saveRoster({ limits: { workstreams: 2, tickets: 3, rework: 1, waves: 0, cycles: 1, parallel: 3 } });
  const run = org.start({ goal: 'g' });
  await until(() => run.status !== 'running');
  let n = 0;
  for (const t of run.org.tickets.values()) for (const a of t.attempts) if (a.review) { n++; assert.notEqual(a.review.harness, a.harness, `${t.id}`); }
  assert.ok(n > 0);
  rmSync(dir, { recursive: true, force: true });
});

test('your reject on a ticket in flight sticks', async () => {
  const { org, dir } = setup();
  org.saveRoster({ limits: { workstreams: 1, tickets: 2, rework: 2, waves: 1, cycles: 1, parallel: 2 } });
  const run = org.start({ goal: 'g' });
  await until(() => [...(run.org?.tickets.values() ?? [])].some((t) => t.status === 'working'));
  const t = [...run.org.tickets.values()].find((x) => x.status === 'working');
  org.override(run.id, t.id, 'reject', 'wrong approach');
  await until(() => run.status !== 'running');
  assert.equal(t.status, 'rejected');
  assert.equal(t.attempts.length, 1);
  rmSync(dir, { recursive: true, force: true });
});

test('a conversational message is answered directly: no plan, no workstreams, no cycle used', async () => {
  const { swarm, org, events } = setup();
  const run = org.start({ goal: 'hi' });
  await until(() => run.status !== 'running');
  assert.deepEqual(events.filter((e) => e.kind === 'agent.start' && e.runId === run.id).map((e) => e.id.replace(/\d+$/, '')), ['desk'], 'only the director reads it; nothing is planned');
  assert.equal(run.status, 'done');
  assert.equal(run.org.streams.length, 0, 'no workstreams for a greeting');
  assert.equal(run.org.cycle, 0, 'no cycle used');
  assert.ok(!events.some((e) => e.kind === 'org.stream'), 'nothing was planned');
  const replies = run.org.chat.filter((c) => c.from === 'director');
  assert.equal(replies.length, 1);
  assert.ok(!replies[0].plan?.length, 'the answer carries no plan');
  // a follow-up that asks for work then plans as usual
  org.say(run.id, 'make the kernel faster');
  await until(() => run.org.streams.length > 0, 60000);
  swarm.stop(run.id);
});

test('default team: Antigravity orchestrates, Claude and Codex work and review; roles stay in their families', async () => {
  const { org, events } = setup();
  const r = normalizeRoster();
  assert.deepEqual(r.roles.director.harnesses, ['antigravity']);
  assert.deepEqual(r.roles.lead.harnesses, ['antigravity']);
  for (const w of ['researcher', 'engineer', 'reviewer']) assert.deepEqual(r.roles[w].harnesses, ['claude', 'codex']);
  const run = org.start({ goal: 'make the kernel faster', size: 'quick' });
  assert.equal(run.org.roster.limits.workstreams, 1, 'quick size caps the plan');
  await until(() => run.status !== 'running', 90000);
  const starts = events.filter((e) => e.kind === 'agent.assign' && e.runId === run.id);
  const byId = (p) => starts.filter((e) => p.test(e.agentId));
  assert.ok(byId(/^plan/).every((e) => e.harness === 'antigravity'), 'the director runs on Antigravity');
  assert.ok(byId(/^lead\./).every((e) => e.harness === 'antigravity'), 'leads run on Antigravity');
  assert.ok(byId(/^T\d+\.[ar]\d/).length && byId(/^T\d+\.[ar]\d/).every((e) => ['claude', 'codex'].includes(e.harness)), 'workers and reviewers run on Claude or Codex');
});

test('team changes asked for in chat apply to new agents, with per-harness models', () => {
  const { org } = setup();
  const run = org.start({ goal: 'x' });
  assert.ok(org.applyTeam(run, { reviewer: { harnesses: ['claude'], models: { claude: 'opus' } }, director: { models: { antigravity: 'gemini-pro-orchestrator' } } }));
  assert.deepEqual(run.org.roster.roles.reviewer.harnesses, ['claude']);
  assert.equal(run.org.roster.roles.reviewer.models.claude, 'opus');
  assert.equal(org.currentRoster().roles.director.models.antigravity, 'gemini-pro-orchestrator', 'saved for later chats too');
  assert.ok(!org.applyTeam(run, { nobody: { harnesses: ['x'] } }), 'unknown roles change nothing');
  assert.equal(normalizeRoster({ roles: { engineer: { models: { codex: 'bad model; rm -rf' } } } }).roles.engineer.models.codex, undefined, 'model names are validated');
  assert.ok(org.applyTeam(run, { engineer: { efforts: { codex: 'high', claude: 'xhigh' } } }));
  assert.deepEqual(run.org.roster.roles.engineer.efforts, { codex: 'high', claude: 'xhigh' });
  assert.equal(normalizeRoster({ roles: { engineer: { efforts: { codex: 'turbo' } } } }).roles.engineer.efforts.codex, undefined, 'unknown effort levels are dropped');
  org.swarm.stop(run.id);
});

test('a question is answered by the director directly, not planned', async () => {
  const { org, events } = setup();
  const run = org.start({ goal: 'what is this workspace?' });
  await until(() => run.status !== 'running');
  const started = events.filter((e) => e.kind === 'agent.start' && e.runId === run.id).map((e) => e.id);
  assert.deepEqual(started.map((id) => id.replace(/\d+$/, '')), ['desk']);
  assert.match(run.org.chat.at(-1).text, /softmax kernel/);
  assert.ok(events.filter((e) => e.kind === 'agent.assign' && e.runId === run.id).every((e) => e.harness === 'antigravity'), 'the director (agy) reads it');
  assert.equal(run.org.streams.length, 0);
});

test('conversational remarks that are not questions also get the quick desk, not a plan', async () => {
  const { org, events } = setup();
  const run = org.start({ goal: 'that is cool, who are you' });
  await until(() => run.status !== 'running');
  assert.ok(events.some((e) => e.kind === 'agent.start' && e.runId === run.id && /^desk/.test(e.id)));
  assert.ok(!events.some((e) => e.kind === 'agent.start' && e.runId === run.id && /^plan/.test(e.id)), 'no planning');
});

test('conversation that is not a question is answered too; work goes on to planning', async () => {
  const { swarm, org, events } = setup();
  const run = org.start({ goal: 'that is cool, who are you' });
  await until(() => run.status !== 'running');
  assert.ok(!events.some((e) => e.kind === 'agent.start' && e.runId === run.id && /^plan/.test(e.id)), 'no planning');
  const run2 = org.start({ goal: 'make the kernel faster' });
  await until(() => events.some((e) => e.kind === 'agent.start' && e.runId === run2.id && /^plan/.test(e.id)), 60000);
  swarm.stop(run2.id);
});

test('chats can be renamed, pinned and deleted; names and pins survive a restart', async () => {
  const { existsSync, readFileSync } = await import('node:fs');
  const { swarm, org, events } = setup();
  const run = org.start({ goal: 'hi' });
  await until(() => run.status !== 'running');
  swarm.updateMeta(run.id, { title: 'Greeting test' });
  swarm.updateMeta(run.id, { pinned: true });
  const meta = JSON.parse(readFileSync(join(run.root, 'meta.json'), 'utf8'));
  assert.equal(meta.title, 'Greeting test'); assert.equal(meta.pinned, true); assert.equal(meta.task, 'hi', 'the goal is kept');
  assert.ok(events.some((e) => e.kind === 'run.meta' && e.title === 'Greeting test' && e.pinned));
  // a fresh server over the same workspace restores the name and pin
  const swarm2 = new Swarm({ pool: swarm.pool, emit: () => {}, settings: { ...swarm.settings } });
  swarm2.restore(20);
  const back = [...swarm2.runs.values()].find((r) => r.root === run.root);
  assert.equal(back.title, 'Greeting test'); assert.equal(back.pinned, true);
  swarm.updateMeta(run.id, { title: null });
  assert.equal(JSON.parse(readFileSync(join(run.root, 'meta.json'), 'utf8')).title, undefined, 'clearing the name falls back to the goal');
  swarm.remove(run.id);
  assert.ok(!existsSync(run.root), 'the folder is gone');
  assert.ok(!swarm.runs.has(run.id));
  assert.ok(events.some((e) => e.kind === 'run.remove' && e.runId === run.id));
  assert.throws(() => swarm.remove(run.id), /No such chat/);
});

test('when a role\'s harness runs out of quota, its work continues on the others and you are told', async () => {
  const { org, pool, events } = setup();
  for (const a of pool.list().filter((x) => x.harness === 'antigravity')) pool.markLimited(a, Date.now() + 3600_000);
  assert.ok(pool.list().filter((x) => x.harness === 'antigravity').every((a) => a.enabled !== false), 'a limited account stays in use and comes back after its reset');
  const run = org.start({ goal: 'make the kernel faster', size: 'quick' });
  await until(() => events.some((e) => e.kind === 'agent.assign' && e.runId === run.id && /^plan/.test(e.agentId)), 30000);
  const dir = events.filter((e) => e.kind === 'agent.assign' && e.runId === run.id && /^(desk|plan)/.test(e.agentId));
  assert.ok(dir.length && dir.every((e) => e.harness !== 'antigravity'), 'the director ran on another harness');
  assert.ok(run.org.chat.some((c) => c.from === 'director' && /antigravity is out of quota/.test(c.text)), 'the user is told once');
  assert.equal(run.org.chat.filter((c) => /antigravity is out of quota/.test(c.text) && /director/.test(c.text)).length, 1);
  org.swarm.stop(run.id);
});

test('an interrupted chat resumes at ticket level: accepted work stays, no new plan', async () => {
  const { org, events } = setup();
  // simulated reviews are random: a run can end with nothing accepted while other work is open, so try again then
  const midway = (r) => { const ts = [...(r.org?.tickets.values() ?? [])]; return ts.some((t) => t.status === 'accepted') && ts.some((t) => !['accepted', 'rejected', 'dropped', 'failed', 'blocked'].includes(t.status)); };
  let run;
  for (let i = 0; i < 6 && !(run && midway(run)); i++) {
    run = org.start({ goal: 'make the kernel faster', size: 'quick' });
    await until(() => midway(run) || run.status !== 'running', 90000);
  }
  assert.ok(midway(run), 'a run got midway');
  const accepted = [...run.org.tickets.values()].filter((t) => t.status === 'accepted').map((t) => t.id);
  // a crash: work stops mid-flight, the server comes back, the run is marked interrupted and rebuilt from disk
  run.abort.abort();
  await until(() => run.status !== 'running');
  run.status = 'interrupted';
  delete run.org;
  const plansBefore = events.filter((e) => e.kind === 'agent.start' && e.runId === run.id && /^plan/.test(e.id)).length;
  assert.ok(org.resumable(run));
  org.resume(run.id);
  await until(() => run.status !== 'running', 90000);
  assert.equal(run.status, 'done');
  assert.equal(events.filter((e) => e.kind === 'agent.start' && e.runId === run.id && /^plan/.test(e.id)).length, plansBefore, 'no re-planning');
  for (const id of accepted) assert.equal(run.org.tickets.get(id).status, 'accepted', `${id} stays accepted`);
  assert.ok([...run.org.tickets.values()].every((t) => ['accepted', 'rejected', 'dropped', 'failed', 'blocked'].includes(t.status)), 'every ticket is settled');
});

test('with worktrees, each ticket works in its own copy and only accepted work reaches the workspace', async () => {
  const { dir, swarm, org } = setup();
  const g = (...a) => execFileSync('git', ['-C', dir, ...a], { stdio: 'pipe', env: { ...process.env, GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@t', GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@t' } });
  writeFileSync(join(dir, 'README.md'), 'demo\n'); g('init', '-q'); g('add', '-A'); g('commit', '-qm', 'init');
  swarm.settings.mockWorktrees = true;
  process.env.RATCHET_HOME ??= mkdtempSync(join(tmpdir(), 'ratchet-home-'));
  const run = org.start({ goal: 'make the kernel faster', size: 'quick' });
  await until(() => run.status !== 'running', 120000);
  const ts = [...run.org.tickets.values()];
  const accepted = ts.filter((t) => t.status === 'accepted');
  assert.ok(accepted.length, 'some ticket was accepted');
  for (const t of accepted) assert.ok(existsSync(join(dir, 'work', `${t.id}.txt`)), `${t.id} merged into the workspace`);
  for (const t of ts.filter((x) => x.status !== 'accepted')) assert.ok(!existsSync(join(dir, 'work', `${t.id}.txt`)), `${t.id} was not merged`);
  assert.ok(ts.every((t) => !t.tree), 'every worktree is cleaned up');
  assert.equal(execFileSync('git', ['-C', dir, 'worktree', 'list'], { encoding: 'utf8' }).trim().split('\n').length, 1);
});

test('a review fails closed: a criterion marked met without an anchor is not an acceptance', async () => {
  const { gateReview: g, INFRA_RE } = await import('../src/org.mjs');
  const loose = g({ verdict: 'accept', score: 9, criteria: [{ n: 1, met: true, note: 'looks fine' }] }, 1);
  assert.equal(loose.verdict, 'revise');
  assert.match(loose.feedback, /without a checkable anchor/);
  const anchored = g({ verdict: 'accept', score: 9, criteria: [{ n: 1, met: true, note: 'checked', anchor: 'src/kernel.py:42' }] }, 1);
  assert.equal(anchored.verdict, 'accept');
  assert.equal(g({ verdict: 'accept', criteria: [{ n: 1, met: true, anchor: 'ran `pytest -q` -> 12 passed' }] }, 1).verdict, 'accept');
  // failures of the machinery, not of the idea
  assert.ok(INFRA_RE.test('timed out after 30 min'));
  assert.ok(INFRA_RE.test('429 Too Many Requests'));
  assert.ok(!INFRA_RE.test('the tests fail: expected 3, got 4'));
});

test('stopping a chat pauses its in-flight tickets, and Resume carries on from there', async () => {
  const { org } = setup();
  const run = org.start({ goal: 'make the kernel faster', size: 'quick' });
  await until(() => [...run.org.tickets.values()].some((t) => ['working', 'review', 'rework'].includes(t.status)), 90000);
  org.swarm.stop(run.id);
  await until(() => run.status === 'stopped' && [...run.org.tickets.values()].every((t) => !['working', 'review', 'rework'].includes(t.status)));
  assert.ok([...run.org.tickets.values()].some((t) => t.status === 'paused'));
  assert.ok(run.org.streams.every((s) => !['active', 'planning', 'review'].includes(s.status)));
  org.resume(run.id);
  await until(() => run.status !== 'running', 90000);
  assert.equal(run.status, 'done');
  assert.ok([...run.org.tickets.values()].every((t) => t.status !== 'paused'));
});

test('writing to a stopped chat with unfinished tickets resumes them instead of planning again', async () => {
  const { org, events } = setup();
  const run = org.start({ goal: 'make the kernel faster', size: 'quick' });
  await until(() => [...run.org.tickets.values()].some((t) => ['working', 'review', 'rework'].includes(t.status)), 90000);
  org.swarm.stop(run.id);
  await until(() => run.status === 'stopped' && ![...run.org.tickets.values()].some((t) => ['working', 'review', 'rework'].includes(t.status)));
  const plans = () => events.filter((e) => e.kind === 'agent.start' && e.runId === run.id && /^plan/.test(e.id)).length;
  const before = plans();
  assert.deepEqual(org.say(run.id, 'continue'), { resumed: true });
  await until(() => run.status !== 'running', 90000);
  assert.equal(plans(), before, 'no new plan');
  assert.equal(run.org.cycle, 1);
});

test('a question to a stopped chat is answered and does not restart the work', async () => {
  const { org } = setup();
  const run = org.start({ goal: 'make the kernel faster', size: 'quick' });
  await until(() => [...run.org.tickets.values()].some((t) => ['working', 'review', 'rework'].includes(t.status)), 90000);
  org.swarm.stop(run.id);
  await until(() => run.status === 'stopped' && ![...run.org.tickets.values()].some((t) => ['working', 'review', 'rework'].includes(t.status)));
  const n = run.org.chat.length;
  assert.deepEqual(org.say(run.id, 'whats the status?'), { replied: true }, 'a status question is answered at once, without an agent');
  assert.equal(run.org.chat.length, n + 2);
  assert.equal(run.status, 'stopped', 'still stopped');
  assert.match(run.org.chat.at(-1).text, /accepted/);
  assert.ok(org.resumable(run), 'the work is still there to continue');
  assert.deepEqual(org.say(run.id, 'continue'), { resumed: true });
  org.swarm.stop(run.id);
});

test('a message while the team works gets the director\'s reply even when every slot is busy', async () => {
  const { org, swarm } = setup();
  swarm.settings.slots = 1;
  const run = org.start({ goal: 'make the kernel faster', size: 'quick' });
  await until(() => [...run.agents.values()].filter((a) => a.status !== 'done').length >= 2 || [...run.org.tickets.values()].some((t) => t.status === 'working'), 90000);
  const n = run.org.chat.length;
  org.say(run.id, 'how is it going?');
  await until(() => run.org.chat.slice(n).some((c) => c.from === 'director'), 30000);
  swarm.stop(run.id);
});

test('Ratchet shutting down leaves running chats interrupted, not stopped', async () => {
  const { org, swarm } = setup();
  const run = org.start({ goal: 'make the kernel faster', size: 'quick' });
  await until(() => run.org.tickets.size > 0, 90000);
  swarm.shuttingDown = true;
  swarm.end(run, 'stopped');
  run.abort.abort();
  assert.equal(run.status, 'interrupted');
});

test('the director checks in while the team works, and moves on an agent that only waits', async () => {
  const { org, swarm, dir } = setup();
  swarm.settings.checkinMin = 0.001; swarm.settings.waitMaxMin = 0.0005;
  org.saveRoster({ limits: { workstreams: 1, tickets: 1, rework: 0, waves: 1, cycles: 1, parallel: 1 } });
  const run = org.start({ goal: 'make softmax faster', mode: 'research' });
  // a worker that has only been sleeping on an outside job
  await until(() => [...run.agents.values()].some((a) => a.running && a.account && a.kick));
  const a = [...run.agents.values()].find((x) => x.running && x.account && x.kick);
  a.said = 'Waiting for the GPU to free up.'; a.saidAt = Date.now(); a.waitFrom = Date.now() - 60000;
  await until(() => run.org.chat.some((c) => c.checkin) || run.status !== 'running', 90000);
  await until(() => run.status !== 'running', 90000);
  assert.ok(run.org.chat.some((c) => c.checkin), 'a check-in was posted');
  rmSync(dir, { recursive: true, force: true });
});

test('a restart restores a chat by its latest end, not its first', () => {
  const { dir, swarm } = setup();
  const root = join(dir, '.ratchet', 'runs', 'x-r1');
  execFileSync('mkdir', ['-p', root]);
  writeFileSync(join(root, 'meta.json'), JSON.stringify({ id: 'r1', task: 'g', kind: 'org', mode: 'research', started: 1 }));
  const ev = [{ kind: 'run.start', runId: 'r1', task: 'g' }, { kind: 'run.end', runId: 'r1', status: 'stopped' }, { kind: 'org.reopen', runId: 'r1' }, { kind: 'run.end', runId: 'r1', status: 'interrupted' }];
  writeFileSync(join(root, 'events.jsonl'), ev.map((e) => JSON.stringify({ ...e, t: Date.now() })).join('\n') + '\n');
  swarm.restore(8);
  assert.equal(swarm.runs.get('r1')?.status, 'interrupted');
});

test('the director briefs in plain words and keeps the target and the best result', async () => {
  const { org, swarm, dir } = setup();
  swarm.settings.checkinMin = 0.001; swarm.settings.mockBriefs = true;
  org.saveRoster({ limits: { workstreams: 1, tickets: 1, rework: 0, waves: 1, cycles: 1, parallel: 1 } });
  const run = org.start({ goal: 'make softmax faster', mode: 'research' });
  await until(() => run.org.chat.some((c) => c.brief) || run.status !== 'running', 90000);
  await until(() => run.status !== 'running', 90000);
  const b = run.org.chat.find((c) => c.brief);
  assert.ok(b, 'a briefing was posted');
  assert.doesNotMatch(b.text, /```/, 'no JSON in the briefing');
  assert.equal(b.parts.where.length > 0, true);
  assert.equal(run.org.ledger.milestones.length, 3);
  assert.deepEqual(run.org.ledger.ruledOut, ['Unrolling the inner loop']);
  const asks = run.org.chat.filter((c) => c.needs);
  assert.equal(asks.length, 1, 'a question is asked once, however many briefings');
  assert.equal(run.org.target.best.value, 30.1);
  assert.match(org.liveState(run), /Target: softmax latency/);
  rmSync(dir, { recursive: true, force: true });
});

test('small, clear work takes the express lane: one worker and a cross-family review, no planning or lead', async () => {
  const { org, dir } = setup();
  org.saveRoster({ roles: { director: { accounts: ['claude-1'] }, reviewer: { accounts: ['codex-1', 'antigravity-1'] } }, limits: { workstreams: 2, tickets: 3, rework: 1, waves: 1, cycles: 1, parallel: 3 } });
  const run = org.start({ goal: 'fix the off-by-one in the softmax loop', mode: 'build' });
  await until(() => run.status !== 'running');
  assert.ok(['done', 'failed'].includes(run.status), run.status);
  const ids = [...run.agents.keys()];
  assert.ok(!ids.some((id) => /^(plan|lead\.|report)/.test(id)), `no planning, lead or report agents: ${ids.join(' ')}`);
  const tickets = [...run.org.tickets.values()];
  assert.equal(tickets.length, 1);
  for (const a of tickets[0].attempts) if (a.review) assert.notEqual(a.review.harness, a.harness, 'still reviewed by another model family');
  assert.ok(run.org.chat.some((c) => c.report && c.express));
  rmSync(dir, { recursive: true, force: true });
});

test('everyday messages act at once: status is answered from what is known, pause stops now and resumes when asked', async () => {
  const { org, dir } = setup();
  org.saveRoster({ roles: { director: { accounts: ['claude-1'] }, reviewer: { accounts: ['codex-1', 'antigravity-1'] } }, limits: { workstreams: 2, tickets: 3, rework: 1, waves: 1, cycles: 1, parallel: 3 } });
  const run = org.start({ goal: 'make softmax faster', mode: 'research' });
  await until(() => run.org.tickets.size > 0 && [...run.agents.values()].some((a) => a.running));
  const before = run.org.chat.length; const agents = run.agents.size;
  org.say(run.id, 'status');
  assert.equal(run.org.chat.length, before + 2, 'the status reply is there at once');
  assert.match(run.org.chat.at(-1).text, /working|accepted/);
  assert.equal(run.agents.size, agents, 'no agent was started to answer');
  const t0 = Date.now();
  org.say(run.id, 'pause for 2 seconds');
  await until(() => run.status !== 'running', 15000);
  assert.ok(Date.now() - t0 < 12000, 'paused within seconds');
  assert.match(run.org.chat.find((c) => /^Pausing now/.test(c.text))?.text ?? '', /2 s/);
  await until(() => run.status === 'running', 20000);
  org.say(run.id, 'stop');
  await until(() => run.status !== 'running', 15000);
  rmSync(dir, { recursive: true, force: true });
});

test('after a restart a cut-off chat asks before carrying on; Continue picks it up, Keep paused leaves it', async () => {
  const { org } = setup();
  const run = org.start({ goal: 'make the kernel faster', size: 'quick' });
  await until(() => [...run.org.tickets.values()].some((t) => ['working', 'review', 'rework'].includes(t.status)), 90000);
  run.abort.abort();
  await until(() => run.status !== 'running');
  run.status = 'interrupted';
  delete run.org;
  assert.ok(org.resumable(run));
  org.offerResume(run);
  org.offerResume(run); // a second restart does not ask twice
  const asks = run.org.chat.filter((c) => c.needs && /Ratchet restarted/.test(c.needs.question));
  assert.equal(asks.length, 1);
  assert.deepEqual(asks[0].needs.options, ['Continue', 'Keep paused']);
  assert.equal(run.status, 'interrupted', 'nothing runs until you say so');
  org.say(run.id, `Keep paused (re: ${asks[0].needs.question})`);
  assert.equal(run.status, 'interrupted');
  assert.match(run.org.chat.at(-1).text, /stays paused/);
  assert.deepEqual(org.say(run.id, `Continue (re: ${asks[0].needs.question})`), { resumed: true });
  assert.equal(run.status, 'running');
  org.swarm.stop(run.id);
  await until(() => run.status !== 'running', 20000);
});

test('git as the user: a repo is made with big data left out, accepted work is committed in your name with no co-authors, and pushed', async () => {
  const wt = await import('../src/worktree.mjs');
  const dir = mkdtempSync(join(tmpdir(), 'ratchet-git-'));
  const remote = mkdtempSync(join(tmpdir(), 'ratchet-remote-'));
  execFileSync('git', ['init', '-q', '--bare', remote]);
  writeFileSync(join(dir, 'a.py'), 'print(1)\n');
  mkdirSync(join(dir, 'data'));
  writeFileSync(join(dir, 'data', 'big.bin'), Buffer.alloc(6 * 1024 * 1024));
  const env = { ...process.env, GIT_CONFIG_GLOBAL: join(dir, '..', `gc-${Date.now()}`) };
  writeFileSync(env.GIT_CONFIG_GLOBAL, '[user]\n\tname = Test Person\n\temail = test@example.com\n');
  const old = process.env.GIT_CONFIG_GLOBAL; process.env.GIT_CONFIG_GLOBAL = env.GIT_CONFIG_GLOBAL;
  try {
    const r = wt.initRepo(dir);
    assert.ok(r.ok, r.error);
    assert.ok(wt.isRepo(dir));
    const tracked = execFileSync('git', ['-C', dir, 'ls-files'], { encoding: 'utf8' });
    assert.match(tracked, /a\.py/); assert.doesNotMatch(tracked, /big\.bin/, 'big data stays out of git');
    assert.match(readFileSync(join(dir, '.gitignore'), 'utf8'), /data\/big\.bin|\/data/);
    execFileSync('git', ['-C', dir, 'remote', 'add', 'origin', remote]);
    writeFileSync(join(dir, 'a.py'), 'print(2)\n');
    const c = wt.commitWork({ dir: realpathSync(dir), env: {}, shadow: false }, ['a.py'], 'Make it print 2\n\nCo-Authored-By: Claude <noreply@anthropic.com>\n🤖 Generated with Claude Code');
    assert.ok(c.ok, c.error);
    const log = execFileSync('git', ['-C', dir, 'log', '-1', '--format=%an <%ae>%n%B'], { encoding: 'utf8' });
    assert.match(log, /^Test Person <test@example\.com>/);
    assert.doesNotMatch(log, /Co-Authored|Generated with|Claude/i);
    const p = wt.pushWork(dir);
    assert.ok(p.ok, p.error);
    assert.match(execFileSync('git', ['-C', remote, 'log', '--oneline', 'main'], { encoding: 'utf8' }), /Make it print 2/);
  } finally {
    if (old === undefined) delete process.env.GIT_CONFIG_GLOBAL; else process.env.GIT_CONFIG_GLOBAL = old;
    rmSync(dir, { recursive: true, force: true }); rmSync(remote, { recursive: true, force: true });
  }
});

test('your call on an unfinished task: accept takes it as soon as it is handed in, stop ends its agent now', async () => {
  const { org } = setup();
  process.env.RATCHET_MOCK_SLOW = '3';
  try {
    const run = org.start({ goal: 'make the kernel faster', size: 'quick' });
    await until(() => [...run.org.tickets.values()].filter((t) => t.status === 'working').length >= 1, 90000);
    const [a, b] = [...run.org.tickets.values()].filter((t) => t.status === 'working');
    org.override(run.id, a.id, 'accept');
    assert.notEqual(a.status, 'accepted', 'not accepted before it is handed in');
    await until(() => a.status === 'accepted' || run.status !== 'running', 90000);
    assert.equal(a.status, 'accepted');
    assert.ok(!a.attempts.at(-1).review, 'no review was waited for');
    if (b && b.status === 'working') {
      org.override(run.id, b.id, 'reject');
      await until(() => ![...run.agents.values()].some((x) => x.running && x.id.startsWith(`${b.id}.`)), 15000);
      assert.equal(b.status, 'rejected');
    }
    org.swarm.stop(run.id);
    await until(() => run.status !== 'running', 20000);
  } finally { delete process.env.RATCHET_MOCK_SLOW; }
});

test('merging accepted work: two tasks that changed different lines of one file both land; the same lines are left for integration', async () => {
  const wt = await import('../src/worktree.mjs');
  const dir = mkdtempSync(join(tmpdir(), 'ratchet-merge-'));
  const lines = Array.from({ length: 30 }, (_, i) => `line ${i}`);
  writeFileSync(join(dir, 'a.txt'), `${lines.join('\n')}\n`);
  const repo = wt.repoFor(dir);
  const t1 = wt.open(repo, `m1-${Date.now()}`); const t2 = wt.open(repo, `m2-${Date.now()}`); const t3 = wt.open(repo, `m3-${Date.now()}`);
  try {
    writeFileSync(join(t1.path, 'a.txt'), `${lines.map((l, i) => (i === 2 ? 'first task' : l)).join('\n')}\n`);
    writeFileSync(join(t2.path, 'a.txt'), `${lines.map((l, i) => (i === 25 ? 'second task' : l)).join('\n')}\n`);
    writeFileSync(join(t3.path, 'a.txt'), `${lines.map((l, i) => (i === 2 ? 'third task' : l)).join('\n')}\n`);
    writeFileSync(join(t2.path, 'new.txt'), 'new file\n');
    assert.ok((await wt.merge(repo, t1)).ok);
    const m2 = await wt.merge(repo, t2);
    assert.ok(m2.ok, m2.conflict);
    const now = readFileSync(join(dir, 'a.txt'), 'utf8');
    assert.match(now, /first task/); assert.match(now, /second task/);
    assert.equal(readFileSync(join(dir, 'new.txt'), 'utf8'), 'new file\n');
    const m3 = await wt.merge(repo, t3);
    assert.equal(m3.ok, false); assert.deepEqual(m3.conflicts, ['a.txt']);
    assert.match(readFileSync(join(dir, 'a.txt'), 'utf8'), /first task/, 'nothing half-written on a conflict');
  } finally { for (const t of [t1, t2, t3]) wt.close(repo, t.path); rmSync(dir, { recursive: true, force: true }); }
});

test('a chat keeps its own folder when Ratchet switches to another one', async () => {
  const { org, swarm, dir } = setup();
  const run = org.start({ goal: 'make the kernel faster', size: 'quick' });
  const other = mkdtempSync(join(tmpdir(), 'ratchet-other-'));
  swarm.settings.dir = other;
  assert.equal(org.dirOf(run), dir);
  org.swarm.stop(run.id);
  await until(() => run.status !== 'running', 20000);
  rmSync(other, { recursive: true, force: true });
});

test('everyday phrases are understood at once: thanks, how long, what is left, cost, fewer agents, cancel it', async () => {
  const { org } = setup();
  const run = org.start({ goal: 'make softmax faster', mode: 'research' });
  await until(() => run.org.tickets.size > 0 && [...run.agents.values()].some((a) => a.running));
  const agents = run.agents.size;
  for (const [said, want] of [['thanks!', /On it/], ['how long will it take?', /minutes|hours|done|wrapping/], ["what's left?", /working|accepted/], ['how much has it cost?', /tokens/], ['too much cpu', /at most \d+ agent/]]) {
    org.say(run.id, said);
    assert.match(run.org.chat.at(-1).text, want, said);
  }
  assert.equal(run.agents.size, agents, 'no agent was started to answer');
  org.swarm.settings.maxAgents = 0;
  assert.deepEqual(org.say(run.id, 'cancel it'), { stopped: true });
  await until(() => run.status !== 'running', 15000);
});

test('a blocked task is not left stuck: an unblock task fixes what it is missing, then it carries on', async () => {
  const { org } = setup();
  org.saveRoster({ roles: { director: { accounts: ['claude-1'] }, reviewer: { accounts: ['codex-1', 'antigravity-1'] } }, limits: { workstreams: 1, tickets: 1, rework: 2, waves: 1, cycles: 1, parallel: 1 } });
  const run = org.start({ goal: 'fix the parser mockblock', size: 'quick' });
  await until(() => [...run.org.tickets.values()].some((t) => /^Unblock T\d+/.test(t.title)), 90000);
  const u = [...run.org.tickets.values()].find((t) => /^Unblock/.test(t.title));
  const blocked = run.org.tickets.get(u.unblocking);
  assert.ok(blocked, 'the unblock task names the ticket it frees');
  await until(() => TERM(u) && (TERM(blocked) || blocked.attempts.length >= 2), 120000);
  assert.ok(run.org.chat.some((c) => /is fixing that now/.test(c.text)), 'the chat says what is being done about it');
  org.swarm.stop(run.id);
  await until(() => run.status !== 'running', 20000);
});
const TERM = (t) => ['accepted', 'rejected', 'dropped', 'failed', 'blocked'].includes(t.status);

test('/btw: a side question is answered without reaching the agents or changing the work', async () => {
  const { org } = setup();
  const run = org.start({ goal: 'make softmax faster', mode: 'research' });
  await until(() => [...run.agents.values()].some((a) => a.running));
  const before = run.followups.length; const n = run.org.chat.length;
  assert.deepEqual(org.say(run.id, 'which model is the lead on?', { aside: true }), { replied: true, aside: true });
  assert.equal(run.followups.length, before, 'not forwarded to the agents');
  await until(() => run.org.chat.length >= n + 2, 30000);
  assert.equal(run.status, 'running');
  org.swarm.stop(run.id);
  await until(() => run.status !== 'running', 20000);
});
