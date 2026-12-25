/**
 * Org mode: the swarm run as an organisation.
 *
 *   you ⇄ director ── plans workstreams, talks to you, signs off each cycle
 *            └─ project lead (one per workstream) ── writes tickets with acceptance criteria,
 *                 │                                   reviews the workstream, adds follow-ups
 *                 └─ researcher / engineer ── work a ticket, submit evidence
 *                      └─ reviewer (another model family) ── accept · revise (rework) · reject
 *
 * Every hand-off is a message on the run's board (org.msg events), tickets move through a small
 * state machine (org.ticket events), and all of it is persisted in events.jsonl like any run.
 * Agents are started through Swarm.agent, so account failover, budgets and usage all apply.
 * Which accounts play which role is the roster in ~/.ratchet/org.json.
 *
 * Limits keep the hierarchy from cascading: a bounded number of workstreams, tickets per
 * workstream, rework attempts per ticket, follow-up waves per workstream and cycles per goal.
 */
import { basename, join } from 'node:path';
import { availableParallelism, totalmem } from 'node:os';
import * as wt from './worktree.mjs';
import { mkdirSync, readFileSync, writeFileSync, existsSync, renameSync, readdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { extractJson } from './swarm.mjs';
import { modeRules } from './modes.mjs';
import { HOME } from './accounts.mjs';
import { MODEL_ID } from './endpoints.mjs';

export const ROLES = {
  director: { label: 'Director', summary: 'Orchestrator. Owns your goal, splits it into workstreams, answers you and signs off.' },
  lead: { label: 'Project lead', summary: 'Turns a workstream into tickets with acceptance criteria, integrates results, asks for follow-ups.' },
  researcher: { label: 'Researcher', summary: 'Reads papers and code, runs experiments, reports claims with evidence.' },
  engineer: { label: 'Engineer', summary: 'Implements, tests and measures changes in the workspace.' },
  reviewer: { label: 'Reviewer', summary: 'QA from another model family. Checks each submission against its criteria: accept, rework or reject.' },
};
export const ROLE_IDS = Object.keys(ROLES);
const WORKER_ROLES = ['researcher', 'engineer'];

export const DEFAULT_ROSTER = {
  roles: {
    // Antigravity orchestrates (director and leads); Claude Code and Codex do and review the work
    director: { accounts: [], harnesses: ['antigravity'], harness: 'antigravity', models: {}, efforts: {}, subagents: 0 },
    lead: { accounts: [], harnesses: ['antigravity'], harness: 'antigravity', models: {}, efforts: {}, subagents: 0 },
    researcher: { accounts: [], harnesses: ['claude', 'codex'], harness: 'any', models: {}, efforts: {}, subagents: 2 },
    engineer: { accounts: [], harnesses: ['claude', 'codex'], harness: 'codex', models: {}, efforts: {}, subagents: 2 },
    reviewer: { accounts: [], harnesses: ['claude', 'codex'], harness: 'any', models: {}, efforts: {}, subagents: 0 },
  },
  limits: { workstreams: 4, tickets: 5, rework: 2, waves: 1, cycles: 1, parallel: 4 },
};
/** Per-chat effort presets over the team's limits (standard keeps the saved limits). */
export const SIZES = {
  quick: { workstreams: 1, tickets: 3, rework: 1, waves: 1, cycles: 1 },
  deep: { workstreams: 6, tickets: 8, rework: 3, waves: 2, cycles: 2 },
};
export const EFFORTS = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'];
/** Effort for an attempt: from the ticket's difficulty (or the role's setting), one level up per rework. */
export const EFFORT_LADDER = ['low', 'medium', 'high', 'xhigh'];
export function effortFor(difficulty, attempt, roleEffort) {
  const base = EFFORT_LADDER.indexOf(roleEffort) >= 0 ? EFFORT_LADDER.indexOf(roleEffort) : { low: 0, medium: 1, high: 2 }[difficulty] ?? 1;
  return EFFORT_LADDER[Math.min(EFFORT_LADDER.length - 1, base + Math.max(0, attempt - 1))];
}

/** What a stopped attempt left in the workspace, for the next attempt: the diff of the ticket's files and its notes. */
export function changesText(cwd, files, notesDir) {
  const out = [];
  try {
    if (files.length && existsSync(join(cwd, '.git'))) {
      const d = execFileSync('git', ['-C', cwd, 'diff', '--stat', '--', ...files], { encoding: 'utf8', timeout: 10000 }).trim();
      if (d) out.push(`Uncommitted changes to the ticket's files (git diff --stat):\n${d.slice(0, 2000)}`);
    }
  } catch { /* not a git workspace */ }
  try {
    const notes = readdirSync(notesDir).slice(0, 30);
    if (notes.length) out.push(`Files already in the ticket folder ${notesDir}: ${notes.join(', ')}`);
  } catch { /* none yet */ }
  return out.join('\n');
}

const LIMIT_MAX = { workstreams: 8, tickets: 12, rework: 5, waves: 3, cycles: 10, parallel: 16 };
const ROSTER_FILE = join(HOME, 'org.json');

const TERMINAL = new Set(['accepted', 'rejected', 'dropped', 'failed', 'blocked']);
const list = (v) => (Array.isArray(v) ? v : v ? [v] : []).map((x) => String(x).trim()).filter(Boolean);
const clip = (s, n) => { s = String(s ?? ''); return s.length > n ? `${s.slice(0, n)}…` : s; };

/** Merge a stored roster over the defaults and clamp everything to sane values. */
export function normalizeRoster(r = {}, accountIds = null) {
  const out = { roles: {}, limits: {} };
  for (const id of ROLE_IDS) {
    const d = DEFAULT_ROSTER.roles[id]; const g = r.roles?.[id] ?? {};
    out.roles[id] = {
      accounts: list(g.accounts).filter((a) => /^[\w.-]{1,64}$/.test(a) && (!accountIds || accountIds.includes(a))),
      harness: typeof g.harness === 'string' && /^[\w-]{1,32}$/.test(g.harness) ? g.harness : d.harness,
      // which harness families may play the role (empty = any); and the model to run on each
      harnesses: (g.harnesses === undefined ? d.harnesses : list(g.harnesses)).filter((h) => /^[\w-]{1,32}$/.test(h)).slice(0, 8),
      efforts: Object.fromEntries(Object.entries(g.efforts && typeof g.efforts === 'object' ? g.efforts : {}).filter(([h, e]) => /^[\w-]{1,32}$/.test(h) && EFFORTS.includes(e))),
      models: Object.fromEntries(Object.entries(g.models && typeof g.models === 'object' ? g.models : {}).filter(([h, m]) => /^[\w-]{1,32}$/.test(h) && typeof m === 'string' && MODEL_ID.test(m))),
      subagents: Math.max(0, Math.min(8, Math.floor(Number(g.subagents ?? d.subagents)) || 0)),
    };
  }
  for (const [k, d] of Object.entries(DEFAULT_ROSTER.limits)) {
    const v = Math.floor(Number(r.limits?.[k] ?? d));
    out.limits[k] = Number.isFinite(v) ? Math.max(k === 'rework' ? 0 : 1, Math.min(LIMIT_MAX[k], v)) : d;
  }
  return out;
}

export function loadRoster() {
  try { return normalizeRoster(JSON.parse(readFileSync(ROSTER_FILE, 'utf8'))); } catch { return normalizeRoster(); }
}

/** A reviewer verdict is only an accept if every criterion it scored was met. */
/** Something a reader can go and check: a path or file:line, a command, a URL, or a quoted number. */
export const ANCHOR_RE = /(https?:\/\/\S+|[\w./-]+\.[a-z]{1,6}(:\d+)?\b|`[^`]+`|\$ \S|\b(ran|running|pytest|npm|node|python3?|make|cargo|go test|bash|curl)\b|\d+(\.\d+)?\s*(%|ms|s|x|×)\b)/i;

/** Failures that say nothing about the ticket: limits, crashes, timeouts, kills. They do not use up an attempt. */
export const INFRA_RE = /\b(rate.?limit|429|quota|usage limit|timed out|timeout|stalled|connection|ECONN|ETIMEDOUT|EPIPE|socket|network|killed|SIGKILL|SIGTERM|exit (124|137|143)|overloaded|503|502|500 internal|no account|all accounts)\b/i;

export function gateReview(v, nCriteria) {
  if (!v || !['accept', 'revise', 'reject'].includes(v.verdict)) return { verdict: 'revise', score: 0, criteria: [], feedback: 'The review could not be read; resubmit with clearer evidence.' };
  const criteria = (Array.isArray(v.criteria) ? v.criteria : []).slice(0, 20).map((c, i) => ({ n: Number(c.n) || i + 1, met: c.met === true, note: clip(c.note, 400), anchor: clip(c.anchor ?? '', 400) }));
  const score = Math.max(0, Math.min(10, Number(v.score) || 0));
  let verdict = v.verdict;
  let feedback = clip(v.feedback, 3000);
  if (verdict === 'accept' && (criteria.some((c) => !c.met) || (nCriteria && criteria.length < nCriteria))) {
    verdict = 'revise';
    feedback = `${feedback}\n(Downgraded to rework: not every acceptance criterion was confirmed met.)`.trim();
  }
  // fail closed: an acceptance has to say where each criterion was checked, or it is not an acceptance
  const loose = criteria.filter((c) => c.met && !ANCHOR_RE.test(c.anchor || c.note || ''));
  if (verdict === 'accept' && loose.length) {
    verdict = 'revise';
    feedback = `${feedback}\n(Downgraded to rework: criteria ${loose.map((c) => c.n).join(', ')} were marked met without a checkable anchor (file:line, a command and its output, or a URL).)`.trim();
  }
  return { verdict, score, criteria, feedback };
}

class Gate {
  constructor(signal) { this.p = new Promise((r) => { this.resolve = r; signal.addEventListener('abort', () => r({ ok: false, aborted: true }), { once: true }); }); }
}

/** Where an agent's work ran: Colab, Kaggle, a remote machine, or this machine. */
function whereOf(rec) { return rec?.where ?? 'local'; }

/** Messages that only mean "go on": no need to ask the director what they want. */
// everyday messages that need no thinking: they act at once instead of waiting on an agent
const PAUSE = /^\s*(?:please\s+)?(pause|stop|halt|hold(?:\s+on)?|wait|freeze|hang on)\b(?:\s+(?:it|everything|all|the\s+(?:team|work|agents)|now|please|for\s+(?:a|an|\d+)\s*(?:sec(?:ond)?s?|min(?:ute)?s?|hours?|h|m)?))*[\s.!]*$/i;
const STATUS = /^\s*(?:(?:what'?s|whats)\s+the\s+)?(status|progress|update|where\s+are\s+we|how'?s\s+it\s+going|what'?s\s+happening|what\s+are\s+(?:they|you|the\s+agents)\s+doing)\b[\s?.!]*(?:now)?[\s?.!]*$/i;
/** "pause for 10 minutes" -> 600000; "pause" -> 0 */
export function pauseFor(text) {
  const m = /for\s+(a|an|\d+)\s*(sec(?:ond)?s?|min(?:ute)?s?|hours?|h|m)?/i.exec(text);
  if (!m) return 0;
  const n = /^an?$/i.test(m[1]) ? 1 : Number(m[1]);
  const u = (m[2] ?? 'min').toLowerCase();
  return n * (u.startsWith('s') ? 1000 : u.startsWith('h') ? 3600000 : 60000);
}
const GIT_INIT = /\b(create|make|init(?:iali[sz]e)?|set\s*up|start)\b.{0,20}\bgit\b.{0,12}\b(repo|repository)\b|^\s*git\s+init\b/i;
const GITHUB = /\b(github)\b.{0,30}\b(repo|repository|publish|push|put|upload)\b|\b(publish|push|put|upload)\b.{0,30}\b(to|on)\s+github\b/i;
const COMMIT = /^\s*(?:please\s+)?commit(?:\s+(?:it|this|that|everything|all|the\s+changes|now|and\s+push(?:\s+it)?))*[\s.!]*$/i;
const PUSH = /^\s*(?:please\s+)?push(?:\s+(?:it|this|that|everything|all|the\s+changes|now))*[\s.!]*$/i;
const GO_ON = /^\s*(continue|go on|resume|keep going|carry on|go ahead|proceed|yes,? continue|ok,? continue)\b[\s.!]*(\(re: .*\)\s*)?$/i;
const KEEP = /^\s*(keep (it )?paused|not now|leave it|later|no)\b[\s.!]*(\(re: .*\)\s*)?$/i;

/** The first sentence of an agent's words, without code or Markdown. */
function firstSentence(x) {
  const p = String(x ?? '').replace(/```[\s\S]*?```/g, ' ').replace(/[`*_#>]/g, '').replace(/\s+/g, ' ').trim();
  if (!p || /^[{[]/.test(p)) return '';
  const m = /^(.{15,260}?[.!?])(\s|$)/.exec(p);
  return m ? m[1] : p.slice(0, 260);
}

export class Org {
  constructor(swarm) {
    this.swarm = swarm;
    this.emit = (ev) => swarm.emit(ev);
    swarm.onNotice = (run, text) => { if (run.org) this.chat(run, 'director', text, { note: true }); };
  }

  get settings() { return this.swarm.settings; }

  roster() { return normalizeRoster(loadRoster(), this.swarm.pool.list().map((a) => a.id)); }

  saveRoster(r) {
    const clean = normalizeRoster(r, this.swarm.pool.list().map((a) => a.id));
    if (!this.settings.mock) {
      const tmp = `${ROSTER_FILE}.${process.pid}.tmp`;
      writeFileSync(tmp, JSON.stringify(clean, null, 2), { mode: 0o600 });
      renameSync(tmp, ROSTER_FILE);
    } else this.mockRoster = clean;
    this.emitRaw({ kind: 'org.roster', roster: clean });
    return clean;
  }

  emitRaw(ev) { this.swarm.emitRaw(ev); }

  currentRoster() { return this.settings.mock && this.mockRoster ? this.mockRoster : this.roster(); }

  /** Accounts that may play a role: the chosen accounts, else every account of the allowed harness families. */
  eligible(r, accts = this.swarm.pool.list().filter((a) => a.enabled !== false)) {
    if (r.accounts.length) return accts.filter((a) => r.accounts.includes(a.id));
    return r.harnesses?.length ? accts.filter((a) => r.harnesses.includes(a.harness)) : accts;
  }

  /** Apply team changes the user asked for in chat: {role: {harnesses?, model?: {harness: id}, harness?}}. */
  applyTeam(run, team) {
    if (!team || typeof team !== 'object') return false;
    const r = structuredClone(this.currentRoster());
    let changed = false;
    for (const [role, ch] of Object.entries(team)) {
      const cur = r.roles[role]; if (!cur || !ch || typeof ch !== 'object') continue;
      if (Array.isArray(ch.harnesses)) { cur.harnesses = ch.harnesses; cur.accounts = []; changed = true; }
      if (typeof ch.harness === 'string') { cur.harness = ch.harness; changed = true; }
      if (ch.efforts && typeof ch.efforts === 'object') { cur.efforts = { ...cur.efforts, ...ch.efforts }; changed = true; }
      const models = ch.models ?? ch.model;
      if (models && typeof models === 'object') { cur.models = { ...cur.models, ...models }; changed = true; }
    }
    if (!changed) return false;
    const saved = this.saveRoster(r);
    if (run?.org) run.org.roster = saved; // agents started from now on use it
    return true;
  }

  /** Tell the user, once per role and harness, that work moved off a harness that ran out. */
  spilled(run, role, from, to) {
    const text = `${from} is out of quota or unavailable, so ${ROLES[role].label.toLowerCase()} work continues on ${to.join(' and ')} until it resets.`;
    if (!run.notices?.has(`spill|${role}|${from}`)) this.msg(run, { from: 'system', to: role, kind: 'note', text });
    this.swarm.notice(run, `spill|${role}|${from}`, text);
  }

  /** Who is on the team, for prompts: role -> accounts (harness). */
  teamText(roster) {
    const accts = this.swarm.pool.list().filter((a) => a.enabled !== false);
    return ROLE_IDS.map((id) => {
      const r = roster.roles[id];
      const who = this.eligible(r, accts).map((a) => `${a.id} (${a.harness}${r.models[a.harness] ? `, ${r.models[a.harness]}` : ''})`);
      return `- ${ROLES[id].label}: ${who.length ? who.join(', ') : 'none available'}`;
    }).join('\n');
  }

  // ---------- board ----------
  msg(run, m) {
    const o = run.org;
    const msg = { id: `m${++o.mseq}`, t: Date.now(), ...m, text: clip(m.text, 4000) };
    this.emit({ kind: 'org.msg', runId: run.id, msg });
    return msg;
  }

  chat(run, from, text, extra = {}) {
    const entry = { id: `c${++run.org.cseq}`, t: Date.now(), from, text: String(text ?? ''), ...extra };
    run.org.chat.push(entry);
    this.emit({ kind: 'org.chat', runId: run.id, entry });
    return entry;
  }

  status(run, phase, text) {
    run.org.phase = phase;
    this.emit({ kind: 'org.status', runId: run.id, phase, text: text ?? null, cycle: run.org.cycle });
  }

  setTicket(run, t, patch = {}) {
    Object.assign(t, patch, { updated: Date.now() });
    this.emit({ kind: 'org.ticket', runId: run.id, ticket: t });
    this.persist(run);
  }

  setStream(run, s, patch = {}) {
    Object.assign(s, patch);
    this.emit({ kind: 'org.stream', runId: run.id, stream: s });
    this.persist(run);
  }

  persist(run) {
    try { writeFileSync(join(run.root, 'org.json'), JSON.stringify({ goal: run.org.goal, target: run.org.target ?? null, ledger: run.org.ledger ?? null, cycle: run.org.cycle, streams: run.org.streams, tickets: [...run.org.tickets.values()] }, null, 2)); } catch { /* best effort */ }
  }

  /** Start one agent in a role: restricted to the role's accounts, falling back to any account. */
  async call(run, role, spec) {
    const roster = run.org.roster;
    const r = roster.roles[role];
    let pref = r.harness || 'any';
    let strict = false;
    if (spec.avoidHarness) {
      const alt = this.swarm.other(spec.avoidHarness, r.accounts.length || r.harnesses?.length ? this.eligible(r, this.swarm.pool.list()).map((a) => a.id) : null);
      // reviewers must come from another model family whenever one exists; it is the point of the review
      if (alt !== 'any') { pref = alt; strict = role === 'reviewer'; }
    }
    const sub = r.subagents > 0 ? `\nYou may use your harness's own sub-agents (for example Claude Code's Task tool) for up to ${r.subagents} parallel sub-tasks when that clearly speeds the work up; you stay responsible for the result.` : '';
    const base = { ...spec, role, pref, strict, prompt: `${spec.prompt}${sub}` };
    const allowIds = r.accounts.length || r.harnesses?.length ? this.eligible(r, this.swarm.pool.list()).map((a) => a.id) : null;
    // a ticket may ask for more effort or a stronger model on rework; the role's settings fill in the rest
    base.models = { ...r.models, ...(spec.models ?? {}) }; base.efforts = { ...r.efforts, ...(spec.efforts ?? {}) };
    // when the role's own harnesses run out of quota, the work continues on the others (and the user is told once)
    base.spill = true;
    base.onSpill = (from, to) => this.spilled(run, role, from, to);
    let res = allowIds?.length ? await this.swarm.agent(run, { ...base, allow: allowIds }) : { ok: false, error: 'no eligible account for this role' };
    if (!allowIds) res = await this.swarm.agent(run, { ...base, allow: null });
    if (!res.ok && allowIds && /no other signed-in account|not found|not in use|no accounts registered|no eligible/.test(res.error ?? '') && !run.abort.signal.aborted) {
      this.msg(run, { from: 'system', to: role, kind: 'note', text: `No ${ROLES[role].label.toLowerCase()} account from the roster was usable (${res.error}); using any signed-in account.` });
      res = await this.swarm.agent(run, { ...base, id: `${spec.id}~`, allow: null });
    }
    return res;
  }

  // ---------- public API ----------
  /** Rough size of a chat before it starts: agents from the limits, cost from this workspace's past chats. */
  estimate(size = 'standard') {
    const L = { ...this.currentRoster().limits, ...(SIZES[size] ?? {}) };
    const W = L.workstreams; const T = L.tickets;
    const agents = Math.round(2 + W * (2 + T * 2 * (1 + 0.6 * Math.min(1, L.rework))) + 1) * Math.max(1, Math.min(L.cycles, 2));
    let per = 0.25; let n = 0; let cost = 0;
    try {
      const base = join(this.settings.dir, '.ratchet', 'runs');
      for (const f of readdirSync(base).sort().slice(-30)) {
        try {
          const m = JSON.parse(readFileSync(join(base, f, 'meta.json'), 'utf8'));
          if (m.kind !== 'org') continue;
          const ev = readFileSync(join(base, f, 'events.jsonl'), 'utf8');
          const starts = (ev.match(/"kind":"agent.start"/g) ?? []).length;
          const last = [...ev.matchAll(/"runCost":([\d.]+)/g)].at(-1);
          if (starts && last) { n += starts; cost += Number(last[1]); }
        } catch { /* skip */ }
      }
      if (n >= 10 && cost > 0) per = cost / n;
    } catch { /* no history */ }
    return { agents, cost: +(agents * per).toFixed(2), perAgent: +per.toFixed(3), fromHistory: n >= 10 };
  }

  start({ goal, mode = 'research', independence = 'full', size = 'standard', budget = 0 }) {
    goal = String(goal ?? '').trim();
    if (!goal) throw new Error('Describe the goal first.');
    if (!this.swarm.pool.list().length) throw new Error('No accounts registered (try: account add claude).');
    const run = this.swarm.newRun(goal, 'org', null, mode);
    this.init(run, goal, independence === 'plan' ? 'plan' : 'full');
    if (SIZES[size]) run.org.roster = { ...run.org.roster, limits: { ...run.org.roster.limits, ...SIZES[size] } };
    run.org.size = SIZES[size] ? size : 'standard';
    if (Number(budget) > 0) run.costBudget = run.costBudget0 = Math.min(10000, Number(budget));
    this.emit({ kind: 'org.start', runId: run.id, goal, mode: run.mode, independence: run.org.independence, roster: run.org.roster });
    this.chat(run, 'user', goal);
    this.launch(run);
    return run;
  }

  init(run, goal, independence, prior = {}) {
    run.org = {
      goal, independence, roster: this.currentRoster(), streams: prior.streams ?? [], tickets: prior.tickets ?? new Map(),
      chat: prior.chat ?? [], reports: prior.reports ?? [], target: prior.target ?? null, ledger: prior.ledger ?? null, cycle: prior.cycle ?? 0, tseq: prior.tseq ?? 0, mseq: prior.mseq ?? 0, cseq: prior.cseq ?? 0, sseq: prior.sseq ?? 0, chats: 0, gate: null,
    };
    run.followups ??= [];
  }

  launch(run) {
    const watch = this.watch(run);
    this.drive(run).catch((e) => {
      this.chat(run, 'director', `The run stopped on an error: ${e.message}`, { error: true });
      this.swarm.end(run, 'failed', e.message);
    }).finally(() => { clearInterval(watch); this.pause(run); this.sweep(run); });
  }

  /**
   * The director watches the team while it works: every few minutes a short check-in in the chat says what each
   * agent is doing in its own latest words, and an agent stuck waiting on outside capacity is told to move on.
   */
  watch(run) {
    const every = (this.settings.checkinMin ?? 10) * 60000;
    let last = Date.now() - Math.max(0, every - 120000); let lastSig = ''; // the first briefing about two minutes in
    const tick = () => {
      try {
        if (run.abort.signal.aborted || run.status !== 'running') return;
        const now = Date.now();
        const all = [...run.agents.values()].filter((a) => a.running);
        const live = all.filter((a) => a.account);
        const queued = all.filter((a) => !a.account && now - (a.t0 ?? now) > 10 * 60000);
        // nobody can work: every account is busy or out of quota, or nothing is running at all; say so once per stretch
        if (!live.length) {
          const idleFor = now - Math.max(last, ...all.map((a) => a.t0 ?? 0));
          if (now - last >= every && (queued.length || (!all.length && idleFor > 5 * 60000))) {
            last = now;
            const out = this.swarm.pool.list().filter((x) => x.limitedUntil && x.limitedUntil > now).map((x) => `${x.id} until ${new Date(x.limitedUntil).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`);
            this.chat(run, 'director', queued.length ? `Check-in: ${queued.length} agent${queued.length === 1 ? ' is' : 's are'} waiting for a free account.${out.length ? ` Out of quota: ${out.join(', ')}.` : ' Every account allowed for these roles is busy.'} Add an account or widen the roles in Team to unblock them.` : 'Check-in: nothing has been running for a while; the team is between steps.', { note: true, checkin: true });
          }
          return;
        }
        // an agent that has done nothing but wait on something outside for half an hour is handed on, once
        const waitMax = (this.settings.waitMaxMin ?? 30) * 60000;
        for (const a of live) {
          if (a.waitFrom && now - a.waitFrom > waitMax && !a.nudged && a.kick) {
            a.nudged = true;
            const mins = Math.round((now - a.waitFrom) / 60000);
            try { this.swarm.kick(run.id, a.id, `the director stopped it after ${mins} min of only waiting on an outside job; do not wait for it again: carry on with what can run now (a smaller run, the CPU, a subsample) and report what could not run`); } catch { /* finished meanwhile */ }
            this.chat(run, 'director', `${this.agentName(run, a)} had only been waiting on an outside job for ${mins} min, so I told it to stop waiting and carry on with what can run now.`, { note: true, checkin: true });
          }
        }
        const sig = live.map((a) => `${a.id}:${a.saidAt ?? 0}`).join('|');
        if (now - last < every || (sig === lastSig && now - last < every * 3)) return;
        last = now; lastSig = sig;
        if (!this.settings.mock || this.settings.mockBriefs) {
          if (run.org.briefing) return;
          run.org.briefing = true;
          this.brief(run).then((ok) => { if (!ok) this.checkin(run, live, queued); }).catch(() => this.checkin(run, live, queued)).finally(() => { run.org.briefing = false; });
          return;
        }
        this.checkin(run, live, queued);
      } catch { /* a check-in never breaks the run */ }
    };
    return setInterval(tick, Math.min(60000, every / 2));
  }

  /** The plain check-in, when no briefing could be written. */
  checkin(run, live, queued) {
    try {
        const now = Date.now();
        const O = run.org; const ts = [...O.tickets.values()].filter((t) => t.cycle === O.cycle);
        const acc = ts.filter((t) => t.status === 'accepted').length;
        const lines = live.slice(0, 10).map((a) => {
          const mins = Math.max(1, Math.round((now - (a.t0 ?? now)) / 60000));
          const words = firstSentence(a.said);
          const wait = a.waitFrom && now - a.waitFrom > 5 * 60000 ? ` Waiting on an outside job for ${Math.round((now - a.waitFrom) / 60000)} min.` : '';
          const quiet = now - (a.lastAt ?? now) > 10 * 60000 ? ` Quiet for ${Math.round((now - a.lastAt) / 60000)} min.` : '';
          return `- **${this.agentName(run, a)}** (${a.account.replace(/~$/, '')}, ${mins} min): ${words || 'working, nothing said yet.'}${wait}${quiet}`;
        });
        const waiting = ts.filter((t) => t.status === 'waiting').length;
        this.chat(run, 'director', `Check-in: ${live.length} working, ${acc}/${ts.length} accepted this cycle${waiting ? `, ${waiting} waiting on others` : ''}${queued.length ? `, ${queued.length} waiting for a free account` : ''}.\n${lines.join('\n')}${live.length > 10 ? `\n- and ${live.length - 10} more` : ''}`, { note: true, checkin: true });
    } catch { /* never breaks the run */ }
  }

  /** The number the goal is about, when there is one: { metric, goal, start, better }. */
  setTarget(run, t) {
    if (!t || typeof t !== 'object') return;
    const num = (x) => (x === null || x === '' || !Number.isFinite(Number(x)) ? null : Number(x));
    const target = { metric: clip(t.metric, 160) || 'score', goal: num(t.goal), start: num(t.start), better: t.better === 'lower' ? 'lower' : 'higher', best: t.best && num(t.best.value) !== null ? { value: num(t.best.value), ticket: clip(t.best.ticket, 12), note: clip(t.best.note, 200) } : run.org.target?.best ?? null };
    if (target.goal === null && target.start === null && !target.best) return;
    run.org.target = target;
    this.emit({ kind: 'org.target', runId: run.id, target });
  }

  /** What the team is doing right now, for the director's briefings and answers. */
  liveState(run) {
    const now = Date.now();
    const live = [...run.agents.values()].filter((a) => a.running);
    const O = run.org;
    const results = [...O.tickets.values()].flatMap((t) => (t.attempts ?? []).flatMap((a) => (a.results ?? []).map((x) => `${t.id} (${t.status}) ${x.what}: ${x.metric} = ${x.value}${x.baseline !== null ? ` (baseline ${x.baseline})` : ''} on ${x.where}`))).slice(-30);
    const lines = live.map((a) => {
      const mins = Math.round((now - (a.t0 ?? now)) / 60000);
      const wait = a.waitFrom ? `, only waiting for ${Math.round((now - a.waitFrom) / 60000)} min` : '';
      return `- ${this.agentName(run, a)} [${a.id}] on ${a.account ?? 'no account yet'}, runs ${whereOf(a) === 'local' ? 'on this machine' : `on ${whereOf(a)}`}, ${mins} min${wait}. Last said: ${firstSentence(a.said) || 'nothing yet'} Last command: ${clip(a.cmd ?? 'none', 160)}`;
    });
    const tg = O.target;
    return `${tg ? `Target: ${tg.metric}: ${tg.start ?? '?'} now, ${tg.goal ?? '?'} wanted (${tg.better} is better)${tg.best ? `; best so far ${tg.best.value} (${tg.best.ticket}${tg.best.note ? `, ${tg.best.note}` : ''})` : ''}.\n` : ''}Agents running now (${live.length}):\n${lines.join('\n') || '- none'}\n${results.length ? `Measured results so far:\n${results.join('\n')}\n` : ''}`;
  }

  /** The director's briefing: where things stand, what is being tried and where, what is stuck, what comes next. */
  async brief(run) {
    const n = (run.org.briefs = (run.org.briefs ?? 0) + 1);
    const L = run.org.ledger;
    const res = await this.call(run, 'director', {
      id: `brief${n}`, title: 'Briefing', parent: 'director', priority: true,
      prompt: `[[ROLE:org-brief]]\nYou are the lead, watching your team work on the user's goal. The user cannot follow the agents' raw logs; keep them informed in plain words.\nGoal: ${clip(run.org.goal, 2000)}\n\nWorkstreams:\n${run.org.streams.filter((s) => s.cycle === run.org.cycle).map((s) => `${s.id} ${s.title} (${s.status}): ${clip(s.objective, 300)}`).join('\n')}\n\nTicket ledger:\n${this.ledger(run)}\n\n${this.liveState(run)}\n${L ? `Your previous ledger:\n${JSON.stringify({ milestones: L.milestones, known: L.known, ruledOut: L.ruledOut, open: L.open })}\n` : ''}${(run.org.chat ?? []).filter((c) => c.needs && !c.answered).length ? `Questions already waiting for the user (do not ask them again):\n${run.org.chat.filter((c) => c.needs && !c.answered).map((c) => `- ${c.needs.question}`).join('\n')}\n` : ''}\nUpdate your ledger and write a briefing. Plain words only: no ticket ids, file names or jargon the user did not use; at most 8 words per milestone title; one short sentence per briefing part.\n- milestones: 3 to 6 steps that together reach the goal, in order, each done | working | blocked | todo, with one line of detail and, for working or blocked ones, one line on whether it is making progress or going in circles and why.\n- known: what is established; ruledOut: ideas tested that did not hold up; open: questions still open (at most 4 each).\n- needs: only decisions that need the user (a login, money, compute, a choice between directions), each with 2 or 3 short options; else [].\n- target: if the goal is a number to move, {"metric","goal","start","better":"higher|lower","best":{"value","ticket","note"}}; else null.\nReply with ONLY:\n\`\`\`json\n{"brief":{"where":"","running":"","stuck":"","next":""},"milestones":[{"title":"","state":"working","detail":"","why":""}],"known":[],"ruledOut":[],"open":[],"needs":[{"question":"","options":["",""]}],"target":null}\n\`\`\``,
    });
    if (!res.ok) return false;
    const j = extractJson(res.text);
    if (!j) {
      const text = res.text.replace(/```[\s\S]*?```/g, '').trim();
      if (!text) return false;
      this.chat(run, 'director', text, { note: true, brief: true });
      return true;
    }
    if (j.target) this.setTarget(run, j.target);
    this.setLedger(run, j);
    const b = j.brief && typeof j.brief === 'object' ? { where: clip(j.brief.where, 400), running: clip(j.brief.running, 400), stuck: clip(j.brief.stuck, 400), next: clip(j.brief.next, 400) } : null;
    if (b && Object.values(b).some(Boolean)) {
      const text = [['Where we stand', b.where], ['Running now', b.running], ['Stuck', b.stuck], ['Next', b.next]].filter(([, v]) => v).map(([k, v]) => `**${k}:** ${v}`).join('\n\n');
      this.chat(run, 'director', text, { note: true, brief: true, parts: b });
    }
    for (const q of Array.isArray(j.needs) ? j.needs.slice(0, 2) : []) this.ask(run, q);
    return true;
  }

  /** The lead's ledger: milestones toward the goal, what is known, ruled out and open. */
  setLedger(run, j) {
    const arr = (x, n = 4) => (Array.isArray(x) ? x : []).map((v) => clip(String(v ?? ''), 200)).filter(Boolean).slice(0, n);
    const milestones = (Array.isArray(j.milestones) ? j.milestones : []).slice(0, 8).map((m) => ({
      title: clip(m?.title, 120), state: ['done', 'working', 'blocked', 'todo'].includes(m?.state) ? m.state : 'todo', detail: clip(m?.detail, 240), why: clip(m?.why, 240),
    })).filter((m) => m.title);
    const prev = run.org.ledger ?? {};
    const ledger = { milestones: milestones.length ? milestones : prev.milestones ?? [], known: j.known ? arr(j.known) : prev.known ?? [], ruledOut: j.ruledOut ? arr(j.ruledOut, 6) : prev.ruledOut ?? [], open: j.open ? arr(j.open) : prev.open ?? [], t: Date.now() };
    run.org.ledger = ledger;
    this.emit({ kind: 'org.ledger', runId: run.id, ledger });
  }

  /** A decision only the user can make, asked once: a question with a few answers to pick from. */
  ask(run, q) {
    const question = clip(q?.question, 400);
    if (!question) return;
    const key = question.toLowerCase().replace(/\W+/g, ' ').slice(0, 60);
    if (run.org.chat.some((c) => c.needs && !c.answered && c.needs.question.toLowerCase().replace(/\W+/g, ' ').slice(0, 60) === key)) return;
    const options = (Array.isArray(q.options) ? q.options : []).map((o) => clip(String(o ?? ''), 80)).filter(Boolean).slice(0, 3);
    this.chat(run, 'director', question, { needs: { question, options } });
  }

  agentName(run, a) {
    const t = /^T\d+/.test(a.id) ? run.org.tickets.get(a.id.split('.')[0]) : null;
    if (/\.r\d+$/.test(a.id)) return `Reviewer of ${t?.title ?? a.title}`;
    if (/^lead\./.test(a.id)) return `Lead: ${a.title}`;
    if (t) return `${t.role === 'engineer' ? 'Engineer' : 'Researcher'} on ${t.title}`;
    return a.title ?? a.id;
  }

  /** A user message. While running: forwarded to every later agent and answered by the director. After: starts another cycle. */
  say(runId, text) {
    const run = this.swarm.runs.get(runId);
    if (!run || run.kind !== 'org') throw new Error('No such organisation run.');
    text = String(text ?? '').trim();
    if (!text) throw new Error('Empty message.');
    if (text.length > 10000) throw new Error('Messages must be 10,000 characters or fewer.');
    if (!run.org) this.revive(run);
    for (const c of run.org.chat) if (c.needs) c.answered = true; // anything you say answers the open questions
    if (GITHUB.test(text) || GIT_INIT.test(text) || COMMIT.test(text) || PUSH.test(text)) { this.chat(run, 'user', text); this.gitDo(run, text); return { replied: true }; }
    if (STATUS.test(text)) { this.chat(run, 'user', text); this.chat(run, 'director', this.quickStatus(run)); return { replied: true }; }
    if (PAUSE.test(text)) {
      this.chat(run, 'user', text);
      if (run.status !== 'running') { this.chat(run, 'director', 'It is already paused. Say "continue" when you want the team back on it.'); return { replied: true }; }
      const ms = pauseFor(text); const live = [...run.agents.values()].filter((a) => a.running).length;
      this.chat(run, 'director', `Pausing now${live ? `: stopping ${live} agent${live > 1 ? 's' : ''}` : ''}. Accepted work stays${ms ? `; I will pick it up again in ${ms >= 3600000 ? `${+(ms / 3600000).toFixed(1)} h` : ms >= 60000 ? `${Math.round(ms / 60000)} min` : `${Math.round(ms / 1000)} s`}` : '; say "continue" to pick it up'}.`, { note: true });
      this.halt(run);
      if (ms) { clearTimeout(run.org.wake); run.org.wake = setTimeout(() => { if (run.status !== 'running') { this.chat(run, 'director', 'Picking it up again, as you asked.', { note: true }); this.carryOn(run, 'continue', 'continue'); } }, ms); run.org.wake.unref?.(); }
      return { paused: true };
    }
    if (run.status !== 'running') {
      // a paused or finished chat: a plain "continue" goes straight on; anything else the director reads first,
      // so a question is answered instead of restarting the work
      this.chat(run, 'user', text);
      if (GO_ON.test(text)) { clearTimeout(run.org.wake); return this.carryOn(run, text, 'continue'); }
      if (KEEP.test(text)) { this.chat(run, 'director', 'Okay, it stays paused. Say "continue" whenever you want the team back on it.'); return { replied: true }; }
      if (run.org.triaging) return { queued: true };
      run.org.triaging = true;
      this.triage(run, text).then((action) => { run.org.triaging = false; if (action !== 'answer') this.carryOn(run, text, action); })
        .catch((e) => { run.org.triaging = false; this.chat(run, 'director', `I could not read that just now (${e.message}). Say "continue" to carry on with the work.`, { error: true }); });
      return { triage: true };
    }
    this.chat(run, 'user', text);
    if (run.org.gate) { run.org.gate.resolve({ ok: false, note: text }); return { revision: true }; }
    run.followups.push(text);
    this.emit({ kind: 'run.instruction', runId: run.id, text });
    this.reply(run, text).catch((e) => this.chat(run, 'director', `I could not answer just now (${e.message}).`, { error: true }));
    return { replied: true };
  }

  /** After a restart cut this chat off: ask before carrying on (once; a second restart does not ask twice). */
  offerResume(run) {
    if (!run.org) this.revive(run);
    const O = run.org;
    const open = [...O.tickets.values()].filter((t) => ['paused', 'working', 'rework', 'review', 'queued', 'waiting'].includes(t.status)).length;
    this.pause(run);
    this.ask(run, { question: `Ratchet restarted while the team was working on this${open ? ` (${open} task${open > 1 ? 's' : ''} unfinished)` : ''}. Continue where it stopped?`, options: ['Continue', 'Keep paused'] });
    this.persist(run);
  }

  /**
   * Git chores done directly, as you (no agent, nobody else named in the history): make the workspace a repository,
   * commit what is there, push it, or publish it as a private GitHub repository.
   */
  gitDo(run, text) {
    const dir = this.settings.dir; const say = (x) => this.chat(run, 'director', x);
    const fresh = () => { this._repo = null; };
    if (GIT_INIT.test(text) || GITHUB.test(text)) {
      const r = wt.initRepo(dir); fresh();
      if (!r.ok) return say(`I could not make it a git repository: ${r.error}`);
      if (!r.existed) say(`It is a git repository now, with a first commit${r.sha ? ` (${r.sha}, ${r.files} files)` : ''} in your name.${r.ignored?.length ? ` Left out as too big for git: ${r.ignored.slice(0, 6).join(', ')}${r.ignored.length > 6 ? ` and ${r.ignored.length - 6} more` : ''} (in .gitignore).` : ''} From now on every accepted task is committed as you${this.settings.push !== false ? ' and pushed when there is a remote' : ''}.`);
      else if (!GITHUB.test(text)) say('It is already a git repository. Accepted tasks are committed in your name as they land.');
      if (GITHUB.test(text)) {
        const g = wt.publishGithub(dir, basename(dir));
        say(g.ok ? `Published as a private GitHub repository${g.url ? `: ${g.url}` : ''}. Accepted work is pushed there as it lands.` : `I could not publish it on GitHub: ${g.error}`);
      }
      return;
    }
    if (COMMIT.test(text)) {
      if (!wt.isRepo(dir)) return say('This folder is not a git repository yet. Say "create a git repo" and I will make one.');
      const c = wt.commitAll(dir, `${(run.title || run.org.goal || 'Work').split('\n')[0].slice(0, 72)}`);
      say(c.ok ? `Committed ${c.sha} (${c.files} files) in your name.` : c.skipped ? 'Nothing to commit: everything is already in.' : `The commit failed: ${c.error}`);
      if (!/push/i.test(text) || !c.ok) return;
    }
    if (!wt.isRepo(dir)) return say('This folder is not a git repository yet. Say "create a git repo" and I will make one.');
    const p = wt.pushWork(dir);
    say(p.ok ? `Pushed to ${p.to}.` : p.skipped === 'no remote' ? 'There is no remote to push to. Say "publish it on GitHub" for a private repository, or add one with  git remote add origin <url>.' : `The push failed: ${p.error}`);
  }

  /** Stop the team now and show it at once; if anything still hangs after 10 s, the chat is marked paused anyway. */
  halt(run) {
    this.status(run, 'stopping', 'Pausing…');
    this.swarm.stop(run.id);
    setTimeout(() => { if (run.status === 'running') { this.swarm.end(run, 'stopped', 'paused'); this.pause(run); } }, 10000).unref?.();
  }

  /** Where things stand, from what is already known: no agent needed, so it is instant. */
  quickStatus(run) {
    const O = run.org; const now = Date.now();
    const ts = [...O.tickets.values()].filter((t) => t.cycle === O.cycle);
    const acc = ts.filter((t) => t.status === 'accepted').length;
    const live = [...run.agents.values()].filter((a) => a.running);
    const tg = O.target;
    const out = [];
    out.push(run.status === 'running' ? `**${live.length} working**, ${acc} of ${ts.length} tasks accepted this cycle.` : `**${run.status === 'done' ? 'Finished' : 'Paused'}**, ${acc} of ${ts.length} tasks accepted.`);
    if (tg && (tg.best || tg.start != null)) out.push(`${tg.metric}: ${tg.best?.value ?? tg.start}${tg.goal != null ? ` (target ${tg.goal})` : ''}.`);
    const ms = O.ledger?.milestones ?? [];
    if (ms.length) out.push(ms.map((m) => `- ${m.state === 'done' ? '✓' : m.state === 'blocked' ? '▲' : m.state === 'working' ? '…' : '·'} ${m.title}${m.detail ? `: ${m.detail}` : ''}`).join('\n'));
    if (live.length) out.push(live.slice(0, 8).map((a) => `- **${this.agentName(run, a)}** (${whereOf(a) === 'local' ? 'this machine' : whereOf(a)}, ${Math.max(1, Math.round((now - (a.t0 ?? now)) / 60000))} min): ${firstSentence(a.said) || 'working, nothing said yet.'}${a.waitFrom && now - a.waitFrom > 5 * 60000 ? ` Waiting ${Math.round((now - a.waitFrom) / 60000)} min on an outside job.` : ''}`).join('\n') + (live.length > 8 ? `\n- and ${live.length - 8} more` : ''));
    const stuck = ts.filter((t) => ['blocked', 'failed', 'rejected'].includes(t.status));
    if (stuck.length) out.push(`Stuck: ${stuck.slice(0, 4).map((t) => `${t.title} (${t.status}${t.note ? `: ${clip(t.note, 120)}` : ''})`).join('; ')}.`);
    return out.join('\n\n');
  }

  /** The director reads a message to a chat that is not running: answer it, continue the unfinished work, or start new work. */
  async triage(run, text) {
    if (run.abort?.signal.aborted) run.abort = new AbortController();
    const n = ++run.org.chats;
    const can = this.resumable(run);
    const res = await this.call(run, 'director', {
      id: `chat${n || 1}`, title: 'Reply to you', parent: 'director', priority: true, efforts: { claude: 'low', codex: 'low', antigravity: 'low', opencode: 'low', gemini: 'low' }, 
      prompt: `[[ROLE:org-triage]]\nYou are the director of an AI organisation. The team is not working right now (the chat is ${run.status}${can ? ', with unfinished work it can pick up' : ''}). The user just wrote to you.\n${this.swarm.ctx(run)}\n\nCurrent state:\n${this.ledger(run)}\n\n${this.liveState(run)}\nUser: ${text}\n\nAnswer briefly, concretely and in plain words from the state above. Then choose what happens: "answer" if they only asked something or chatted (status, results, explanations); "continue" if they want the unfinished work to go on (as it stands, or with this as an extra instruction); "new_work" if they ask for something the current work does not cover.\nReply with ONLY:\n\`\`\`json\n{"reply":"...","action":"answer|continue|new_work"}\n\`\`\``,
    });
    const j = res.ok ? extractJson(res.text) : null;
    const action = ['answer', 'continue', 'new_work'].includes(j?.action) ? j.action : 'answer';
    this.chat(run, 'director', j?.reply ?? (res.ok ? res.text : `I could not answer just now (${res.error}). Say "continue" to carry on with the work.`));
    return action;
  }

  /** Go on after a message: resume the unfinished tickets, or start another cycle for new work. */
  carryOn(run, text, action) {
    if (run.status === 'running') return { running: true };
    if (action === 'continue' && this.resumable(run)) {
      run.followups.push(text);
      this.resume(run);
      return { resumed: true };
    }
    {
      run.abort = new AbortController();
      run.status = 'running';
      run.org.roster = this.currentRoster();
      run.org.goal = `${run.org.goal}\n\nFollow-up from the user: ${text}`;
      run.org.extraCycle = true;
      run.spawned = 0;
      this.supersede(run, run.org.cycle + 1);
      // a chat that stopped on its budget continues with the same budget again on top of what it spent
      if (run.costBudget && (run.usage?.cost ?? 0) >= run.costBudget) run.costBudget = +((run.usage?.cost ?? 0) + (run.costBudget0 ?? run.costBudget)).toFixed(2);
      this.emit({ kind: 'org.reopen', runId: run.id });
      this.launch(run);
      return { reopened: true };
    }
  }

  /** Unfinished tickets of cycles before `upTo` (default: the current one) will not be worked on again: drop them. */
  supersede(run, upTo = run.org.cycle) {
    const O = run.org;
    const old = new Set(O.streams.filter((s) => s.cycle < upTo).map((s) => s.id));
    for (const t of O.tickets.values()) if (old.has(t.stream) && !TERMINAL.has(t.status)) this.setTicket(run, t, { status: 'dropped', note: `superseded by cycle ${upTo}` });
    for (const s of O.streams) if (old.has(s.id) && !['complete', 'partial', 'failed'].includes(s.status)) this.setStream(run, s, { status: 'partial' });
  }

  /** Unfinished workstreams in the current cycle: a restart can pick them up where they stopped. */
  resumable(run) {
    if (!run.org) this.revive(run);
    const O = run.org;
    return O.cycle > 0 && O.streams.some((s) => s.cycle === O.cycle && !['complete', 'partial', 'failed'].includes(s.status));
  }

  /** Continue an interrupted chat at ticket level: accepted tickets stay, unfinished ones run again with their history. */
  resume(runId) {
    const run = typeof runId === 'string' ? this.swarm.runs.get(runId) : runId;
    if (!run || run.kind !== 'org') throw new Error('No such organisation run.');
    if (run.status === 'running') throw new Error('It is already running.');
    if (!this.resumable(run)) throw new Error('Nothing unfinished to resume; send a message to start another cycle.');
    run.abort = new AbortController();
    run.status = 'running';
    run.org.roster = this.currentRoster();
    run.org.resume = true;
    run.spawned = 0; // a resumed chat gets a fresh allowance of agents
    this.supersede(run);
    this.emit({ kind: 'org.reopen', runId: run.id, resumed: true });
    this.chat(run, 'director', 'Picking up where we stopped: accepted work stays, unfinished tickets continue.', { note: true });
    this.launch(run);
    return run;
  }

  async reply(run, text) {
    const n = ++run.org.chats;
    const res = await this.call(run, 'director', {
      id: `chat${n || 1}`, title: 'Reply to you', parent: 'director', priority: true, efforts: { claude: 'low', codex: 'low', antigravity: 'low', opencode: 'low', gemini: 'low' }, 
      prompt: `[[ROLE:org-chat]]\nYou are the director of an AI organisation working on the user's goal. The user just wrote to you while the team is working.\n${this.swarm.ctx(run)}\n\nCurrent state:\n${this.ledger(run)}\n\n${this.liveState(run)}\nUser: ${text}\n\nYou watch the team; the agents work on their own and cannot be asked directly, so answer for them: briefly, concretely and in plain words from the state above (what each line of work is doing, where it runs, what it measured, what is stuck). Do not start new work yourself. Their message is already forwarded to every agent that starts from now on; say how it changes the plan if it does. Set "stop" to true only if the user asks to stop. If they ask to change who plays a role or which model a harness runs, set "team" (e.g. {"reviewer":{"harnesses":["claude"],"models":{"claude":"opus"}}}); it applies to agents started from now on.\nReply with ONLY:\n\`\`\`json\n{"reply":"...","stop":false,"team":null}\n\`\`\``,
    });
    const j = res.ok ? extractJson(res.text) : null;
    if (j?.team) this.applyTeam(run, j.team);
    this.chat(run, 'director', j?.reply ?? (res.ok ? res.text : `I could not answer just now (${res.error}). Your message was forwarded to the team.`));
    if (j?.stop === true) this.swarm.stop(run.id);
  }

  /** Approve or send back the director's plan (independence = plan). */
  approve(runId, { ok, note = '' }) {
    const run = this.swarm.runs.get(runId);
    if (!run?.org?.gate) throw new Error('Nothing is waiting for approval.');
    if (note) this.chat(run, 'user', note);
    run.org.gate.resolve({ ok: !!ok, note: String(note ?? '') });
  }

  /** Human override of a ticket: accept it, or send it back for rework with a note. */
  override(runId, ticketId, action, note = '') {
    const run = this.swarm.runs.get(runId);
    const t = run?.org?.tickets.get(ticketId);
    if (!t) throw new Error('No such ticket.');
    if (!['accept', 'revise', 'reject'].includes(action)) throw new Error('Unknown action.');
    this.msg(run, { from: 'user', to: t.id, kind: 'decision', ticket: t.id, text: `${action}${note ? `: ${note}` : ''}` });
    const busy = ['working', 'rework', 'queued', 'waiting'].includes(t.status);
    if (action === 'accept' && busy && run.status === 'running') {
      // unfinished: take whatever it hands in, without waiting for a review
      t.userAccept = true;
      this.setTicket(run, t, { override: 'you accept it when it finishes' });
      this.chat(run, 'director', `${t.id} is still being worked on. I will accept it as soon as it finishes, without a review${t.tree ? ', and merge it' : ''}.`, { note: true });
      return;
    }
    if (action === 'reject' && busy) for (const a of run.agents.values()) if (a.running && (a.id === t.id || a.id.startsWith(`${t.id}.`) || a.id.startsWith(`${t.id}~`))) this.swarm.cancel(run, a.id);
    if (action === 'accept') {
      const idle = t.status !== 'working' && t.status !== 'rework' && t.status !== 'review';
      this.setTicket(run, t, { status: 'accepted', override: 'accepted by you' });
      if (idle && t.tree) this.settle(run, run.org.streams.find((s) => s.id === t.stream), t).catch(() => {}); // a settled ticket: merge its kept worktree now
      return;
    }
    if (action === 'reject') { this.setTicket(run, t, { status: 'rejected', override: 'rejected by you' }); return; }
    if (run.status !== 'running') throw new Error('The run has ended; send a chat message to start another cycle.');
    if (!TERMINAL.has(t.status)) { t.userNote = note; this.msg(run, { from: 'system', to: t.id, kind: 'note', ticket: t.id, text: 'Your note will be added to the next review.' }); return; }
    const stream = run.org.streams.find((s) => s.id === t.stream);
    t.extra = (t.extra ?? 0) + 1;
    t.userNote = note || 'Rework requested by the user.';
    this.setTicket(run, t, { status: 'queued', override: null });
    this.ticket(run, stream, t, t.userNote).catch(() => {});
  }

  /** Rebuild org state for a run restored from disk, so a chat message can continue it. */
  revive(run) {
    const prior = { chat: [], tickets: new Map(), streams: [], reports: [] };
    let goal = run.task;
    let independence = 'full';
    try {
      for (const line of readFileSync(join(run.root, 'events.jsonl'), 'utf8').trim().split('\n')) {
        const e = JSON.parse(line);
        if (e.kind === 'org.chat') prior.chat.push(e.entry);
        else if (e.kind === 'org.ticket') prior.tickets.set(e.ticket.id, e.ticket);
        else if (e.kind === 'org.stream') { const i = prior.streams.findIndex((s) => s.id === e.stream.id); if (i >= 0) prior.streams[i] = e.stream; else prior.streams.push(e.stream); }
        else if (e.kind === 'run.report') prior.reports.push(e.markdown);
        else if (e.kind === 'org.start') { goal = e.goal; independence = e.independence === 'plan' ? 'plan' : 'full'; }
        else if (e.kind === 'org.status' && e.cycle) prior.cycle = e.cycle;
        else if (e.kind === 'org.target') prior.target = e.target;
        else if (e.kind === 'org.ledger') prior.ledger = e.ledger;
      }
    } catch { /* nothing on disk */ }
    prior.chat.forEach((c, i) => { if (c.needs && prior.chat.slice(i + 1).some((x) => x.from === 'user')) c.answered = true; });
    prior.tseq = prior.tickets.size; prior.sseq = prior.streams.length; prior.cseq = prior.chat.length; prior.mseq = 100000;
    this.init(run, goal, independence, prior);
  }

  // ---------- the organisation at work ----------
  async drive(run) {
    const O = run.org;
    const signal = run.abort.signal;
    const { limits } = O.roster;
    const cycles = O.extraCycle ? O.cycle + 1 : limits.cycles;
    O.extraCycle = false;
    if (O.resume) {
      O.resume = false;
      const open = O.streams.filter((s) => s.cycle === O.cycle && !['complete', 'partial', 'failed'].includes(s.status));
      if (open.length) {
        this.status(run, 'working', `Resuming ${open.length} workstream${open.length > 1 ? 's' : ''}`);
        for (const s of open) s.resume = true;
        const all = O.streams.filter((s) => s.cycle === O.cycle);
        await Promise.all(open.map((s) => this.stream(run, s, all)));
        if (signal.aborted) return this.swarm.end(run, 'stopped');
        const verdict = await this.report(run, all);
        if (signal.aborted) return this.swarm.end(run, 'stopped');
        if (verdict === 'met' || O.cycle >= cycles) { this.status(run, 'done', null); return this.swarm.end(run, 'done'); }
      }
    }
    while (O.cycle < cycles) {
      O.cycle++;
      const plan = await this.plan(run);
      if (signal.aborted) return this.swarm.end(run, 'stopped');
      if (!plan) return this.swarm.end(run, 'failed', 'the director produced no plan');
      if (plan.express) { await this.express(run, plan.express); return; }
      if (plan.answer && !plan.workstreams.length) { O.cycle--; this.status(run, 'idle', 'Answered'); return this.swarm.end(run, 'done', 'answered'); } // conversation does not use up a cycle
      if (plan.done || !plan.workstreams.length) { this.status(run, 'done', 'The director judged the goal met.'); return this.swarm.end(run, 'done'); }

      this.status(run, 'working', `${plan.workstreams.length} workstream${plan.workstreams.length > 1 ? 's' : ''} under way`);
      const streams = plan.workstreams.map((w) => {
        const s = { id: `S${++O.sseq}`, cycle: O.cycle, title: clip(w.title || 'Workstream', 80), objective: clip(w.objective, 1500), kind: w.kind ?? 'analysis', acceptance: list(w.acceptance).slice(0, 8).map((x) => clip(x, 400)), brief: clip(w.brief, 3000), status: 'planning', summary: '' };
        O.streams.push(s);
        this.setStream(run, s);
        this.msg(run, { from: 'director', to: s.id, kind: 'brief', stream: s.id, text: `${s.title}: ${s.objective}\nAcceptance:\n${s.acceptance.map((a) => `- ${a}`).join('\n')}` });
        return s;
      });
      await Promise.all(streams.map((s) => this.stream(run, s, streams)));
      if (signal.aborted) return this.swarm.end(run, 'stopped');

      const verdict = await this.report(run, streams);
      if (signal.aborted) return this.swarm.end(run, 'stopped');
      if (verdict === 'met') break;
      if (O.cycle < cycles && O.independence === 'plan') {
        const ok = await this.checkpoint(run, { kind: 'continue', text: `Cycle ${O.cycle} ended with the goal ${verdict === 'partial' ? 'partly met' : 'not met'}. Start cycle ${O.cycle + 1}?` });
        if (!ok.ok) break;
      }
    }
    this.status(run, 'done', null);
    this.swarm.end(run, 'done');
  }

  async checkpoint(run, card) {
    const O = run.org;
    O.gate = new Gate(run.abort.signal);
    this.status(run, 'waiting', 'Waiting for your approval');
    this.emit({ kind: 'org.approval', runId: run.id, pending: true, card });
    const answer = await O.gate.p;
    O.gate = null;
    this.emit({ kind: 'org.approval', runId: run.id, pending: false, answer: { ok: answer.ok, note: answer.note ?? '' } });
    return answer;
  }

  /**
   * The director reads every new user message first, with a short prompt: conversation is answered on the spot,
   * and only work goes on to planning. Returns the reply, or null when the message needs the team.
   */
  async desk(run) {
    const O = run.org;
    this.status(run, 'planning', 'Reading your message');
    const res = await this.call(run, 'director', {
      id: `desk${++O.cseq}`, title: 'Read your message', parent: null, priority: true, efforts: { claude: 'low', codex: 'low', antigravity: 'low', opencode: 'low', gemini: 'low' }, 
      prompt: `[[ROLE:org-desk]]\nYou are the director of an AI organisation in this workspace (${this.settings.dir}). Read the user's latest message and decide: is it conversation, or work for the team?\nConversation: greetings, small talk, reactions, questions about you or the team, questions you can answer yourself with at most a quick look at a file or two (what is this workspace, where do things stand, what does X mean, what should we do next). Answer it yourself, briefly and naturally.\nWork: anything that needs changes, experiments, research with deliverables, reviews or a plan. Do not start it and do not plan it here; hand it on.\nSmall work: a change or check one person can finish in one sitting, clear enough to need no planning (fix this bug, add this flag, rename this, explain or verify one thing with a command, write one short file). Hand small work on as an express task with a brief, checkable acceptance criteria and the files it changes; everything bigger or open-ended goes to the team.\n\nConversation so far:\n${O.chat.slice(-8).map((c) => `${c.from}: ${clip(c.text, 800)}`).join('\n')}\n\nReply with ONLY:\n\`\`\`json\n{"work":false,"reply":"your answer"}\n\`\`\`\nor, for small work:\n\`\`\`json\n{"work":true,"express":{"title":"plain words, at most 8","role":"engineer|researcher","brief":"self-contained instructions","acceptance":["checkable criterion"],"deliverable":"","files":[]}}\n\`\`\`\nor, for anything bigger:\n\`\`\`json\n{"work":true}\n\`\`\``,
    });
    if (run.abort.signal.aborted || !res.ok) return null;
    const j = extractJson(res.text);
    if (j?.work === true && j.express && typeof j.express === 'object' && String(j.express.brief ?? '').trim()) return { express: j.express };
    return j && j.work !== true && String(j.reply ?? '').trim() ? String(j.reply).trim() : null;
  }

  async plan(run) {
    const O = run.org;
    if (!O.streams.filter((s) => s.cycle === O.cycle).length) {
      const quick = await this.desk(run);
      if (run.abort.signal.aborted) return null;
      if (quick?.express) return { express: quick.express, workstreams: [] };
      if (quick) { this.chat(run, 'director', quick); return { reply: quick, answer: true, done: false, workstreams: [] }; }
    }
    const { limits } = O.roster;
    let revision = '';
    for (let round = 1; round <= 4; round++) {
      this.status(run, 'planning', round === 1 && !O.streams.length ? 'Thinking' : 'The director is planning');
      const last = O.reports.at(-1);
      const id = `plan${O.cycle}${round > 1 ? `.${round}` : ''}`;
      const res = await this.call(run, 'director', {
        id, title: `Plan cycle ${O.cycle}`, parent: null,
        prompt: `[[ROLE:org-plan]]\nYou are the director (the orchestrator) of an AI organisation working in this workspace. You own the user's goal: split it into workstreams, each run by a project lead with researchers, engineers and reviewers, and sign off at the end. Do not do the work yourself; inspect the workspace only enough to plan well.\n${this.swarm.ctx(run)}\n\nYour team (role: accounts):\n${this.teamText(O.roster)}\n\nConversation with the user so far:\n${O.chat.slice(-12).map((c) => `${c.from}: ${clip(c.text, 1500)}`).join('\n')}\n\n${this.swarm.memory()}${last ? `This is cycle ${O.cycle}. The previous cycle's report:\n${clip(last, 6000)}\n\nDo not redo accepted work; close the gaps it names.\n\n` : ''}${revision ? `The user sent your previous plan back with this note; revise accordingly:\n${revision}\n\n` : ''}${modeRules(run.mode, 'plan')}Rules: 1 to ${limits.workstreams} workstreams with clear, non-overlapping boundaries (one is right for a small goal). Give each acceptance criteria a reviewer can check: a command and its expected output, a file that must exist, a number to beat, or a question answered with cited evidence. For open research include, across the workstreams, a literature line, an invention line (a new method, prototyped and measured) and a falsification line. For building include tests.\nFirst decide whether the latest user message needs the team at all. Greetings, small talk, and questions you can answer yourself by reading the workspace (what is this, where does it stand, what does X do, what should we do next) do NOT: answer them fully and directly in "reply" (as long as the answer needs, in plain prose, with no plan) and set "mode":"answer" with no workstreams. Only goals that need work done (changes, experiments, research with deliverables, reviews of code) get "mode":"work" and workstreams; when the request is ambiguous, answer and offer what the team could do.\nIf the user asks to change who plays which role or which model a harness runs (for example "use Codex as director", "reviewers on Claude opus"), set "team" to the change, e.g. {"director":{"harnesses":["codex"],"models":{"codex":"gpt-6.3-astra"},"efforts":{"codex":"high"}},"reviewer":{"models":{"claude":"opus"}}} (roles: director, lead, researcher, engineer, reviewer; harnesses: claude, codex, antigravity, opencode), confirm it in "reply", and use "mode":"answer" unless they also asked for work.\nFor work, start with a short message to the user (what you will do and why, 2-5 sentences). Then ONE JSON block:\n\`\`\`json\n{"mode":"answer|work","reply":"message to the user","team":null,"done":false,"target":null,"workstreams":[{"title":"short","objective":"what it must establish or deliver","kind":"research|build|experiment|analysis","acceptance":["checkable criterion"],"brief":"what the lead needs to know"}]}\n\`\`\`\nSet "done": true with no workstreams only if the goal is already met. When the goal is a number to move (a score, a latency, an accuracy), set "target" to {"metric":"what is measured and on what","goal":70,"start":49.03,"better":"higher|lower"} with the start taken from the workspace; otherwise leave it null.`,
      });
      if (run.abort.signal.aborted) return null;
      const j = res.ok ? extractJson(res.text) : null;
      if (!j) { this.chat(run, 'director', `I could not produce a plan: ${res.error ?? 'the reply had no plan in it'}.`, { error: true }); return null; }
      if (j.team && this.applyTeam(run, j.team)) this.msg(run, { from: 'director', to: 'team', kind: 'note', text: `Team changed: ${JSON.stringify(j.team)}` });
      const plan = { reply: String(j.reply ?? res.text.replace(/```[\s\S]*```/g, '').trim()), done: j.done === true, answer: j.mode === 'answer', workstreams: (Array.isArray(j.workstreams) ? j.workstreams : []).slice(0, limits.workstreams) };
      if (plan.answer && !plan.workstreams.length) { this.chat(run, 'director', plan.reply); return plan; } // a conversational turn: no plan, no approval
      this.setTarget(run, j.target);
      this.chat(run, 'director', plan.reply, { plan: plan.workstreams.map((w) => ({ title: w.title, objective: w.objective, kind: w.kind, acceptance: list(w.acceptance) })) });
      if (O.independence !== 'plan' || plan.done) return plan;
      const answer = await this.checkpoint(run, { kind: 'plan', text: 'Approve this plan, or reply with what to change.' });
      if (answer.aborted) return null;
      if (answer.ok) return plan;
      revision = answer.note || 'The user did not approve the plan; propose a different one.';
    }
    return null;
  }

  async stream(run, s, siblings) {
    const O = run.org;
    const { limits } = O.roster;
    const signal = run.abort.signal;
    const left = [...O.tickets.values()].filter((t) => t.stream === s.id);
    if (s.resume && left.length) {
      // resuming after a restart: keep accepted tickets, put the unfinished ones back in the queue (their attempts stay)
      s.resume = false;
      const open = left.filter((t) => !TERMINAL.has(t.status));
      for (const t of open) this.setTicket(run, t, { status: 'queued', note: t.attempts.length ? `resumed after ${t.attempts.length} attempt(s)` : 'resumed' });
      this.setStream(run, s, { status: 'active' });
      this.msg(run, { from: s.id, to: 'team', kind: 'plan', stream: s.id, text: `Resumed: ${left.length - open.length} ticket(s) already settled, ${open.length} back in the queue.` });
      return this.waves(run, s, open);
    }
    const others = siblings.filter((x) => x !== s).map((x) => `- ${x.title}: ${x.objective}`).join('\n');
    const leadId = `lead.${s.id}`;
    const res = await this.call(run, 'lead', {
      id: leadId, title: `Lead: ${s.title}`, parent: `plan${O.cycle}`,
      prompt: `[[ROLE:org-lead]]\nYou are the project lead for workstream ${s.id} "${s.title}" in an AI organisation. The director gave you:\nObjective: ${s.objective}\nAcceptance criteria for the workstream:\n${s.acceptance.map((a) => `- ${a}`).join('\n')}\nBrief: ${s.brief}\n${others ? `Other workstreams (do not overlap with them):\n${others}\n` : ''}\n${this.swarm.ctx(run)}\n\nYour team (role: accounts):\n${this.teamText(O.roster)}\n\n${modeRules(run.mode, 'plan')}Break the workstream into at most ${Math.min(limits.tickets, Math.max(1, this.capacity(run)))} tickets (that is how many agents can run at once right now: more would only queue). Each ticket has one owner role (researcher for reading, analysis and experiments that answer questions; engineer for building, changing and measuring code), a self-contained brief, acceptance criteria a reviewer from another model family can verify, the deliverable, the workspace files it will modify (tickets that modify the same file never run at the same time; leave it empty when nothing is modified), and deps: keys of tickets that must be accepted first. Divide the work so the tickets run at the same time without waiting on each other: each owns its own files and its own outputs, none edits what another produces, and none waits for another unless it truly needs that result (a ticket that needs a result builds the smallest version it needs itself rather than waiting). Prefer fewer, bigger tickets over chains of small ones. Inspect the workspace briefly if it helps you scope. Titles are for the user: plain words, at most 8, no file names, ids or jargon they did not use (good: "Measure the Task 3 GPU speed-up").\nReply with ONLY:\n\`\`\`json\n{"tickets":[{"key":"a","title":"short","role":"researcher|engineer","brief":"","acceptance":["checkable criterion"],"deliverable":"","files":[],"deps":[],"difficulty":"low|medium|high"}]}\n\`\`\``,
    });
    if (signal.aborted) return;
    const j = res.ok ? extractJson(res.text) : null;
    const specs = (Array.isArray(j?.tickets) ? j.tickets : []).slice(0, limits.tickets);
    if (!specs.length) { this.setStream(run, s, { status: 'failed', summary: res.error ?? 'the lead wrote no tickets' }); return; }
    const tickets = this.makeTickets(run, s, specs);
    this.setStream(run, s, { status: 'active' });
    this.msg(run, { from: s.id, to: 'team', kind: 'plan', stream: s.id, text: tickets.map((t) => `${t.id} [${t.role}] ${t.title}${t.deps.length ? ` (after ${t.deps.join(', ')})` : ''}`).join('\n') });
    return this.waves(run, s, tickets);
  }

  /** Run a workstream's tickets wave by wave, with the lead reviewing after each wave and adding follow-ups. */
  async waves(run, s, tickets) {
    const O = run.org;
    const { limits } = O.roster;
    const signal = run.abort.signal;
    const leadId = `lead.${s.id}`;

    for (let wave = 0; ; wave++) {
      await this.schedule(run, s, tickets, limits.parallel);
      if (signal.aborted) return;
      const mine = [...O.tickets.values()].filter((t) => t.stream === s.id);
      if (mine.length && mine.every((t) => t.status === 'accepted')) {
        const summary = mine.map((t) => `${t.title}: ${clip(t.attempts?.at(-1)?.summary ?? '', 300)}`).join('\n');
        this.msg(run, { from: s.id, to: 'director', kind: 'review', stream: s.id, text: `complete: every task accepted by its reviewer` });
        this.setStream(run, s, { status: 'complete', summary: clip(summary, 4000) });
        return;
      }
      this.setStream(run, s, { status: 'review' });
      const canAdd = wave < limits.waves;
      const rv = await this.call(run, 'lead', {
        id: `${leadId}.review${wave + 1}`, title: `Review ${s.title}`, parent: leadId,
        prompt: `[[ROLE:org-lead-review]]\nYou are the project lead for workstream ${s.id} "${s.title}". Review where it stands.\nObjective: ${s.objective}\nAcceptance criteria:\n${s.acceptance.map((a) => `- ${a}`).join('\n')}\n\nTickets:\n${mine.map((t) => this.ticketLine(t)).join('\n')}\n\n${this.swarm.ctx(run)}\n\nDecide whether the workstream meets its acceptance criteria, judging only from accepted work. ${canAdd ? `If there are gaps you can close, add at most ${limits.tickets} follow-up tickets (re-scope rejected tickets with a different approach rather than repeating them).` : 'No more tickets can be added; report honestly.'} Write a summary for the director: what is established, with ticket ids, and what is not.\nReply with ONLY:\n\`\`\`json\n{"verdict":"complete|needs_more|failed","summary":"for the director","followups":[{"key":"a","title":"","role":"researcher|engineer","brief":"","acceptance":[""],"deliverable":"","files":[],"deps":[],"difficulty":"medium"}]}\n\`\`\``,
      });
      if (signal.aborted) return;
      const r = rv.ok ? extractJson(rv.text) : null;
      const verdict = ['complete', 'needs_more', 'failed'].includes(r?.verdict) ? r.verdict : 'needs_more';
      const follow = canAdd && verdict === 'needs_more' && Array.isArray(r?.followups) ? r.followups.slice(0, limits.tickets) : [];
      this.msg(run, { from: s.id, to: 'director', kind: 'review', stream: s.id, text: `${verdict}: ${clip(r?.summary ?? rv.error ?? '', 2000)}` });
      if (follow.length) {
        tickets = this.makeTickets(run, s, follow);
        this.msg(run, { from: s.id, to: 'team', kind: 'plan', stream: s.id, text: `Follow-up wave ${wave + 1}:\n${tickets.map((t) => `${t.id} [${t.role}] ${t.title}`).join('\n')}` });
        this.setStream(run, s, { status: 'active' });
        continue;
      }
      const accepted = mine.filter((t) => t.status === 'accepted').length;
      this.setStream(run, s, { status: verdict === 'complete' ? 'complete' : accepted ? 'partial' : 'failed', summary: clip(r?.summary ?? '', 4000) });
      return;
    }
  }

  makeTickets(run, s, specs) {
    const O = run.org;
    const keys = new Map();
    const made = specs.map((sp) => {
      const t = {
        id: `T${++O.tseq}`, stream: s.id, cycle: O.cycle, title: clip(sp.title || 'Ticket', 90), role: WORKER_ROLES.includes(sp.role) ? sp.role : 'researcher',
        brief: clip(sp.brief, 4000), acceptance: list(sp.acceptance).slice(0, 8).map((x) => clip(x, 400)), deliverable: clip(sp.deliverable, 600),
        files: list(sp.files).slice(0, 30).map((f) => f.replace(/^\.\//, '')), difficulty: ['low', 'medium', 'high'].includes(sp.difficulty) ? sp.difficulty : 'medium',
        rawDeps: list(sp.deps), deps: [], status: 'queued', attempts: [], score: null, created: Date.now(),
      };
      if (!t.acceptance.length) t.acceptance = [t.deliverable ? `Delivers: ${t.deliverable}` : 'The brief is fully addressed with checkable evidence'];
      if (sp.key) keys.set(String(sp.key), t.id);
      O.tickets.set(t.id, t);
      return t;
    });
    for (const t of made) {
      t.deps = t.rawDeps.map((k) => keys.get(k) ?? (O.tickets.has(k) ? k : null)).filter((d) => d && d !== t.id);
      delete t.rawDeps;
      this.setTicket(run, t);
    }
    return made;
  }

  /** Run tickets respecting deps, file locks and the per-workstream parallel cap. */
  async schedule(run, s, tickets, parallel) {
    const O = run.org;
    const signal = run.abort.signal;
    const running = new Map();
    const locked = new Set();
    for (;;) {
      if (signal.aborted) return;
      for (const t of tickets) {
        if (t.status !== 'queued' && t.status !== 'waiting') continue;
        const deps = t.deps.map((d) => O.tickets.get(d)).filter(Boolean);
        const dead = deps.find((d) => TERMINAL.has(d.status) && d.status !== 'accepted');
        if (dead) { this.setTicket(run, t, { status: 'dropped', note: `${dead.id} was not accepted` }); this.msg(run, { from: s.id, to: t.id, kind: 'decision', ticket: t.id, text: `Dropped: depends on ${dead.id}, which was ${dead.status}.` }); continue; }
        if (!deps.every((d) => d.status === 'accepted')) { if (t.status !== 'waiting') this.setTicket(run, t, { status: 'waiting' }); continue; }
        if ((!this.trees(run) && t.files.some((f) => locked.has(f))) || running.size >= parallel) continue;
        t.files.forEach((f) => locked.add(f));
        running.set(t.id, this.ticket(run, s, t).catch((e) => this.setTicket(run, t, { status: 'failed', note: e.message })).finally(() => { t.files.forEach((f) => locked.delete(f)); running.delete(t.id); }));
      }
      if (!running.size) {
        // anything still waiting has a cycle or a dependency outside this wave that will never be accepted
        for (const t of tickets) if (t.status === 'waiting' || t.status === 'queued') this.setTicket(run, t, { status: 'dropped', note: 'its dependencies can never be met' });
        return;
      }
      await Promise.race(running.values());
    }
  }

  /** Agents this machine can take right now for one workstream: the machine-wide limit shared between the open workstreams. */
  capacity(run) {
    const cap = Number(this.settings.maxAgents) || Math.max(2, Math.min(availableParallelism(), Math.floor(totalmem() / 2 ** 31)));
    const open = Math.max(1, run.org.streams.filter((x) => x.cycle === run.org.cycle && !['complete', 'partial', 'failed'].includes(x.status)).length);
    return Math.max(1, Math.floor(cap / open));
  }

  /** Whether tickets get their own copy of the workspace (any folder, while git is installed; worktrees: false turns it off). */
  trees(run) {
    if (this.settings.worktrees === false || this.settings.mock && !this.settings.mockWorktrees) return false;
    return !!this.repo();
  }

  /** The git store behind the copies: the workspace's own repository, or a private shadow store for a plain folder. */
  repo() {
    const dir = this.settings.dir;
    if (this._repo?.key !== dir) { let r = null; try { r = wt.repoFor(dir); } catch { r = null; } this._repo = { key: dir, r }; }
    return this._repo.r;
  }

  /** Work a ticket in its own worktree when the workspace is a git repo; merge it on acceptance, discard it otherwise. */
  async ticket(run, s, t, note = '') {
    if (!this.trees(run)) return this.work(run, s, t, note);
    const repo = this.repo();
    if (!t.tree || !existsSync(t.tree.path)) {
      try { t.tree = wt.open(repo, `${run.id}-${t.id}`); this.setTicket(run, t); } catch (e) { t.tree = null; this.chat(run, 'director', `Could not make a worktree for ${t.id} (${clip(e.message, 200)}); it works in the workspace itself.`, { note: true }); return this.work(run, s, t, note); }
    }
    try { await this.work(run, s, t, note); } finally { if (!run.abort.signal.aborted || TERMINAL.has(t.status)) await this.settle(run, s, t); }
  }

  /** Bring an accepted ticket's changes into the workspace, or throw a finished ticket's worktree away. */
  async settle(run, s, t) {
    const tree = t.tree; if (!tree || !TERMINAL.has(t.status)) return;
    const repo = this.repo(); if (!repo) return;
    if (t.status !== 'accepted') return; // kept until the chat ends, in case you accept it after all
    let m;
    // accepted work becomes a commit of yours (no agent named in it), pushed when the branch has a remote
    const commit = this.settings.commits !== false ? `${t.title}\n\n${clip(t.attempts?.at(-1)?.summary ?? '', 1200)}` : null;
    try { m = await wt.merge(repo, tree, { commit, push: this.settings.push !== false }); } catch (e) { m = { ok: false, conflict: e.message }; }
    if (m.ok) {
      wt.close(repo, tree.path); t.tree = null;
      this.setTicket(run, t, { merged: m.files ?? [] });
      if (m.files?.length) this.msg(run, { from: 'system', to: s.id, kind: 'note', ticket: t.id, text: `Merged ${t.id} into the workspace${m.threeWay ? ' (three-way)' : ''}${m.commit?.ok ? `, committed ${m.commit.sha}${m.push?.ok ? ` and pushed to ${m.push.to}` : ''}` : ''}: ${m.files.slice(0, 12).join(', ')}${m.files.length > 12 ? ` and ${m.files.length - 12} more` : ''}` });
      if (m.commit?.ok) this.setTicket(run, t, { commit: m.commit.sha });
      if (m.commit?.error) this.chat(run, 'director', `${t.title} was merged but not committed: ${m.commit.error}`, { note: true });
      if (m.push && !m.push.ok && m.push.error && !run.org.pushWarned) { run.org.pushWarned = true; this.chat(run, 'director', `Committed, but the push failed: ${m.push.error}. Commits stay local until it works; \`set push off\` stops trying.`, { note: true }); }
    } else {
      this.setTicket(run, t, { merged: null, note: `accepted, but its changes conflict with the workspace; kept in ${tree.path}` });
      this.msg(run, { from: 'system', to: s.id, kind: 'decision', ticket: t.id, text: `${t.id} was accepted but its changes conflict with what is in the workspace now, so they were not applied. The worktree is kept at ${tree.path}.\n${clip(m.conflict ?? '', 400)}` });
      this.chat(run, 'director', `${t.id} was accepted but could not be merged cleanly; its worktree is kept at ${tree.path} for you to look at.`, { note: true });
    }
  }

  /** A chat that stopped leaves nothing marked as in progress: unfinished tickets and workstreams are paused. */
  pause(run) {
    const O = run.org; if (!O || run.status === 'running') return;
    for (const t of O.tickets.values()) if (['working', 'rework', 'review'].includes(t.status)) this.setTicket(run, t, { status: 'paused' });
    for (const s of O.streams) if (['planning', 'active', 'review'].includes(s.status)) this.setStream(run, s, { status: 'paused' });
  }

  /** When a chat ends: throw away the worktrees of tickets that were not accepted (conflicted accepted ones stay). */
  sweep(run) {
    if (run.status === 'interrupted' || !run.org) return;
    for (const t of run.org.tickets.values()) {
      if (!t.tree || t.status === 'accepted' || (!TERMINAL.has(t.status) && run.status === 'running')) continue;
      const repo = this.repo(); if (repo) wt.close(repo, t.tree.path); t.tree = null; this.setTicket(run, t);
    }
  }

  /** Work a ticket: worker submits, a reviewer from another family accepts, asks for rework, or rejects. */
  async work(run, s, t, note = '') {
    const O = run.org;
    const { limits } = O.roster;
    const signal = run.abort.signal;
    const dir = join(run.root, 'tickets', t.id);
    mkdirSync(dir, { recursive: true });
    const maxAttempts = limits.rework + 1 + (t.extra ?? 0);
    let feedback = note;
    while (t.attempts.length < maxAttempts) {
      if (signal.aborted || (t.attempts.length && TERMINAL.has(t.status))) return; // you decided it while it was being reworked
      const n = t.attempts.length + 1;
      const prev = t.attempts.at(-1);
      const wid = `${t.id}.a${n}`;
      this.setTicket(run, t, { status: n > 1 ? 'rework' : 'working' });
      this.msg(run, { from: s.id, to: wid, kind: n > 1 ? 'feedback' : 'brief', ticket: t.id, text: n > 1 ? `Attempt ${n}. ${feedback}` : t.brief });
      const work = await this.call(run, t.role, {
        id: wid, title: `${t.id} ${t.title}${n > 1 ? ` (attempt ${n})` : ''}`, parent: `lead.${s.id}`,
        // cheap first, stronger only where review found problems: effort climbs one level per rework
        efforts: { claude: effortFor(t.difficulty, n, O.roster.roles[t.role].efforts?.claude), codex: effortFor(t.difficulty, n, O.roster.roles[t.role].efforts?.codex) },
        models: n > 1 && n === maxAttempts && !O.roster.roles[t.role].models?.claude ? { claude: 'opus' } : {},
        handoverExtra: () => (t.tree ? `\nFiles changed so far in this ticket's worktree: ${wt.changedFiles(t.tree).join(', ') || 'none'}\nNotes so far: ${changesText(t.tree.path, [], dir).trim()}` : changesText(this.settings.dir, t.files, dir)),
        ...(t.tree ? { cwd: t.tree.path, addDirs: [dir] } : {}),
        // the last rework attempt goes to a different harness: a fresh model often unsticks a ticket
        avoidHarness: n > 1 && n === maxAttempts ? prev?.harness : null,
        prompt: `[[ROLE:org-work]]\nYou are ${t.role === 'engineer' ? 'an engineer' : 'a researcher'} in an AI organisation. Your project lead (workstream ${s.id} "${s.title}") assigned you ticket ${t.id}: ${t.title}\n\nBrief:\n${t.brief}\n\nAcceptance criteria (a reviewer from another model family will check every one against your evidence):\n${t.acceptance.map((a, i) => `${i + 1}. ${a}`).join('\n')}\nDeliverable: ${t.deliverable || 'see the brief'}\n${t.tree ? `You work in your own copy of the workspace (a git worktree at ${t.tree.path}); change what the ticket needs there. Your changes reach the real workspace only if the reviewer accepts them. Do not commit or push: Ratchet commits accepted work in the user's name. Large data, ignored folders (data, virtualenvs) and big files are links to the real workspace: read them freely, but write new outputs as new files rather than overwriting shared ones. Other agents work at the same time: anything only one can use at once (a Colab runtime, a GPU, a Kaggle kernel slot, a port) you take with: mkdir -p ~/.ratchet/locks && flock ~/.ratchet/locks/<name>.lock <command> (so you wait your turn instead of colliding); never stop or reuse a session another agent started. Do not wait long on outside capacity: if a GPU, Colab runtime, remote kernel or API is unavailable for 15 minutes, stop retrying and carry on without it (a smaller run on the CPU you have, or a subsample), saying plainly what you could not run. Keep long jobs bounded too: time a small slice first and cut the size so the run finishes within about 20 minutes.${t.files.length ? ` Expected files: ${t.files.join(', ')}.` : ''}` : t.files.length ? `Workspace files this ticket may modify: ${t.files.join(', ')}. Colleagues are editing other files at the same time; do not modify files outside this list unless the brief requires it.` : 'Do not modify existing workspace files unless the brief requires it; colleagues are working in the same folder.'} Never commit, push or add yourself as an author: Ratchet commits accepted work in the user's name, with no co-author lines.\n${prev ? `\nThis is attempt ${n}. Your previous submission was sent back.\nPrevious summary: ${clip(prev.summary, 1500)}\nFeedback to address, point by point:\n${feedback}\n` : ''}\n${this.swarm.ctx(run)}\n\n${modeRules(run.mode, 'worker')}${t.role === 'researcher' ? 'Work from primary evidence: read the papers, code and data, run the experiments, cite exactly. Think first: write your hypotheses and what would prove them wrong in your notes before experimenting.' : 'Build it properly: run the tests or checks, measure against the baseline when performance matters, and show the exact commands and their decisive output.'}\nWrite notes and artifacts under ${dir}/.\n\nThe user watches your log and is not an expert in your tools. Before each step, say in one plain sentence what you are doing and why; after a result, one plain sentence on what it showed. Keep a short plan of 3 to 6 steps and post it at the start and again whenever a step finishes, exactly in this form:\nPlan:\n- [x] a finished step\n- [ ] the next step\n\nFinish with a short summary, then ONE JSON block:\n\`\`\`json\n{"summary":"what you did and the result","artifacts":["paths"],"evidence":[{"claim":"","source":"url | file:line | command and its decisive output"}],"results":[{"what":"the variant you measured, in a few words","metric":"what was measured, on what data","value":0,"baseline":0,"where":"local|colab|kaggle|other"}],"status":"done|blocked","blocker":""}\n\`\`\`\nList in "results" every number you measured that bears on the goal (leave it empty if you measured nothing).`,
      });
      if (signal.aborted) return;
      const rec = run.agents.get(wid) ?? run.agents.get(`${wid}~`) ?? {};
      const j = work.ok ? extractJson(work.text) : null;
      const attempt = {
        n, agent: rec.id ?? wid, account: rec.account, harness: rec.harness, ok: work.ok,
        summary: clip(j?.summary ?? (work.ok ? work.text : work.error), 3000), artifacts: list(j?.artifacts).slice(0, 20),
        evidence: (Array.isArray(j?.evidence) ? j.evidence : []).slice(0, 20).map((e) => ({ claim: clip(e.claim, 400), source: clip(e.source, 400) })), review: null,
        results: (Array.isArray(j?.results) ? j.results : []).filter((x) => x && Number.isFinite(Number(x.value))).slice(0, 12).map((x) => ({ what: clip(x.what, 160), metric: clip(x.metric, 160), value: Number(x.value), baseline: Number.isFinite(Number(x.baseline)) && x.baseline !== null && x.baseline !== '' ? Number(x.baseline) : null, where: clip(x.where, 20) || whereOf(rec) })),
      };
      t.attempts.push(attempt);
      if (TERMINAL.has(t.status)) { this.setTicket(run, t); return; } // you accepted or rejected it while it ran
      if (!work.ok && INFRA_RE.test(work.error ?? '') && (t.infra ?? 0) < 2) {
        // the run broke, not the idea: try again without using up an attempt
        t.attempts.pop(); t.infra = (t.infra ?? 0) + 1;
        this.msg(run, { from: wid, to: s.id, kind: 'note', ticket: t.id, text: `Infrastructure failure (${clip(work.error, 200)}); retrying without counting it as an attempt.` });
        this.setTicket(run, t);
        continue;
      }
      if (!work.ok) { this.setTicket(run, t, { status: 'failed', note: work.error }); this.msg(run, { from: wid, to: s.id, kind: 'note', ticket: t.id, text: `Failed: ${work.error}` }); return; }
      if (j?.status === 'blocked') { this.setTicket(run, t, { status: 'blocked', note: clip(j.blocker, 600) }); this.msg(run, { from: wid, to: s.id, kind: 'note', ticket: t.id, text: `Blocked: ${j.blocker ?? ''}` }); return; }
      this.msg(run, { from: wid, to: 'review', kind: 'submission', ticket: t.id, text: attempt.summary });
      if (t.userAccept) { t.userAccept = false; this.setTicket(run, t, { status: 'accepted', override: 'accepted by you' }); this.chat(run, 'director', `${t.id} finished and is accepted, as you asked.`, { note: true }); return; }

      this.setTicket(run, t, { status: 'review' });
      const userNote = t.userNote; t.userNote = null;
      const rid = `${t.id}.r${n}`;
      const rv = await this.call(run, 'reviewer', {
        id: rid, title: `Review ${t.id}${n > 1 ? ` (attempt ${n})` : ''}`, parent: wid, avoidHarness: attempt.harness,
        ...(t.tree ? { cwd: t.tree.path, addDirs: [dir] } : {}),
        prompt: `[[ROLE:org-review]]\nYou are a reviewer (QA) in an AI organisation, from a different model family than the author. Check this submission for ticket ${t.id} "${t.title}" against its acceptance criteria. Do not trust the summary: open the artifacts, re-run the commands that matter, check the sources. A criterion counts as met only with an anchor: the file and line, the command you ran with its output, or the URL where you confirmed it yourself.\n\nBrief:\n${t.brief}\n\nAcceptance criteria:\n${t.acceptance.map((a, i) => `${i + 1}. ${a}`).join('\n')}\n\nSubmission (attempt ${n} of at most ${maxAttempts}):\n${attempt.summary}\nArtifacts: ${attempt.artifacts.join(', ') || 'none listed'}\nEvidence:\n${attempt.evidence.map((e) => `- ${e.claim} | ${e.source}`).join('\n') || '- none given'}\nTicket folder: ${dir}\n${userNote ? `\nThe user added: ${userNote}\n` : ''}\n${this.swarm.ctx(run)}\n\n${modeRules(run.mode, 'verify')}Verdict: "accept" only if every criterion is met with evidence you checked yourself; "revise" if the work is on track but incomplete or wrong in ways that can be fixed (give specific, actionable feedback); "reject" if the approach cannot meet the ticket (say why and what should be done instead). Score the work 0-10.\nReply with ONLY:\n\`\`\`json\n{"verdict":"accept|revise|reject","score":7,"criteria":[{"n":1,"met":true,"note":"what you checked","anchor":"where you saw it: file:line, the command you ran and its decisive output, or a URL"}],"feedback":"specific instructions for the author"}\n\`\`\``,
      });
      if (signal.aborted) return;
      const rrec = run.agents.get(rid) ?? run.agents.get(`${rid}~`) ?? {};
      const g = rv.ok ? gateReview(extractJson(rv.text), t.acceptance.length) : { verdict: 'revise', score: 0, criteria: [], feedback: `Review failed (${rv.error}); resubmit.` };
      attempt.review = { ...g, agent: rrec.id ?? rid, account: rrec.account, harness: rrec.harness };
      t.score = g.score;
      this.msg(run, { from: rid, to: wid, kind: 'review', ticket: t.id, verdict: g.verdict, text: `${g.verdict} (${g.score}/10). ${g.feedback}` });
      if (TERMINAL.has(t.status) && t.status !== 'review') return;
      if (g.verdict === 'accept') { this.setTicket(run, t, { status: 'accepted' }); return; }
      if (g.verdict === 'reject') { this.setTicket(run, t, { status: 'rejected', note: clip(g.feedback, 600) }); this.msg(run, { from: rid, to: s.id, kind: 'decision', ticket: t.id, text: `Rejected ${t.id}; escalated to the lead.` }); return; }
      feedback = g.feedback;
      this.setTicket(run, t);
    }
    this.setTicket(run, t, { status: 'rejected', note: `Out of rework attempts (${maxAttempts}).` });
    this.msg(run, { from: 'system', to: s.id, kind: 'decision', ticket: t.id, text: `${t.id} used all ${maxAttempts} attempts without acceptance; escalated to the lead.` });
  }

  ticketLine(t) {
    const last = t.attempts.at(-1);
    return `- ${t.id} [${t.role}] ${t.title}: ${t.status}${t.score != null ? `, review score ${t.score}/10` : ''}, ${t.attempts.length} attempt(s)${t.note ? ` (${clip(t.note, 200)})` : ''}\n  result: ${clip(last?.summary ?? '', 700)}${last?.review?.feedback && t.status !== 'accepted' ? `\n  reviewer: ${clip(last.review.feedback, 400)}` : ''}`;
  }

  ledger(run) {
    const O = run.org;
    return O.streams.filter((s) => s.cycle === O.cycle).map((s) => `${s.id} ${s.title}: ${s.status}\n${[...O.tickets.values()].filter((t) => t.stream === s.id).map((t) => this.ticketLine(t)).join('\n')}`).join('\n\n') || '(no workstreams yet)';
  }

  /**
   * The express lane: small, clear work goes straight to one worker and one reviewer from another model family.
   * No planning rounds, no lead, no written report: the review is the sign-off. Three agents instead of seven.
   */
  async express(run, e) {
    const O = run.org;
    const signal = run.abort.signal;
    const title = clip(e.title || 'Task', 80);
    const s = { id: `S${++O.sseq}`, cycle: O.cycle, title, objective: clip(e.brief, 1500), kind: 'express', acceptance: list(e.acceptance).slice(0, 8).map((x) => clip(x, 400)), brief: clip(e.brief, 3000), status: 'active', summary: '', express: true };
    O.streams.push(s);
    this.setStream(run, s);
    const [t] = this.makeTickets(run, s, [{ key: 'a', title, role: e.role === 'researcher' ? 'researcher' : 'engineer', brief: e.brief, acceptance: list(e.acceptance), deliverable: e.deliverable ?? '', files: list(e.files), deps: [], difficulty: 'low' }]);
    this.chat(run, 'director', `Small enough to do directly: one ${t.role} on it, checked by a reviewer from another model family.`, { note: true });
    this.status(run, 'working', title);
    await this.schedule(run, s, [t], 1);
    if (signal.aborted) return this.swarm.end(run, 'stopped');
    const ok = t.status === 'accepted';
    const last = t.attempts?.at(-1);
    this.setStream(run, s, { status: ok ? 'complete' : 'failed', summary: clip(last?.summary ?? t.note ?? '', 4000) });
    const verdict = ok ? 'met' : 'not_met';
    const md = ok
      ? `**Done:** ${clip(last?.summary ?? title, 3000)}${(last?.artifacts ?? []).length ? `\n\nFiles: ${last.artifacts.map((a) => `\`${a}\``).join(', ')}` : ''}`
      : `**Not done:** ${clip(t.note || last?.summary || 'the work did not pass review', 3000)}\n\nSay what to change, or ask for the full team to take it on.`;
    O.reports.push(md); run.report = md;
    this.chat(run, 'director', md, { report: true, verdict, cycle: O.cycle, express: true });
    this.status(run, 'done', null);
    return this.swarm.end(run, ok ? 'done' : 'failed', ok ? null : 'the express task did not pass review');
  }

  async report(run, streams) {
    const O = run.org;
    this.status(run, 'reporting', 'The director is writing the report');
    const res = await this.call(run, 'director', {
      id: `report${O.cycle}`, title: `Report cycle ${O.cycle}`, parent: `plan${O.cycle}`,
      prompt: `[[ROLE:org-report]]\nYou are the director. Your organisation finished cycle ${O.cycle} on the user's goal. Sign off: write the report to the user.\n${this.swarm.ctx(run)}\n\nWorkstreams and their leads' reviews:\n${streams.map((s) => `${s.id} ${s.title} (${s.status}): ${s.summary}`).join('\n')}\n\nTicket ledger (only accepted tickets passed independent review):\n${this.ledger(run)}\n\n${modeRules(run.mode, 'synth')}Write Markdown for the user: lead with what was achieved and independently accepted, with ticket ids and the key numbers or sources; then what was rejected and why (dead ends); then open problems and the best next steps. Be plain and honest; do not present unaccepted work as a result.\nAfter the report add ONE JSON block:\n\`\`\`json\n{"verdict":"met|partial|not_met","next":["most valuable next step"]}\n\`\`\``,
    });
    const j = res.ok ? extractJson(res.text) : null;
    const md = res.ok ? res.text.replace(/```json\s*\{[\s\S]*?"verdict"[\s\S]*?```\s*$/m, '').trim() : `# Report (the director could not write it)\n\n${res.error ?? ''}\n\n${this.ledger(run)}`;
    O.reports.push(md);
    run.report = md;
    try { writeFileSync(join(run.root, 'REPORT.md'), md); } catch { /* best effort */ }
    this.emit({ kind: 'run.report', runId: run.id, markdown: md, path: join(run.root, 'REPORT.md'), meta: [], next: list(j?.next) });
    const verdict = ['met', 'partial', 'not_met'].includes(j?.verdict) ? j.verdict : 'partial';
    this.chat(run, 'director', md, { report: true, verdict, cycle: O.cycle });
    return verdict;
  }
}

export const rosterFileExists = () => existsSync(ROSTER_FILE);
