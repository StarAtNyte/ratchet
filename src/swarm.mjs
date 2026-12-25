import { join, isAbsolute, resolve, dirname } from 'node:path';
import { mkdirSync, writeFileSync, readFileSync, appendFileSync, existsSync, readdirSync, rmSync } from 'node:fs';
import { homedir, availableParallelism, totalmem, freemem } from 'node:os';
import { runCli } from './harness.mjs';
import { runMock } from './mock.mjs';
import { listModels } from './models.mjs';

/** The provider rejected the model (not a quota problem). */
export const MODEL_RE = /model[^\n]{0,80}(not supported|not found|does not exist|not available|unsupported|is invalid|unknown)|model_not_found|invalid model|unknown model/i;
/** A brief rate limit (too many requests), as opposed to a used-up quota. */
const RATE_ONLY_RE = /too many requests|\b429\b|rate.?limit|overloaded|concurren/i;
const USAGE_RE = /usage limit|quota|weekly|daily|credit|hit your|limit reached|five.hour|session limit/i;
import { modeRules } from './modes.mjs';
import { linesFor, difficultyOf, DIFFICULTY, brief, gateVerdict, missingLocalSource, applyStrikes, elo, pairings, cluster } from './methods.mjs';

const sleep = (ms, signal) => new Promise((resolve) => {
  const t = setTimeout(resolve, ms);
  signal?.addEventListener('abort', () => { clearTimeout(t); resolve(); }, { once: true });
});

export function extractJson(text) {
  const fenced = [...text.matchAll(/```(?:json)?\s*([\s\S]*?)```/g)].map((m) => m[1]).reverse();
  for (const f of fenced) { try { return JSON.parse(f); } catch { /* next */ } }
  const a = text.indexOf('{');
  const b = text.lastIndexOf('}');
  if (a >= 0 && b > a) { try { return JSON.parse(text.slice(a, b + 1)); } catch { /* none */ } }
  return null;
}


/** Models a provider rejected for an account, kept for a week so a restart does not try them all again. */
const BAD_FILE = () => join(process.env.RATCHET_HOME ?? join(homedir(), '.ratchet'), 'bad-models.json');
export function saveBadModels(pool) {
  try {
    const out = {};
    for (const a of pool.list()) if (a.badModels?.size) out[a.id] = { models: [...a.badModels], t: a.badModelsT ?? Date.now() };
    writeFileSync(BAD_FILE(), JSON.stringify(out, null, 1));
  } catch { /* best effort */ }
}
export function loadBadModels(pool) {
  try {
    const saved = JSON.parse(readFileSync(BAD_FILE(), 'utf8'));
    for (const a of pool.list()) {
      const e = saved[a.id];
      if (e && Date.now() - (e.t ?? 0) < 7 * 86400_000) { a.badModels = new Set(e.models); a.badModelsT = e.t; }
    }
  } catch { /* none yet */ }
}

export class Swarm {
  constructor({ pool, emit, settings }) {
    this.pool = pool;
    if (!settings.mock) loadBadModels(pool);
    this.emitRaw = emit;
    // every run event is also appended to the run's events.jsonl so a restart can show and resume it
    this.emit = (ev) => {
      emit(ev);
      const run = ev.runId && this.runs.get(ev.runId);
      if (run?.root) { try { appendFileSync(join(run.root, 'events.jsonl'), `${JSON.stringify({ ...ev, t: Date.now() })}\n`); } catch { /* best effort */ } }
    };
    this.settings = settings; // {dir, mode, mock, slots, workers}
    this.runs = new Map();
    this.seq = 0;
  }

  /** Pick the best account for a harness preference, waiting for slots / resets. */
  async acquire(pref, signal, onWait, pin = null, exclude = new Set(), strict = false, allow = null, opts = {}) {
    let announced = false;
    let scope = allow;
    for (;;) {
      if (signal.aborted) throw new Error('aborted');
      // allow: a role restricted to a set of accounts (org roster) sees only those, unless they have all run out (spill)
      const all = this.pool.list().filter((a) => !scope || scope.includes(a.id));
      if (scope && opts.spill && !pin) {
        const now = Date.now();
        const ready = (a) => a.enabled !== false && a.authed !== false && !exclude.has(a.id) && (this.pool.refresh(a), a.limitedUntil <= now);
        const fits = (a) => !strict || !opts.avoid || a.harness !== opts.avoid;
        if (!all.some((a) => ready(a) && fits(a))) {
          const others = this.pool.list().filter((a) => !scope.includes(a.id) && ready(a) && fits(a));
          if (others.length) {
            const out = [...new Set(all.map((a) => a.harness))].join(', ') || 'its accounts';
            opts.onSpill?.(out, [...new Set(others.map((a) => a.harness))]);
            onWait(`${out} out of quota or unavailable; continuing on ${[...new Set(others.map((a) => a.harness))].join(', ')}`);
            scope = null;
            if (strict && opts.avoid) { strict = false; pref = 'any'; exclude = new Set([...exclude, ...this.pool.list().filter((a) => a.harness === opts.avoid).map((a) => a.id)]); }
            continue;
          }
        }
      }
      all.forEach((a) => this.pool.refresh(a));
      // signed-out accounts and accounts that already failed this agent are skipped
      const eligible = all.filter((a) => a.enabled !== false && (pin ? a.id === pin : a.authed !== false && !exclude.has(a.id)));
      if (pin && all.some((a) => a.id === pin && a.enabled === false)) throw new Error(`account ${pin} is not in use`);
      if (!pin && !eligible.length) throw new Error('no other signed-in account left to try');
      if (strict && opts.avoid && pref && pref !== 'any' && !eligible.some((a) => a.harness === pref && a.limitedUntil <= Date.now()) && eligible.some((a) => a.harness !== opts.avoid && a.limitedUntil <= Date.now())) pref = eligible.find((a) => a.harness !== opts.avoid && a.limitedUntil <= Date.now()).harness;
      if (strict && pref && pref !== 'any' && !eligible.some((a) => a.harness === pref)) throw new Error(`no eligible ${pref} account for independent verification`);
      const usable = eligible.filter((a) => a.limitedUntil <= Date.now());
      if (pin && !all.some((a) => a.id === pin)) throw new Error(`account ${pin} not found`);
      if (!all.length) throw new Error('no accounts registered (try: account add claude)');
      if (!usable.length) {
        const wake = Math.min(...eligible.map((a) => a.limitedUntil));
        if (!announced) { onWait(`all accounts limited; waiting until ${new Date(wake).toLocaleTimeString()}`); announced = true; this.emitRaw({ kind: 'pool.wait', until: wake }); }
        await sleep(Math.min(Math.max(wake - Date.now(), 1000), 15_000), signal);
        continue;
      }
      // your messages do not queue behind the team's work: the director's reply may use one slot over the cap
      const free = usable.filter((a) => this.pool.free(a, this.settings.slots + (opts.priority ? 1 : 0)));
      const preferred = pref && pref !== 'any' ? free.filter((a) => a.harness === pref) : free;
      let pool = preferred.length ? preferred : strict && pref && pref !== 'any' ? [] : free;
      // spread quota: when every preferred account is already busy and another provider has an idle account, use it
      if (!strict && !pin && pref && pref !== 'any' && preferred.length && Math.min(...preferred.map((a) => a.load)) >= 1) {
        const idle = free.filter((a) => a.load === 0 && a.harness !== pref);
        if (idle.length) pool = idle;
      }
      // accounts close to their quota (90%+ of a window) are used last, so work moves off them before they hit the wall
      const near = (a) => (a.quota && a.quota.used >= 0.9 && a.quota.resetAt > Date.now() ? 1 : 0);
      const candidates = pool.sort((x, y) => near(x) - near(y) || x.load - y.load || x.done - y.done);
      // the machine, not the accounts, is the limit: a few agents at a time, none while memory is short
      const room = this.room(opts.priority);
      if (candidates.length && !room.ok) {
        if (!announced) { onWait(room.why); announced = true; }
        await sleep(2000, signal);
        continue;
      }
      if (candidates.length) { const a = candidates[0]; a.load++; return a; }
      await sleep(400, signal);
    }
  }

  /**
   * Whether this machine can take one more agent. At most maxAgents run at once (by default one per 2 GB of memory,
   * at most one per core, at least 2), and none starts while less than 1 GB is free, unless nothing else is running.
   * A priority agent (the lead answering you) may go one over the count.
   */
  /** How many agents may run at once on this machine. */
  cap() { return Number(this.settings.maxAgents) || Math.max(2, Math.min(availableParallelism(), Math.floor(totalmem() / 2 ** 31))); }

  room(priority = false) {
    if (this.settings.mock && !this.settings.maxAgents) return { ok: true };
    const running = this.pool.list().reduce((n, a) => n + (a.load || 0), 0);
    const cap = this.cap();
    if (running >= cap + (priority ? 1 : 0)) return { ok: false, why: `${running} agents running, this machine's limit is ${cap}; starts when one finishes` };
    const free = this.settings.mock ? Infinity : freemem();
    if (running > 0 && free < 2 ** 30 && !priority) return { ok: false, why: `waiting for memory: ${(free / 2 ** 30).toFixed(1)} GB free, starts when an agent finishes` };
    return { ok: true };
  }

  /** A harness different from `h` that has accounts, for cross-model checks; 'any' when none. */
  other(h, allow = null) {
    const alts = [...new Set(this.pool.list().filter((a) => a.enabled !== false && (!allow || allow.includes(a.id))).map((a) => a.harness))].filter((x) => x !== h);
    return alts.length ? alts[Math.floor(Math.random() * alts.length)] : 'any';
  }

  release(a, ok) {
    a.load = Math.max(0, a.load - 1);
    if (ok) a.done++;
    if (!a.load) a.task = null;
    this.pool.refresh(a);
    this.pool.publish(a);
  }

  /** Run one agent with automatic failover across accounts. */
  async agent(run, spec) {
    const id = spec.id;
    const rec = { id, role: spec.role, title: spec.title, parent: spec.parent ?? null, harness: null, account: null };
    // run budget: a hard ceiling on agents per run keeps runaway fan-out from draining every account
    const budget = this.settings.runAgentBudget ?? 300;
    run.spawned = (run.spawned ?? 0) + 1;
    if (budget && run.spawned > budget && !run.cache.get(id)) {
      run.agents.set(id, rec);
      this.emit({ kind: 'agent.start', runId: run.id, ...rec, pref: spec.pref, prompt: '' });
      return this.finish(run, rec, { ok: false, text: '', error: `run agent budget (${budget}) reached` });
    }
    run.agents.set(id, rec);
    this.emit({ kind: 'agent.start', runId: run.id, ...rec, pref: spec.pref, prompt: String(spec.prompt ?? '').slice(0, 6000) });
    rec.running = true; rec.t0 = Date.now(); rec.lastAt = Date.now();
    const log = (kind, text) => {
      this.emit({ kind: 'agent.log', runId: run.id, agentId: id, logKind: kind, text });
      // what the director's check-ins read: the latest words, the latest command, and how long it has only been waiting
      rec.lastAt = Date.now();
      if (kind === 'text') { const words = String(text).replace(/^\s*Plan:\s*\n(?:\s*[-*]\s*\[[ xX]\].*(?:\n|$))+/gm, '').trim(); if (words) { rec.said = words; rec.saidAt = Date.now(); } }
      if (kind === 'tool') {
        rec.cmd = String(text);
        const waiting = /^(sleep\b|for i in .*sleep|while .*sleep)/.test(rec.cmd);
        // where the work runs, said plainly: the last remote place it used, else this machine
        const place = /\bcolab\b/i.test(rec.cmd) ? 'Colab' : /\bkaggle\s+(kernels|competitions|datasets)\b/i.test(rec.cmd) ? 'Kaggle' : /\b(ssh|modal|runpod|sbatch|srun)\b/.test(rec.cmd) ? 'a remote machine' : null;
        if (place && place !== rec.where) { rec.where = place; this.emitRaw({ kind: 'agent.where', runId: run.id, agentId: id, where: place }); }
        if (waiting) rec.waitFrom ??= Date.now(); else rec.waitFrom = null;
      }
      // isolation: researchers must not read other researchers' raw notes (only verified claims are shared)
      if (kind === 'tool' && (spec.role === 'worker' || spec.role === 'sub')) {
        const m = /findings\/(w\d+(?:\.\d+)?)(?:-work|\.md)/.exec(text);
        if (m && m[1] !== id && !m[1].startsWith(`${id}.`) && !id.startsWith(`${m[1]}.`)) this.strike(run, id, `read another researcher's notes (${m[1]})`);
      }
    };
    const hit = run.cache.get(id);
    if (hit) {
      Object.assign(rec, { harness: hit.harness, account: hit.account });
      this.emit({ kind: 'agent.assign', runId: run.id, agentId: id, harness: hit.harness, account: hit.account, attempt: 0 });
      log('sys', 'restored from the previous session (not re-run)');
      return this.finish(run, rec, hit);
    }
    let avoid = null;
    const tried = new Set();
    let handover = ''; // what earlier attempts did, so the next account continues instead of starting over
    const stallMin = this.settings.stallMin ?? 15;

    for (let attempt = 0; attempt < 8; attempt++) {
      let acct;
      try {
        acct = await this.acquire(avoid ? this.other(avoid, spec.allow) : spec.pref, run.abort.signal, (m) => log('sys', m), spec.pin ?? null, tried, spec.role === 'verify' || spec.strict === true, spec.allow ?? null,
          { spill: spec.spill === true, priority: spec.priority === true, avoid: spec.avoidHarness ?? null, onSpill: (from, to) => spec.onSpill?.(from, to) });
      }
      catch (e) { return this.finish(run, rec, { ok: false, text: '', error: e.message }); }
      rec.harness = acct.harness; rec.account = acct.id;
      acct.task = `${spec.role}: ${spec.title}`;
      this.pool.refresh(acct); this.pool.publish(acct);
      // the model: the role's choice, else the account's; one the provider rejected for this account is skipped
      const model = await this.modelFor(acct, spec.models?.[acct.harness] ?? null);
      const effort = spec.efforts?.[acct.harness] ?? null;
      this.emit({ kind: 'agent.assign', runId: run.id, agentId: id, harness: acct.harness, account: acct.id, attempt, model: model.id ?? null, effort });
      log('sys', `running on ${acct.id}${model.id ? ` · ${model.id}` : ''}${effort ? ` · effort ${effort}` : ''}`);
      if (model.note) log('sys', model.note);

      const runner = this.settings.mock ? runMock : runCli;
      const limitMs = (this.settings.agentTimeoutMin ?? 30) * 60000;
      const timer = AbortSignal.timeout(limitMs);
      // watchdog: an agent that shows no activity for stallMin minutes is stopped and its work handed on
      const stall = new AbortController();
      rec.kick = () => { rec.kicked = true; stall.abort(); }; // "hand over" from the page: same path as a stall
      rec.cancel = () => { rec.cancelled = true; stall.abort(); }; // stop this one agent for good, no hand-over
      let lastAct = Date.now();
      const trail = [];
      // a command that is still running (a long test, a training job, a sleep waiting on a remote one) is not a stall
      const busy = new Set(); let liveTok = 0; let liveAt = 0;
      const watch = stallMin > 0 ? setInterval(() => { if (!busy.size && Date.now() - lastAct > stallMin * 60000) stall.abort(); }, Math.min(30000, stallMin * 15000)) : null;
      let res;
      try {
        res = await runner({
          harness: acct.harness, account: { ...acct, model: model.id, ...(effort ? { effort } : {}) }, env: this.pool.env(acct), cwd: spec.cwd ?? this.settings.dir,
          prompt: handover ? `${spec.prompt}${handover}` : spec.prompt, mode: this.settings.mode, addDirs: spec.addDirs ?? [], signal: AbortSignal.any([run.abort.signal, timer, stall.signal]),
          onLog: (l) => { lastAct = Date.now(); if (l.kind === 'busy') { if (l.on) busy.add(l.id ?? 'x'); else busy.delete(l.id ?? 'x'); return; }
            if (l.kind === 'tokens') { liveTok += l.n ?? 0; if (Date.now() - liveAt > 10000) { liveAt = Date.now(); this.emitRaw({ kind: 'agent.live', runId: run.id, agentId: id, tokens: liveTok }); } return; } if (l.kind === 'tool' || l.kind === 'text') { trail.push(`${l.kind === 'tool' ? '$ ' : ''}${String(l.text).slice(0, 300)}`); if (trail.length > 60) trail.shift(); } log(l.kind, l.text); },
        });
      } catch (e) { res = { ok: false, limited: false, text: '', error: e?.message ?? String(e) }; } // a runner that throws is a failed attempt, never a crash
      finally { if (watch) clearInterval(watch); }
      rec.kick = null; rec.cancel = null;
      if (!res.ok && stall.signal.aborted && !run.abort.signal.aborted) res = { ...res, limited: false, stalled: true, error: rec.kicked ? (rec.kickReason ?? 'handed over by you') : `stalled: no activity for ${stallMin} min` };
      else if (!res.ok && timer.aborted && !run.abort.signal.aborted) res = { ...res, limited: false, error: `timed out after ${limitMs / 60000} min` };
      rec.kicked = false; rec.kickReason = null; rec.waitFrom = null;
      if (res.usage) this.addUsage(run, rec, acct, res.usage);
      if (res.quota) this.pool.setQuota(acct, res.quota);
      if (res.ok) {
        acct.authed = true;
        run.results[id] = { ok: true, text: res.text, harness: acct.harness, account: acct.id };
        try { writeFileSync(join(run.root, 'results.json'), JSON.stringify(run.results)); } catch { /* best effort */ }
      }
      this.release(acct, res.ok);
      if (res.ok) return this.finish(run, rec, res);
      if (run.abort.signal.aborted) return this.finish(run, rec, { ...res, error: 'stopped' });
      if (rec.cancelled) { rec.cancelled = false; return this.finish(run, rec, { ...res, ok: false, error: 'stopped by you' }); }

      acct.failed++;
      const err = String(res.error ?? '');
      // what this attempt got done goes to the next one
      if (trail.length || res.text) {
        const extra = (() => { try { return spec.handoverExtra?.() ?? ''; } catch { return ''; } })();
        handover = `\n\n---\nA colleague (${acct.id}) started this task and stopped before finishing (${err.slice(0, 160) || 'unknown reason'}). Continue from where they left off; do not redo steps that are done, but check anything that looks half-finished.\nTheir last actions:\n${trail.slice(-30).join('\n') || '(none recorded)'}\n${res.text ? `Their last message:\n${String(res.text).slice(-1500)}\n` : ''}${extra ? `${extra}\n` : ''}---`;
        this.emit({ kind: 'agent.handover', runId: run.id, agentId: id, from: acct.id, steps: trail.length });
      }
      if (MODEL_RE.test(err) && !res.limited) {
        // the provider rejected the model for this account: remember it, retry the same account on another model
        (acct.badModels ??= new Set()).add(model.id ?? ''); acct.badModelsT ??= Date.now();
        this.pool.publish(acct);
        log('err', `${acct.id} cannot use model ${model.id ?? '(its configured default)'}; retrying with another model`);
        if (!this.settings.mock) saveBadModels(this.pool);
        avoid = null;
        continue;
      }
      if (res.limited) {
        if (RATE_ONLY_RE.test(err) && !USAGE_RE.test(err) && !res.quota?.blocked) {
          this.pool.throttle(acct);
          log('err', `${acct.id} was rate-limited for running too many agents at once; it now runs fewer for 15 minutes`);
        } else {
          this.pool.markLimited(acct, res.resetAt);
          log('err', `${acct.id} hit its limit (resets ${new Date(res.resetAt).toLocaleString()}); retrying on another account, and it comes back when the limit resets`);
        }
        this.emit({ kind: 'agent.failover', runId: run.id, agentId: id, from: acct.id });
        avoid = null;
        continue;
      }
      tried.add(acct.id);
      if (/\b401\b|unauthori[sz]ed|not logged in|authentication required|please (log|sign) ?in|missing bearer|invalid api key/i.test(err)) {
        acct.authed = false;
        log('err', `${acct.id} is not signed in; skipping it until you sign it in`);
      } else log('err', err || 'failed');
      this.pool.publish(acct);
      avoid = spec.pin ? null : acct.harness; // try the other harness next unless pinned
    }
    return this.finish(run, rec, { ok: false, text: '', error: 'gave up after repeated failures' });
  }

  /** Stop an agent's current attempt and give its work, with what it did so far, to another account. */
  /** Stop one agent for good (no hand-over to another account). */
  cancel(run, agentId) {
    const rec = run?.agents.get(agentId) ?? run?.agents.get(`${agentId}~`);
    rec?.cancel?.();
  }

  kick(runId, agentId, reason = null) {
    const run = this.runs.get(runId);
    const rec = run?.agents.get(agentId) ?? run?.agents.get(`${agentId}~`);
    if (!rec?.kick) throw new Error('That agent is not running.');
    rec.kickReason = reason;
    rec.kick();
  }

  /** Something the user should hear about once per run (shown in the chat in organisation mode). */
  notice(run, key, text) {
    run.notices ??= new Set();
    if (run.notices.has(key)) return;
    run.notices.add(key);
    this.emit({ kind: 'notice', runId: run.id, key, text });
    this.onNotice?.(run, text);
  }

  /** Model for an account: the wanted one, else its default, else the first listed model it has not rejected. */
  async modelFor(acct, wanted) {
    const bad = acct.badModels ?? new Set();
    const own = wanted ?? acct.model ?? null;
    if (!bad.has(own ?? '')) return { id: own };
    if (own && !bad.has(acct.model ?? '')) return { id: acct.model ?? null, note: `using ${acct.model ?? 'the default model'} (${own} was rejected for ${acct.id})` };
    const listed = await listModels(acct.harness, this.pool.list(), { mock: this.settings.mock }).catch(() => []);
    const alt = listed.find((m) => !bad.has(m.id));
    return alt ? { id: alt.id, note: `using ${alt.id} (${[...bad].map((b) => b || 'the default').join(', ')} rejected for ${acct.id})` } : { id: own };
  }

  /** Graduated sanctions: strike 1 flags the researcher, strike 2 quarantines all its claims. */
  strike(run, agentId, reason) {
    run.strikes ??= new Map();
    const key = `${agentId}|${reason}`;
    run.struck ??= new Set();
    if (run.struck.has(key)) return;
    run.struck.add(key);
    const n = (run.strikes.get(agentId) ?? 0) + 1;
    run.strikes.set(agentId, n);
    this.emit({ kind: 'agent.strike', runId: run.id, agentId, strikes: n, reason });
    this.emit({ kind: 'agent.log', runId: run.id, agentId, logKind: 'err', text: `strike ${n}: ${reason}${n >= 2 ? ' (claims quarantined)' : ''}` });
    const ids = applyStrikes(run.strikes, run.claims);
    if (ids.length) {
      const updates = run.claims.filter((c) => ids.includes(c.id)).map((c) => Object.assign(c, { verdict: 'quarantined', note: `quarantined: ${reason}` }));
      this.emit({ kind: 'claims', runId: run.id, claims: updates });
      this.persist(run);
    }
  }

  /** Token and cost accounting per agent, run and account. */
  addUsage(run, rec, acct, u) {
    const tokens = (u.input_tokens ?? 0) + (u.output_tokens ?? 0) + (u.cache_read_input_tokens ?? 0) + (u.cache_creation_input_tokens ?? 0);
    const cost = Number(u.cost_usd ?? 0) || 0;
    run.usage ??= { tokens: 0, cost: 0 };
    run.usage.tokens += tokens; run.usage.cost += cost;
    acct.usage ??= { tokens: 0, cost: 0 };
    acct.usage.tokens += tokens; acct.usage.cost += cost;
    this.emit({ kind: 'agent.usage', runId: run.id, agentId: rec.id, account: acct.id, tokens, cost, runTokens: run.usage.tokens, runCost: run.usage.cost });
    const cap = run.costBudget ?? this.settings.runCostBudget ?? 0;
    if (cap > 0 && run.usage.cost >= cap && run.status === 'running') {
      if (run.chain) run.chain.stopped = true;
      this.emit({ kind: 'agent.log', runId: run.id, agentId: rec.id, logKind: 'err', text: `run cost budget $${cap} reached; stopping the run` });
      this.notice(run, 'budget', `This chat reached its budget of $${cap} and stopped. Send a message to continue with a new budget, or raise it with /budget.`);
      run.abort.abort();
    }
  }

  finish(run, rec, res) {
    rec.running = false;
    this.emit({ kind: 'agent.end', runId: run.id, agentId: rec.id, ok: res.ok, error: res.error ?? null });
    return res;
  }

  newRun(task, kind = 'research', reuse = null, mode = 'research') {
    let id = reuse?.id;
    if (!id) { do id = `r${Date.now().toString(36).slice(-4)}${++this.seq}`; while (this.runs.has(id)); }
    const root = reuse?.root ?? join(this.settings.dir, '.ratchet', 'runs', `${Date.now().toString(36)}-${id}`);
    mkdirSync(join(root, 'findings'), { recursive: true });
    const run = { id, task, kind, mode: reuse?.mode ?? mode, root, dir: reuse?.dir ?? this.settings.dir, agents: new Map(), claims: [], abort: new AbortController(), status: 'running', report: null, cache: reuse?.cache ?? new Map(), results: reuse?.results ?? {} };
    this.runs.set(id, run);
    if (!reuse) writeFileSync(join(root, 'meta.json'), JSON.stringify({ id, task, kind, mode, started: Date.now() }));
    this.emit({ kind: 'run.start', runId: id, task, dir: this.settings.dir, root, mode: run.mode });
    return run;
  }

  /** Show runs of this workspace from earlier sessions; unfinished ones are marked interrupted. */
  restore(limit = 8) {
    const dir = join(this.settings.dir, '.ratchet', 'runs');
    if (!existsSync(dir)) return 0;
    const folders = readdirSync(dir).filter((f) => existsSync(join(dir, f, 'events.jsonl'))).sort().slice(-limit);
    const loaded = new Set([...this.runs.values()].map((r) => r.root));
    let n = 0;
    for (const f of folders) {
      const root = join(dir, f);
      if (loaded.has(root)) continue; // already open from an earlier visit to this workspace
      n++;
      let events;
      try { events = readFileSync(join(root, 'events.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l)); } catch { continue; }
      const start = events.find((e) => e.kind === 'run.start');
      if (!start) continue;
      let id = start.runId;
      if (this.runs.has(id)) id = `${id}-${f.slice(0, 4)}`;
      // the latest end counts, and only if the chat was not reopened or resumed after it
      const lastI = events.findLastIndex((e) => e.kind === 'run.end');
      const ended = lastI >= 0 && !events.slice(lastI + 1).some((e) => e.kind === 'org.reopen') ? events[lastI] : null;
      const meta = (() => { try { return JSON.parse(readFileSync(join(root, 'meta.json'), 'utf8')); } catch { return {}; } })();
      const report = events.find((e) => e.kind === 'run.report')?.markdown ?? null;
      const claims = [];
      for (const e of events) if (e.kind === 'claims') for (const c of e.claims) { const i = claims.findIndex((x) => x.id === c.id); if (i >= 0) claims[i] = c; else claims.push(c); }
      const run = { id, task: start.task, kind: meta.kind ?? 'research', mode: meta.mode ?? 'research', root, dir: start.dir ?? dir.slice(0, -'/.ratchet/runs'.length), agents: new Map(), claims, abort: new AbortController(), status: ended ? ended.status : 'interrupted', report, cache: new Map(), results: {}, restored: true };
      for (const e of events) if (e.kind === 'agent.start') run.agents.set(e.id, { id: e.id, role: e.role, title: e.title, parent: e.parent });
      if (meta.title) run.title = meta.title;
      if (meta.pinned) run.pinned = true;
      this.runs.set(id, run);
      for (const e of events) this.emitRaw({ ...e, runId: id, restored: true });
      if (meta.title || meta.pinned) this.emitRaw({ kind: 'run.meta', runId: id, title: meta.title ?? null, pinned: !!meta.pinned, restored: true });
      if (!ended) this.emitRaw({ kind: 'run.end', runId: id, status: 'interrupted', note: `Ratchet stopped mid-run. Type: resume ${id}` });
    }
    return n;
  }

  /** The folder of a run in the current workspace, loaded or not. */
  runRoot(id) {
    const live = this.runs.get(id)?.root;
    if (live) return live;
    const base = join(this.settings.dir, '.ratchet', 'runs');
    let folders = [];
    try { folders = readdirSync(base); } catch { return null; }
    for (const f of folders) {
      try { if (JSON.parse(readFileSync(join(base, f, 'meta.json'), 'utf8')).id === id) return join(base, f); } catch { /* not a run */ }
    }
    return null;
  }

  /** Change a chat's saved details (title, pinned). */
  updateMeta(id, patch) {
    const root = this.runRoot(id);
    if (!root) throw new Error('No such chat in this workspace.');
    const f = join(root, 'meta.json');
    const meta = { ...JSON.parse(readFileSync(f, 'utf8')), ...patch };
    for (const k of Object.keys(patch)) if (patch[k] == null) delete meta[k];
    writeFileSync(f, JSON.stringify(meta));
    const run = this.runs.get(id);
    if (run) Object.assign(run, { title: meta.title ?? null, pinned: !!meta.pinned });
    this.emitRaw({ kind: 'run.meta', runId: id, title: meta.title ?? null, pinned: !!meta.pinned });
    return meta;
  }

  /** Delete a chat: stop it if it is running, then remove its folder (only ever inside .ratchet/runs). */
  remove(id) {
    const root = this.runRoot(id);
    if (!root) throw new Error('No such chat in this workspace.');
    const base = resolve(this.settings.dir, '.ratchet', 'runs');
    if (dirname(resolve(root)) !== base) throw new Error('Refusing to delete a folder outside .ratchet/runs.');
    const run = this.runs.get(id);
    if (run?.status === 'running') this.stop(id);
    this.runs.delete(id);
    rmSync(root, { recursive: true, force: true });
    this.emitRaw({ kind: 'run.remove', runId: id });
  }

  /** Re-run an interrupted or failed run; agents that already succeeded are restored from disk, not re-run. */
  resume(id) {
    const old = this.runs.get(id);
    if (!old) throw new Error(`no run ${id}`);
    if (old.status === 'running') throw new Error(`${id} is still running`);
    if (old.kind !== 'research') throw new Error(`only research runs can be resumed (this one is ${old.kind})`);
    let results = {};
    try { results = JSON.parse(readFileSync(join(old.root, 'results.json'), 'utf8')); } catch { /* none saved */ }
    const cache = new Map(Object.entries(results));
    this.runs.delete(id);
    const run = this.newRun(old.task, 'research', { id, root: old.root, cache, results, mode: old.mode ?? 'research' });
    try { run.followups = readFileSync(join(old.root, 'instructions.jsonl'), 'utf8').trim().split('\n').filter(Boolean).map((line) => JSON.parse(line).text); } catch { run.followups = []; }
    this.drive(run).catch((e) => this.end(run, 'failed', e.message));
    return { run, restored: cache.size };
  }

  /** Start a research run. Rounds chain until the user stops them or the round limit is reached. */
  start(task, chain = { round: 1, stopped: false, prev: null }, mode = chain.mode ?? 'research') {
    chain.mode = mode;
    const run = this.newRun(chain.round > 1 ? `${task} (round ${chain.round})` : task, 'research', null, mode);
    run.followups = [...(chain.followups ?? [])];
    if (run.followups.length) writeFileSync(join(run.root, 'instructions.jsonl'), run.followups.map((text) => JSON.stringify({ t: Date.now(), text })).join('\n') + '\n');
    run.chain = chain; run.baseTask = task;
    this.emit({ kind: 'run.round', runId: run.id, round: chain.round });
    this.drive(run).catch((e) => this.end(run, 'failed', e.message)).finally(() => {
      const limit = this.settings.rounds ?? 0; // 0 = until stopped
      if (chain.stopped || run.status !== 'done' || (limit && chain.round >= limit)) return;
      setTimeout(() => { if (!chain.stopped) this.start(task, { round: chain.round + 1, stopped: false, prev: { id: run.id, report: run.report, meta: run.meta, next: run.next }, followups: [...(run.followups ?? [])], mode }); chain.stopped = true; }, 5000);
    });
    return run;
  }

  /** One user-launched agent on a chosen harness/account; joins the running run or opens its own. */
  adhoc({ harness = 'any', account = null, title, prompt }) {
    let run = [...this.runs.values()].reverse().find((r) => r.status === 'running');
    const own = !run;
    if (own) {
      run = this.newRun('ad-hoc agent', 'adhoc');
      this.emit({ kind: 'agent.start', runId: run.id, id: 'lead', role: 'lead', title: 'You', parent: null, harness: null, account: null });
      run.agents.set('lead', { id: 'lead', role: 'lead', title: 'You' });
      this.emit({ kind: 'agent.end', runId: run.id, agentId: 'lead', ok: true, error: null });
    }
    const id = `m${(run.manual = (run.manual ?? 0) + 1)}`;
    this.agent(run, {
      id, role: 'worker', title: title || 'Ad-hoc agent', parent: 'lead', pref: harness, pin: account || null,
      prompt: `[[ROLE:adhoc]]\n${this.ctx(run)}\nNotes and artifacts belong under ${join(run.root, 'findings', id + '-work')}/.\n\nTask from the user:\n${prompt}`,
    }).then((res) => {
      this.emit({ kind: 'agent.output', runId: run.id, agentId: id, text: String(res.text ?? '').slice(0, 20000) });
      if (own) this.end(run, res.ok ? 'done' : 'failed', res.ok ? null : res.error);
    });
    return { runId: run.id, agentId: id };
  }

  /** Queue user instructions for future agent turns and subsequent rounds. */
  followup(text, id = null) {
    const run = id ? this.runs.get(id) : [...this.runs.values()].reverse().find((r) => r.status === 'running' && r.kind === 'research');
    if (!run || run.status !== 'running' || run.kind !== 'research') throw new Error('No active research run to update.');
    const instruction = String(text ?? '').trim();
    if (!instruction) throw new Error('Usage: follow <instruction>');
    if (instruction.length > 10000) throw new Error('Instruction must be 10,000 characters or fewer.');
    (run.followups ??= []).push(instruction);
    appendFileSync(join(run.root, 'instructions.jsonl'), JSON.stringify({ t: Date.now(), text: instruction }) + '\n');
    this.emit({ kind: 'run.instruction', runId: run.id, text: instruction });
    return run.id;
  }

  stop(id) {
    const targets = id === 'all' ? [...this.runs.values()] : [this.runs.get(id)].filter(Boolean);
    targets.forEach((r) => { if (r.chain) r.chain.stopped = true; });
    targets.filter((r) => r.status === 'running').forEach((r) => r.abort.abort());
    return targets.length;
  }

  end(run, status, note) {
    if (run.status !== 'running') return;
    // Ratchet itself going down is not you stopping the chat: it stays interrupted, and the next start resumes it
    if (this.shuttingDown && status === 'stopped') { status = 'interrupted'; note = 'Ratchet stopped mid-run; when Ratchet starts again it asks before carrying on'; }
    run.status = status;
    for (const a of run.agents.values()) if (a.running || a.status === 'running' || a.status === 'queued') { a.running = false; a.status = 'done'; this.emit({ kind: 'agent.end', runId: run.id, agentId: a.id, ok: false, error: status === 'interrupted' ? 'interrupted: Ratchet stopped' : 'stopped with the chat', t: Date.now() }); }
    this.emit({ kind: 'run.end', runId: run.id, status, note: note ?? null });
  }

  memory() {
    try {
      const rows = readFileSync(join(this.settings.dir, '.ratchet', 'memory.jsonl'), 'utf8').trim().split('\n').slice(-25).map((l) => JSON.parse(l));
      return rows.length ? `Known dead ends from earlier runs (do not repeat):\n${rows.map((r) => `- ${r.text} (${r.note})`).join('\n')}\n\n` : '';
    } catch { return ''; }
  }

  remember(run) {
    const dead = run.claims.filter((c) => c.verdict === 'refuted');
    if (!dead.length) return;
    appendFileSync(join(this.settings.dir, '.ratchet', 'memory.jsonl'), dead.map((c) => JSON.stringify({ ts: Date.now(), text: c.text, note: c.note })).join('\n') + '\n');
  }

  /** The user's research program (program.md, as in autoresearch): steers every agent in every mode. */
  program() {
    for (const f of [join(this.settings.dir, 'program.md'), join(this.settings.dir, '.ratchet', 'program.md')]) {
      try { const t = readFileSync(f, 'utf8').trim(); if (t) return t.slice(0, 8000); } catch { /* next */ }
    }
    return '';
  }

  ctx(run) {
    const program = this.program();
    const cpu = this.settings.cpus ? `Compute budget: use at most ${this.settings.cpus} CPU cores in total, shared with other agents. Never start process pools or thread pools larger than that, and prefer one process; this machine is someone's workstation.\n` : '';
    return `${program ? `Research program from the user (program.md), follow it:\n${program}\n\n` : ''}${cpu}Workspace folder: ${run.dir ?? this.settings.dir}\nRun notes folder: ${run.root}\nOverall research task: ${run.task}${run.followups?.length ? `\nAdditional user instructions for subsequent work:\n${run.followups.map((text, i) => `${i + 1}. ${text}`).join('\n')}` : ''}`;
  }

  async drive(run) {
    const signal = run.abort.signal;
    const maxWorkers = this.settings.workers;
    const prev = run.chain?.prev;

    // 1. plan, with explicit effort scaling (Anthropic): the lead classifies the question first
    const plan = await this.agent(run, {
      id: 'lead', role: 'lead', title: 'Plan', pref: 'claude',
      prompt: `[[ROLE:plan]]\nYou are the lead of a research swarm.\n${this.ctx(run)}\n\n${this.memory()}${prev?.report ? `This is round ${run.chain.round}. The previous round (${prev.id}) concluded:\n${String(prev.report).slice(0, 6000)}\n\n${prev.meta?.length ? `Its meta-review found these recurring weaknesses; fix them in this round's briefs:\n${prev.meta.map((m) => `- ${m}`).join('\n')}\n\n` : ''}${prev.next?.length ? `Suggested next lines:\n${prev.next.map((m) => `- ${m}`).join('\n')}\n\n` : ''}Do not redo settled work. Go deeper: chase its open questions, unclear claims and best next experiments.\n\n` : ''}${modeRules(run.mode, 'plan')}Inspect the workspace briefly. First classify the question:\n- "simple": one fact or one check (1-2 lines of attack)\n- "comparison": compare a few options (2-4 lines)\n- "complex": open research (up to ${maxWorkers} lines with clearly divided responsibilities)\nThen split it into independent lines of attack that different researchers can pursue in parallel. Cover distinct approaches, not rewordings, and give each line explicit boundaries so researchers do not duplicate each other. For comparison and complex questions the portfolio must include: (1) a literature line that reads recent papers and preprints (arXiv, Hugging Face papers, conference proceedings, strong engineering posts) and extracts concrete mechanisms with citations; (2) at least one invention line that proposes a genuinely new algorithm, method or architecture (combining or going beyond what the literature does), then builds a prototype and measures it against the best known baseline; (3) a falsification line that tries to break the leading hypotheses with counterexamples, adversarial inputs or ablations. Mark each line's kind. When the user requests performance optimization, assign concrete implementation, correctness checks, benchmarking and iteration; when the user explicitly requests submission, include the documented submission and result-review workflow. Coordinate shared files and remote benchmarks to avoid conflicting concurrent work. Each line gets a harness: "claude" for long reading/synthesis/writing, "codex" for code-heavy experiments, "any" otherwise, and a difficulty: "low" (direct answer), "medium", or "high" (may split into sub-investigations).\nReply with ONLY a JSON block:\n\`\`\`json\n{"complexity":"simple|comparison|complex","subtasks":[{"title":"short","objective":"what this line must establish","prompt":"self-contained instructions","non_goals":["what this line must not do"],"output":"what to deliver","stop_when":"stop condition","harness":"claude|codex|any","difficulty":"low|medium|high","kind":"literature|invention|experiment|falsification|analysis"}]}\n\`\`\``,
    });
    if (signal.aborted) return this.end(run, 'stopped');
    const parsed = plan.ok ? extractJson(plan.text) : null;
    const complexity = ['simple', 'comparison', 'complex'].includes(parsed?.complexity) ? parsed.complexity : 'complex';
    const all = parsed?.subtasks ?? [];
    const subtasks = all.slice(0, linesFor(complexity, all.length, maxWorkers));
    if (!subtasks.length) return this.end(run, 'failed', plan.error ?? 'planner returned no subtasks');
    run.complexity = complexity;
    this.emit({ kind: 'run.plan', runId: run.id, complexity, lines: subtasks.map((s) => ({ title: s.title, difficulty: difficultyOf(s.difficulty), harness: s.harness ?? 'any', kind: s.kind ?? 'analysis' })) });

    // 2. research, each line with a structured brief naming its siblings
    const titles = subtasks.map((s) => s.title);
    const results = await Promise.all(subtasks.map((st, i) => this.worker(run, `w${i + 1}`, { ...st, siblings: titles.filter((_, j) => j !== i) }, null, 1)));
    if (signal.aborted) return this.end(run, 'stopped');

    // 3. cross-verify: each batch is checked by a different model family, evidence required
    const batches = new Map();
    for (const c of run.claims) {
      if (c.verdict === 'quarantined') continue;
      if (!batches.has(c.agent)) batches.set(c.agent, []);
      batches.get(c.agent).push(c);
    }
    await Promise.all([...batches.entries()].map(([aid, claims], i) => this.verify(run, `v${i + 1}`, aid, claims)));
    if (signal.aborted) return this.end(run, 'stopped');

    // 4. rank surviving findings in a pairwise tournament (co-scientist style Elo)
    await this.rank(run);
    if (signal.aborted) return this.end(run, 'stopped');

    // 5. synthesize, with a meta-review that feeds the next round
    const { report, meta, next } = await this.synth(run, results);
    run.report = report; run.meta = meta; run.next = next;
    this.remember(run);
    writeFileSync(join(run.root, 'REPORT.md'), report);
    this.emit({ kind: 'run.report', runId: run.id, markdown: report, path: join(run.root, 'REPORT.md'), meta, next });

    // 6. score the round with a rubric judge so rounds and harness changes can be compared
    await this.judge(run);
    this.end(run, signal.aborted ? 'stopped' : 'done');
  }

  async worker(run, id, st, parent, depth) {
    const notes = join(run.root, 'findings', `${id}.md`);
    const maxSpawn = depth < 2 ? DIFFICULTY[difficultyOf(st.difficulty)].maxSpawn : 0;
    const spawnRule = maxSpawn > 0
      ? `If a part of your task deserves its own investigator, list up to ${maxSpawn} in "spawn" (title, objective, prompt, harness, difficulty). They run as sub-agents and their claims merge into yours.`
      : `Do not spawn further agents.${depth >= 2 ? ' [[DEPTH:2]]' : ''}`;
    const res = await this.agent(run, {
      id, role: depth > 1 ? 'sub' : 'worker', title: st.title, parent: parent ?? 'lead', pref: st.harness,
      prompt: `[[ROLE:worker]]\nYou are a researcher in a swarm. Think before acting: write down your hypotheses, the mechanism by which each could work, and what result would prove you wrong, in your notes before running experiments. Read the relevant papers and prior work (search arXiv, Hugging Face papers, proceedings, code repositories) instead of relying on memory, and cite what you use. Aim for new ideas: when existing methods fall short, design a new algorithm, method or architecture, build a prototype and test it against the strongest baseline. Be rigorous; check every claim against primary evidence (papers, code you actually ran, data). Prefer experiments and proofs over opinion.\n${this.ctx(run)}\n\nYour assignment (${st.kind ?? 'analysis'} line): ${st.title}\n${brief(st, st.siblings ?? [])}${st.kind === 'invention' ? '\nThis is an invention line: the deliverable is a new method with a working prototype, a measured comparison against the best known baseline, and an honest account of where it fails.' : st.kind === 'literature' ? '\nThis is a literature line: read primary sources, extract mechanisms and results with exact citations, and point out gaps nobody has tried.' : st.kind === 'falsification' ? '\nThis is a falsification line: try hard to break the leading ideas with counterexamples, adversarial inputs and ablations; a refutation is a success.' : ''}\n\nWork only from primary evidence and your own notes. Do not read other researchers' notes or work folders under ${join(run.root, 'findings')}; verified results are shared with you when relevant. ${modeRules(run.mode, 'worker')}Every claim must point to evidence another model can check: a URL, a file path with line, or a command and its output. Tag each claim: "finding" (established by evidence), "hypothesis" (plausible, not yet shown), or "invention" (a new method you built and measured; its source must be the prototype and the command that measures it).\n\nWrite working notes and artifacts under ${join(run.root, 'findings', id + '-work')}/ and a summary to ${notes}. Do not modify existing project files unless the task requires it.\n${spawnRule}\nIf this assignment requests optimization, make concrete improvements, run correctness and performance checks, compare results to the baseline, and iterate using the measured outcome. If the user explicitly requested submissions, use the workspace's documented submission process, record the result and iterate; never claim a submission or benchmark succeeded without evidence. Coordinate shared files and benchmark resources with other workers.\n\nFinish with a short prose summary, then ONE JSON block:\n\`\`\`json\n{"claims":[{"text":"one checkable claim","source":"where the evidence is (url, file, command)","type":"finding|hypothesis|invention"}],"spawn":[]}\n\`\`\``,
    });
    const out = res.ok ? extractJson(res.text) : null;
    const rec = run.agents.get(id);
    const claims = (out?.claims ?? []).map((c, i) => ({ id: `${id}.c${i}`, agent: id, by: rec.account, harness: rec.harness, text: String(c.text), source: String(c.source ?? ''), type: ['finding', 'hypothesis', 'invention'].includes(c.type) ? c.type : 'finding', kind: st.kind ?? null, verdict: 'pending', note: '' }));
    run.claims.push(...claims);
    this.emit({ kind: 'claims', runId: run.id, claims });
    this.persist(run);

    let children = [];
    if (depth < 2 && out?.spawn?.length) {
      const sib = out.spawn.slice(0, maxSpawn).map((s) => s.title);
      children = await Promise.all(out.spawn.slice(0, maxSpawn).map((s, i) => this.worker(run, `${id}.${i + 1}`, { ...s, siblings: sib.filter((_, j) => j !== i) }, id, 2)));
    }
    return { id, title: st.title, ok: res.ok, children };
  }

  async verify(run, id, authorAgent, claims) {
    const author = run.agents.get(authorAgent);
    // evidence pointing at local files that do not exist is caught before any model looks at it
    const exists = (p) => { const abs = isAbsolute(p) ? p : resolve(this.settings.dir, p.replace(/^~\//, `${process.env.HOME}/`)); return existsSync(abs) || existsSync(resolve(run.root, p)); };
    for (const c of claims) {
      const missing = missingLocalSource(c.source, exists);
      if (missing) { c.flag = `cited file ${missing} does not exist`; this.strike(run, authorAgent, `cited a file that does not exist (${missing})`); }
    }
    const list = claims.map((c) => `- (id: ${c.id}) ${c.text}\n  evidence claimed: ${c.source}${c.flag ? `\n  note: ${c.flag}` : ''}`).join('\n');
    const res = await this.agent(run, {
      id, role: 'verify', title: `Check ${authorAgent}`, parent: authorAgent, pref: this.other(author?.harness),
      prompt: `[[ROLE:verify]]\nYou are an independent verifier from a different model family than the author. Do not trust the author. Re-derive or re-run what you can; look for counterexamples.\n${this.ctx(run)}\nAuthor notes: ${join(run.root, 'findings', authorAgent + '.md')}\n\nClaims to check:\n${list}\n\n${modeRules(run.mode, 'verify')}For each claim give verdict "confirmed" (you reproduced it; for an invention, you re-ran the prototype and measurement yourself), "refuted" (you found it false), or "unclear" (cannot tell), a one-line note, and "evidence": a short verbatim quote from the source you checked, or the command you ran and the decisive line of its output. A confirmation without evidence counts as unclear. Set "fabricated": true only when the cited evidence does not exist or says something different.\nReply with ONLY:\n\`\`\`json\n{"verdicts":[{"id":"...","verdict":"confirmed|refuted|unclear","note":"...","evidence":"...","fabricated":false}]}\n\`\`\``,
    });
    const out = res.ok ? extractJson(res.text) : null;
    const rec = run.agents.get(id);
    const updates = [];
    for (const v of out?.verdicts ?? []) {
      const c = run.claims.find((x) => x.id === v.id);
      const g = gateVerdict(v);
      if (!c || !g || c.verdict === 'quarantined') continue;
      Object.assign(c, { verdict: g.verdict, note: g.note, evidence: g.evidence, checkedBy: rec.account });
      if (g.fabricated) this.strike(run, authorAgent, `verifier found fabricated evidence for ${c.id}`);
      updates.push(c);
    }
    this.emit({ kind: 'claims', runId: run.id, claims: updates.filter((c) => c.verdict !== 'quarantined') });
    this.persist(run);
  }

  /** Pairwise tournament over surviving findings; near-duplicates are merged first. */
  async rank(run) {
    const pool = run.claims.filter((c) => c.verdict === 'confirmed' || c.verdict === 'unclear');
    if (pool.length < 3) { pool.forEach((c) => { c.elo = 1200; }); return; }
    const groups = cluster(pool.map((c) => c.text), 0.6);
    const reps = groups.map((g) => pool[g[0]]);
    groups.forEach((g) => g.slice(1).forEach((i) => { pool[i].dupOf = pool[g[0]].id; }));
    const pairs = pairings(reps.map((c) => c.id), 3).slice(0, 30);
    const byId = new Map(reps.map((c) => [c.id, c]));
    const res = await this.agent(run, {
      id: 'rank', role: 'judge', title: 'Rank findings', parent: 'lead', pref: 'any',
      prompt: `[[ROLE:rank]]\nYou judge a tournament between research findings for: ${run.task}\nFor each pair pick the finding that matters more for the task: better supported, more consequential, more novel. Judge only what is written; do not favour longer text.\n\n${pairs.map(([a, b], i) => `Match ${i + 1}\nA (${a}): ${byId.get(a).text}\nB (${b}): ${byId.get(b).text}`).join('\n\n')}\n\nReply with ONLY:\n\`\`\`json\n{"winners":[{"match":1,"winner":"A|B"}]}\n\`\`\``,
    });
    const out = res.ok ? extractJson(res.text) : null;
    const matches = [];
    for (const w of out?.winners ?? []) {
      const p = pairs[Number(w.match) - 1];
      if (!p || !['A', 'B'].includes(w.winner)) continue;
      matches.push(w.winner === 'A' ? [p[0], p[1]] : [p[1], p[0]]);
    }
    const ratings = elo(reps.map((c) => c.id), matches.sort(() => Math.random() - 0.5));
    for (const c of pool) c.elo = Math.round(ratings.get(c.dupOf ?? c.id) ?? 1200);
    this.emit({ kind: 'claims', runId: run.id, claims: pool });
    this.persist(run);
  }

  /** Rubric judge for the round (accuracy, citations, completeness, sources, efficiency). */
  async judge(run) {
    if (!run.report) return;
    const res = await this.agent(run, {
      id: 'judge', role: 'judge', title: 'Score round', parent: 'synth', pref: 'any',
      prompt: `[[ROLE:judge]]\nScore this research report for the task "${run.task}" from 0.0 to 1.0 on: factual accuracy (claims match the ledger verdicts), citation accuracy, completeness, source quality, efficiency (${run.agents.size} agents used). Then give an overall score.\n\nReport:\n${String(run.report).slice(0, 12000)}\n\nReply with ONLY:\n\`\`\`json\n{"accuracy":0.0,"citations":0.0,"completeness":0.0,"sources":0.0,"efficiency":0.0,"overall":0.0,"why":"one sentence"}\n\`\`\``,
    });
    const s = res.ok ? extractJson(res.text) : null;
    if (!s || typeof s.overall !== 'number') return;
    run.score = s;
    writeFileSync(join(run.root, 'score.json'), JSON.stringify(s, null, 2));
    try { appendFileSync(join(this.settings.dir, '.ratchet', 'scores.jsonl'), JSON.stringify({ t: Date.now(), run: run.id, task: run.baseTask ?? run.task, round: run.chain?.round ?? 1, ...s, agents: run.agents.size, tokens: run.usage?.tokens ?? 0, cost: run.usage?.cost ?? 0 }) + '\n'); } catch { /* best effort */ }
    this.emit({ kind: 'run.score', runId: run.id, score: s });
  }

  async synth(run) {
    const shown = run.claims.filter((c) => c.verdict !== 'quarantined').sort((a, b) => (b.elo ?? 0) - (a.elo ?? 0));
    const ledger = shown.map((c) => `- [${c.verdict}${c.elo ? `, rank ${c.elo}` : ''}] (${c.id}, by ${c.by}${c.checkedBy ? `, checked by ${c.checkedBy}` : ''}) ${c.text} | source: ${c.source}${c.note ? ` | verifier: ${c.note}` : ''}${c.dupOf ? ` | duplicate of ${c.dupOf}` : ''}`).join('\n');
    const quarantined = run.claims.filter((c) => c.verdict === 'quarantined').length;
    const res = await this.agent(run, {
      id: 'synth', role: 'lead', title: 'Synthesis', parent: 'lead', pref: 'claude',
      prompt: `[[ROLE:synth]]\nWrite the final research report in Markdown.\n${this.ctx(run)}\n\nClaim ledger, highest-ranked first (verdicts come from an independent model; rank comes from a pairwise tournament):\n${ledger || '(no claims were produced)'}\n${quarantined ? `\n${quarantined} claims were quarantined for integrity problems and must not be used.\n` : ''}\nResearcher notes are in ${join(run.root, 'findings')}. ${modeRules(run.mode, 'synth')}Rules: lead with the highest-ranked confirmed findings and any confirmed inventions (new methods with measured results), explaining the mechanism of each; state confirmed claims plainly; flag unclear ones as unverified; do NOT present refuted claims as results, list them separately as dead ends with the reason; merge duplicates. Cite claim ids. End with open questions and the best next experiments.\n\nAfter the report, add ONE JSON block for the next round:\n\`\`\`json\n{"meta_review":["recurring weakness in this round's research, phrased as an instruction for the next round"],"next_lines":["most valuable next line of attack"]}\n\`\`\``,
    });
    if (!res.ok) return { report: `# Report (fallback: synthesis failed)\n\n${res.error ?? ''}\n\n## Ledger\n${ledger}\n`, meta: [], next: [] };
    const j = extractJson(res.text);
    const report = res.text.replace(/```json\s*\{[\s\S]*?"meta_review"[\s\S]*?```\s*$/m, '').trim();
    return { report, meta: (j?.meta_review ?? []).map(String).slice(0, 8), next: (j?.next_lines ?? []).map(String).slice(0, 8) };
  }

  persist(run) {
    try { writeFileSync(join(run.root, 'claims.json'), JSON.stringify(run.claims, null, 2)); } catch { /* best effort */ }
  }
}
