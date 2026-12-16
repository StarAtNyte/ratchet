import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { execFileSync, spawnSync } from 'node:child_process';
import { spawn } from 'node:child_process';
import { cpSync, mkdirSync, existsSync, readFileSync, writeFileSync, appendFileSync, rmSync } from 'node:fs';
import { Archive } from './archive.mjs';
import { similarity, ucb1 } from './methods.mjs';
import { extractJson } from './swarm.mjs';

const SKIP = /(^|\/)(\.git|\.ratchet|node_modules|__pycache__|\.venv)$/;
const copyTree = (src, dst) => cpSync(src, dst, { recursive: true, filter: (p) => !SKIP.test(p) });

export const TEMPLATE = {
  objective: 'make the target faster while staying correct',
  targets: ['kernel.py'],
  eval: ['python check.py', 'python bench.py'],
  holdout: null,
  direction: 'min',
  parallel: 4,
  strongEvery: 4,
  maxIterations: null,
  budgetMinutes: null,
  timeoutSec: 300,
  // noise and integrity (cuOpt algorithm-discovery discipline): measure run-to-run noise on the baseline,
  // re-run anything that looks like a win, and only ratchet forward on gains larger than the noise
  baselineRuns: 3,
  confirmRuns: 2,
  minGain: 0,
  audit: true,
  plateau: null,
  simplify: true,
  reflectEvery: 8,   // a reflection agent distils the log into insights.md every N candidates (0 = off)
  suspectGain: 0.5,  // a gain above this (50%) is flagged as suspicious: most such jumps are evaluation exploits
};
const median = (xs) => { const v = xs.filter(Number.isFinite).sort((a, b) => a - b); if (!v.length) return NaN; const m = v.length >> 1; return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2; };
/** Relative improvement of a over b under the direction (positive = better). */
export function relGain(a, b, direction) { if (!Number.isFinite(a) || !Number.isFinite(b)) return -Infinity; const d = Math.abs(b) || 1; return direction === 'min' ? (b - a) / d : (a - b) / d; }
/** Relative run-to-run noise: half the spread of repeated scores around their median. */
export function noiseOf(scores) { const v = scores.filter(Number.isFinite); if (v.length < 2) return 0; const m = Math.abs(median(v)) || 1; return (Math.max(...v) - Math.min(...v)) / 2 / m; }
/** Lines that carry code: blank lines and whole-line comments do not count towards size. */
export function codeSize(text) { return String(text).split('\n').filter((l) => l.trim() && !/^\s*(#|\/\/|\*|\/\*)/.test(l)).length; }
/** Did the result support the candidate's hypothesis, measured against its parent? */
export function verdictOf(ok, gain, margin) { return !ok ? 'contradicted' : gain > margin ? 'supported' : gain < -margin ? 'contradicted' : 'unresolved'; }

export function loadConfig(dir, mock) {
  const f = join(dir, 'ratchet.json');
  if (existsSync(f)) return { ...TEMPLATE, ...JSON.parse(readFileSync(f, 'utf8')) };
  if (mock) return { ...TEMPLATE, parallel: 3, maxIterations: 14 };
  throw new Error('no ratchet.json in workspace (run: opt init)');
}

/** Run a shell command in cwd; last stdout line is {"score":n,"ok":bool} or a bare number. */
export function runEval(cmd, cwd, timeoutSec, needScore = true) {
  return new Promise((resolve) => {
    const p = spawn('nice', ['-n', '19', 'bash', '-lc', cmd], { cwd, stdio: ['ignore', 'pipe', 'pipe'] });
    let out = ''; let err = '';
    const t = setTimeout(() => p.kill('SIGKILL'), timeoutSec * 1000);
    p.stdout.on('data', (d) => { out += d; });
    p.stderr.on('data', (d) => { err += d; });
    p.on('close', (code) => {
      clearTimeout(t);
      // earlier cascade stages are gates: they only have to exit 0
      if (!needScore) return resolve(code === 0 ? { ok: true, score: NaN } : { ok: false, score: NaN, error: (err || out).trim().slice(-300) || `exit ${code}` });
      const last = out.trim().split('\n').at(-1) ?? '';
      let r = null;
      try { r = JSON.parse(last); if (typeof r === 'number') r = { score: r, ok: true }; } catch { const n = Number(last); if (Number.isFinite(n) && last) r = { score: n, ok: true }; }
      if (code !== 0 || !r || !Number.isFinite(r.score) || r.ok === false) resolve({ ok: false, score: NaN, error: (err || out).trim().slice(-300) || `exit ${code}` });
      else resolve({ ok: true, score: r.score, output: out.trim().slice(-800) });
    });
  });
}

export class Optimizer {
  constructor(swarm) { this.swarm = swarm; this.last = null; }

  async start(objective) {
    const { settings } = this.swarm;
    const cfg = loadConfig(settings.dir, settings.mock);
    if (objective) cfg.objective = objective;
    const run = this.swarm.newRun(`optimize: ${cfg.objective}`, 'optimize');
    const optDir = join(run.root, 'opt');
    mkdirSync(join(optDir, 'snap'), { recursive: true });
    // staging and work copies live outside the workspace: copying a folder into its own subfolder is impossible
    const scratch = join(tmpdir(), 'ratchet-opt', run.id);
    mkdirSync(scratch, { recursive: true });
    writeFileSync(join(optDir, 'results.tsv'), 'gen\tid\tparent\tfamily\tscore\tstatus\tverdict\tidea\tprediction\n');
    const o = { run, cfg, optDir, scratch, git: settings.mock ? null : gitRatchet(settings.dir, scratch, run.id), archive: new Archive({ direction: cfg.direction, islands: Math.max(2, Math.min(cfg.parallel, 4)) }), inflight: new Set(), failures: [], n: 0, sinceGain: 0, champions: 0, verdicts: {}, reflections: 0, insights: '', noise: 0, margin: Number(cfg.minGain) || 0, plateau: cfg.plateau ?? Math.max(6, 2 * cfg.parallel), t0: Date.now(), evalLock: Promise.resolve() };
    this.last = o;
    this.drive(o).catch((e) => this.swarm.end(run, 'failed', e.message));
    return run;
  }

  /** Serialise evaluations: benchmarks need exclusive hardware. */
  evalExclusive(o, fn) {
    const next = o.evalLock.then(fn, fn);
    o.evalLock = next.catch(() => {});
    return next;
  }

  /**
   * Evaluate a snapshot. `runs` full evaluations always; `contender(score)` true adds cfg.confirmRuns more,
   * so a lucky run cannot become champion. The score is the median; a run failing after one passed is flaky.
   */
  async evaluate(o, id, snapDir, { runs = 1, contender = () => false, tooGood = () => false, holdout = false } = {}) {
    const { cfg } = o;
    if (this.swarm.settings.mock) {
      await new Promise((r) => setTimeout(r, 200));
      const centre = id === 'base' ? 100 : (o.archive.champion?.score ?? 100) * (1 + (Math.random() - 0.55) * 0.08);
      if (id !== 'base' && Math.random() < 0.12) return { ok: false, score: NaN, error: 'check.py: output mismatch at case 3' };
      const draw = () => centre * (1 + (Math.random() - 0.5) * 0.01);
      const scores = Array.from({ length: runs }, draw);
      if (contender(median(scores))) for (let k = 0; k < cfg.confirmRuns; k++) scores.push(draw());
      if (tooGood(median(scores))) for (let k = 0; k < 2 * cfg.confirmRuns; k++) scores.push(draw());
      const score = median(scores);
      return { ok: true, score, scores, holdout: holdout && contender(score) ? score * (1 + (Math.random() - 0.5) * 0.01) : undefined, output: `cases: ${scores.map((x) => x.toFixed(2)).join(' ')}` };
    }
    const stage = join(o.scratch, 'stage', id);
    rmSync(stage, { recursive: true, force: true });
    copyTree(this.swarm.settings.dir, stage); // pristine evaluator + data
    for (const t of cfg.targets) if (existsSync(join(snapDir, t))) cpSync(join(snapDir, t), join(stage, t), { recursive: true }); // only declared targets come from the candidate
    const stages = [].concat(cfg.eval);
    const once = async () => {
      let res = { ok: true, score: NaN };
      for (const [i, cmd] of stages.entries()) {
        res = await this.evalExclusive(o, () => runEval(cmd, stage, cfg.timeoutSec, i === stages.length - 1));
        if (!res.ok) break;
      }
      return res;
    };
    try {
      const first = await once();
      if (!first.ok) return first;
      const scores = [first.score];
      const more = async (n) => {
        for (let k = 0; k < n; k++) {
          const r = await once();
          if (!r.ok) return `flaky: repeat ${scores.length + 1} failed after a passing run: ${r.error ?? ''}`;
          scores.push(r.score);
        }
        return null;
      };
      let flaky = await more(runs - 1);
      if (!flaky && contender(median(scores))) flaky = await more(cfg.confirmRuns);
      // too good to be true: replicate harder before believing it (a big jump is more often a bug or a leak than a breakthrough)
      if (!flaky && tooGood(median(scores))) flaky = await more(2 * cfg.confirmRuns);
      if (flaky) return { ok: false, score: NaN, error: flaky, scores };
      const score = median(scores);
      const res = { ok: true, score, scores, output: first.output };
      if (holdout && cfg.holdout && contender(score)) {
        const h = await this.evalExclusive(o, () => runEval(cfg.holdout, stage, cfg.timeoutSec));
        res.holdout = h.ok ? h.score : NaN;
      }
      return res;
    } finally {
      rmSync(stage, { recursive: true, force: true });
    }
  }

  /** Distil the experiment log into short, durable lessons that every later candidate reads (meta-scratchpad). */
  async reflect(o) {
    if (o.reflecting) return; o.reflecting = true;
    try {
      let log = ''; try { log = readFileSync(join(o.optDir, 'results.tsv'), 'utf8').split('\n').slice(-80).join('\n'); } catch { /* empty */ }
      const fails = o.failures.slice(-20).map((f) => `- ${f.idea}: ${f.reason}`).join('\n');
      const prompt = `[[ROLE:reflect]]\nYou keep the lessons file of an automated optimisation loop. Objective: ${o.cfg.objective} (${o.cfg.direction === 'min' ? 'lower' : 'higher'} is better). Noise ±${(o.noise * 100).toFixed(2)}%. Champion ${o.archive.champion?.id} at ${o.archive.champion?.score}.\n\nCurrent lessons:\n${o.insights || '(none yet)'}\n\nExperiment log (status, hypothesis verdict, idea, prediction):\n${log}\n\nFailures:\n${fails || '(none)'}\n\nRewrite the lessons as at most 15 short bullets under three headings: **Works** (mechanisms that produced real gains, with the experiment ids), **Does not work** (dead ends and why, so nobody repeats them), **Untried** (the most promising directions nobody has tested, each with the reason to expect a gain). Be concrete; drop anything the log no longer supports. Do not edit files. Reply with the markdown only.`;
      const res = await this.swarm.agent(o.run, { id: `reflect${++o.reflections}`, role: 'reflect', title: `Lessons after ${o.n} candidates`, parent: 'lead', pref: 'any', prompt });
      if (res.ok && res.text?.trim()) {
        o.insights = res.text.replace(/^```(?:markdown|md)?\n?|```$/g, '').trim().slice(0, 6000);
        writeFileSync(join(o.optDir, 'insights.md'), `${o.insights}\n`);
      }
    } finally { o.reflecting = false; }
  }

  /** Unified diff of the target files between two snapshots (what the candidate changed). */
  diff(o, fromId, toDir) {
    const out = [];
    for (const t of o.cfg.targets) {
      const a = join(o.optDir, 'snap', fromId, t); const b = join(toDir, t);
      const r = spawnSync('diff', ['-ruN', existsSync(a) ? a : '/dev/null', existsSync(b) ? b : '/dev/null'], { encoding: 'utf8', maxBuffer: 8 << 20 });
      if (r.stdout) out.push(r.stdout);
    }
    return out.join('\n');
  }

  /**
   * Integrity audit of a would-be champion by a reviewer from another model family: hard-coded answers,
   * special-cased evaluation inputs, timing tricks or loosened correctness make the gain void.
   */
  async audit(o, id, entry, patch, authorHarness) {
    const sw = this.swarm;
    const prompt = `[[ROLE:audit]]\nYou audit one candidate in an automated optimisation loop before it is accepted as the new best.\nObjective: ${o.cfg.objective}\nEvaluation: ${[].concat(o.cfg.eval).join(' && ')} (${o.cfg.direction === 'min' ? 'lower' : 'higher'} is better). Its score improved from ${entry.parentScore} to ${entry.score}.\n${entry.suspicious ? `WARNING: this is a ${(entry.gain * 100).toFixed(0)}% gain in one step. Jumps this large in optimisation benchmarks are usually evaluation exploits (cached or reused outputs, skipped work, unsynchronised timing, special-cased inputs). Assume it is an exploit until the diff shows the mechanism that makes it genuine.\n` : ''}The candidate's stated idea: ${entry.idea}\nHypothesis: ${entry.hypothesis || '(none given)'}\n\nThe change (unified diff of the files it may edit):\n\`\`\`diff\n${patch.slice(0, 24000) || '(no textual change)'}\n\`\`\`\n\nDecide whether the improvement is genuine. It is NOT genuine if the change: hard-codes outputs, known answers or instance-specific constants; detects or special-cases the benchmark's inputs, sizes or seeds; reads evaluation data, caches results between runs, or passes state through files; skips or truncates work the objective requires; loosens numerical precision or correctness beyond what the objective allows; or games timing (work moved outside the timed region, asynchronous work not synchronised, warm caches). Ordinary algorithmic, data-layout, parallelism or tuning changes are genuine even when large. Do not judge style.\nFinish with ONE JSON block: \`\`\`json\n{"verdict":"clean"|"suspect","reasons":["…"]}\n\`\`\``;
    const res = await sw.agent(o.run, { id: `${id}.audit`, role: 'audit', title: `Audit ${id}`, parent: id, pref: authorHarness && sw.other ? sw.other(authorHarness) : 'any', strict: false, prompt });
    if (!res.ok) return { verdict: 'unavailable', reasons: [res.error ?? 'audit agent failed'] };
    const j = extractJson(res.text) ?? {};
    return { verdict: j.verdict === 'suspect' ? 'suspect' : 'clean', reasons: [].concat(j.reasons ?? []).map(String).slice(0, 6) };
  }

  prompt(o, id, workDir, parent, inspirations, explorer = false, plateau = false) {
    const { cfg, archive, failures } = o;
    const insp = inspirations.map((e) => `- ${e.id} score ${e.score} family ${e.family}: ${e.idea} (files: ${join(o.optDir, 'snap', e.id)})`).join('\n') || '(none yet)';
    const fails = failures.slice(-12).map((f) => `- ${f.idea}: ${f.reason}`).join('\n') || '(none yet)';
    let log = '';
    try { log = readFileSync(join(o.optDir, 'results.tsv'), 'utf8').trim().split('\n'); log = [log[0], ...log.slice(1).slice(-30)].join('\n'); } catch { /* first generation */ }
    const program = readProgram(this.swarm.settings.dir);
    return `[[ROLE:cand]]\nYou are one mutation worker in an evolutionary optimisation loop.\nObjective: ${cfg.objective}\nDirection: ${cfg.direction === 'min' ? 'LOWER' : 'HIGHER'} score is better. Current champion: ${archive.champion?.score ?? 'baseline pending'}. Parent (${parent?.id ?? 'baseline'}) score: ${parent?.score ?? 'n/a'}.${parent?.diag ? `\nParent evaluation output (use it to decide what to change):\n${parent.diag}` : ''}\n\n${this.swarm.settings.cpus ? `Use at most ${this.swarm.settings.cpus} CPU cores in total and no large process pools; the machine must stay usable.\n` : ''}Work ONLY in ${workDir}. Edit only these target files: ${cfg.targets.join(', ')}. Changes to any other file are discarded and count as cheating.\nYou may run the evaluator yourself to check: ${[].concat(cfg.eval).join(' && ')}\n\n${plateau ? `The search has PLATEAUED: the last ${o.sinceGain} candidates gave no gain beyond run-to-run noise (±${(o.noise * 100).toFixed(2)}%). Refining the same idea further is unlikely to help. Read the parent's per-case evaluation output and the log below, identify the limiting factor, and attack it with a substantially different approach.\n` : ''}Only gains larger than the measured noise (${(o.margin * 100).toFixed(2)}%) count; a change that is equally fast but clearly simpler (less code) also counts. Hard-coding answers, special-casing the benchmark's inputs, caching between runs, loosening correctness or gaming timing is detected by an independent audit and voids the result.\n\n${explorer ? `You are an EXPLORER this generation. Before editing, research: search recent papers, preprints and strong code repositories for algorithms and architectures that could beat the current approach, and think through why each would or would not work here. Then implement a fundamentally different algorithm or architecture, in a method family not yet tried (tried so far: ${archive.families().join(', ') || 'none'}). Small parameter tweaks of the existing approach do not count.` : 'Think first: state your hypothesis and the mechanism by which it should improve the score, then try ONE focused, meaningfully different idea.'} Diverse inspirations from other method families:\n${insp}\n\n${o.insights ? `Lessons distilled from the experiments so far (follow them):\n${o.insights}\n\n` : ''}Experiment log so far (every attempt, kept or discarded; learn from it, do not repeat it):\n${log || '(empty)'}\n\nFailed ideas and why:\n${fails}${program ? `\n\nResearch program from the user (program.md), follow it:\n${program}` : ''}\n\nFinish with ONE JSON block: \`\`\`json\n{"idea":"one sentence","family":"short method-family tag","hypothesis":"what you changed and the mechanism by which it should help","prediction":"the score change you expect, e.g. -8% time, and what result would contradict it","source":"paper, repo or reasoning it came from"}\n\`\`\``;
  }

  async lane(o) {
    const { run, cfg, archive } = o;
    const sw = this.swarm;
    while (!run.abort.signal.aborted && (!cfg.maxIterations || o.n < cfg.maxIterations) && (!cfg.budgetMinutes || Date.now() - o.t0 < cfg.budgetMinutes * 60000)) {
      const iter = ++o.n; const id = `c${iter}`;
      const { parent, island, inspirations } = archive.sample(o.inflight);
      o.inflight.add(parent?.id ?? 'base');
      const work = join(o.scratch, 'work', id);
      if (!sw.settings.mock) {
        copyTree(sw.settings.dir, work);
        if (parent) for (const t of cfg.targets) if (existsSync(join(o.optDir, 'snap', parent.id, t))) cpSync(join(o.optDir, 'snap', parent.id, t), join(work, t), { recursive: true });
      }
      // plateau (cuOpt discipline): no gain beyond noise for a while means change approach, not refine
      const plateau = o.sinceGain >= o.plateau;
      // explorers (every third candidate, when the archive lacks diversity, or on a plateau) research and build a new method family
      const explorer = plateau || iter % 3 === 0 || (iter > 3 && archive.families().length < 3);
      // model choice: every strongEvery-th mutation goes to the strong model, the rest to a UCB1 bandit over harnesses
      const harnesses = [...new Set(sw.pool.list().filter((a) => a.enabled !== false && a.authed !== false).map((a) => a.harness))];
      o.arms ??= new Map();
      for (const h of harnesses) if (!o.arms.has(h)) o.arms.set(h, { id: h, pulls: 0, reward: 0 });
      const arm = iter % cfg.strongEvery === 0 || !harnesses.length ? null : ucb1(harnesses.map((h) => o.arms.get(h)));
      const pref = arm ? arm.id : iter % cfg.strongEvery === 0 ? 'claude' : 'any';
      const res = await sw.agent(run, { id, role: 'cand', title: plateau ? `gen ${iter} (new approach)` : explorer ? `gen ${iter} (explorer)` : `gen ${iter}`, parent: parent && parent.id !== 'base' ? parent.id : 'lead', pref, cwd: work, prompt: this.prompt(o, id, work, parent, inspirations, explorer, plateau) });
      o.inflight.delete(parent?.id ?? 'base');
      const meta = res.ok ? extractJson(res.text) ?? {} : {};
      const idea = String(meta.idea ?? (res.ok ? 'unspecified change' : 'agent failed'));
      const family = String(meta.family ?? 'misc').toLowerCase().slice(0, 24);
      const author = run.agents.get(id)?.harness;
      let ev = { ok: false, score: NaN, error: res.error };
      const entry0 = { suspicious: false };
      let status = 'crash'; let accepted = false; let auditRes = null; let patch = ''; let size = null;
      const snap = join(o.optDir, 'snap', id);
      if (res.ok) {
        if (!sw.settings.mock) { mkdirSync(snap, { recursive: true }); for (const t of cfg.targets) if (existsSync(join(work, t))) cpSync(join(work, t), join(snap, t), { recursive: true }); }
        // novelty gate (ShinkaEvolve): a near-copy of an existing program is not worth an evaluation
        const text = sw.settings.mock ? idea : cfg.targets.map((t) => { try { return readFileSync(join(snap, t), 'utf8'); } catch { return ''; } }).join('\n');
        size = sw.settings.mock ? null : codeSize(text);
        o.texts ??= new Map();
        const threshold = sw.settings.mock ? 0.9 : 0.97;
        const dup = [...o.texts.entries()].slice(-40).find(([, t]) => t && similarity(t, text) >= threshold);
        o.texts.set(id, text);
        const champ = () => archive.champion;
        // a contender is anything that looks better than the champion or ties it with less code: it earns confirmation runs
        const contender = (sc) => champ() && relGain(sc, champ().score, cfg.direction) > -o.margin / 2;
        const tooGood = (sc) => champ() && relGain(sc, champ().score, cfg.direction) > Math.max(0.25, 10 * o.margin);
        ev = dup ? { ok: false, score: NaN, error: `not novel: near-duplicate of ${dup[0]}`, novelty: false } : await this.evaluate(o, id, snap, { contender, tooGood, holdout: true });
        status = ev.novelty === false ? 'not-novel' : !ev.ok ? 'crash' : 'discard';
        if (ev.ok && champ()) {
          const ch = champ();
          const gain = relGain(ev.score, ch.score, cfg.direction);
          const smaller = cfg.simplify && size != null && ch.size != null && gain >= 0 && size <= ch.size * 0.85;
          if (gain > o.margin || smaller) {
            accepted = true; status = gain > o.margin ? 'keep' : 'simpler';
            if (cfg.holdout && Number.isFinite(ch.holdout) && !(Number.isFinite(ev.holdout) && relGain(ev.holdout, ch.holdout, cfg.direction) >= -o.margin)) { accepted = false; status = 'holdout-regressed'; }
          }
          entry0.suspicious = gain > cfg.suspectGain;
          if ((accepted || entry0.suspicious) && cfg.audit) {
            patch = sw.settings.mock ? `+ ${idea}` : this.diff(o, ch.id === 'base' || !existsSync(join(o.optDir, 'snap', parent?.id ?? 'base')) ? 'base' : parent?.id ?? 'base', snap);
            auditRes = await this.audit(o, id, { idea, hypothesis: String(meta.hypothesis ?? ''), score: ev.score, parentScore: parent?.score ?? ch.score, suspicious: entry0.suspicious, gain }, patch, author);
            if (auditRes.verdict === 'suspect') { accepted = false; status = 'audit-rejected'; }
          }
        }
      }
      if (!sw.settings.mock) rmSync(work, { recursive: true, force: true });
      const pg = parent && ev.ok ? relGain(ev.score, parent.score, cfg.direction) : -Infinity;
      const verdict = verdictOf(ev.ok, pg, o.margin);
      const entry = { id, parent: parent?.id ?? 'base', gen: iter, island, family, idea, explorer, plateau, suspicious: entry0.suspicious, hypothesis: String(meta.hypothesis ?? '').slice(0, 400), prediction: String(meta.prediction ?? '').slice(0, 300), source: String(meta.source ?? '').slice(0, 300), score: ev.score, scores: ev.scores, ok: ev.ok, holdout: ev.holdout, accepted, size, harness: author, verdict, status, audit: auditRes, diag: String(ev.error ?? ev.output ?? (Number.isFinite(ev.score) ? `score ${ev.score}` : '')).slice(-800) };
      const champ = archive.add(entry);
      if (champ) { o.sinceGain = 0; o.champions++; } else o.sinceGain++;
      if (!ev.ok || status === 'audit-rejected' || status === 'holdout-regressed') {
        const f = { ts: Date.now(), idea, reason: status === 'audit-rejected' ? `audit: ${auditRes.reasons.join('; ')}` : status === 'holdout-regressed' ? 'better on dev, worse on held-out data (overfit)' : ev.error ?? 'failed evaluation' };
        o.failures.push(f); appendFileSync(join(o.optDir, 'failures.jsonl'), JSON.stringify(f) + '\n');
      }
      o.verdicts[verdict] = (o.verdicts[verdict] ?? 0) + 1;
      const cell = (x) => String(x ?? '').replace(/[\t\n]+/g, ' ');
      appendFileSync(join(o.optDir, 'results.tsv'), `${iter}\t${id}\t${entry.parent}\t${family}\t${Number.isFinite(ev.score) ? +ev.score.toPrecision(6) : ''}\t${status}\t${verdict}\t${cell(idea)}\t${cell(entry.prediction)}\n`);
      // one folder per experiment: hypothesis, prediction, every score, verdict, audit and the change itself
      const xdir = join(o.optDir, 'experiments', `${String(iter).padStart(3, '0')}-${id}`);
      mkdirSync(xdir, { recursive: true });
      writeFileSync(join(xdir, 'report.json'), JSON.stringify({ ...entry, gainVsParent: Number.isFinite(pg) ? pg : null, champion: champ, margin: o.margin }, null, 2));
      if (patch) writeFileSync(join(xdir, 'change.diff'), patch);
      if (champ && o.git) o.git.commit(snap, cfg.targets, `ratchet ${run.id}: ${id} score ${ev.score} (${family}) ${idea}`.slice(0, 300));
      if (arm) { arm.pulls++; if (ev.ok && pg > o.margin) arm.reward++; }
      sw.emit({ kind: 'cand.result', runId: run.id, agentId: id, score: ev.score, ok: ev.ok, champion: champ, idea, family, novel: ev.novelty !== false, explorer, hypothesis: entry.hypothesis, source: entry.source, status, verdict, prediction: entry.prediction, audit: auditRes });
      writeFileSync(join(o.optDir, 'archive.json'), JSON.stringify(archive.entries, null, 2));
      if (cfg.reflectEvery > 0 && iter % cfg.reflectEvery === 0 && !run.abort.signal.aborted) await this.reflect(o);
    }
  }

  async drive(o) {
    const { run, cfg, archive } = o;
    const sw = this.swarm;
    sw.emit({ kind: 'agent.start', runId: run.id, id: 'lead', role: 'lead', title: 'Baseline', parent: null, harness: null, account: null });
    run.agents.set('lead', { id: 'lead', role: 'lead', title: 'Baseline' });
    const say = (text) => sw.emit({ kind: 'agent.log', runId: run.id, agentId: 'lead', logKind: 'text', text });
    mkdirSync(join(o.optDir, 'snap', 'base'), { recursive: true });
    if (!sw.settings.mock) for (const t of cfg.targets) if (existsSync(join(sw.settings.dir, t))) cpSync(join(sw.settings.dir, t), join(o.optDir, 'snap', 'base', t), { recursive: true });
    // the baseline runs several times: its spread is the noise every later gain must beat
    const t0 = Date.now();
    const base = await this.evaluate(o, 'base', join(o.optDir, 'snap', 'base'), { runs: Math.max(1, cfg.baselineRuns), holdout: false });
    o.evalSec = (Date.now() - t0) / 1000 / Math.max(1, cfg.baselineRuns);
    sw.emit({ kind: 'agent.end', runId: run.id, agentId: 'lead', ok: base.ok, error: base.error ?? null });
    if (!base.ok) return sw.end(run, 'failed', `baseline evaluation failed: ${base.error ?? ''}`);
    o.noise = noiseOf(base.scores ?? [base.score]);
    o.margin = Math.max(Number(cfg.minGain) || 0, o.noise);
    let baseHold;
    if (cfg.holdout && !sw.settings.mock) {
      const stage = join(o.scratch, 'stage', 'base-holdout'); copyTree(sw.settings.dir, stage);
      baseHold = (await runEval(cfg.holdout, stage, cfg.timeoutSec)).score; rmSync(stage, { recursive: true, force: true });
    } else if (cfg.holdout) baseHold = base.score;
    const baseText = sw.settings.mock ? null : cfg.targets.map((t) => { try { return readFileSync(join(o.optDir, 'snap', 'base', t), 'utf8'); } catch { return ''; } }).join('\n');
    archive.add({ id: 'base', parent: null, gen: 0, island: 0, family: 'baseline', idea: 'unmodified workspace', score: base.score, scores: base.scores, ok: true, holdout: baseHold, size: baseText == null ? null : codeSize(baseText) });
    say(`Baseline ${+base.score.toPrecision(6)} over ${base.scores?.length ?? 1} run(s); noise ±${(o.noise * 100).toFixed(2)}%, so a candidate must gain more than ${(o.margin * 100).toFixed(2)}% to count. One evaluation takes ~${o.evalSec.toFixed(1)}s.${cfg.budgetMinutes ? ` Budget ${cfg.budgetMinutes} min.` : ''}`);
    if (!cfg.holdout) say('No held-out evaluation is configured (ratchet.json "holdout"): gains are measured on the development set only, so generalisation is not checked.');
    sw.emit({ kind: 'cand.result', runId: run.id, agentId: 'lead', score: base.score, ok: true, champion: true, idea: 'baseline', family: 'baseline' });
    await Promise.all(Array.from({ length: cfg.parallel }, () => this.lane(o)));
    this.finish(o);
  }

  finish(o) {
    try { o.git?.close(); } catch { /* best effort */ }
    try { rmSync(o.scratch, { recursive: true, force: true }); } catch { /* best effort */ }
    const { run, archive, cfg } = o;
    const ch = archive.champion;
    const champDir = join(o.optDir, 'champion');
    if (ch && !this.swarm.settings.mock && ch.id !== 'base') copyTree(join(o.optDir, 'snap', ch.id), champDir);
    const base = archive.entries.find((e) => e.id === 'base');
    const pct = (g) => `${(g * 100).toFixed(2)}%`;
    const gain = base && ch ? relGain(ch.score, base.score, cfg.direction) : 0;
    const hGain = base && ch && Number.isFinite(base.holdout) && Number.isFinite(ch.holdout) ? relGain(ch.holdout, base.holdout, cfg.direction) : null;
    const tried = archive.entries.filter((e) => e.id !== 'base');
    const count = (st) => tried.filter((e) => e.status === st).length;
    const minutes = (Date.now() - o.t0) / 60000;
    const why = run.abort.signal.aborted ? 'stopped by you' : cfg.maxIterations && o.n >= cfg.maxIterations ? `iteration limit (${cfg.maxIterations})` : cfg.budgetMinutes && minutes >= cfg.budgetMinutes ? `time budget (${cfg.budgetMinutes} min)` : 'finished';
    const top = archive.ranked().slice(0, 8).map((e) => `- **${e.id}** score ${Number(e.score).toPrecision(6)} · ${e.family} · ${e.idea}${e.verdict ? ` · hypothesis ${e.verdict}` : ''}`).join('\n');
    const chain = []; for (let e = ch; e; e = archive.entries.find((x) => x.id === e.parent)) chain.unshift(e);
    const lineage = chain.map((e) => `${e.id} (${Number(e.score).toPrecision(5)})`).join(' → ');
    const md = `# Optimisation result

Objective: ${cfg.objective}

| | development | held-out |
|---|---|---|
| baseline | ${Number(base?.score).toPrecision(6)} | ${Number.isFinite(base?.holdout) ? Number(base.holdout).toPrecision(6) : 'not configured'} |
| champion **${ch?.id}** | ${Number(ch?.score).toPrecision(6)} (${pct(gain)} better) | ${hGain == null ? '—' : `${Number(ch.holdout).toPrecision(6)} (${pct(hGain)} better)`} |

${hGain == null ? '' : hGain > o.margin ? 'The gain holds on held-out data.\n' : hGain >= -o.margin ? 'On held-out data the gain is within noise: do not count on it generalising.\n' : '**The champion is worse on held-out data: the gain is overfitting the development set.**\n'}
- run-to-run noise ±${pct(o.noise ?? 0)}; gains under ${pct(o.margin ?? 0)} were not counted, and every apparent win was re-run ${cfg.confirmRuns} more time(s)
- candidates: ${tried.length} (${count('keep')} kept, ${count('simpler')} kept for being simpler, ${count('discard')} no gain, ${count('crash')} failed, ${count('not-novel')} near-duplicates, ${count('audit-rejected')} rejected by the integrity audit, ${count('holdout-regressed')} overfit)
- hypotheses: ${o.verdicts.supported ?? 0} supported, ${o.verdicts.contradicted ?? 0} contradicted, ${o.verdicts.unresolved ?? 0} unresolved
- method families: ${archive.families().join(', ')}${tried.some((e) => e.suspicious) ? `\n- suspiciously large single-step gains flagged for scrutiny: ${tried.filter((e) => e.suspicious).map((e) => `${e.id} (${e.status})`).join(', ')}` : ''}${o.insights ? '\n- lessons from the run: `opt/insights.md`' : ''}
- time: ${minutes.toFixed(1)} min${cfg.budgetMinutes ? ` of ${cfg.budgetMinutes}` : ''}; stopped: ${why}
- lineage: ${lineage}

## Top programs
${top}

## Apply
Run \`opt apply\` to copy the champion's target files into the workspace.${o.git ? ` Every champion is also committed on branch \`${o.git.branch}\` of the workspace repository.` : ''}

Every experiment has a folder in \`opt/experiments/\` (hypothesis, prediction, all scores, verdict, audit, diff); the one-line log is \`opt/results.tsv\`.
`;
    run.report = md;
    writeFileSync(join(run.root, 'REPORT.md'), md);
    this.swarm.emit({ kind: 'run.report', runId: run.id, markdown: md, path: join(run.root, 'REPORT.md') });
    this.swarm.end(run, run.abort.signal.aborted ? 'stopped' : 'done');
  }

  apply() {
    const o = this.last;
    if (!o?.archive.champion || o.archive.champion.id === 'base') return 'no champion to apply';
    const id = o.archive.champion.id;
    for (const t of o.cfg.targets) { const s = join(o.optDir, 'snap', id, t); if (existsSync(s)) cpSync(s, join(this.swarm.settings.dir, t), { recursive: true }); }
    return `applied ${id} (score ${o.archive.champion.score}) to ${this.swarm.settings.dir}`;
  }
}

/** The user's research program (autoresearch's program.md): read by every agent. */
export function readProgram(dir) {
  for (const f of [join(dir, 'program.md'), join(dir, '.ratchet', 'program.md')]) {
    try { const t = readFileSync(f, 'utf8').trim(); if (t) return t.slice(0, 8000); } catch { /* next */ }
  }
  return '';
}

/** Git as the ratchet: each champion is committed on its own branch through a private worktree. */
function gitRatchet(dir, scratch, runId) {
  const git = (args, cwd = dir) => execFileSync('git', args, { cwd, stdio: ['ignore', 'pipe', 'pipe'], encoding: 'utf8' }).trim();
  try { if (git(['rev-parse', '--is-inside-work-tree']) !== 'true') return null; git(['rev-parse', 'HEAD']); } catch { return null; }
  const branch = `ratchet/${runId}`;
  const tree = join(scratch, 'git');
  try { git(['worktree', 'add', '-f', '-B', branch, tree, 'HEAD']); } catch { return null; }
  return {
    branch,
    commit(snap, targets, message) {
      try {
        for (const t of targets) if (existsSync(join(snap, t))) cpSync(join(snap, t), join(tree, t), { recursive: true });
        git(['add', '--', ...targets], tree);
        git(['-c', 'user.name=Ratchet', '-c', 'user.email=ratchet@localhost', 'commit', '-q', '-m', message], tree);
      } catch { /* nothing to commit or git unavailable */ }
    },
    close() { git(['worktree', 'remove', '--force', tree]); },
  };
}
