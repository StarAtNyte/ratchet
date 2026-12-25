const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const TOPICS = [
  'prior art and known results', 'numerical experiments', 'structural decomposition',
  'counterexample search', 'literature of adjacent fields', 'formal / symbolic approach',
];

const SCENARIO = new Map();
const DEMO_HIT = new Set();
const roleOf = (prompt) => /\[\[ROLE:([\w-]+)\]\]/.exec(prompt)?.[1] ?? 'worker';

import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

/** Simulated agent: no CLI, no quota. Mirrors the real result contract. */
export async function runMock(args) {
  const res = await runMockInner(args);
  // simulated token usage so the cost and token meters have something to show
  const tokens = 2000 + Math.floor(Math.random() * 18000);
  return { ...res, usage: { input_tokens: Math.floor(tokens * 0.8), output_tokens: Math.floor(tokens * 0.2), cost_usd: +(tokens * 0.000004).toFixed(4) } };
}

async function runMockInner({ account, prompt, onLog, signal, cwd }) {
  const role = roleOf(prompt);
  // a worker in its own worktree leaves a file there, so merging can be seen end to end
  if (role === 'org-work' && cwd && /a git worktree at /.test(prompt)) {
    const id = /assigned you ticket ([\w.-]+):/.exec(prompt)?.[1] ?? 'T';
    try { mkdirSync(join(cwd, 'work'), { recursive: true }); writeFileSync(join(cwd, 'work', `${id}.txt`), `${id} by ${account.id}\n`); } catch { /* fine */ }
  }
  const step = async (kind, text, ms = 500 + Math.random() * 900) => {
    if (signal?.aborted) throw new Error('aborted');
    await sleep(ms);
    onLog({ kind, text });
  };

  // test scenarios, chosen by a marker in the prompt; each counts its own calls
  const sc = /\[\[MOCK:([\w-]+)\]\]/.exec(prompt)?.[1];
  if (sc) {
    const key = prompt.split('\n')[0]; const n = (SCENARIO.get(key) ?? 0) + 1; SCENARIO.set(key, n);
    if (sc === 'stall' && n === 1) { onLog({ kind: 'tool', text: 'Bash make bench' }); await new Promise((_, rej) => signal?.addEventListener('abort', () => rej(new Error('aborted')), { once: true })); }
    if (sc === 'model' && !account.model) return { ok: false, limited: false, error: "The 'gpt-6.3-astra' model is not supported when using Codex with a ChatGPT account." };
    if (sc === 'crash' && n === 1) { onLog({ kind: 'tool', text: 'Edit src/kernel.py' }); onLog({ kind: 'tool', text: 'Bash pytest -q' }); return { ok: false, limited: false, text: 'Tiling done, tests half run.', error: 'connection reset by peer' }; }
    if (sc === 'rate' && n === 1) return { ok: false, limited: true, resetAt: Date.now() + 1800_000, error: '429 Too Many Requests: rate limit exceeded' };
    await sleep(100);
    return { ok: true, text: /A colleague \(/.test(prompt) ? `continued from the handover (model ${account.model ?? 'default'})` : `done (model ${account.model ?? 'default'}, effort ${account.effort ?? 'default'})` };
  }

  if (account.id.endsWith('-2') && account.harness === 'claude' && !DEMO_HIT.has(account.id)) {
    DEMO_HIT.add(account.id);
    await sleep(600);
    return { ok: false, limited: true, resetAt: Date.now() + 75_000, error: 'Claude usage limit reached. Your limit will reset at 3pm.' };
  }

  try {
    if (role.startsWith('org-')) return await mockOrg(role, prompt, step);
    if (role === 'plan') {
      await step('text', 'Reading the workspace and decomposing the task into independent lines of attack.');
      await step('tool', 'Glob **/*');
      await step('text', 'Six lines of attack; mixing harnesses so every claim has a cross-model checker.');
      const subtasks = TOPICS.map((t, i) => ({
        title: t[0].toUpperCase() + t.slice(1),
        objective: `Establish what ${t} says about the question.`,
        prompt: `Investigate: ${t}. Report concrete, checkable claims.`,
        non_goals: ['re-deriving results another line covers'],
        harness: i % 2 ? 'codex' : 'claude',
        difficulty: ['low', 'medium', 'high'][i % 3],
      }));
      return { ok: true, text: `\`\`\`json\n${JSON.stringify({ complexity: 'complex', subtasks })}\n\`\`\`` };
    }

    if (role === 'cand') {
      await step('tool', 'Read kernel.py');
      await step('text', 'Trying a tiled variant of the inner loop.');
      await step('tool', 'Bash python bench.py');
      const fam = ['tiling', 'fusion', 'vectorize', 'cache-blocking', 'unroll'][Math.floor(Math.random() * 5)];
      const knob = ['block size', 'unroll factor', 'vector width', 'tile shape', 'prefetch distance'][Math.floor(Math.random() * 5)];
      return { ok: true, text: `\`\`\`json\n${JSON.stringify({ idea: `${fam} of the hot loop with ${knob} ${2 ** (2 + Math.floor(Math.random() * 6))}`, family: fam, hypothesis: `${fam} cuts memory traffic in the inner loop`, prediction: '-5% time; no change would contradict it' })}\n\`\`\`` };
    }

    if (role === 'reflect') {
      await step('text', 'Reading the experiment log.');
      return { ok: true, text: '**Works**\n- tiling of the hot loop (c3, c7): fewer cache misses\n\n**Does not work**\n- unrolling beyond 8: no gain beyond noise\n\n**Untried**\n- fusing the reduction with the exponent pass: one memory sweep instead of two' };
    }

    if (role === 'audit') {
      await step('text', 'Reading the diff for hard-coded answers, special cases and timing tricks.');
      const bad = Math.random() < 0.15;
      return { ok: true, text: `\`\`\`json\n${JSON.stringify(bad ? { verdict: 'suspect', reasons: ['returns a cached result when the input size matches the benchmark'] } : { verdict: 'clean', reasons: [] })}\n\`\`\`` };
    }

    if (role === 'worker') {
      await step('tool', 'WebSearch survey of recent results');
      await step('text', 'Found two promising threads; testing the stronger one.');
      await step('tool', 'Bash python experiment.py --n 4096');
      await step('text', 'Experiment finished; writing up claims with sources.');
      const spawn = Math.random() < 0.35 && !/\[\[DEPTH:2\]\]/.test(prompt)
        ? [{ title: 'Sub-question: edge cases', prompt: 'Probe edge cases of the main claim.', harness: 'any' }] : [];
      const claims = [
        { text: `Finding A (${(Math.random() * 100).toFixed(0)}): the bound tightens under the stated constraint.`, source: 'https://arxiv.org/abs/2506.13131 section 3' },
        { text: 'Finding B: naive approach fails past n=2^12; structured variant holds.', source: 'command: python bench.py --n 4096' },
      ];
      return { ok: true, text: `Summary of findings.\n\`\`\`json\n${JSON.stringify({ claims, spawn })}\n\`\`\`` };
    }

    if (role === 'verify') {
      const ids = [...prompt.matchAll(/\(id: ([\w.]+)\)/g)].map((m) => m[1]);
      await step('tool', 'Read findings/…');
      await step('text', 'Re-deriving each claim independently.');
      await step('tool', 'Bash python recheck.py');
      const verdicts = ids.map((id) => {
        const r = Math.random();
        return { id, verdict: r < 0.65 ? 'confirmed' : r < 0.85 ? 'unclear' : 'refuted', note: r < 0.65 ? 'Reproduced independently.' : r < 0.85 ? 'Plausible, could not fully reproduce.' : 'Counterexample found at n=37.', evidence: r < 0.65 ? 'bench.py --n 4096: max error 3.1e-7 (structured), 0.42 (naive)' : '' };
      });
      return { ok: true, text: `\`\`\`json\n${JSON.stringify({ verdicts })}\n\`\`\`` };
    }

    if (role === 'rank') {
      const n = [...prompt.matchAll(/^Match (\d+)$/gm)].length;
      await step('text', `Judging ${n} pairwise matches.`);
      return { ok: true, text: `\`\`\`json\n${JSON.stringify({ winners: Array.from({ length: n }, (_, i) => ({ match: i + 1, winner: Math.random() < 0.5 ? 'A' : 'B' })) })}\n\`\`\`` };
    }

    if (role === 'judge') {
      await step('text', 'Scoring the report against the rubric.');
      const r = () => +(0.6 + Math.random() * 0.35).toFixed(2);
      const sc = { accuracy: r(), citations: r(), completeness: r(), sources: r(), efficiency: r() };
      return { ok: true, text: `\`\`\`json\n${JSON.stringify({ ...sc, overall: +((sc.accuracy + sc.citations + sc.completeness + sc.sources + sc.efficiency) / 5).toFixed(2), why: 'Mostly well supported; two claims rest on one source.' })}\n\`\`\`` };
    }

    await step('text', 'Merging findings, discarding refuted claims, flagging unclear ones.');
    await step('text', 'Drafting report.', 1200);
    return { ok: true, text: '# Report (mock)\n\n## Summary\nSimulated swarm run. Confirmed claims carry a cross-model check; refuted claims were dropped.\n\n## Confirmed\n- See the claim ledger.\n\n## Open questions\n- Everything marked unclear.\n\n\`\`\`json\n{"meta_review":["Several lines cited a single source; require two independent sources per claim."],"next_lines":["Re-run the structured variant at n=2^14 to test the bound."]}\n\`\`\`' };
  } catch (e) {
    return { ok: false, text: '', error: e.message, limited: false };
  }
}

const pick = (a) => a[Math.floor(Math.random() * a.length)];
const json = (o, pre = '') => ({ ok: true, text: `${pre}\n\`\`\`json\n${JSON.stringify(o)}\n\`\`\`` });

/** Organisation roles: director, leads, workers and reviewers, with a realistic share of rework. */
async function mockOrg(role, prompt, step) {
  if (role === 'org-desk') {
    const last = /\nuser: ([^\n]*)\n(?![\s\S]*\nuser: )/.exec(prompt)?.[1] ?? '';
    if (/^(fix|rename|add a flag|typo)\b/i.test(last.trim())) return json({ work: true, express: { title: 'Fix the off-by-one in the loop', role: 'engineer', brief: last, acceptance: ['the loop covers every element', 'tests pass'], deliverable: 'the fix', files: ['src/kernel.py'] } });
    if (!/^(hi|hello|hey|halo)\b|\?|what is|who are you|cool|thanks/i.test(last.trim())) return { ok: true, text: '```json\n{"work":true}\n```' };
    await step('text', 'Conversation, not work: answering directly.');
    return { ok: true, text: '```json\n{"work":false,"reply":"Hi! This workspace holds a small softmax kernel and its benchmark. Give me a goal and I will set up the team."}\n```' };
  }
  if (role === 'org-plan') {
    const said = /\nuser: ([^\n]*)\n(?![\s\S]*\nuser: )/.exec(prompt)?.[1] ?? '';
    if (/^(hi|hello|hey|halo|thanks?)\b|^what is this\b/i.test(said.trim())) {
      await step('tool', 'Read README.md');
      return { ok: true, text: `Hi! This workspace holds a small kernel project.\n\`\`\`json\n${JSON.stringify({ mode: 'answer', reply: 'Hi! This workspace holds a small softmax kernel and its benchmark. Give me a goal and I will set up the team.', workstreams: [] })}\n\`\`\`` };
    }
    await step('tool', 'Glob **/*');
    await step('text', 'Reading the workspace to scope the goal.');
    const ws = [
      { title: 'Literature and prior art', objective: 'Establish what is known and the strongest baseline.', kind: 'research', acceptance: ['At least 3 primary sources cited with the mechanism each uses', 'Baseline named with its reported number'], brief: 'Survey, then pick the baseline.' },
      { title: 'Prototype and measure', objective: 'Build the most promising method and measure it against the baseline.', kind: 'build', acceptance: ['Prototype runs from one command', 'Measured against the baseline on the same split'], brief: 'Code-heavy; tests required.' },
      { title: 'Falsification', objective: 'Try to break the leading idea.', kind: 'experiment', acceptance: ['At least two adversarial cases run with their outputs recorded'], brief: 'A refutation counts as success.' },
    ];
    return json({ reply: 'I will run this as three workstreams: a literature line to fix the baseline, a build line that prototypes the best method and measures it, and a falsification line that tries to break it. Each ticket is reviewed by a different model family before it counts.', done: false, workstreams: ws }, 'Plan ready.');
  }
  if (role === 'org-lead') {
    await step('text', 'Splitting the workstream into tickets.');
    const n = 2 + Math.floor(Math.random() * 2);
    const tickets = Array.from({ length: n }, (_, i) => ({
      key: String.fromCharCode(97 + i), title: pick(['Survey recent papers', 'Reproduce the baseline', 'Implement tiled variant', 'Write the benchmark harness', 'Ablate the cache size', 'Search counterexamples', 'Profile the hot loop', 'Check units and edge cases']),
      role: i % 2 ? 'engineer' : 'researcher', brief: 'Do the work described in the title and report checkable evidence.',
      acceptance: ['Evidence for every claim (url, file:line or command output)', 'Result compared with the baseline'], deliverable: 'notes.md with results',
      files: i % 2 ? ['src/kernel.py'] : [], deps: i === n - 1 && n > 2 ? ['a'] : [], difficulty: pick(['low', 'medium', 'high']),
    }));
    return json({ tickets });
  }
  if (role === 'org-work') {
    // a goal that says "mockblock": the first try of each ticket reports it is blocked, so unblocking can be tested
    if (/mockblock/i.test(prompt) && !/Unblock T\d+|Your blocker was removed/.test(prompt)) {
      await step('text', 'The benchmark data file this needs is missing, so I cannot run it.');
      return json({ summary: 'could not start: bench/data.json is missing', artifacts: [], evidence: [], results: [], status: 'blocked', blocker: 'bench/data.json is missing from the workspace' });
    }
    const slow = Number(process.env.RATCHET_MOCK_SLOW ?? 1);
    await step('text', 'Plan:\n- [ ] Read the code and earlier attempts\n- [ ] Measure the baseline\n- [ ] Try the change and measure it\n- [ ] Write up the result');
    await step('text', 'I am reading the kernel and the earlier attempts first, so the measurement compares like with like.');
    await step('tool', pick(['Read src/kernel.py', 'Search "softmax tiling"', 'Grep "baseline" in src']));
    await step('tool', 'Read bench.py');
    await step('text', 'Plan:\n- [x] Read the code and earlier attempts\n- [ ] Measure the baseline\n- [ ] Try the change and measure it\n- [ ] Write up the result');
    await step('tool', 'python bench.py --n 4096', 900 * slow);
    await step('text', pick(['The baseline runs at 41.2 ms on this machine; now trying the tiled version.', 'Baseline measured: 41.2 ms. Next, the change.']));
    await step('tool', pick(['pytest -q', 'python bench.py --n 4096 --tiled']), 900 * slow);
    await step('text', 'Plan:\n- [x] Read the code and earlier attempts\n- [x] Measure the baseline\n- [x] Try the change and measure it\n- [ ] Write up the result');
    return json({ summary: `Done: ${pick(['baseline reproduced at 41.2 ms', 'tiled variant 1.37x faster than baseline', 'three sources agree on the mechanism', 'found a counterexample at n=37'])}.`, artifacts: ['notes.md'], evidence: [{ claim: 'Measured result', source: 'command: python bench.py --n 4096 -> 30.1 ms' }], status: 'done' }, 'Summary of the work.');
  }
  if (role === 'org-review') {
    await step('tool', 'Read notes.md');
    await step('tool', 'Bash python bench.py --n 4096');
    const attempt = Number(/attempt (\d+) of/.exec(prompt)?.[1] ?? 1);
    const r = Math.random();
    const verdict = attempt === 1 ? (r < 0.5 ? 'accept' : r < 0.9 ? 'revise' : 'reject') : r < 0.8 ? 'accept' : 'revise';
    const met = verdict === 'accept';
    return json({ verdict, score: met ? 7 + Math.floor(Math.random() * 3) : 3 + Math.floor(Math.random() * 3), criteria: [{ n: 1, met: true, note: 'sources open and match', anchor: 'notes.md:12, https://arxiv.org/abs/2401.01234' }, { n: 2, met, note: met ? 'reproduced 30.4 ms vs 41.0 ms baseline' : 'no comparison on the same split', anchor: met ? '`python3 bench.py --seed 0` -> 30.4 ms' : '' }], feedback: met ? 'Solid.' : verdict === 'revise' ? 'Compare against the baseline on the same split and seed, and give the exact command.' : 'This approach cannot meet the criterion; measure end-to-end instead of the micro-benchmark.' });
  }
  if (role === 'org-lead-review') {
    await step('text', 'Reviewing the tickets against the workstream criteria.');
    const canAdd = !/No more tickets can be added/.test(prompt);
    const more = canAdd && Math.random() < 0.35;
    return json({ verdict: more ? 'needs_more' : 'complete', summary: 'Accepted tickets establish the baseline and a measured improvement; one rejected approach is recorded as a dead end.', followups: more ? [{ key: 'f', title: 'Close the remaining gap', role: 'engineer', brief: 'Re-scope the rejected ticket end-to-end.', acceptance: ['End-to-end number reported'], deliverable: 'notes.md', files: [], deps: [], difficulty: 'medium' }] : [] });
  }
  if (role === 'org-chat') {
    await step('text', 'Checking the board.');
    return json({ reply: 'Noted. The team is mid-way: tickets in review are being checked by another model family. Your instruction now goes to every agent that starts from here.', stop: false });
  }
  if (role === 'org-brief') {
    return json({ brief: { where: 'The baseline reproduces at 41.2 ms; a tiled version reached 30.1 ms.', running: 'This machine: measuring the tiled version at a larger size.', stuck: 'Nothing.', next: 'Re-measure at n=2^14, then write it up.' },
      milestones: [{ title: 'Reproduce the baseline', state: 'done', detail: '41.2 ms on the reference input', why: '' }, { title: 'Try a tiled version', state: 'working', detail: '30.1 ms so far', why: 'Making progress: each attempt is faster' }, { title: 'Confirm at a larger size', state: 'todo', detail: 'After the tiled version', why: '' }],
      known: ['The baseline is 41.2 ms'], ruledOut: ['Unrolling the inner loop'], open: ['Does it hold at n=2^14?'],
      needs: [{ question: 'Should the team also try the GPU path?', options: ['Yes, try it', 'No, CPU only'] }],
      target: { metric: 'softmax latency (ms)', goal: 30, start: 41.2, better: 'lower', best: { value: 30.1, ticket: 'T3', note: 'tiled' } } });
  }
  if (role === 'org-triage') {
    const said = /\nUser: ([^\n]*)/.exec(prompt)?.[1] ?? '';
    return json({ reply: /\?|status|how/i.test(said) ? '13 of 28 tickets are accepted; two are unfinished and will continue when you say so.' : 'On it.', action: /\?|status|how/i.test(said) ? 'answer' : /new|also|instead/i.test(said) ? 'new_work' : 'continue' });
  }
  if (role === 'org-report') {
    await step('text', 'Writing the report.', 900);
    return { ok: true, text: '## What we established\n\n- The baseline reproduces at **41.2 ms** (T1, accepted).\n- A tiled variant is **1.37x faster** on the same split, independently re-measured (T3, accepted).\n\n## Dead ends\n\n- Micro-benchmark-only speedups were rejected by review: they did not hold end to end.\n\n## Next\n\n- Try the tiled variant at n=2^14.\n\n```json\n{"verdict":"partial","next":["Run the tiled variant at n=2^14"]}\n```' };
  }
  return json({});
}
