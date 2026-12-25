/**
 * Ratchet full screen: it takes over the terminal the way Claude Code does. The conversation scrolls in the middle,
 * the chat and its state sit on top, the team's live work and anything that needs you sit just above a boxed input,
 * and typing / opens a list of commands. Leaving puts the terminal back as it was; the work goes on in the background.
 */
import { homedir } from 'node:os';
import { readFileSync } from 'node:fs';
import { k, width, head, spread } from './look.mjs';
import { running } from './client.mjs';
import { PRESETS } from './endpoints.mjs';
import { State, show, parseGoal, parseTeam, team, openUrl, title, openNeeds, tick, PASS, one, tint } from './cli.mjs';

const out = process.stdout;
const TOKEN = /\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07|[\s\S]/gu;

/** A styled line cut to n columns, escapes kept. */
export function fit(s, n) {
  let o = ''; let w = 0;
  for (const [t] of String(s).matchAll(TOKEN)) {
    if (t[0] === '\x1b') { o += t; continue; }
    if (t === '\n' || t === '\r') continue;
    if (w >= n) continue;
    o += t; w++;
  }
  return `${o}\x1b[0m`;
}
/** A styled line broken into rows of n columns; the colour in force carries over to the next row. */
export function rows(s, n) {
  const res = []; let o = ''; let w = 0; let sgr = '';
  for (const [t] of String(s).matchAll(TOKEN)) {
    if (t === '\n') { res.push(`${o}\x1b[0m`); o = sgr; w = 0; continue; }
    if (t[0] === '\x1b') { o += t; if (t.endsWith('m')) sgr = /\x1b\[0?m/.test(t) ? '' : sgr + t; continue; }
    if (w >= n) { res.push(`${o}\x1b[0m`); o = sgr; w = 0; }
    o += t; w++;
  }
  res.push(`${o}\x1b[0m`);
  return res;
}

const COMMANDS = [
  ['status', '', 'where it stands: tasks, agents, spend'],
  ['pause', '[minutes]', 'pause the team now, optionally for a while'],
  ['resume', '', 'earlier chats, in any folder: pick one to open and continue'],
  ['continue', '', 'pick the open chat up again'],
  ['agents', '', 'every running agent: where, how long, what it last said'],
  ['agent', '[id]', 'pick a working agent and open its log (or ↓ from the input)'],
  ['log', '<agent|task>', 'open one agent\'s full log'],
  ['tasks', '', 'every task and its state'],
  ['btw', '<question>', 'ask the lead something on the side, without changing the work'],
  ['new', '<goal>', 'start another chat'],
  ['commit', '[push]', 'commit the workspace in your name'],
  ['push', '', 'push it to its remote'],
  ['publish', '', 'publish it as a private GitHub repository'],
  ['accept', '<task>', 'accept a task (when it finishes, if it is still running)'],
  ['rework', '<task> <note>', 'send a task back with a note'],
  ['drop', '<task>', 'stop a task and drop it'],
  ['handover', '<agent>', 'move a stuck agent to another account'],
  ['yes', '', 'approve the plan'],
  ['no', '<why>', 'send the plan back'],
  ['stop', '', 'stop the open chat'],
  ['watch', '', 'every agent step in the conversation (on/off)'],
  ['details', '', 'show or hide the live team panel (Ctrl+T)'],
  ['setup', '', 'team, models, accounts, parallel agents, git, sandbox: step by step'],
  ['team', '[role harness,…]', 'who leads, works and reviews (pick from lists)'],
  ['usage', '', 'every account: quota bars, resets, limits, spend'],
  ['models', '[use|rm]', 'add a model through an API, step by step'],
  ['mode', 'yolo|auto', 'agents without or with a sandbox'],
  ['set', '<key> <value>', 'agents, slots, push, autoresume…'],
  ['dir', '[path]', 'the workspace folder'],
  ['cost', '', 'tokens and spend of the open chat'],
  ['diagnose', '', 'what has slowed this chat down and where it got stuck'],
  ['web', '', 'the same chats in the browser'],
  ['clear', '', 'clear the conversation view'],
  ['help', '', 'keys and commands'],
  ['quit', '', 'leave; the work goes on in the background'],
];
const SPIN = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
const ago = (t) => { const m = Math.max(0, Math.round((Date.now() - (t ?? Date.now())) / 60000)); return m < 60 ? `${m}m` : `${Math.floor(m / 60)}h${m % 60 ? `${m % 60}m` : ''}`; };
const fam = (acct) => String(acct ?? '').replace(/~$/, '').replace(/-\d+$/, '');
const cap = (s) => String(s ?? '').charAt(0).toUpperCase() + String(s ?? '').slice(1);
const plainLine = (s) => String(s ?? '').replace(/\x1b\[[0-9;]*m/g, '').replace(/\s+/g, ' ').trim();

// the ratchet wheel, small: six pixel rows in three rows of half blocks
const WHEEL = ['.#.#.#.', '#######', '##...##', '##...##', '#######', '.#.#.#.'];
const mark = () => [0, 2, 4].map((y) => [...WHEEL[y]].map((t, x) => { const b = WHEEL[y + 1][x] === '#'; return t === '#' ? (b ? '█' : '▀') : b ? '▄' : ' '; }).join(''));
/** The opening card: the mark and name, who leads and works, the folder, and how to begin. */
function welcome({ dir, on, roster, mock, started, chats, live }) {
  const VERSION = (() => { try { return JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version; } catch { return ''; } })();
  const fams = [...new Set(on.map((a) => a.harness))];
  const lead = roster?.director ?? fams[0];
  const workers = roster?.workers?.length ? roster.workers : fams.filter((f) => f !== lead);
  const m = mark();
  const w = Math.min((out.columns || 100) - 4, 78);
  const line = (s = '') => `${k.faint('│')} ${s}${' '.repeat(Math.max(0, w - 4 - width(s)))} ${k.faint('│')}`;
  const team = on.length ? `${k.green(lead)} ${k.mute('leads')} ${k.faint('·')} ${k.amber((workers.length ? workers : [lead]).join(', '))} ${k.mute('work')} ${k.faint('·')} ${k.mute(fams.length > 1 ? 'reviews cross model families' : 'a separate agent reviews')}` : k.amber('no accounts yet: /account add claude, or ratchet models add');
  const card = [
    k.faint(`╭${'─'.repeat(w - 2)}╮`),
    line(`${k.amber(m[0])}  ${k.b(k.text('Ratchet'))} ${k.faint(VERSION ? `v${VERSION}` : '')}`),
    line(`${k.amber(m[1])}  ${k.mute('a lead and a team of coding agents')}`),
    line(`${k.amber(m[2])}  ${k.faint(caps2('lead + team'))}`),
    line(),
    line(team),
    line(`${k.mute('folder')} ${k.text(dir)}${mock ? k.faint(' · simulated') : ''}`),
    k.faint(`╰${'─'.repeat(w - 2)}╯`),
  ];
  const tips = live ? [`${k.text(`${live} chat${live > 1 ? 's are' : ' is'} working here`)} ${k.mute('— opening the latest. Type to talk to its lead.')}`]
    : [`${k.mute('1.')} ${k.text('Describe a goal')} ${k.mute('— the lead plans it, workers build it, reviewers check it')}`,
      `${k.mute('2.')} ${k.text('Talk to it any time')} ${k.mute('— "status", "pause for 10 minutes", "commit and push"')}`,
      `${k.mute('3.')} ${k.text('/')} ${k.mute('for commands,')} ${k.text('/chats')} ${k.mute(chats ? `for the ${chats} earlier here` : 'to come back to earlier work')}`];
  return ['', ...card.map((l) => ` ${l}`), '', ` ${k.mute(live ? '' : 'Getting started')}`, ...tips.map((t) => `  ${t}`), started ? `  ${k.faint('Ratchet started in the background; it keeps working after you leave.')}` : ''].filter((x, i, a) => x !== '' || a[i - 1] !== '').join('\n');
}
const caps2 = (s) => s.toUpperCase().split('').join(' ');

/**
 * A step, said plainly: Claude's tool calls ("Read x", "Edit x") stay; shell commands read as what they do, from the
 * main command of the line (cd, export, VAR= and echo set-up dropped). Returns { icon, text, raw }.
 */
export function human(x) {
  const short = (p) => String(p ?? '').replace(/^["']|["']$/g, '').replace(/^.*\/(\.ratchet\/(?:worktrees|runs)\/[^/]+\/)/, '').split('/').slice(-2).join('/');
  const tool = /^(Read|Edit|Write|MultiEdit|Grep|Glob|Search|WebFetch|WebSearch|Task|TodoWrite|NotebookEdit|LS)\b:?\s*(.*)$/s.exec(x);
  if (tool) {
    const [, t, rest] = tool;
    const icon = { Read: k.blue('◇'), Edit: k.amber('✎'), MultiEdit: k.amber('✎'), Write: k.amber('✎'), NotebookEdit: k.amber('✎'), Grep: k.blue('⌕'), Glob: k.blue('⌕'), Search: k.blue('⌕'), LS: k.blue('⌕'), WebFetch: k.teal('↗'), WebSearch: k.teal('↗'), Task: k.teal('⇉'), TodoWrite: k.faint('☐') }[t];
    const what = t === 'Read' || t === 'Edit' || t === 'Write' || t === 'MultiEdit' ? `${t === 'Read' ? 'Read' : t === 'Write' ? 'Wrote' : 'Edited'} ${short(rest.split(/\s/)[0])}` : t === 'TodoWrite' ? 'Updated its to-do list' : t === 'Task' ? `Asked a helper: ${rest}` : `${t === 'WebFetch' ? 'Opened' : t === 'WebSearch' ? 'Searched the web for' : 'Searched'} ${rest}`;
    return { icon, text: one(what, 70), raw: '' };
  }
  const cmd = x.replace(/<<'?(\w+)'?[\s\S]*?\n\1\b/g, '<<…');
  const parts = cmd.split(/\s*(?:&&|\|\||;|\n)\s*/).map((p) => p.trim()).filter(Boolean)
    .filter((p) => !/^(cd|export|set|echo|printf|true|:|source|\.)\b|^\w+=\S*$/.test(p));
  const bare = (p) => { let q = p.replace(/^[({\s]+|[)}\s]+$/g, ''); for (let i = 0; i < 4; i++) q = q.replace(/^(?:time|nice(?:\s+-n\s*-?\d+)?|timeout\s+\S+|env(?:\s+\w+=\S+)+|stdbuf\s+\S+|\w+=\S+|sudo)\s+/, ''); return q; };
  // the step that matters most on the line: tests, then builds, runs, edits, reads, searches, the rest
  const rank = (p) => { const q = bare(p); const c = q.split(/\s+/)[0]?.split('/').pop() ?? ''; return /\btest\b|pytest/.test(q) ? 7 : /^(make|cmake|ninja|clang\+\+|clang|gcc|g\+\+|nvcc|rustc)$/.test(c) || /^\S+\s+(build|compile)\b/.test(q) ? 6 : /^(python3?|node|bun|deno|cargo|go|npm|pnpm|yarn|blood|uv|bash|sh|ollama|curl|wget|gh)$/.test(c) ? 5 : /^(nvidia-smi|git)$/.test(c) ? 4 : /\bsed\s+-i\b|apply_patch|tee\s|>\s*\S/.test(q) ? 4 : /^(cat|sed|head|tail|diff|less|bat|nl)$/.test(c) ? 3 : /^(grep|rg|ag)$/.test(c) ? 2 : /^(ls|find|tree|du|wc|stat|which)$/.test(c) ? 1 : 0; };
  const best = parts.reduce((m, p) => (rank(p) > rank(m) ? p : m), parts[0] ?? cmd);
  const main = bare(best); const w = main.split(/\s+/); const c0 = w[0]?.split('/').pop() ?? '';
  const files = (s) => [...new Set((s.match(/[\w.~/-]+\.(?:py|ipynb|md|json|jsonl|txt|log|sh|js|mjs|ts|rs|go|c|cc|cu|cuh|cpp|h|hpp|blood|ptx|toml|yaml|yml|csv|lock|cfg)\b/g) ?? []).map(short))];
  const raw = one(cmd.replace(/\s+/g, ' '), 200);
  const all = files(cmd);
  const list = (fs) => `${fs.slice(0, 3).join(', ')}${fs.length > 3 ? ` +${fs.length - 3}` : ''}`;
  if (/^(cat|sed|head|tail|less|more|bat|nl|wc|xxd|od|diff|cmp)$/.test(c0) && !/\bsed\s+-i\b/.test(main) && !/>\s*\S/.test(main)) return { icon: k.blue('◇'), text: all.length ? `Read ${list(all)}` : c0 === 'diff' ? 'Compared files' : 'Read a file', raw };
  if (/^(grep|rg|ag|ack)$/.test(c0)) { const pat = /(?:-\S+\s+)*['"]([^'"]+)['"]/.exec(main.slice(c0.length))?.[1] ?? w.find((t, i) => i && !t.startsWith('-')) ?? ''; return { icon: k.blue('⌕'), text: `Searched for "${one(pat, 30)}"${all.length ? ` in ${list(all)}` : ''}`, raw }; }
  if (/^(ls|find|tree|du|stat|file|pwd|which|type)$/.test(c0)) return { icon: k.blue('⌕'), text: c0 === 'which' || c0 === 'type' ? 'Checked which tools are installed' : 'Looked around the files', raw };
  if (/^(pytest|cargo|go|npm|pnpm|yarn|node|deno|bun|make|cmake|ninja|clang\+\+|clang|gcc|g\+\+|nvcc|rustc|blood|uv|pip|python3?|bash|sh|zsh)$/.test(c0) || /\.venv\/bin\/python/.test(main)) {
    const sub = w[1] ?? '';
    if (/\btest\b|pytest|--test\b/.test(main)) return { icon: k.green('▶'), text: 'Ran the tests', raw };
    if (/^(build|compile)$/.test(sub) || /^(make|cmake|ninja|clang\+\+|clang|gcc|g\+\+|nvcc|rustc)$/.test(c0)) return { icon: k.amber('⚙'), text: `Built ${all.find((f) => /\.(cu|c|cc|cpp|rs|blood)$/.test(f)) ?? (/--release/.test(main) ? 'a release build' : 'the code')}`, raw };
    if (/^(pip|uv)$/.test(c0) && /install|add|sync/.test(main)) return { icon: k.amber('⚙'), text: 'Installed packages', raw };
    if (/^(python3?|node|bun|deno|bash|sh)$/.test(c0) && / - <<|-c ["']|<<…/.test(main)) return { icon: k.green('▶'), text: 'Ran a short script', raw };
    return { icon: k.green('▶'), text: `Ran ${all[0] ?? w.slice(0, 2).join(' ')}`, raw };
  }
  if (/^(nvidia-smi|nvtop|rocm-smi)$/.test(c0)) return { icon: k.teal('◈'), text: 'Checked the GPU', raw };
  if (/^(ps|top|htop|uptime|free|nproc|lscpu|pgrep)$/.test(c0)) return { icon: k.teal('◈'), text: 'Checked the machine', raw };
  if (c0 === 'git') return { icon: k.teal('⎇'), text: `git ${w[1] ?? ''}`.trim(), raw };
  if (/^(cp|mv|rm|mkdir|ln|touch|chmod|tar|unzip)$/.test(c0)) return { icon: k.amber('✎'), text: { cp: 'Copied', mv: 'Moved', rm: 'Removed', mkdir: 'Made a folder', ln: 'Linked', touch: 'Created', chmod: 'Made executable', tar: 'Packed/unpacked', unzip: 'Unpacked' }[c0] + (all.length ? ` ${list(all)}` : ''), raw };
  if (/^(curl|wget|gh|ollama)$/.test(c0)) return { icon: k.teal('↗'), text: c0 === 'ollama' ? `ollama ${w[1] ?? ''}`.trim() : `Fetched ${one(w.find((t) => /^https?:/.test(t)) ?? '', 50) || 'from the web'}`, raw };
  if (/^sleep$/.test(c0)) return { icon: k.faint('◷'), text: 'Waited', raw };
  if (/apply_patch|\bsed\s+-i\b|tee\s|>\s*\S/.test(cmd)) return { icon: k.amber('✎'), text: `Edited ${list(all) || 'files'}`, raw };
  return { icon: k.faint('▸'), text: one(main, 60), raw: main.length > 60 ? raw : '' };
}

export async function tui({ cl, started, mock }) {
  const st = new State(); const ac = new AbortController();
  let cur = null; let watch = false; let passing = 0; let greeted = false; let leaving = false; let details = true;
  let src = []; let wrapped = []; let wrapW = 0; let scroll = 0; let unseen = 0;
  let buf = ''; let pos = 0; let hist = []; let hi = -1; let draft = ''; let sel = 0; let notice = ''; let noticeT = 0; let focus = 'input'; let agSel = 0; let picker = null; let ask = null; let view = null; let vScroll = 0; let armed = 0; let tick0 = 0;

  // ---------- the conversation ----------
  const bodyW = () => Math.max(20, (out.columns || 100) - 2);
  const rewrap = () => { wrapW = bodyW(); wrapped = src.flatMap((s) => rows(s, wrapW)); };
  const log = (text) => {
    if (leaving || text == null) return;
    const s = String(text).replace(/^\n/, '\n'); src.push(s); if (src.length > 4000) { src = src.slice(-3000); rewrap(); }
    const add = rows(s, bodyW()); if (wrapW !== bodyW()) rewrap(); else wrapped.push(...add);
    if (scroll) { scroll += add.length; unseen += add.length; }
    draw();
  };
  const say = (text, tone = k.mute) => log(`  ${tone(text)}`);
  const flash = (text) => { notice = text; noticeT = Date.now(); draw(); setTimeout(draw, 4100).unref?.(); };

  const open = (id, tail = 8) => {
    cur = id; const r = st.runs.get(id); if (!r) return;
    log(`\n${k.faint('──')} ${k.b(k.text(title(r)))} ${k.mute(r.status)} ${k.faint('─'.repeat(Math.max(2, bodyW() - width(title(r)) - width(r.status) - 6)))}`);
    for (const entry of r.chat.slice(-tail)) log(show({ kind: 'org.chat', entry }, r, st));
    if (r.approval) log(show({ kind: 'org.approval', pending: true, card: r.approval }, r, st));
  };

  // ---------- drawing ----------
  let pend = false;
  const draw = () => { if (pend || leaving) return; pend = true; setImmediate(() => { pend = false; frame(); }); };
  const palette = () => {
    if (picker || ask || !buf.startsWith('/') || /\s/.test(buf)) return [];
    const q = buf.slice(1).toLowerCase();
    return COMMANDS.filter(([n]) => n.startsWith(q)).concat(q ? COMMANDS.filter(([n, , d]) => !n.startsWith(q) && (n.includes(q) || d.toLowerCase().includes(q))) : []);
  };
  /** The input as rows of the box's inner width, and where the cursor falls. */
  const layoutInput = (iw) => { const text = ask?.secret ? '•'.repeat(buf.length) : buf; return layoutText(iw, text); };
  const layoutText = (iw, buf) => {
    const lines = ['']; let r = 0; let c = 0; let cr = 0; let cc = 0; let i = 0;
    for (const ch of buf) {
      if (ch === '\n') { if (i === pos) { cr = r; cc = c; } lines.push(''); r++; c = 0; }
      else { if (c >= iw) { lines.push(''); r++; c = 0; } if (i === pos) { cr = r; cc = c; } lines[r] += ch; c++; }
      i += ch.length;
    }
    if (pos >= buf.length) { if (c >= iw) { lines.push(''); r++; c = 0; } cr = r; cc = c; }
    return { lines, cr, cc };
  };
  function frame() {
    if (leaving) return;
    if (view) return logFrame();
    const W = out.columns || 100; const H = out.rows || 30;
    if (wrapW !== bodyW()) rewrap();
    const r = cur && st.runs.get(cur);
    const busy = r?.status === 'running';
    const live = r ? [...r.agents.values()].filter((a) => a.live) : [];
    const ts = r ? [...r.tickets.values()] : [];
    const acc = ts.filter((t) => t.status === 'accepted').length;

    // what the team is doing, in one line above the input, the way Claude Code shows it is thinking
    const STAR = ['✻', '✺', '✹', '✸', '✷', '✶', '✵', '✶', '✷', '✸', '✹', '✺'];
    const status = busy ? [` ${k.amber(STAR[tick0 % STAR.length])} ${k.amber(`${cap(r.phaseText ?? r.phase ?? 'working')}…`)} ${k.faint(`(${[live.length ? `${live.length} agent${live.length > 1 ? 's' : ''}` : '', ts.length ? `${acc}/${ts.length} accepted` : '', r.cost ? `$${r.cost.toFixed(2)}` : '', `${ago(r.t ?? r.started)}`, 'esc esc to pause'].filter(Boolean).join(' · ')})`)}`]
      : r && ['stopped', 'interrupted'].includes(r.status) ? [` ${k.faint('■')} ${k.mute(`Paused${ts.length ? ` · ${acc}/${ts.length} accepted` : ''} · say "continue" to pick it up`)}`] : [];

    // bottom, from the input upwards
    const iw = Math.max(10, W - 7);
    const { lines: il, cr, cc } = layoutInput(iw);
    const maxIn = Math.min(8, Math.max(1, Math.floor(H / 4)));
    const first = Math.max(0, Math.min(cr - maxIn + 1, il.length - maxIn));
    const shown = il.slice(first, first + maxIn);
    const ph = !buf ? (ask ? ask.label : picker ? 'type to filter · ↑↓ choose · ↵ pick · esc cancel' : r ? (busy ? 'Talk to the lead, or steer the team…' : 'Say "continue", ask a question, or give a new goal…') : 'Describe a goal… "make the parser twice as fast"') : '';
    const box = [
      k.faint(`╭${'─'.repeat(W - 2)}╮`),
      ...shown.map((l, i) => `${k.faint('│')} ${i === 0 && first === 0 ? k.b(k.amber('›')) : ' '} ${ph && i === 0 ? k.faint(ph) : k.text(l)}${' '.repeat(Math.max(0, iw - (ph && i === 0 ? width(ph) : [...l].length)))} ${k.faint('│')}`),
      k.faint(`╰${'─'.repeat(W - 2)}╯`),
    ];
    const cursorRow = 1 + (cr - first); const cursorCol = 5 + cc;

    const pal = palette(); if (sel >= pal.length) sel = Math.max(0, pal.length - 1);
    const palRows = pal.slice(Math.max(0, sel - 7), Math.max(0, sel - 7) + 8).map(([n, a, d]) => {
      const on = pal[sel]?.[0] === n;
      return `${on ? k.amber(' › ') : '   '}${(on ? (s) => k.b(k.amber(s)) : k.text)(`/${n}`)}${a ? ` ${k.faint(a)}` : ''}${' '.repeat(Math.max(1, 26 - n.length - (a ? a.length + 1 : 0)))}${k.mute(d)}`;
    });

    const q = r && openNeeds(r);
    const needs = q ? [
      `${k.amber(' ▲ Needs you')}  ${k.text(one(q.question, W - 16))}`,
      ...(q.options?.length ? [`   ${q.options.map((o, i) => `${k.b(k.amber(String(i + 1)))} ${k.text(one(o, 40))}`).join(k.faint('   ·   '))}   ${k.faint('type a number, or your own answer')}`] : []),
    ] : r?.approval ? [`${k.amber(' ▲ Approve the plan?')}  ${k.mute('/yes to go ahead, /no <why> to change it')}`] : [];

    // the team under the input, like Claude Code's background tasks: ↓ moves into it, Enter opens an agent's log
    if (agSel >= live.length) agSel = Math.max(0, live.length - 1);
    if (focus === 'agents' && !live.length) focus = 'input';
    const lim = focus === 'agents' ? Math.min(live.length, Math.max(3, Math.floor(H / 3))) : Math.min(live.length, Math.min(5, Math.max(1, Math.floor(H / 7))));
    const from = focus === 'agents' ? Math.max(0, Math.min(agSel - Math.floor(lim / 2), live.length - lim)) : 0;
    const team = (details || focus === 'agents') && live.length ? [
      ...live.slice(from, from + lim).map((a, j) => {
        const i = from + j; const on = focus === 'agents' && i === agSel;
        const who = `${cap(a.role ?? 'agent')}${a.account ? ` ${fam(a.account)}` : ''}`;
        const task = plainLine(a.title).replace(/^(T\d+)\s+/, '');
        const what = !a.account ? (a.wait ?? 'queued: waiting for room') : (a.said || a.step || 'starting…');
        const room = Math.max(10, W - 40); const tw = Math.min(34, Math.floor(room / 2.5));
        const row = `${a.account ? k.amber('◆') : k.faint('◇')} ${k.faint(a.id.replace(/~$/, '').replace(/\.a\d+$/, '').padEnd(6))} ${k.text(who.padEnd(18).slice(0, 18))} ${k.faint(ago(a.t).padStart(4))}  ${k.text(one(task, tw))} ${k.faint('·')} ${(a.account ? k.mute : k.faint)(one(plainLine(what), room - tw - 3))}`;
        return on ? `${k.amber(' ›')} \x1b[48;2;42;36;30m${row}\x1b[49m` : `   ${row}`;
      }),
      ...(live.length > from + lim ? [`   ${k.faint(`+${live.length - from - lim} more${focus === 'agents' ? '' : ' · ↓ to look through them'}`)}`] : []),
    ] : [];

    const hint = Date.now() - noticeT < 4000 && notice ? k.amber(`  ${notice}`) : focus === 'agents' ? `  ${k.mute('↑↓')} ${k.faint('choose')}  ${k.mute('↵')} ${k.faint('open log')}  ${k.mute('h')} ${k.faint('hand over')}  ${k.mute('esc')} ${k.faint('back to typing')}` : scroll ? k.amber(`  ↓ ${unseen ? `${unseen} new lines · ` : ''}End to jump back`) : `  ${k.mute('/')} ${k.faint('for commands')}  ${k.mute('!')} ${k.faint('for shell')}  ${k.mute('⇧↵')} ${k.faint('new line')}${live.length ? `  ${k.mute('↓')} ${k.faint('team')}  ${k.mute('^T')} ${k.faint(details ? 'hide' : 'show')}` : ''}`;
    const where = `${r ? `${k.mute(one(title(r), 40))} ${k.faint('·')} ` : ''}${k.faint((st.settings?.dir ?? '').replace(homedir(), '~'))}${mock ? k.faint(' · simulated') : ''} `;
    const foot = spread(hint, fit(where, Math.max(0, W - width(hint) - 2)), W);

    // the conversation runs from the top and the input follows it, as in Claude Code; once the screen is full it scrolls
    const above = [...needs, ...(needs.length ? [''] : []), ...status];
    const pick = picker ? pickRows(W, H) : null;
    const below = pick ?? (ask ? [`  ${k.faint(ask.hint ?? '↵ done · esc cancel')}`] : pal.length ? palRows : [...team, foot]);
    const fixed = above.length + box.length + below.length;
    const bodyH = Math.max(1, H - fixed);
    const maxScroll = Math.max(0, wrapped.length - bodyH); if (scroll > maxScroll) scroll = maxScroll; if (!scroll) unseen = 0;
    const end = wrapped.length - scroll;
    const body = wrapped.slice(Math.max(0, end - bodyH), end).map((l) => ` ${l}`);
    if (body.length && (above.length || body.length < bodyH)) body.push('');
    while (body.length > bodyH) body.shift();

    const all = [...body, ...above, ...box, ...below].slice(0, H);
    while (all.length < H) all.push('');
    let o = '\x1b[?25l\x1b[H';
    o += all.map((l) => `${fit(l, W)}\x1b[K`).join('\r\n');
    const boxTop = body.length + above.length;
    o += `\x1b[${boxTop + cursorRow + 1};${Math.min(W, cursorCol)}H\x1b[?25h`;
    out.write(o);
  }

  // ---------- picking from a list: setup, team, models ----------
  const pickItems = () => { if (!picker) return []; const q = buf.toLowerCase().trim(); return picker.items.filter((x) => !q || `${x.label} ${x.detail ?? ''}`.toLowerCase().includes(q)); };
  function pickRows(W, H) {
    const items = pickItems(); if (picker.sel >= items.length) picker.sel = Math.max(0, items.length - 1);
    const lim = Math.max(4, Math.min(12, H - 12)); const from = Math.max(0, Math.min(picker.sel - Math.floor(lim / 2), items.length - lim));
    return [
      `  ${k.b(k.amber(picker.title))}${picker.note ? `  ${k.faint(picker.note)}` : ''}`,
      ...items.slice(from, from + lim).map((x, j) => { const on = from + j === picker.sel; return `${on ? k.amber('  › ') : '    '}${(on ? (t) => k.b(k.amber(t)) : k.text)(x.label)}${x.detail ? `  ${k.mute(one(x.detail, W - width(x.label) - 10))}` : ''}`; }),
      ...(items.length > from + lim ? [`    ${k.faint(`+${items.length - from - lim} more · type to filter`)}`] : []),
      ...(items.length ? [] : [`    ${k.faint('nothing matches')}`]),
    ];
  }
  /** Ask to choose from a list; resolves to the item, or null on Esc. */
  const choose = (title, items, note = '', filter = '') => new Promise((ok) => { buf = filter; pos = filter.length; focus = 'input'; picker = { title, items, note, sel: Math.max(0, items.findIndex((x) => x.current)), ok }; draw(); });
  /** Ask for a line of text (hidden for a key); resolves to the text, or null on Esc. */
  const prompt = (label, { secret = false, hint } = {}) => new Promise((ok) => { buf = ''; pos = 0; ask = { label, secret, hint, ok }; draw(); });
  const settle = (v) => { if (picker) { const p0 = picker; picker = null; buf = ''; pos = 0; p0.ok(v); } else if (ask) { const a0 = ask; ask = null; buf = ''; pos = 0; a0.ok(v); } draw(); };

  /** Who leads, works and reviews: pick a role, then a model family, then a model. */
  async function setupTeam() {
    const { roster, roles } = await cl.call('GET', '/api/org/roster');
    const accts = (await cl.call('GET', '/api/metrics')).accounts.filter((x) => x.enabled !== false && x.authed !== false);
    const fams = [...new Set(accts.map((x) => x.harness))];
    const who = (r) => (r.accounts?.length ? r.accounts : r.harnesses?.length ? r.harnesses : ['any']).map((h) => `${h}${r.models?.[h] ? ` ${r.models[h]}` : ''}`).join(', ');
    for (;;) {
      const role = await choose('Which role?', [...Object.entries(roster.roles).map(([id, r]) => ({ label: roles[id]?.label ?? id, detail: who(r), value: id })), { label: 'Everyone', detail: 'every role at once', value: 'all' }, { label: 'Done', detail: '', value: null }], 'the lead plans, workers build, reviewers check from another family');
      if (!role?.value) return;
      const fam = await choose(`${role.label}: which model family?`, [...fams.map((h) => ({ label: h, detail: `${accts.filter((x) => x.harness === h).length} account(s)`, value: h })), { label: 'several', detail: 'more than one family, shared out', value: '*' }, { label: 'any', detail: 'whichever is free', value: 'any' }]);
      if (!fam) continue;
      let spec = fam.value;
      if (fam.value === '*') { const t = await prompt('Families, comma separated (e.g. claude,codex)', { hint: `you have: ${fams.join(', ')} · ↵ done · esc cancel` }); if (!t) continue; spec = t.replace(/\s+/g, ''); }
      else if (fam.value !== 'any') {
        let models = []; try { models = (await cl.call('GET', `/api/models?harness=${encodeURIComponent(fam.value)}`)).models ?? []; } catch { /* the default then */ }
        const m = await choose(`${role.label} on ${fam.value}: which model?`, [{ label: 'default', detail: 'what the CLI picks', value: '' }, ...models.map((x) => ({ label: x.id ?? String(x), detail: x.label && x.label !== x.id ? x.label : '', value: x.id ?? String(x) }))]);
        if (!m) continue;
        if (m.value) spec = `${fam.value}:${m.value}`;
      }
      const ids = role.value === 'all' ? Object.keys(roster.roles) : [role.value];
      for (const id of ids) { roster.roles[id] = parseTeam(roster.roles[id], spec); if (!spec.includes(':') && fam.value !== 'any' && fam.value !== '*') delete roster.roles[id].models[fam.value]; }
      Object.assign(roster, (await cl.call('POST', '/api/org/roster', { roster })).roster);
      log(['', head('◆', 'Team', 'saved', k.green), ...Object.entries(roster.roles).map(([id, r]) => `  ${k.text((roles[id]?.label ?? id).padEnd(14))} ${k.mute(who(r))}`)].join('\n'));
    }
  }

  /** A model through an API: provider, key (hidden), default model, then which role it plays. */
  async function setupModel() {
    const pv = await choose('Which provider?', [...Object.entries(PRESETS).map(([id, x]) => ({ label: x.label, detail: x.local ? 'runs locally, no key' : x.keyEnv && process.env[x.keyEnv] ? `key found in $${x.keyEnv}` : '', value: id })), { label: 'Another URL', detail: 'any OpenAI-compatible endpoint', value: '' }]);
    if (!pv) return;
    let name = pv.value; let url;
    if (!name) { name = await prompt('A short name for it'); if (!name) return; url = await prompt('Its base URL (https://…/v1)'); if (!url) return; }
    const p = PRESETS[name]; let key = null;
    if (!p?.local) {
      if (p?.keyEnv && process.env[p.keyEnv]) { const u = await choose(`Use the key in $${p.keyEnv}?`, [{ label: 'Yes', value: true }, { label: 'No, type another', value: false }], 'it is copied to Ratchet\'s key file'); if (!u) return; if (u.value) key = process.env[p.keyEnv]; }
      if (!key) { key = await prompt(`API key for ${p?.label ?? name}${p ? '' : ' (empty if it needs none)'}`, { secret: true, hint: 'hidden as you type · ↵ done · esc cancel' }); if (key === null) return; }
    }
    say('Checking it…');
    const r = await cl.call('POST', '/api/harnesses/endpoint', { name, baseUrl: url, key });
    if (r.ok === false) { await cl.call('POST', '/api/cmd', { line: `models rm ${r.id}` }).catch(() => {}); throw new Error(`${r.message}. Nothing was added.`); }
    let model = r.model;
    if (!model && r.models?.length) { const m = await choose(`${r.id}: default model`, r.models.map((x) => ({ label: x.id, detail: x.label && x.label !== x.id ? x.label : '', value: x.id })), `${r.models.length} models · type to filter`); if (m) { model = m.value; await cl.call('POST', '/api/account/model', { id: r.id, model }); } }
    say(`Added ${r.id}${model ? `, running ${model}` : ''}.`, k.green);
    const go = await choose('Put it to work?', [{ label: 'Yes, choose its role', value: true }, { label: 'Not now', value: false }]);
    if (go?.value) await setupTeam();
  }

  /** Earlier chats in every folder, most recent first; the picked one opens (switching folder if it must) and can carry on. */
  async function resumePick(q = '') {
    const { workspaces } = await cl.call('GET', '/api/workspaces');
    const here = st.settings?.dir;
    const items = workspaces.flatMap((w) => w.chats.map((c) => {
      const r = st.runs.get(c.id); const status = w.dir === here && r ? (r.status === 'running' ? 'working' : openNeeds(r) ? 'needs you' : r.status) : '';
      return { label: one(c.title || String(c.task ?? '').split('\n')[0] || c.id, 58), detail: `${w.dir === here ? 'this folder' : w.dir.replace(homedir(), '~')} · ${ago(c.t)} ago${status ? ` · ${status}` : ''}`, value: { id: c.id, dir: w.dir }, t: c.t ?? 0 };
    })).sort((x, y) => y.t - x.t);
    if (!items.length) return say('No earlier chats yet. Type a goal to start one.');
    const pick = await choose('Resume a chat', items, `${items.length} chat${items.length > 1 ? 's' : ''} · type to filter`, q);
    if (!pick) return;
    const { id, dir } = pick.value;
    if (dir !== st.settings?.dir) {
      log(`\n${k.faint('/')}${k.text(`dir ${dir.replace(homedir(), '~')}`)}`);
      await pass(`dir "${dir}"`);
      for (let i = 0; i < 40 && !st.runs.get(id); i++) await new Promise((r) => setTimeout(r, 100));
    }
    const r = st.runs.get(id); if (!r) throw new Error('That chat could not be loaded.');
    open(id, 10);
    const unfinished = [...r.tickets.values()].some((t) => !['accepted', 'rejected', 'dropped', 'failed'].includes(t.status));
    if (r.status !== 'running' && (unfinished || openNeeds(r))) {
      const go = await choose('Carry on with it?', [{ label: 'Continue now', detail: 'the team picks up where it stopped', value: true }, { label: 'Just look', detail: 'leave it paused; say "continue" later', value: false }]);
      if (go?.value) { log(`\n${k.amber('›')} ${k.text('continue')}`); await tell('continue'); }
    }
  }

  async function setup() {
    const it = await choose('Set up', [
      { label: 'Team', detail: 'who leads, works and reviews, on which models', value: 'team' },
      { label: 'Add a model', detail: 'OpenAI, Anthropic, OpenRouter, a local server, any URL', value: 'model' },
      { label: 'Sign in a CLI', detail: 'another Claude, Codex, Antigravity or OpenCode account', value: 'account' },
      { label: 'Agents at once', detail: `how many run in parallel on this machine (now ${st.settings?.maxAgents || 'auto'})`, value: 'agents' },
      { label: 'Git', detail: 'commit accepted work in your name, and push it', value: 'git' },
      { label: 'Sandbox', detail: `agents with or without a sandbox (now ${st.settings?.mode ?? 'yolo'})`, value: 'mode' },
    ]);
    if (!it) return;
    if (it.value === 'team') return setupTeam();
    if (it.value === 'model') return setupModel();
    if (it.value === 'account') { const h = await choose('Which CLI?', ['claude', 'codex', 'antigravity', 'opencode'].map((x) => ({ label: x, value: x })), 'it signs in with the CLI\'s own login'); if (h) { log(`\n${k.faint('/')}${k.text(`account add ${h.value}`)}`); await pass(`account add ${h.value}`); } return; }
    if (it.value === 'agents') { const n = await choose('Agents at once', [0, 2, 3, 4, 6, 8, 12, 16].map((x) => ({ label: x ? String(x) : 'auto', detail: x ? '' : 'one per 2 GB of memory', value: x, current: (st.settings?.maxAgents ?? 0) === x }))); if (n) await pass(`set agents ${n.value}`); return; }
    if (it.value === 'git') { const g = await choose('Git', [{ label: 'Commit and push', value: ['on', 'on'] }, { label: 'Commit only', value: ['on', 'off'] }, { label: 'Neither', value: ['off', 'off'] }], 'accepted work goes in under your name, never an agent\'s'); if (g) { await pass(`set commits ${g.value[0]}`); await pass(`set push ${g.value[1]}`); } return; }
    if (it.value === 'mode') { const m = await choose('Sandbox', [{ label: 'yolo', detail: 'agents run anything (fastest)', value: 'yolo' }, { label: 'auto', detail: 'agents run sandboxed', value: 'auto' }]); if (m) await pass(`mode ${m.value}`); }
  }

  /** One agent's log, full screen: what it was asked, then every step it took, following live. */
  function logFrame() {
    const W = out.columns || 100; const H = out.rows || 30;
    const r = cur && st.runs.get(cur); const a = r && (r.agents.get(view) ?? r.agents.get(`${view}~`));
    if (!a) { view = null; return frame(); }
    const trail = a.trail ?? [];
    const n = Math.max(30, W - 14);

    // the latest plan, as a progress card instead of raw text in the stream
    const planText = [...trail].reverse().find((l) => l.k === 'text' && /^\s*plan:/i.test(l.x))?.x ?? '';
    const plan = planText.split('\n').map((l) => /^\s*[-*]\s*\[( |x|X)\]\s*(.+)$/.exec(l)).filter(Boolean).map((m) => ({ done: m[1] !== ' ', text: m[2].trim() }));
    const nextI = plan.findIndex((p) => !p.done);

    // header: who, on what, where, how long
    const state = a.live ? k.green(`${SPIN[tick0 % SPIN.length]} working`) : a.ok === false ? k.red('✗ ended') : k.green('✓ finished');
    const top = [
      spread(` ${k.b(k.text(`${cap(a.role ?? 'agent')}`))} ${k.faint(a.id.replace(/~$/, ''))}  ${state}`, k.faint(`${a.account ?? 'queued'}${a.model ? ` · ${a.model}` : ''} · ${ago(a.t)} `), W),
      ` ${k.text(one(plainLine(a.title).replace(/^T\d+\s+/, ''), W - 4))}`,
    ];
    const card = plan.length ? [
      '',
      ` ${k.amber('Plan')} ${k.faint(`${plan.filter((p) => p.done).length}/${plan.length}`)}  ${k.green('━'.repeat(Math.round((plan.filter((p) => p.done).length / plan.length) * 20)))}${k.faint('━'.repeat(20 - Math.round((plan.filter((p) => p.done).length / plan.length) * 20)))}`,
      ...plan.map((p, i) => `   ${p.done ? k.green('✓') : i === nextI ? k.amber('▸') : k.faint('○')} ${(p.done ? k.mute : i === nextI ? k.text : k.faint)(one(p.text, W - 8))}`),
    ] : [];

    // the stream: what it said stands out; each step reads as what it did, the raw command short and faint
    const lines = []; let lastMin = '';
    for (const l of trail) {
      if (l.k === 'text' && /^\s*plan:/i.test(l.x)) continue;
      const tm = new Date(l.t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      const gut = tm !== lastMin ? k.faint(tm.padStart(8)) : ' '.repeat(8); lastMin = tm;
      const txt = String(l.x).replace(/\x1b\[[0-9;]*m/g, '').trim();
      if (l.k === 'tool') {
        const h = human(txt);
        const raw = h.raw ? `  ${k.faint(one(h.raw, Math.max(0, n - width(h.text) - 6)))}` : '';
        lines.push(` ${gut}  ${h.icon} ${k.mute(h.text)}${raw}`);
        continue;
      }
      const paint = l.k === 'err' ? k.red : k.text;
      lines.push('');
      txt.split('\n').filter((x, i, all) => x.trim() || (i > 0 && all[i - 1].trim())).flatMap((ln) => rows(paint(ln), n)).forEach((x, i) => lines.push(` ${i ? ' '.repeat(8) : gut}  ${i ? ' ' : l.k === 'err' ? k.red('!') : k.amber('●')} ${x}`));
      lines.push('');
    }
    while (lines.length && !lines.at(-1)) lines.pop();
    if (!lines.length) lines.push(` ${k.faint(a.account ? '         Nothing logged yet.' : `         ${a.wait ?? 'Queued: waiting for room to start.'}`)}`);
    if (a.live) lines.push('', ` ${' '.repeat(8)}  ${k.green(SPIN[tick0 % SPIN.length])} ${k.faint(plan[nextI] ? one(plan[nextI].text, n) : 'working…')}`);
    else lines.push('', ` ${' '.repeat(8)}  ${a.ok === false ? k.red(`Ended: ${a.error ?? 'failed'}`) : k.green('Finished.')}`);

    const fixed = top.length + card.length + 2;
    const bodyH = Math.max(3, H - fixed);
    const maxS = Math.max(0, lines.length - bodyH); if (vScroll > maxS) vScroll = maxS;
    const end = lines.length - vScroll;
    const body = lines.slice(Math.max(0, end - bodyH), end); while (body.length < bodyH) body.push('');
    const foot = spread(`  ${k.mute('↑↓ PgUp PgDn')} ${k.faint('scroll')}  ${k.mute('End')} ${k.faint('follow')}  ${a.live ? `${k.mute('h')} ${k.faint('hand over')}  ` : ''}${k.mute('esc')} ${k.faint('back')}`, k.faint(`${vScroll ? `${vScroll} lines below · ` : 'following · '}${trail.length} steps `), W);
    const all = [...top, ...card, k.faint('─'.repeat(W)), ...body, foot].slice(0, H); while (all.length < H) all.push('');
    out.write(`\x1b[?25l\x1b[H${all.map((l) => `${fit(l, W)}\x1b[K`).join('\r\n')}`);
  }
  const openLog = (id) => { view = id; vScroll = 0; draw(); };

  // ---------- leaving ----------
  const restore = () => { out.write('\x1b[?1000l\x1b[?1006l\x1b[?2004l\x1b[?25h\x1b[?1049l'); try { process.stdin.setRawMode(false); } catch { /* fine */ } };
  const leave = (code = 0) => {
    if (leaving) return; leaving = true; ac.abort(); clearInterval(spinT); restore();
    const n = st.chats().filter((r) => r.status === 'running').length;
    console.log(n ? k.mute(`${n} chat${n > 1 ? 's keep' : ' keeps'} working in the background. Come back with  ratchet cli , end it with  ratchet stop`) : k.mute('Bye.'));
    process.exit(code);
  };
  process.on('exit', () => { if (!leaving) restore(); });
  process.on('uncaughtException', (e) => { restore(); console.error(e); process.exit(1); });

  // ---------- the server ----------
  let rosterLine = null;
  try { const { roster } = await cl.call('GET', '/api/org/roster'); const f = (x) => (x?.accounts?.length ? x.accounts[0].replace(/-\d+$/, '') : x?.harnesses?.[0] ?? null); const lead = f(roster.roles.director); const w = [...new Set(['engineer', 'researcher'].map((x) => f(roster.roles[x])).filter(Boolean))]; if (lead) rosterLine = { director: lead, workers: w }; } catch { /* falls back to the accounts */ }

  out.write('\x1b[?1049h\x1b[?2004h\x1b[?1000h\x1b[?1006h\x1b[2J');
  process.stdin.setRawMode(true); process.stdin.resume(); process.stdin.setEncoding('utf8');
  out.on('resize', () => { rewrap(); draw(); });
  const spinT = setInterval(() => { const r = cur && st.runs.get(cur); if (r?.status === 'running' || (notice && Date.now() - noticeT < 4200)) { tick0++; draw(); } }, 160); spinT.unref?.();

  cl.follow((e) => {
    const r = st.apply(e);
    if (e.kind === 'agent.log' && r) {
      const a = r.agents.get(e.agentId) ?? r.agents.get(`${e.agentId}~`);
      if (a) { const x = String(e.text ?? ''); if (['text', 'tool', 'err'].includes(e.logKind)) { (a.trail ??= []).push({ t: e.t ?? Date.now(), k: e.logKind, x }); if (a.trail.length > 600) a.trail.shift(); } if (e.logKind === 'text' && !/^\s*plan:/i.test(x)) a.said = x.split('\n').find((l) => l.trim()) ?? a.said; else if (e.logKind === 'tool') a.step = x; else if (e.logKind === 'sys' && !a.account) a.wait = /memory/i.test(x) ? 'queued: waiting for free memory' : /limit is|agents running/i.test(x) ? `queued: ${x.replace(/;.*$/, '')}` : /limited/i.test(x) ? 'queued: every account is rate-limited' : a.wait; }
    }
    if (e.kind === 'ready' && !greeted) {
      greeted = true;
      const on = [...st.accounts.values()].filter((a) => a.enabled !== false && a.authed !== false);
      const chats = st.chats(); const live = chats.filter((x) => x.status === 'running');
      const waiting = chats.filter((x) => openNeeds(x));
      log(welcome({ dir: (st.settings.dir ?? '').replace(homedir(), '~'), on, roster: rosterLine, mock, started, chats: chats.length, live: live.length }));
      const pick = live.at(-1) ?? waiting.at(-1);
      if (pick) open(pick.id, 4);
      return;
    }
    if (!st.ready) return;
    if (e.kind === 'term' && passing && e.cls !== 'echo') { log(`  ${tint(e)}`); return; }
    if (r && e.runId === cur && !(e.kind === 'org.chat' && e.entry.from === 'user')) { const t = show(e, r, st, { watch }); if (t) log(t); else draw(); }
    else if (r && e.kind === 'org.approval' && e.pending) flash(`"${title(r)}" is waiting for your approval: /chats`);
    else draw();
  }, { signal: ac.signal, onLost: async () => { if (leaving) return false; if (await running()) return true; leave(1); return false; } });

  // ---------- commands ----------
  const pass = async (line) => { passing++; try { await cl.call('POST', '/api/cmd', { line }); await new Promise((r) => setTimeout(r, 80)); } finally { passing--; } };
  const need = () => { const r = cur && st.runs.get(cur); if (!r) throw new Error('No chat is open. Type a goal, or pick one with /chats.'); return r; };
  const tell = (text) => cl.call('POST', '/api/org/say', { runId: need().id, text });
  const begin = async (words) => {
    const o = parseGoal(words); if (!o.goal) throw new Error('usage: /new [-m mode] [--quick|--deep] [--plan] [--budget usd] <goal>');
    if (st.modes?.length && !st.modes.some((m) => m.id === o.mode)) throw new Error(`modes: ${st.modes.map((m) => m.id).join(', ')}`);
    cur = (await cl.call('POST', '/api/org/start', o)).runId; log(`\n${k.amber('›')} ${k.text(o.goal)}`); say(`◆ started${o.size !== 'standard' ? ` · ${o.size}` : ''} · the lead is reading it`, k.green);
  };
  const agentsView = (r) => {
    const live = [...r.agents.values()].filter((a) => a.live); const n = bodyW() - 2;
    if (!live.length) return say('No agent is running.');
    log(['', head('◆', 'Running now', `${live.length} agent${live.length > 1 ? 's' : ''}`, k.green), ...live.map((a) => `  ${a.account ? k.amber('●') : k.faint('○')} ${k.faint(a.id.replace(/~$/, '').padEnd(8))} ${k.text(`${cap(a.role ?? 'agent')} ${fam(a.account)}`.padEnd(20))} ${k.faint(ago(a.t).padStart(5))}  ${k.text(one(a.title, n - 34))}\n${k.mute(`     ${one(plainLine(a.account ? (a.said || a.step || 'starting…') : (a.wait ?? 'queued')), n - 6)}`)}${a.model ? k.faint(`\n     ${a.account} · ${a.model}`) : ''}`)].join('\n'));
  };
  const handle = async (text) => {
    if (!text) return;
    if (text.startsWith('!')) { log(`\n${k.faint('$')} ${k.text(text.slice(1).trim())}`); return pass(text.slice(1).trim()); }
    if (!text.startsWith('/') || text.includes('\n')) {
      const r = cur && st.runs.get(cur);
      if (!r) return begin([text]);
      log(`\n${k.amber('›')} ${k.text(text)}`);
      const q = openNeeds(r); const pick = /^\d$/.test(text) && q?.options?.[Number(text) - 1];
      await tell(pick ? `${pick} (re: ${q.question})` : text); return;
    }
    const [cmd, ...a] = text.slice(1).split(/\s+/);
    if (cmd === 'setup' || cmd === 'config') return setup();
    if (cmd === 'team' && !a.length) return setupTeam();
    if (cmd === 'models' && (!a.length || a[0] === 'add')) return setupModel();
    if (PASS.includes(cmd)) {
      if (cmd === 'models' && a[0] === 'add' && !a.includes('--key-env') && !PRESETS[a[1]]?.local && !process.env[PRESETS[a[1]]?.keyEnv]) return say(`Keys are typed hidden, outside this screen. In another terminal:  ratchet models add ${a.slice(1).join(' ')}`);
      log(`\n${k.faint('/')}${k.text(text.slice(1))}`); return pass(text.slice(1));
    }
    switch (cmd) {
      case 'help': case '?': return log(['', head('◆', 'Commands', '', k.green), ...COMMANDS.map(([n, ar, d]) => `  ${k.amber(`/${n}`)}${ar ? ` ${k.faint(ar)}` : ''}${' '.repeat(Math.max(1, 26 - n.length - (ar ? ar.length + 1 : 0)))}${k.mute(d)}`), '', head('◇', 'Keys', '', k.mute),
        ...[['Enter', 'send'], ['Shift+Enter, Alt+Enter, \\ then Enter', 'new line'], ['↑ ↓', 'history (or move inside a long message)'], ['Tab', 'complete a command'], ['PgUp PgDn, mouse wheel', 'scroll; End jumps back'], ['Shift+drag', 'select text to copy'], ['Ctrl+T', 'show or hide the live team'], ['Ctrl+L', 'redraw'], ['!<command>', 'run a shell command in the workspace'], ['Ctrl+C twice', 'leave; work goes on in the background']].map(([kk, d]) => `  ${k.text(kk.padEnd(36))} ${k.mute(d)}`)].join('\n'));
      case 'new': if (!a.length) { cur = null; return say('Type the goal of the new chat.'); } return begin(a);
      case 'open': { const r = st.chats()[Number(a[0]) - 1] ?? st.chats().find((x) => x.id === a[0]); if (!r) throw new Error('usage: /open <number from /chats>'); return open(r.id, 10); }
      case 'status': case 'tasks': {
        const r = need(); const ts = [...r.tickets.values()]; const done = ts.filter((t) => t.status === 'accepted').length; const n = bodyW() - 2;
        const bar = ts.length ? `${k.green('━'.repeat(Math.round((done / ts.length) * 24)))}${k.faint('━'.repeat(24 - Math.round((done / ts.length) * 24)))}` : '';
        log(['', spread(`${k.b(k.text(title(r)))}  ${k.mute(r.phaseText ?? r.status)}`, k.mute(`${r.tokens ? `${Math.round(r.tokens / 1000)}k tokens` : ''}${r.cost ? ` · $${r.cost.toFixed(2)}` : ''}`), n), ...(ts.length ? [`${bar}  ${k.mute(`${done} of ${ts.length} accepted`)}`, '', ...ts.map(tick)] : ['  No tasks yet.'])].join('\n'));
        if (cmd === 'status') agentsView(r); return;
      }
      case 'agents': return agentsView(need());
      case 'diagnose': case 'why': return tell('diagnose');
      case 'usage': {
        cl.call('POST', '/api/usage').catch(() => {});
        const accts = [...st.accounts.values()].sort((x, y) => x.id.localeCompare(y.id, undefined, { numeric: true }));
        if (!accts.length) return say('No accounts yet: /account add claude, or ratchet models add');
        const bar = (u) => { const pct = Math.max(0, Math.min(100, Math.round(u * 100))); const f = Math.round(pct / 5); const tone = pct >= 90 ? k.red : pct >= 70 ? k.amber : k.green; return `${tone('━'.repeat(f))}${k.faint('━'.repeat(20 - f))} ${tone(`${String(pct).padStart(3)}%`)}`; };
        const until = (t) => { const m = Math.max(0, Math.round((t - Date.now()) / 60000)); return m < 60 ? `${m} min` : m < 1440 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${Math.round(m / 1440)} d`; };
        const outl = ['', head('◆', 'Usage', `${accts.filter((x) => x.enabled !== false).length} accounts in use`, k.green)];
        for (const h of [...new Set(accts.map((x) => x.harness))]) {
          outl.push('', `  ${k.b(k.text(cap(h)))}`);
          for (const x of accts.filter((y) => y.harness === h)) {
            const limited = x.status === 'limited' && x.limitedUntil > Date.now();
            const state = x.authed === false ? k.red('signed out') : x.enabled === false ? k.faint('off') : limited ? k.amber(`limited · back in ${until(x.limitedUntil)}`) : x.load ? k.amber(`${x.load} running`) : k.green('ready');
            const spend = x.usage?.tokens ? k.mute(`${Math.round(x.usage.tokens / 1000)}k tokens${x.usage.cost ? ` · $${x.usage.cost.toFixed(2)}` : ''} this session`) : '';
            outl.push(`    ${k.text(x.id.padEnd(16))} ${state}${spend ? `   ${spend}` : ''}`);
            const q = x.quota;
            if (q?.windows?.length) for (const w of q.windows) outl.push(`      ${k.mute(String(w.name ?? '').replace(/_/g, ' ').padEnd(14))} ${bar(w.used ?? 0)}${w.resetsAt ? k.faint(`  resets in ${until(typeof w.resetsAt === 'number' && w.resetsAt < 1e12 ? w.resetsAt * 1000 : new Date(w.resetsAt).getTime())}`) : ''}`);
            else if (q?.free) outl.push(`      ${k.mute('free models')}`);
            else if (x.enabled !== false) outl.push(`      ${k.faint(x.harness === 'claude' ? 'no reading yet: it comes with its next call' : 'no reading yet: checking now, run /usage again in a moment')}`);
          }
        }
        return log(outl.join('\n'));
      }
      case 'agent': {
        const r = need(); const live = [...r.agents.values()].filter((x) => x.live);
        if (a[0]) { const list = [...r.agents.values()]; const ag = list.find((x) => x.id === a[0] || x.id === `${a[0]}~`) ?? list.filter((x) => x.id.toLowerCase().startsWith(`${a[0].toLowerCase()}.`)).sort((x, y) => (y.t ?? 0) - (x.t ?? 0))[0]; if (!ag) throw new Error(`No agent ${a[0]}.`); return openLog(ag.id); }
        if (!live.length) throw new Error('No agent is running. /agent <id> opens a finished one.');
        focus = 'agents'; agSel = 0; return flash('↑↓ to choose, Enter to open its log');
      }
      case 'log': {
        const r = need(); const id = a[0]; if (!id) throw new Error('usage: /log <agent or task>, e.g. /log T3 (see /agents)');
        const list = [...r.agents.values()];
        const ag = list.find((x) => x.id === id || x.id === `${id}~`) ?? list.filter((x) => x.id.toLowerCase().startsWith(`${id.toLowerCase()}.`)).sort((x, y) => (y.t ?? 0) - (x.t ?? 0))[0];
        if (!ag) throw new Error(`No agent ${id}. /agents lists them.`);
        return openLog(ag.id);
        const n = bodyW() - 12;
        return log(['', head('◆', `${cap(ag.role ?? 'agent')} ${ag.id}`, `${ag.account ?? 'queued'}${ag.model ? ` · ${ag.model}` : ''}`, k.green), `  ${k.text(one(ag.title, n))}`,
          ...(ag.trail?.length ? ag.trail.slice(-25).map((l) => `  ${k.faint(new Date(l.t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }))}  ${(l.k === 'err' ? k.red : l.k === 'tool' ? k.mute : k.text)(one(plainLine(l.x), n))}`) : [k.faint('  nothing seen since this screen opened; the web page has its full log')])].join('\n'));
      }
      case 'accept': case 'rework': case 'drop': {
        const r = need(); const id = (a[0] ?? '').toUpperCase(); if (!r.tickets.has(id)) throw new Error(`usage: /${cmd} <task>${cmd === 'rework' ? ' <note>' : ''}  (see /tasks)`);
        await cl.call('POST', '/api/org/ticket', { runId: r.id, ticket: id, action: { accept: 'accept', rework: 'revise', drop: 'reject' }[cmd], note: a.slice(1).join(' ') });
        return say({ accept: `${id}: accepted (when it finishes, if it is still running)`, rework: `${id}: sent back${a.length > 1 ? ' with your note' : ''}`, drop: `${id}: stopped and dropped` }[cmd], k.green);
      }
      case 'handover': {
        const r = need(); const id = a[0]; const ag = [...r.agents.values()].find((x) => x.live && (x.id === id || x.id.startsWith(`${id}.`)));
        if (!ag) throw new Error('usage: /handover <agent>  (a running one, see /agents)');
        await cl.call('POST', '/api/org/agent/handover', { runId: r.id, agentId: ag.id }); return say(`${ag.id}: handed over to another account`, k.green);
      }
      case 'details': details = !details; return flash(details ? 'Live team shown' : 'Live team hidden');
      case 'watch': watch = !watch; return say(watch ? 'Showing every agent’s steps. /watch turns it off.' : 'Agent steps hidden.');
      case 'pause': return tell(a.length ? `pause for ${a.join(' ')}${/^\d+$/.test(a[0]) && a.length === 1 ? ' minutes' : ''}` : 'pause');
      case 'continue': return tell('continue');
      case 'resume': case 'chats': return resumePick(a.join(' '));
      case 'btw': { const r = need(); if (!a.length) throw new Error('usage: /btw <question>  (answered on the side; the team carries on unchanged)'); const qq = a.join(' '); log(`\n${k.faint('btw')} ${k.text(qq)}`); return void await cl.call('POST', '/api/org/say', { runId: r.id, text: qq, aside: true }); }
      case 'stop': return void await cl.call('POST', '/api/org/stop', { runId: need().id });
      case 'yes': case 'approve': { const r = need(); if (!r.approval) throw new Error('Nothing is waiting for approval.'); return void await cl.call('POST', '/api/org/approve', { runId: r.id, ok: true }); }
      case 'no': { const r = need(); if (!r.approval) throw new Error('Nothing is waiting for approval.'); if (!a.length) throw new Error('Say what to change: /no <why>'); return void await cl.call('POST', '/api/org/approve', { runId: r.id, ok: false, note: a.join(' ') }); }
      case 'commit': return tell(a.includes('push') ? 'commit and push' : 'commit');
      case 'push': return tell('push');
      case 'publish': return tell('publish it on github');
      case 'cost': { const r = need(); return say(`${r.tokens ? `${Math.round(r.tokens / 1000)}k tokens` : 'no tokens counted yet'}${r.cost ? ` · $${r.cost.toFixed(2)}` : ''} in this chat`, k.text); }
      case 'team': { const l = []; await team(cl, a, (x) => l.push(x)); return log(l.join('\n')); }
      case 'dir': case 'cd': await pass(a.length ? `dir ${a.join(' ')}` : 'dir'); if (a.length) cur = null; return;
      case 'web': openUrl(cl.link); return say(cl.link, k.text);
      case 'clear': src = []; wrapped = []; scroll = 0; return draw();
      case 'quit': case 'exit': case 'q': return leave();
      default: throw new Error(`No command /${cmd}. Type / to see them.`);
    }
  };
  const submit = () => {
    const text = buf.trim(); buf = ''; pos = 0; hi = -1; sel = 0; scroll = 0;
    if (text && hist.at(-1) !== text) hist.push(text);
    draw();
    handle(text).catch((e) => say(e.message, k.red)).finally(draw);
  };

  // ---------- keys ----------
  const insert = (s) => { s = s.replace(/\r\n?/g, '\n'); buf = buf.slice(0, pos) + s + buf.slice(pos); pos += s.length; sel = 0; };
  const wordLeft = () => { let i = pos; while (i > 0 && /\s/.test(buf[i - 1])) i--; while (i > 0 && !/\s/.test(buf[i - 1])) i--; return i; };
  const wordRight = () => { let i = pos; while (i < buf.length && /\s/.test(buf[i])) i++; while (i < buf.length && !/\s/.test(buf[i])) i++; return i; };
  const lineStart = () => buf.lastIndexOf('\n', pos - 1) + 1;
  const lineEnd = () => { const i = buf.indexOf('\n', pos); return i < 0 ? buf.length : i; };
  const vert = (d) => {
    if (view) { vScroll = Math.max(0, vScroll - d * 1); return; }
    if (picker) { const n = pickItems().length; if (n) picker.sel = (picker.sel + d + n) % n; return; }
    if (focus === 'agents') { if (d < 0 && agSel === 0) { focus = 'input'; return; } const r = cur && st.runs.get(cur); const n = r ? [...r.agents.values()].filter((x) => x.live).length : 0; agSel = Math.max(0, Math.min(n - 1, agSel + d)); return; }
    if (d > 0 && !ask && hi < 0 && lineEnd() === buf.length) { const r = cur && st.runs.get(cur); if (r && [...r.agents.values()].some((x) => x.live)) { focus = 'agents'; agSel = 0; return; } }
    const pal = palette(); if (pal.length) { sel = (sel + d + pal.length) % pal.length; return; }
    const ls = lineStart(); const col = pos - ls;
    if (d < 0 && ls > 0) { const ps = buf.lastIndexOf('\n', ls - 2) + 1; pos = Math.min(ps + col, ls - 1); return; }
    if (d > 0 && lineEnd() < buf.length) { const ns = lineEnd() + 1; const ne = buf.indexOf('\n', ns) < 0 ? buf.length : buf.indexOf('\n', ns); pos = Math.min(ns + col, ne); return; }
    if (!hist.length) return;
    if (hi < 0) { if (d > 0) return; draft = buf; hi = hist.length - 1; } else hi += d;
    if (hi >= hist.length) { hi = -1; buf = draft; } else { hi = Math.max(0, hi); buf = hist[hi]; }
    pos = buf.length;
  };
  const page = (d) => { if (view) { vScroll = Math.max(0, vScroll + d * Math.max(3, (out.rows || 30) - 6)); return; }
    const H = out.rows || 30; scroll = Math.max(0, scroll + d * Math.max(3, H - 14)); };
  const enter = () => {
    if (view) return;
    if (picker) { const it = pickItems()[picker.sel]; if (it) settle(it); return; }
    if (ask) { settle(buf); return; }
    if (focus === 'agents') { const r = cur && st.runs.get(cur); const ag = r && [...r.agents.values()].filter((x) => x.live)[agSel]; if (ag) openLog(ag.id); return; }
    const pal = palette();
    if (pal.length) {
      const [n, ar] = pal[sel];
      if (buf.slice(1) !== n && ar.startsWith('<')) { buf = `/${n} `; pos = buf.length; return; }
      buf = `/${n}`; pos = buf.length;
    }
    if (buf.endsWith('\\') && pos === buf.length) { buf = buf.slice(0, -1); pos--; insert('\n'); return; }
    submit();
  };
  const csi = (p, f) => {
    const mod = Number(p.split(';')[1] ?? 1); const ctrl = mod === 5 || mod === 3;
    if (f === 'A') return vert(-1);
    if (f === 'B') return vert(1);
    if (f === 'C') { pos = ctrl ? wordRight() : Math.min(buf.length, pos + 1); return; }
    if (f === 'D') { pos = ctrl ? wordLeft() : Math.max(0, pos - 1); return; }
    if (f === 'H') { pos = lineStart(); return; }
    if (f === 'F') { if (view) { vScroll = 0; return; } if (!buf) { scroll = 0; return; } pos = lineEnd(); return; }
    if (f === 'Z') return vert(-1);
    if (f === 'u') { const [code, m] = p.split(';').map(Number); if (code === 13) return m > 1 ? insert('\n') : enter(); if (code === 27) return escape(); return; }
    if (f === '~') {
      const [n, m, code] = p.split(';').map(Number);
      if (n === 27 && code === 13) return insert('\n');
      if (n === 1 || n === 7) { pos = lineStart(); return; }
      if (n === 4 || n === 8) { if (!buf) { scroll = 0; return; } pos = lineEnd(); return; }
      if (n === 3) { buf = buf.slice(0, pos) + buf.slice(pos + 1); return; }
      if (n === 5) return page(1);
      if (n === 6) return page(-1);
      void m;
    }
  };
  let escAt = 0;
  const escape = () => {
    if (view) { view = null; return; }
    if (picker || ask) { settle(null); return; }
    if (focus === 'agents') { focus = 'input'; return; }
    if (palette().length || buf.startsWith('/')) { buf = ''; pos = 0; return; }
    if (scroll) { scroll = 0; return; }
    const r = cur && st.runs.get(cur);
    if (r?.status === 'running' && !buf) {
      // twice, so a stray Esc never stops a team by accident
      if (Date.now() - escAt < 1500) { escAt = 0; log(`\n${k.amber('›')} ${k.text('pause')}`); tell('pause').catch((e) => say(e.message, k.red)); return; }
      escAt = Date.now(); flash('Esc again to pause the team');
    }
  };
  let pasting = false; let q = '';
  process.stdin.on('data', (d) => {
    q += d;
    while (q.length) {
      if (pasting) { const i = q.indexOf('\x1b[201~'); if (i < 0) { insert(q); q = ''; break; } insert(q.slice(0, i)); q = q.slice(i + 6); pasting = false; continue; }
      if (q.startsWith('\x1b[200~')) { pasting = true; q = q.slice(6); continue; }
      let m = /^\x1b\[<(\d+);(\d+);(\d+)([Mm])/.exec(q);
      if (m) { q = q.slice(m[0].length); const b = Number(m[1]); if (b === 64) scroll = Math.min(scroll + 3, 1e9); else if (b === 65) scroll = Math.max(0, scroll - 3); continue; }
      m = /^\x1b\[([0-9;]*)([~A-Za-z])/.exec(q);
      if (m) { q = q.slice(m[0].length); csi(m[1], m[2]); continue; }
      m = /^\x1bO([A-Za-z])/.exec(q);
      if (m) { q = q.slice(m[0].length); csi('', m[1]); continue; }
      if (q[0] === '\x1b') {
        if (q.length === 1) { q = ''; escape(); break; }
        const c2 = q[1];
        if (!['\r', '\n', '\x7f', 'b', 'f'].includes(c2)) { q = q.slice(1); escape(); continue; } // a lone Esc, then a key
        q = q.slice(2);
        if (c2 === '\r' || c2 === '\n') insert('\n');
        else if (c2 === '\x7f') { const i = wordLeft(); buf = buf.slice(0, i) + buf.slice(pos); pos = i; }
        else if (c2 === 'b') pos = wordLeft();
        else if (c2 === 'f') pos = wordRight();
        continue;
      }
      const ch = String.fromCodePoint(q.codePointAt(0)); q = q.slice(ch.length);
      switch (ch) {
        case '\r': enter(); break;
        case '\n': insert('\n'); break;
        case '\x7f': case '\b': if (pos > 0) { buf = buf.slice(0, pos - 1) + buf.slice(pos); pos--; } sel = 0; break;
        case '\t': { const pal = palette(); if (pal.length) { buf = `/${pal[sel][0]}${pal[sel][1] ? ' ' : ''}`; pos = buf.length; } break; }
        case '\x01': pos = lineStart(); break;
        case '\x05': pos = lineEnd(); break;
        case '\x02': pos = Math.max(0, pos - 1); break;
        case '\x06': pos = Math.min(buf.length, pos + 1); break;
        case '\x15': buf = buf.slice(pos); pos = 0; break;
        case '\x0b': buf = buf.slice(0, pos); break;
        case '\x17': { const i = wordLeft(); buf = buf.slice(0, i) + buf.slice(pos); pos = i; break; }
        case '\x0c': out.write('\x1b[2J'); break;
        case '\x14': details = !details; break;
        case '\x04': if (!buf) return leave(); break;
        case '\x03':
          if (buf) { buf = ''; pos = 0; break; }
          if (Date.now() - armed < 2000) return leave();
          armed = Date.now(); flash('Ctrl+C again to leave (the work goes on in the background); /stop ends the open chat'); break;
        default:
          if (ch < ' ') break;
          if (view || focus === 'agents') {
            const r = cur && st.runs.get(cur);
            const ag = view ? r?.agents.get(view) ?? r?.agents.get(`${view}~`) : r && [...r.agents.values()].filter((x) => x.live)[agSel];
            if (ch === 'h' && ag?.live) { cl.call('POST', '/api/org/agent/handover', { runId: r.id, agentId: ag.id }).then(() => flash(`${ag.id}: handed over to another account`), (e) => flash(e.message)); break; }
            if (view && ch === 'q') { view = null; break; }
            if (view) break;
            focus = 'input';
          }
          insert(ch);
      }
    }
    draw();
  });
  draw();
  await new Promise(() => {});
}
