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
import { State, show, parseGoal, team, openUrl, title, openNeeds, tick, PASS, one, tint } from './cli.mjs';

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
  ['continue', '', 'pick the open chat up again'],
  ['agents', '', 'every running agent: where, how long, what it last said'],
  ['log', '<agent|task>', 'the latest steps of one agent'],
  ['tasks', '', 'every task and its state'],
  ['chats', '', 'chats in this folder'],
  ['open', '<n>', 'open a chat from /chats'],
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
  ['team', '[role harness,…]', 'who leads, works and reviews'],
  ['usage', '', 'accounts, their quota and state'],
  ['models', '[add|use|rm]', 'models through API endpoints'],
  ['mode', 'yolo|auto', 'agents without or with a sandbox'],
  ['set', '<key> <value>', 'agents, slots, push, autoresume…'],
  ['dir', '[path]', 'the workspace folder'],
  ['cost', '', 'tokens and spend of the open chat'],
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
  const team = on.length ? `${k.green(lead)} ${k.mute('leads')} ${k.faint('·')} ${k.amber((workers.length ? workers : [lead]).join(', '))} ${k.mute('work')} ${k.faint('·')} ${k.mute('reviews cross model families')}` : k.amber('no accounts yet: /account add claude, or ratchet models add');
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

export async function tui({ cl, started, mock }) {
  const st = new State(); const ac = new AbortController();
  let cur = null; let watch = false; let passing = 0; let greeted = false; let leaving = false; let details = true;
  let src = []; let wrapped = []; let wrapW = 0; let scroll = 0; let unseen = 0;
  let buf = ''; let pos = 0; let hist = []; let hi = -1; let draft = ''; let sel = 0; let notice = ''; let noticeT = 0; let armed = 0; let tick0 = 0;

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
    if (!buf.startsWith('/') || /\s/.test(buf)) return [];
    const q = buf.slice(1).toLowerCase();
    return COMMANDS.filter(([n]) => n.startsWith(q)).concat(q ? COMMANDS.filter(([n, , d]) => !n.startsWith(q) && (n.includes(q) || d.toLowerCase().includes(q))) : []);
  };
  /** The input as rows of the box's inner width, and where the cursor falls. */
  const layoutInput = (iw) => {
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
    const ph = !buf ? (r ? (busy ? 'Talk to the lead, or steer the team…' : 'Say "continue", ask a question, or give a new goal…') : 'Describe a goal… "make the parser twice as fast"') : '';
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

    const team = details && busy && live.length ? [
      spread(` ${k.green('●')} ${k.text(`${live.length} working`)}${ts.length ? k.mute(` · ${acc} of ${ts.length} accepted`) : ''}`, k.faint('Ctrl+T hides '), W),
      ...live.slice(0, Math.min(6, Math.max(1, Math.floor(H / 6)))).map((a) => {
        const who = `${cap(a.role ?? 'agent')}${a.account ? ` ${fam(a.account)}` : ''}`;
        const task = plainLine(a.title).replace(/^(T\d+)\s+/, '');
        const what = !a.account ? (a.wait ?? 'queued: waiting for room') : (a.said || a.step || 'starting…');
        const room = Math.max(10, W - 38);
        return `   ${a.account ? k.amber('◆') : k.faint('◇')} ${k.faint(a.id.replace(/~$/, '').replace(/\.a\d+$/, '').padEnd(6))} ${k.text(who.padEnd(18).slice(0, 18))} ${k.faint(ago(a.t).padStart(4))}  ${k.text(one(task, Math.min(34, Math.floor(room / 2.5))))} ${k.faint('·')} ${(a.account ? k.mute : k.faint)(one(plainLine(what), room - Math.min(34, Math.floor(room / 2.5)) - 3))}`;
      }),
      ...(live.length > 6 ? [`   ${k.faint(`+${live.length - 6} more · /agents`)}`] : []),
    ] : [];

    const hint = Date.now() - noticeT < 4000 && notice ? k.amber(`  ${notice}`) : scroll ? k.amber(`  ↓ ${unseen ? `${unseen} new lines · ` : ''}End to jump back`) : `  ${k.mute('/')} ${k.faint('for commands')}  ${k.mute('!')} ${k.faint('for shell')}  ${k.mute('⇧↵')} ${k.faint('new line')}${live.length ? `  ${k.mute('^T')} ${k.faint(details ? 'hide team' : 'show team')}` : ''}`;
    const where = `${r ? `${k.mute(one(title(r), 40))} ${k.faint('·')} ` : ''}${k.faint((st.settings?.dir ?? '').replace(homedir(), '~'))}${mock ? k.faint(' · simulated') : ''} `;
    const foot = spread(hint, fit(where, Math.max(0, W - width(hint) - 2)), W);

    // the conversation runs from the top and the input follows it, as in Claude Code; once the screen is full it scrolls
    const above = [...team, ...(team.length ? [''] : []), ...needs, ...(needs.length ? [''] : []), ...status];
    const below = pal.length ? palRows : [foot];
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
      if (a) { const x = String(e.text ?? ''); if (['text', 'tool', 'err'].includes(e.logKind)) { (a.trail ??= []).push({ t: e.t ?? Date.now(), k: e.logKind, x }); if (a.trail.length > 60) a.trail.shift(); } if (e.logKind === 'text' && !/^\s*plan:/i.test(x)) a.said = x.split('\n').find((l) => l.trim()) ?? a.said; else if (e.logKind === 'tool') a.step = x; else if (e.logKind === 'sys' && !a.account) a.wait = /memory/i.test(x) ? 'queued: waiting for free memory' : /limit is|agents running/i.test(x) ? `queued: ${x.replace(/;.*$/, '')}` : /limited/i.test(x) ? 'queued: every account is rate-limited' : a.wait; }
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
    if (PASS.includes(cmd)) {
      if (cmd === 'models' && a[0] === 'add' && !a.includes('--key-env') && !PRESETS[a[1]]?.local && !process.env[PRESETS[a[1]]?.keyEnv]) return say(`Keys are typed hidden, outside this screen. In another terminal:  ratchet models add ${a.slice(1).join(' ')}`);
      log(`\n${k.faint('/')}${k.text(text.slice(1))}`); return pass(text.slice(1));
    }
    switch (cmd) {
      case 'help': case '?': return log(['', head('◆', 'Commands', '', k.green), ...COMMANDS.map(([n, ar, d]) => `  ${k.amber(`/${n}`)}${ar ? ` ${k.faint(ar)}` : ''}${' '.repeat(Math.max(1, 26 - n.length - (ar ? ar.length + 1 : 0)))}${k.mute(d)}`), '', head('◇', 'Keys', '', k.mute),
        ...[['Enter', 'send'], ['Shift+Enter, Alt+Enter, \\ then Enter', 'new line'], ['↑ ↓', 'history (or move inside a long message)'], ['Tab', 'complete a command'], ['PgUp PgDn, mouse wheel', 'scroll; End jumps back'], ['Shift+drag', 'select text to copy'], ['Ctrl+T', 'show or hide the live team'], ['Ctrl+L', 'redraw'], ['!<command>', 'run a shell command in the workspace'], ['Ctrl+C twice', 'leave; work goes on in the background']].map(([kk, d]) => `  ${k.text(kk.padEnd(36))} ${k.mute(d)}`)].join('\n'));
      case 'new': if (!a.length) { cur = null; return say('Type the goal of the new chat.'); } return begin(a);
      case 'chats': { const l = st.chats(); return log(l.length ? ['', head('◆', 'Chats', (st.settings.dir ?? '').replace(homedir(), '~'), k.green), ...l.map((r, i) => `  ${k.faint(String(i + 1).padStart(2, '0'))}  ${r.status === 'running' ? (r.approval ? k.amber('●') : k.green('●')) : openNeeds(r) ? k.amber('▲') : k.faint('○')} ${k.text(one(title(r), 60).padEnd(62))} ${(r.status === 'running' ? (r.approval ? k.amber : k.green) : k.mute)(r.approval ? 'waiting' : openNeeds(r) ? 'needs you' : r.status)}${r.id === cur ? k.amber('  ‹') : ''}`), k.faint('  /open <n> to open one')].join('\n') : '  No chats in this folder yet.'); }
      case 'open': { const r = st.chats()[Number(a[0]) - 1] ?? st.chats().find((x) => x.id === a[0]); if (!r) throw new Error('usage: /open <number from /chats>'); return open(r.id, 10); }
      case 'status': case 'tasks': {
        const r = need(); const ts = [...r.tickets.values()]; const done = ts.filter((t) => t.status === 'accepted').length; const n = bodyW() - 2;
        const bar = ts.length ? `${k.green('━'.repeat(Math.round((done / ts.length) * 24)))}${k.faint('━'.repeat(24 - Math.round((done / ts.length) * 24)))}` : '';
        log(['', spread(`${k.b(k.text(title(r)))}  ${k.mute(r.phaseText ?? r.status)}`, k.mute(`${r.tokens ? `${Math.round(r.tokens / 1000)}k tokens` : ''}${r.cost ? ` · $${r.cost.toFixed(2)}` : ''}`), n), ...(ts.length ? [`${bar}  ${k.mute(`${done} of ${ts.length} accepted`)}`, '', ...ts.map(tick)] : ['  No tasks yet.'])].join('\n'));
        if (cmd === 'status') agentsView(r); return;
      }
      case 'agents': return agentsView(need());
      case 'usage': log(`\n${k.faint('/')}${k.text('accounts')}`); return pass('accounts');
      case 'log': {
        const r = need(); const id = a[0]; if (!id) throw new Error('usage: /log <agent or task>, e.g. /log T3 (see /agents)');
        const list = [...r.agents.values()];
        const ag = list.find((x) => x.id === id || x.id === `${id}~`) ?? list.filter((x) => x.id.toLowerCase().startsWith(`${id.toLowerCase()}.`)).sort((x, y) => (y.t ?? 0) - (x.t ?? 0))[0];
        if (!ag) throw new Error(`No agent ${id}. /agents lists them.`);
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
      case 'continue': case 'resume': return tell('continue');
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
    const pal = palette(); if (pal.length) { sel = (sel + d + pal.length) % pal.length; return; }
    const ls = lineStart(); const col = pos - ls;
    if (d < 0 && ls > 0) { const ps = buf.lastIndexOf('\n', ls - 2) + 1; pos = Math.min(ps + col, ls - 1); return; }
    if (d > 0 && lineEnd() < buf.length) { const ns = lineEnd() + 1; const ne = buf.indexOf('\n', ns) < 0 ? buf.length : buf.indexOf('\n', ns); pos = Math.min(ns + col, ne); return; }
    if (!hist.length) return;
    if (hi < 0) { if (d > 0) return; draft = buf; hi = hist.length - 1; } else hi += d;
    if (hi >= hist.length) { hi = -1; buf = draft; } else { hi = Math.max(0, hi); buf = hist[hi]; }
    pos = buf.length;
  };
  const page = (d) => { const H = out.rows || 30; scroll = Math.max(0, scroll + d * Math.max(3, H - 14)); };
  const enter = () => {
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
    if (f === 'F') { if (!buf) { scroll = 0; return; } pos = lineEnd(); return; }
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
        const c2 = q[1]; q = q.slice(2);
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
        default: if (ch >= ' ') insert(ch);
      }
    }
    draw();
  });
  draw();
  await new Promise(() => {});
}
