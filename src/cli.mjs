/**
 * Ratchet in the terminal: the same chats, team and accounts as the web page, on the same background server.
 * Type a goal to start a chat, type again to talk to its lead; a line that starts with / is a command, with ! a shell command.
 */
import readline from 'node:readline';
import { basename } from 'node:path';
import { homedir } from 'node:os';
import { spawn } from 'node:child_process';
import { Client, running, start } from './client.mjs';
import { PRESETS } from './endpoints.mjs';

const color = process.stdout.isTTY && !process.env.NO_COLOR;
const sgr = (a, b) => (s) => (color ? `\x1b[${a}m${s}\x1b[${b}m` : String(s));
const c = { b: sgr(1, 22), dim: sgr(2, 22), red: sgr(31, 39), green: sgr(32, 39), yellow: sgr(33, 39), blue: sgr(36, 39), u: sgr(4, 24) };
/** Text from a model or a command must not be able to drive the terminal (escape codes, carriage returns). */
export const plain = (s) => String(s ?? '').replace(/\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-9;?]*[ -/]*[@-~]/g, '').replace(/[\x00-\x08\x0b-\x1f\x7f-\x9f]/g, '');
const cols = () => Math.max(40, Math.min(process.stdout.columns || 100, 110));
const one = (s, n = cols() - 12) => { s = plain(s).replace(/\s+/g, ' ').trim(); return s.length > n ? `${s.slice(0, Math.max(1, n - 1))}…` : s; };

/** Wrap to the terminal, keeping indentation, list markers and code blocks. */
export function wrap(text, width = cols(), indent = '  ') {
  const out = []; let code = false;
  for (const raw of plain(text).split('\n')) {
    if (/^\s*```/.test(raw)) { code = !code; continue; }
    if (code || /^\s*\|/.test(raw)) { out.push(indent + (code ? c.dim(raw) : raw)); continue; }
    const h = /^#{1,6}\s+(.*)/.exec(raw);
    const m = /^(\s*(?:[-*]|\d+[.)])\s+)(.*)$/.exec(raw);
    const lead = m ? m[1].replace('*', '-') : ''; let line = lead;
    for (const w of (h?.[1] ?? m?.[2] ?? raw).split(/\s+/).filter(Boolean)) {
      if (line.length > lead.length && line.length + w.length + 1 > width - indent.length) { out.push([line, h]); line = ' '.repeat(lead.length) + w; } else line += (line.length > lead.length ? ' ' : '') + w;
    }
    out.push([line, h]);
  }
  return out.map((x) => (typeof x === 'string' ? x : indent + (x[1] ? c.b(x[0]) : x[0].replace(/\*\*([^*]+)\*\*/g, (_, t) => c.b(t)).replace(/`([^`]+)`/g, (_, t) => c.blue(t))))).join('\n').replace(/^(\s*\n)+|(\n\s*)+$/g, '');
}

/** Options of a new chat: [-m mode] [--quick|--deep] [--plan] [--budget usd] goal */
export function parseGoal(words) {
  const o = { mode: 'research', size: 'standard', independence: 'full', budget: 0 }; const rest = [];
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    if (rest.length && !w.startsWith('--')) { rest.push(w); continue; }
    if (w === '-m' || w === '--mode') o.mode = words[++i] ?? '';
    else if (w === '--quick' || w === '--deep') o.size = w.slice(2);
    else if (w === '--plan') o.independence = 'plan';
    else if (w === '--budget') { o.budget = Number(words[++i]); if (!(o.budget > 0)) throw new Error('--budget takes an amount in USD, for example --budget 5'); } else rest.push(w);
  }
  return { ...o, goal: rest.join(' ').trim() };
}

/** "engineer openrouter:vendor/model,claude" -> roster change for one role */
export function parseTeam(cur, spec) {
  const harnesses = []; const models = { ...cur.models };
  for (const p of spec.split(',').map((x) => x.trim()).filter(Boolean)) {
    const i = p.indexOf(':'); const h = i < 0 ? p : p.slice(0, i);
    harnesses.push(h); if (i >= 0) models[h] = p.slice(i + 1);
  }
  const any = harnesses.length === 1 && harnesses[0] === 'any';
  return { ...cur, accounts: [], harnesses: any ? [] : harnesses, harness: any || harnesses.length > 1 ? 'any' : harnesses[0], models };
}

/** What every client needs to know about the chats, kept from the event stream. */
export class State {
  constructor() { this.runs = new Map(); this.accounts = new Map(); this.settings = {}; this.ready = false; }
  run(id) { if (!this.runs.has(id)) this.runs.set(id, { id, org: false, status: 'running', chat: [], tickets: new Map(), agents: new Map() }); return this.runs.get(id); }
  apply(e) {
    const r = e.runId ? this.run(e.runId) : null;
    switch (e.kind) {
      case 'hello': this.runs.clear(); this.accounts.clear(); this.settings = e.settings; this.modes = e.modes ?? []; this.ready = false; break;
      case 'ready': this.ready = true; break;
      case 'settings': this.settings = e.settings; break;
      case 'account': this.accounts.set(e.account.id, e.account); break;
      case 'account.remove': this.accounts.delete(e.id); break;
      case 'run.start': Object.assign(r, { task: e.task, status: 'running', t: e.t, dir: e.dir }); break;
      case 'run.end': r.status = e.status; r.approval = null; break;
      case 'run.meta': r.title = e.title; break;
      case 'run.remove': this.runs.delete(e.runId); break;
      case 'org.start': r.org = true; r.task = e.goal; break;
      case 'org.reopen': r.status = 'running'; break;
      case 'org.status': r.phase = e.phase; r.phaseText = e.text; break;
      case 'org.approval': r.approval = e.pending ? e.card : null; break;
      case 'org.chat': r.org = true; r.chat.push(e.entry); break;
      case 'org.ticket': r.was = r.tickets.get(e.ticket.id)?.status; r.tickets.set(e.ticket.id, { ...e.ticket }); break;
      case 'agent.start': r.agents.set(e.id, { id: e.id, role: e.role, title: e.title, live: !e.restored, t: e.t }); break;
      case 'agent.assign': Object.assign(r.agents.get(e.agentId) ?? {}, { account: e.account, model: e.model }); break;
      case 'agent.end': Object.assign(r.agents.get(e.agentId) ?? {}, { live: false, ok: e.ok, error: e.error }); break;
      case 'agent.usage': r.cost = e.runCost; r.tokens = e.runTokens; break;
      default:
    }
    return r;
  }
  chats() { return [...this.runs.values()].filter((r) => r.org && (!r.dir || r.dir === this.settings.dir)); }
}
const title = (r) => one(r.title || String(r.task ?? '').split('\n')[0] || r.id, 60);
const openNeeds = (r) => { const i = r.chat.findLastIndex((x) => x.from === 'user'); return r.chat.slice(i + 1).findLast((x) => x.needs)?.needs ?? null; };
const TICKET = { accepted: c.green, rejected: c.red, failed: c.red, blocked: c.red, dropped: c.dim };

/** One event as terminal text, or null when it is not worth a line. */
export function show(e, r, st, { watch = false } = {}) {
  if (e.kind === 'org.chat') {
    const x = e.entry;
    if (x.from === 'user') return `\n${c.b(c.blue('You'))}\n${wrap(x.text)}`;
    if (x.needs) return `\n${c.b(c.yellow('Needs you'))}\n${wrap(x.needs.question)}${(x.needs.options ?? []).map((o, i) => `\n  ${c.b(i + 1)}  ${plain(o)}`).join('')}${x.needs.options?.length ? `\n  ${c.dim('type a number, or your own answer')}` : ''}`;
    const p = x.parts && [['Where we stand', x.parts.where], ['Running now', x.parts.running], ['Stuck', x.parts.stuck], ['Next', x.parts.next]].filter(([, v]) => v).map(([k, v]) => `  ${c.b(k)}\n${wrap(v)}`).join('\n');
    const plan = (x.plan ?? []).map((w, i) => `\n  ${c.b(`${i + 1}. ${one(w.title)}`)}\n${wrap(w.objective, cols(), '     ')}`).join('');
    const head = x.error ? c.red('Lead') : c.b(x.report ? 'Report' : x.brief ? 'Briefing' : 'Lead');
    return `\n${head}\n${p || wrap(x.text)}${plan}`;
  }
  if (e.kind === 'org.approval' && e.pending) return `\n${c.b(c.yellow('Approve?'))}\n${wrap(e.card?.text ?? 'The lead is waiting for your approval of the plan.')}\n  ${c.dim('/yes to go ahead, or type what to change')}`;
  if (e.kind === 'org.ticket') return e.ticket.status === r.was || (!watch && !['accepted', 'rework', 'rejected', 'failed', 'blocked'].includes(e.ticket.status)) ? null : `  ${c.dim(e.ticket.id.padEnd(4))} ${(TICKET[e.ticket.status] ?? c.dim)(String(e.ticket.status).padEnd(11))} ${one(e.ticket.title, cols() - 22)}`;
  if (e.kind === 'agent.assign' && watch) return c.dim(`  ${e.agentId} started on ${e.account}${e.model ? ` · ${e.model}` : ''}`);
  if (e.kind === 'agent.log' && watch && ['tool', 'text', 'err'].includes(e.logKind)) return c.dim(`  ${e.agentId} ${e.logKind === 'tool' ? '$ ' : ''}${one(e.text, cols() - e.agentId.length - 6)}`);
  if (e.kind === 'agent.failover') return c.dim(`  ${e.agentId} moved off ${e.from} (limit reached)`);
  if (e.kind === 'pool.wait') return c.yellow(`  Every account is limited; work waits until ${new Date(e.until).toLocaleTimeString()}`);
  if (e.kind === 'run.end' && e.note !== 'answered') { const ok = [...r.tickets.values()].filter((t) => t.status === 'accepted').length; return `\n${e.status === 'done' ? c.green('Finished') : c.yellow(e.status[0].toUpperCase() + e.status.slice(1))}${r.tickets.size ? c.dim(` · ${ok} of ${r.tickets.size} tickets accepted`) : ''}${r.cost ? c.dim(` · $${r.cost.toFixed(2)}`) : ''}`; }
  return null;
}

// ---------- connecting ----------
/** The server for this terminal: the running one, or a new one in the background. */
async function connect({ dir, explicitDir, port, mock, verb }) {
  let link = await running(); let started = false;
  if (!link) { link = (await start({ dir, port, mock })).link; started = true; }
  const cl = new Client(link);
  const { workspace, mock: isMock } = await cl.call('GET', '/api/metrics');
  // never spend real quota for someone who asked for a simulation
  if (mock && !isMock) throw new Error('A real Ratchet is already running. Stop it first (ratchet stop) to use --mock.');
  // a folder matters to work, not to looking at accounts or models
  if (!started && workspace !== dir && (!verb || verb === 'run') && (explicitDir || dir !== homedir())) { await cl.call('POST', '/api/cmd', { line: `dir "${dir}"` }); }
  return { cl, started, mock: isMock };
}

/** Run a server command and print what it says. */
async function serverCommand(cl, line, print = (s) => console.log(s)) {
  const ac = new AbortController(); let on = false; let bad = false;
  await new Promise((done, fail) => {
    cl.follow((e) => {
      if (e.kind === 'ready') { on = true; cl.call('POST', '/api/cmd', { line }).then(() => setTimeout(done, 60), fail); return; }
      if (on && e.kind === 'term' && e.cls !== 'echo') { if (e.cls === 'err') bad = true; print(tint(e)); }
    }, { signal: ac.signal, onLost: () => { fail(new Error('Ratchet stopped')); return false; } });
  }).finally(() => ac.abort());
  return !bad;
}
const tint = (e) => ({ err: c.red, warn: c.yellow, ok: c.green, dim: (s) => s }[e.cls] ?? ((s) => s))(plain(e.text));

/** Ask for a secret without showing it. */
function secret(q) {
  if (!process.stdin.isTTY) return new Promise((ok) => { let s = ''; process.stdin.setEncoding('utf8'); process.stdin.on('data', (d) => { s += d; }).on('end', () => ok(s.trim())); });
  return new Promise((ok, no) => {
    process.stdout.write(q); let s = ''; const i = process.stdin;
    i.setRawMode(true); i.resume(); i.setEncoding('utf8');
    const end = (f) => { i.setRawMode(false); i.pause(); i.off('data', on); process.stdout.write('\n'); f(); };
    const on = (d) => { for (const ch of d.replace(/\x1b\[20[01]~/g, '')) { if (ch === '\r' || ch === '\n') return end(() => ok(s.trim())); if (ch === '\x03') return end(() => no(new Error('cancelled'))); if (ch === '\x7f' || ch === '\b') s = s.slice(0, -1); else if (ch >= ' ') s += ch; } };
    i.on('data', on);
  });
}
const ask = (q) => new Promise((ok) => { const rl = readline.createInterface({ input: process.stdin, output: process.stdout }); rl.on('SIGINT', () => { rl.close(); process.exit(130); }); rl.question(q, (a) => { rl.close(); ok(a.trim()); }); });

/** ratchet models add <provider|name> [url]: the key is typed hidden or piped in, never an argument. */
async function modelsAdd(cl, args) {
  const opt = {}; const pos = [];
  for (let i = 0; i < args.length; i++) { const m = /^--(api|key-env|model|key)$/.exec(args[i]); if (m) opt[m[1]] = args[++i]; else pos.push(args[i]); }
  if ('key' in opt) throw new Error('A key on the command line ends up in your shell history. Leave it out: you will be asked for it, or pipe it in, or use --key-env NAME.');
  const tty = process.stdin.isTTY;
  let [name, url] = pos;
  if (!name) {
    if (!tty) throw new Error('usage: ratchet models add <provider|name> [url]');
    const ids = Object.keys(PRESETS);
    ids.forEach((id, i) => console.log(`  ${String(i + 1).padStart(2)}  ${PRESETS[id].label}`));
    console.log(`  ${String(ids.length + 1).padStart(2)}  Another URL`);
    const n = Number(await ask('Provider: '));
    if (ids[n - 1]) name = ids[n - 1]; else if (n === ids.length + 1) { name = await ask('Short name: '); } else throw new Error('Pick a number from the list.');
  }
  const p = PRESETS[name];
  if (!p && !url) { if (!tty) throw new Error(`${name} is not a known provider; give its base URL too`); url = await ask('Base URL: '); }
  let key = null; let keyEnv = opt['key-env'] ?? null;
  if (!keyEnv && !p?.local) {
    if (tty && p?.keyEnv && process.env[p.keyEnv] && /^(y|yes|)$/i.test(await ask(`Use the key in $${p.keyEnv}? It is copied to Ratchet's key file. [Y/n] `))) key = process.env[p.keyEnv];
    else key = await secret(`API key${p ? '' : ' (empty if it needs none)'}: `);
  }
  const r = await cl.call('POST', '/api/harnesses/endpoint', { name, baseUrl: url, api: opt.api, keyEnv, key, model: opt.model });
  if (r.ok === false) { await cl.call('POST', '/api/cmd', { line: `models rm ${r.id}` }); throw new Error(`${r.message}. Nothing was added.`); }
  console.log(c.green(`Added ${r.id}`) + (r.message ? c.yellow(`: ${r.message}`) : c.dim(` · ${r.models.length} models`)));
  let model = r.model;
  if (!model && tty && r.models.length) {
    for (;;) {
      const q = await ask('Default model (type part of its name): '); if (!q) break;
      const hits = r.models.filter((m) => `${m.id} ${m.label}`.toLowerCase().includes(q.toLowerCase()));
      const exact = r.models.find((m) => m.id === q) ?? (hits.length === 1 ? hits[0] : null);
      if (exact) { model = exact.id; break; }
      hits.slice(0, 20).forEach((m) => console.log(`  ${m.id}`)); console.log(c.dim(hits.length ? `  ${hits.length} match` : '  nothing matches'));
    }
    if (model) await cl.call('POST', '/api/account/model', { id: r.id, model });
  }
  console.log(model ? `It runs ${c.b(model)}.` : `Choose its model:  ratchet models use ${r.id} <model>   (list: ratchet models ${r.harness})`);
  console.log(c.dim(`Put it to work:  ratchet team engineer ${r.harness}   (or "all", or several: ${r.harness},claude)`));
}

async function team(cl, args, print = console.log) {
  const { roster, roles } = await cl.call('GET', '/api/org/roster');
  if (args.length) {
    const [role, ...spec] = args;
    if (!spec.length || (role !== 'all' && !roster.roles[role])) throw new Error(`usage: team <${Object.keys(roles).join('|')}|all> <harness[:model]>[,<harness>…]   (or "any")`);
    const accts = (await cl.call('GET', '/api/metrics')).accounts;
    for (const id of role === 'all' ? Object.keys(roster.roles) : [role]) {
      const next = parseTeam(roster.roles[id], spec.join(''));
      const no = next.harnesses.find((h) => !accts.some((a) => a.harness === h));
      if (no) throw new Error(`no account of "${no}". You have: ${[...new Set(accts.map((a) => a.harness))].join(', ') || 'none'}`);
      roster.roles[id] = next;
    }
    Object.assign(roster, (await cl.call('POST', '/api/org/roster', { roster })).roster);
  }
  for (const [id, r] of Object.entries(roster.roles)) {
    const who = r.accounts.length ? r.accounts : r.harnesses.length ? r.harnesses : ['any'];
    print(`  ${c.b(roles[id].label.padEnd(13))} ${who.map((h) => `${h}${r.models[h] ? c.dim(` ${r.models[h]}`) : ''}`).join(', ')}`);
  }
}

// ---------- one goal, then exit ----------
async function runOnce(cl, words) {
  let o = parseGoal(words);
  if (!o.goal && !process.stdin.isTTY) o = { ...o, goal: await secret('') };
  if (!o.goal) throw new Error('usage: ratchet run [-m mode] [--quick|--deep] [--budget usd] <goal>');
  const st = new State(); const ac = new AbortController(); let id = null; let early = [];
  const done = new Promise((ok) => {
    const on = (e) => {
      const r = st.apply(e);
      if (e.kind === 'ready') { if (!id) cl.call('POST', '/api/org/start', o).then((x) => { id = x.runId; early.splice(0).forEach(print); }, (err) => { console.error(c.red(err.message)); ok(1); }); return; }
      if (st.ready) { if (id) print(e, r); else early.push(e); }
    };
    const print = (e, r = st.runs.get(e.runId)) => {
      if (e.runId !== id || !r || (e.kind === 'org.chat' && e.entry.from === 'user')) return;
      const t = show(e, r, st); if (t) console.log(t);
      if (e.kind === 'run.end') ok(e.status === 'done' ? 0 : 1);
      // nobody is there to answer
      if (e.kind === 'org.approval' && e.pending) cl.call('POST', '/api/org/approve', { runId: id, ok: true }).catch(() => {});
    };
    cl.follow(on, { signal: ac.signal, onLost: () => { console.error(c.red('Ratchet stopped.')); ok(1); return false; } });
    process.on('SIGINT', () => { if (id) cl.call('POST', '/api/org/stop', { runId: id }).finally(() => ok(130)); else ok(130); });
  });
  const code = await done; ac.abort(); return code;
}

// ---------- the interactive session ----------
const HELP = [
  ['<text>', 'start a chat, or talk to the lead of the open one'],
  ['/new [-m mode] [--quick|--deep] [--plan] [--budget usd] <goal>', 'start another chat; --plan asks you before work starts'],
  ['/chats, /open <n>', 'list chats, open one'], ['/status', 'tickets and running agents'], ['/watch', 'show what every agent does, line by line (on/off)'],
  ['/yes, /no <why>', 'approve or send back a plan'], ['/stop, /resume', 'stop or pick up the open chat'],
  ['/team [role harness[:model],…]', 'who plays which role'], ['/models [add|use|rm|<name>]', 'models through API endpoints (keys: ratchet models add)'],
  ['/accounts, /account …', 'logins and their state'], ['/mode yolo|auto', 'agents without or with a sandbox'], ['/dir [path]', 'workspace folder'],
  ['!<command>', 'run a shell command in the workspace'], ['/web', 'open the same chats in the browser'], ['/quit', 'leave; work goes on in the background'],
];
const PASS = ['models', 'accounts', 'account', 'mode', 'modes', 'set', 'program', 'scores', 'kernel', 'opt'];

async function interactive({ cl, started, mock }) {
  const st = new State(); const ac = new AbortController();
  let cur = null; let watch = false; let passing = 0; let greeted = false; let leaving = false;
  const names = [...new Set(['/new', '/chats', '/open', '/status', '/watch', '/yes', '/no', '/stop', '/resume', '/team', '/dir', '/web', '/help', '/quit', ...PASS.map((p) => `/${p}`)])];
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout, historySize: 200, completer: (l) => { const h = names.filter((n) => n.startsWith(l)); return [l.startsWith('/') && !l.includes(' ') ? h : [], l]; } });
  const prompt = () => {
    const r = cur && st.runs.get(cur); let s = '';
    if (r?.status === 'running') { const live = [...r.agents.values()].filter((a) => a.live).length; const t = [...r.tickets.values()]; s = `${r.approval ? 'waiting for you' : r.phase ?? 'working'}${live ? ` · ${live} agent${live > 1 ? 's' : ''}` : ''}${t.length ? ` · ${t.filter((x) => x.status === 'accepted').length}/${t.length}` : ''} `; }
    rl.setPrompt(`${c.dim(s)}${c.b('›')} `);
  };
  // print above the line being typed, then put it back
  const out = (text) => { if (leaving) return; const { rows } = rl.getCursorPos(); readline.cursorTo(process.stdout, 0); if (rows) readline.moveCursor(process.stdout, 0, -rows); readline.clearScreenDown(process.stdout); process.stdout.write(`${text}\n`); prompt(); rl.prompt(true); };
  let sig = '';
  const refresh = () => { const old = sig; prompt(); sig = rl.getPrompt(); if (sig !== old) { const { rows } = rl.getCursorPos(); readline.cursorTo(process.stdout, 0); if (rows) readline.moveCursor(process.stdout, 0, -rows); readline.clearScreenDown(process.stdout); rl.prompt(true); } };
  const open = (id, tail = 6) => { cur = id; const r = st.runs.get(id); if (!r) return; out([`${c.b(title(r))} ${c.dim(r.status)}`, ...r.chat.slice(-tail).map((entry) => show({ kind: 'org.chat', entry }, r, st))].join('\n')); if (r.approval) out(show({ kind: 'org.approval', pending: true, card: r.approval }, r, st)); };
  const leave = () => { if (leaving) return; const n = st.chats().filter((r) => r.status === 'running').length; leaving = true; rl.close(); ac.abort(); console.log(n ? c.dim(`${n} chat${n > 1 ? 's keep' : ' keeps'} working in the background. Come back with  ratchet , end it with  ratchet stop`) : c.dim('Bye.')); process.exit(0); };

  cl.follow((e) => {
    const r = st.apply(e);
    if (e.kind === 'ready' && !greeted) {
      greeted = true;
      const on = [...st.accounts.values()].filter((a) => a.enabled !== false && a.authed !== false);
      const fam = [...new Set(on.map((a) => a.harness))];
      const chats = st.chats(); const live = chats.filter((x) => x.status === 'running');
      out(`${c.b('Ratchet')} ${c.dim(`${st.settings.dir.replace(homedir(), '~')}${mock ? ' · simulated agents' : ''}${started ? ' · started in the background' : ''}`)}\n${on.length ? c.dim(`${on.length} account${on.length > 1 ? 's' : ''}: ${fam.join(', ')}`) : c.yellow('No accounts yet. Sign in to a CLI (claude, codex, agy) and run  /account add claude , or connect an API:  ratchet models add')}${chats.length ? c.dim(`\n${chats.length} earlier chat${chats.length > 1 ? 's' : ''} here: /chats`) : ''}\n${c.dim('Type a goal to start. /help lists commands.')}`);
      if (live.length) open(live.at(-1).id, 3);
      return;
    }
    if (!st.ready) return;
    if (e.kind === 'term' && passing && e.cls !== 'echo') { out(tint(e)); return; }
    if (r && e.runId === cur && !(e.kind === 'org.chat' && e.entry.from === 'user')) { const t = show(e, r, st, { watch }); if (t) out(t); else refresh(); } else if (r && e.kind === 'org.approval' && e.pending) out(c.yellow(`  "${title(r)}" is waiting for your approval: /chats`));
  }, { signal: ac.signal, onLost: async () => { if (leaving) return false; if (await running()) return true; out(c.red('Ratchet was stopped. Start it again with  ratchet')); leaving = true; process.exit(1); } });

  const pass = async (line) => { passing++; try { await cl.call('POST', '/api/cmd', { line }); await new Promise((r) => setTimeout(r, 60)); } finally { passing--; } };
  const need = () => { const r = cur && st.runs.get(cur); if (!r) throw new Error('No chat is open. Type a goal, or pick one from /chats.'); return r; };
  const begin = async (words) => {
    const o = parseGoal(words); if (!o.goal) throw new Error('usage: /new [-m mode] [--quick|--deep] [--plan] [--budget usd] <goal>');
    if (st.modes?.length && !st.modes.some((m) => m.id === o.mode)) throw new Error(`modes: ${st.modes.map((m) => m.id).join(', ')}`);
    cur = (await cl.call('POST', '/api/org/start', o)).runId; out(c.dim(`  started${o.size !== 'standard' ? ` · ${o.size}` : ''} · ${cur}`));
  };
  const handle = async (text) => {
    if (!text) return;
    if (text.startsWith('!')) return pass(text.slice(1).trim());
    if (!text.startsWith('/') || text.includes('\n')) {
      const r = cur && st.runs.get(cur);
      if (!r) return begin([text]);
      const q = openNeeds(r); const pick = /^\d$/.test(text) && q?.options?.[Number(text) - 1];
      await cl.call('POST', '/api/org/say', { runId: r.id, text: pick ? `${pick} (re: ${q.question})` : text }); return;
    }
    const [cmd, ...a] = text.slice(1).split(/\s+/);
    if (PASS.includes(cmd)) {
      if (cmd === 'models' && a[0] === 'add' && !a.includes('--key-env') && !PRESETS[a[1]]?.local && !process.env[PRESETS[a[1]]?.keyEnv]) return out(`  Keys are typed hidden, outside this session. In another terminal:  ${c.b(`ratchet models add ${a.slice(1).join(' ')}`.trim())}`);
      return pass(text.slice(1));
    }
    switch (cmd) {
      case 'help': case '?': return out(HELP.map(([k, d]) => `  ${c.b(k)}\n      ${d}`).join('\n'));
      case 'new': if (!a.length) { cur = null; return out(c.dim('  Type the goal of the new chat.')); } return begin(a);
      case 'chats': { const l = st.chats(); return out(l.length ? l.map((r, i) => `  ${c.b(String(i + 1).padStart(2))}  ${(r.status === 'running' ? c.green : c.dim)(String(r.approval ? 'waiting' : r.status).padEnd(11))} ${title(r)}${r.id === cur ? c.dim('  (open)') : ''}`).join('\n') : c.dim('  No chats in this folder yet.')); }
      case 'open': { const r = st.chats()[Number(a[0]) - 1] ?? st.chats().find((x) => x.id === a[0]); if (!r) throw new Error('usage: /open <number from /chats>'); return open(r.id, 10); }
      case 'status': {
        const r = need(); const live = [...r.agents.values()].filter((x) => x.live);
        return out([`${c.b(title(r))} ${c.dim(`${r.status}${r.phaseText ? ` · ${r.phaseText}` : ''}${r.tokens ? ` · ${Math.round(r.tokens / 1000)}k tokens` : ''}${r.cost ? ` · $${r.cost.toFixed(2)}` : ''}`)}`,
          ...[...r.tickets.values()].map((t) => `  ${c.dim(t.id.padEnd(4))} ${(TICKET[t.status] ?? ((x) => x))(String(t.status).padEnd(11))} ${one(t.title, cols() - 22)}`), ...(live.length ? [c.b('Running now')] : []), ...live.map((x) => `  ${one(x.title, 50)} ${c.dim(`${x.role} · ${x.account ?? 'waiting for an account'}${x.model ? ` · ${x.model}` : ''}`)}`)].join('\n'));
      }
      case 'watch': watch = !watch; return out(c.dim(watch ? '  Showing every agent’s steps. /watch turns it off.' : '  Agent steps hidden.'));
      case 'yes': case 'approve': { const r = need(); if (!r.approval) throw new Error('Nothing is waiting for approval.'); return void await cl.call('POST', '/api/org/approve', { runId: r.id, ok: true }); }
      case 'no': { const r = need(); if (!r.approval) throw new Error('Nothing is waiting for approval.'); if (!a.length) throw new Error('Say what to change: /no <why>'); return void await cl.call('POST', '/api/org/approve', { runId: r.id, ok: false, note: a.join(' ') }); }
      case 'stop': return void await cl.call('POST', '/api/org/stop', { runId: need().id });
      case 'resume': return void await cl.call('POST', '/api/org/resume', { runId: need().id });
      case 'team': { const l = []; await team(cl, a, (x) => l.push(x)); return out(l.join('\n')); }
      case 'dir': case 'cd': await pass(a.length ? `dir ${a.join(' ')}` : 'dir'); if (a.length) cur = null; return;
      case 'web': openUrl(cl.link); return out(`  ${c.u(cl.link)}`);
      case 'clear': return void process.stdout.write('\x1b[2J\x1b[H');
      case 'quit': case 'exit': case 'q': return leave();
      default: throw new Error(`No command /${cmd}. /help lists them.`);
    }
  };
  // a pasted text arrives as many lines at once: it is one message
  let lines = []; let timer = null;
  rl.on('line', (l) => { lines.push(l); clearTimeout(timer); timer = setTimeout(() => { const text = lines.join('\n').trim(); lines = []; handle(text).catch((e) => out(c.red(`  ${e.message}`))).finally(() => { if (!leaving) refresh(); }); }, 15); prompt(); rl.prompt(); });
  let armed = 0;
  rl.on('SIGINT', () => { if (rl.line) { rl.write(null, { ctrl: true, name: 'e' }); rl.write(null, { ctrl: true, name: 'u' }); return; } if (Date.now() - armed < 2000) return leave(); armed = Date.now(); out(c.dim('  Ctrl+C again to leave (work goes on in the background); /stop ends the open chat.')); });
  rl.on('close', leave);
  await new Promise(() => {});
}

export function openUrl(u) { spawn(process.platform === 'darwin' ? 'open' : 'xdg-open', [u], { stdio: 'ignore', detached: true }).on('error', () => {}).unref(); }

export const VERBS = ['run', 'models', 'accounts', 'account', 'team', 'chats'];
export async function main({ verb, rest, ...o }) {
  const s = await connect(o);
  if (verb === 'run') return runOnce(s.cl, rest);
  if (verb === 'team') { await team(s.cl, rest); return 0; }
  if (verb === 'chats') { const { workspaces } = await s.cl.call('GET', '/api/workspaces'); for (const w of workspaces) { if (!w.chats.length) continue; console.log(c.b(w.dir.replace(homedir(), '~'))); for (const x of w.chats) console.log(`  ${c.dim(new Date(x.t).toLocaleDateString())}  ${one(x.title || x.task, 80)}`); } return 0; }
  if (verb === 'models' && rest[0] === 'add') { await modelsAdd(s.cl, rest.slice(1)); return 0; }
  if (verb === 'models' && rest[0] === 'key') { if (!rest[1]) throw new Error('usage: ratchet models key <id>'); const r = await s.cl.call('POST', '/api/harnesses/endpoint', { id: rest[1], key: await secret('New API key: ') }); console.log(r.ok === false ? c.red(r.message) : c.green(`${r.id} updated${r.message ? `: ${r.message}` : ''}`)); return r.ok === false ? 1 : 0; }
  if (verb) return (await serverCommand(s.cl, [verb, ...rest].join(' '))) ? 0 : 1;
  if (!process.stdin.isTTY || !process.stdout.isTTY) throw new Error('This is not an interactive terminal. Use  ratchet run "<goal>" , or  ratchet  for the browser');
  return interactive(s);
}
