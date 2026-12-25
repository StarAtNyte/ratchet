// Ratchet · organisation workspace. State is rebuilt from the server's event stream; every view re-renders from it.
const $ = (s, r = document) => r.querySelector(s);
const token = new URLSearchParams(location.search).get('t') ?? '';
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const h = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const clock = (t) => new Date(t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hourCycle: 'h23' });
const ago = (t) => { if (!t) return ''; const s = (Date.now() - t) / 1000; return s < 60 ? 'now' : s < 3600 ? `${Math.floor(s / 60)}m` : s < 86400 ? `${Math.floor(s / 3600)}h` : s < 86400 * 30 ? `${Math.floor(s / 86400)}d` : new Date(t).toLocaleDateString([], { month: 'short', day: 'numeric' }); };
const dur = (ms) => { const s = Math.max(0, Math.round(ms / 1000)); return s < 60 ? `${s}s` : s < 3600 ? `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, '0')}s` : `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`; };
const fmtTok = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n ?? 0));
const fmtSize = (n) => (n == null ? '' : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : n >= 1e3 ? `${(n / 1e3).toFixed(1)} KB` : `${n} B`);
const HCOLOR = (hn) => `var(--harness-${['claude', 'codex', 'antigravity'].includes(hn) ? hn : 'other'})`;
const RCOLOR = (r) => `var(--role-${r})`;
const ROLE_LABEL = { director: 'Director', lead: 'Lead', researcher: 'Researcher', engineer: 'Engineer', reviewer: 'Reviewer' };
const base = (p) => String(p ?? '').replace(/\/+$/, '').split('/').pop() || p;
const dirOf = (root) => (root ? String(root).replace(/\/\.ratchet\/runs\/[^/]+\/?$/, '') : null);
/** Below this width the chat list is a drawer over the page. */
const DRAWER = matchMedia('(max-width: 860px)');
const store = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } };
const stored = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } };

const S = {
  hellos: 0, settings: {}, modes: [], accounts: new Map(), runs: new Map(), order: [],
  current: localStorage.getItem('ratchet.org.current') || null,
  view: null, // 'progress' | 'chat' | 'activity' (null = smart default per run)
  actFilter: 'all', actStream: '',
  openStreams: new Set(), // inline-expanded workstreams in Overview
  pendingMsg: null, // optimistic user message while awaiting server echo
  ticket: null, agent: null, attemptIdx: null, tab: 'inspect', panel: false, panelHistory: [],
  roster: null, rosterDraft: null, roles: {}, harnesses: [],
  logins: {}, dialog: null,
  files: new Map(), fopen: new Set(['']), ftabs: [], factive: null, fcache: new Map(),
  openGroups: new Set(), toastT: null,
  spaces: [], sidebarShut: DRAWER.matches || stored('ratchet.org.sidebarShut', false),
};

function blankRun(id) {
  return { id, task: '', kind: 'research', mode: 'research', status: 'running', t: Date.now(), dir: null, org: false, chat: [], msgs: [], tickets: new Map(), streams: new Map(), agents: new Map(), phase: null, phaseText: null, approval: null, report: null, usage: { tokens: 0, cost: 0 }, independence: 'full' };
}
const run = (id) => { if (!S.runs.has(id)) { S.runs.set(id, blankRun(id)); S.order.push(id); } return S.runs.get(id); };
const cur = () => (S.current ? S.runs.get(S.current) : null);

// ---------- events ----------
function onEvent(e) {
  switch (e.kind) {
    case 'hello':
      if (S.hellos++) { S.runs.clear(); S.order = []; S.accounts.clear(); }
      S.settings = e.settings ?? {}; S.modes = e.modes ?? [];
      if (S.hellos === 1) setTimeout(firstRunSetup, 1200); // after the account list has arrived
      fillModes(); loadSpaces(); break;
    case 'run.meta': { const r = run(e.runId); r.title = e.title ?? null; r.pinned = !!e.pinned; const c = S.spaces.flatMap((w) => w.chats).find((x) => x.id === e.runId); if (c) { c.title = e.title ?? null; c.pinned = !!e.pinned; } break; }
    case 'run.remove': { S.runs.delete(e.runId); for (const w of S.spaces) w.chats = w.chats.filter((x) => x.id !== e.runId); if (S.current === e.runId) select(null); break; }
    case 'run.start': { const r = run(e.runId); Object.assign(r, { task: e.task, mode: e.mode ?? r.mode, status: 'running', t: e.t ?? r.t, dir: e.dir ?? dirOf(e.root) ?? r.dir }); break; }
    case 'run.end': { const r = run(e.runId); r.status = e.status; r.endNote = e.note; r.t1 = e.t ?? Date.now(); if (r.approval) r.approval = null; for (const a of r.agents.values()) if (a.status === 'running' || a.status === 'queued') a.status = 'done'; break; }
    case 'org.start': { const r = run(e.runId); Object.assign(r, { org: true, kind: 'org', goal: e.goal, mode: e.mode, independence: e.independence }); if (!e.restored) loadSpaces(); break; }
    case 'org.reopen': { const r = run(e.runId); r.status = 'running'; break; }
    case 'org.target': run(e.runId).target = e.target; break;
    case 'org.ledger': run(e.runId).ledger = e.ledger; break;
    case 'agent.where': { const a = run(e.runId).agents.get(e.agentId); if (a) a.where = e.where; break; }
    case 'org.chat': { const r = run(e.runId); r.org = true; r.kind = 'org'; if (!r.chat.some((c) => c.id === e.entry.id && c.t === e.entry.t)) r.chat.push(e.entry); if (e.entry.from === 'user' && S.pendingMsg?.runId === e.runId) S.pendingMsg = null; break; }
    case 'org.msg': run(e.runId).msgs.push(e.msg); break;
    case 'org.ticket': run(e.runId).tickets.set(e.ticket.id, e.ticket); break;
    case 'org.stream': run(e.runId).streams.set(e.stream.id, e.stream); break;
    case 'org.status': { const r = run(e.runId); r.phase = e.phase; r.phaseText = e.text; break; }
    case 'org.approval': run(e.runId).approval = e.pending ? e.card : null; break;
    case 'org.roster': S.roster = e.roster; if (!S.rosterDirty) S.rosterDraft = structuredClone(e.roster); break;
    case 'run.report': run(e.runId).report = e.markdown; break;
    case 'agent.start': { const r = run(e.runId); r.agents.set(e.id, { id: e.id, role: e.role, title: e.title, parent: e.parent, account: e.account, harness: e.harness, status: e.restored ? 'done' : 'running', logs: [], tools: 0, t: e.t ?? Date.now() }); break; }
    case 'agent.log': { const a = run(e.runId).agents.get(e.agentId); if (a) { if (e.logKind === 'tool') a.tools++; a.logs.push({ k: e.logKind, x: e.text, t: e.t }); if (a.logs.length > 600) a.logs.splice(0, a.logs.length - 600); } break; }
    case 'agent.assign': { const a = run(e.runId).agents.get(e.agentId); if (a) { a.account = e.account; a.harness = e.harness; a.model = e.model ?? null; a.effort = e.effort ?? null; a.attempt = e.attempt; (a.accounts ??= []).includes(e.account) || a.accounts.push(e.account); } break; }
    case 'agent.usage': { const r = run(e.runId); const a = r.agents.get(e.agentId); if (a) { a.tokens = (a.tokens ?? 0) + (e.tokens ?? 0); a.cost = (a.cost ?? 0) + (e.cost ?? 0); a.live = 0; } if (e.runTokens != null) r.usage = { tokens: e.runTokens, cost: e.runCost }; break; }
    case 'agent.live': { const a = run(e.runId).agents.get(e.agentId); if (a) a.live = e.tokens; break; }
    case 'agent.handover': { const a = run(e.runId).agents.get(e.agentId); if (a) a.handovers = (a.handovers ?? 0) + 1; break; }
    case 'agent.end': { const a = run(e.runId).agents.get(e.agentId); if (a) { a.status = e.ok ? 'done' : 'failed'; a.error = e.error; a.t1 = e.t ?? Date.now(); } break; }
    case 'account': S.accounts.set(e.account.id, e.account); if (S.dialog?.kind === 'harness') S.dialog.render(); if (S.pop?.el.classList.contains('usagepop')) S.pop.render(); break;
    case 'settings': {
      const moved = S.settings.dir !== e.settings.dir;
      S.settings = e.settings;
      if (moved) { pathIdx = null; S.files.clear(); S.fopen = new Set(['']); S.ftabs = []; S.factive = null; S.fcache.clear(); loadDir(''); }
      loadSpaces();
      break;
    }
    case 'login': {
      const L = (S.logins[e.id] = e.reset ? { text: '', url: null, done: false } : (S.logins[e.id] ?? { text: '', url: null, done: false }));
      if (e.text && !(e.reset && e.text === 'starting sign-in…')) L.text = `${L.text}${e.text}\n`.slice(-4000);
      if (e.url) L.url = e.url;
      if (e.done) { L.done = true; L.ok = e.ok; }
      if (S.dialog?.kind === 'harness') S.dialog.render();
      break;
    }
    case 'account.remove': S.accounts.delete(e.id); if (S.dialog?.kind === 'harness') S.dialog.render(); break;
    default: return;
  }
  if (!S.current && e.kind === 'org.start' && !e.restored) S.current = e.runId;
  schedule();
}

let pending = false;
function schedule() { if (pending) return; pending = true; requestAnimationFrame(() => { pending = false; render(); }); }
setInterval(() => { if (cur()?.status === 'running') schedule(); }, 1000); // live timers

// what a new chat will roughly take, before it starts
let estKey = null;
async function loadEstimate() {
  const size = $('#size').value; const key = `${size}|${S.settings.dir}|${S.roster ? JSON.stringify(S.roster.limits) : ''}`;
  if (key === estKey) return; estKey = key;
  try {
    const e = await call('GET', `/api/org/estimate?size=${size}`);
    $('#estimate').textContent = `about ${e.agents} agents · ~$${e.cost < 10 ? e.cost.toFixed(2) : Math.round(e.cost)}`;
    $('#estimate').title = e.fromHistory ? `From this workspace's earlier chats: about $${e.perAgent} per agent. A real chat often stops earlier, when the goal is met.` : 'A rough guess (no earlier chats in this workspace to learn from). A real chat often stops earlier, when the goal is met.';
  } catch { estKey = null; }
}
$('#size').addEventListener('change', () => loadEstimate());

// desktop notifications from the page, when it is in the background
function alertOf(e) {
  if (e.restored) return null;
  const goal = (id) => { const r = S.runs.get(id); return String(r?.title || r?.goal || r?.task || '').split('\n')[0].slice(0, 80); };
  if (e.kind === 'org.approval' && e.pending) return ['Approval needed', `${goal(e.runId)}: ${e.card?.text ?? 'the director is waiting for you'}`];
  if (e.kind === 'run.end' && ['done', 'failed'].includes(e.status) && e.note !== 'answered' && S.runs.get(e.runId)?.org) return [e.status === 'done' ? 'Chat finished' : 'Chat stopped on an error', goal(e.runId)];
  if (e.kind === 'pool.wait') return ['Every account is limited', `Work waits until ${clock(e.until)}.`];
  return null;
}
function notifyOf(e) {
  if (!document.hidden || !('Notification' in window) || Notification.permission !== 'granted' || localStorage.getItem('ratchet.notify') === 'off') return;
  const a = alertOf(e); if (!a) return;
  try { const n = new Notification(`Ratchet: ${a[0]}`, { body: a[1], tag: `${e.kind}|${e.runId ?? ''}` }); n.onclick = () => { window.focus(); if (e.runId) select(e.runId); n.close(); }; } catch { /* not allowed here */ }
}
function askNotify() { if ('Notification' in window && Notification.permission === 'default' && localStorage.getItem('ratchet.notify') !== 'off') Notification.requestPermission().catch(() => {}); }

function connect() {
  const es = new EventSource(`/api/events?t=${encodeURIComponent(token)}`);
  es.onopen = () => { const c = $('#conn'); c.textContent = ''; c.title = 'Connected'; c.className = 'chip ok'; };
  es.onerror = () => { const c = $('#conn'); c.textContent = 'Reconnecting'; c.className = 'chip bad'; };
  es.onmessage = (m) => { try { const e = JSON.parse(m.data); if (e.kind === 'batch') { for (const x of e.events) onEvent(x); return; } onEvent(e); notifyOf(e); } catch (err) { console.error(err); } };
}

// ---------- api ----------
async function call(method, u, body) {
  const r = await fetch(u + (method === 'GET' ? `${u.includes('?') ? '&' : '?'}t=${encodeURIComponent(token)}` : ''), { method, headers: { 'x-ratchet-token': token, 'content-type': 'application/json' }, body: body ? JSON.stringify(body) : undefined });
  if (r.status === 204) return null;
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `${r.status} ${r.statusText}`);
  return j;
}
function toast(text, bad = true) {
  let t = $('#toast');
  if (!t) { t = h('div', '', ''); t.id = 'toast'; document.body.append(t); }
  t.textContent = text; t.style.color = bad ? 'var(--bad)' : 'var(--text)'; t.hidden = false;
  clearTimeout(S.toastT); S.toastT = setTimeout(() => { t.hidden = true; }, 4500);
}

// ---------- markdown (escaped first; only a safe subset is turned into tags) ----------
function inline(s, tickets) {
  const codes = [];
  s = String(s).replace(/`([^`\n]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  s = esc(s)
    .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*\w])\*([^*\s][^*\n]*?)\*(?!\w)/g, '$1<em>$2</em>')
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
    .replace(/(^|[\s(>])(https?:\/\/[^\s<)]+)/g, '$1<a href="$2" target="_blank" rel="noopener noreferrer">$2</a>');
  if (tickets) s = s.replace(/\b(T\d{1,4})\b(?![^<]*<\/a>)/g, (m) => (tickets.has(m) ? `<button type="button" class="cite" data-ticket="${m}">${m}</button>` : m));
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${esc(codes[i])}</code>`);
}
function md(src, tickets) {
  const L = String(src ?? '').replace(/\r/g, '').split('\n'); const out = []; let i = 0;
  const block = /^(```|#{1,6}\s|\s*[-*+]\s+|\s*\d+[.)]\s+|>)/;
  while (i < L.length) {
    const l = L[i];
    if (/^```/.test(l)) { const lang = l.slice(3).trim().split(/\s/)[0] || 'code'; const b = []; i++; while (i < L.length && !/^```/.test(L[i])) b.push(L[i++]); i++; out.push(`<div class="codeblk"><div class="cbh"><span>${esc(lang)}</span><button type="button" class="cbcopy" title="Copy" aria-label="Copy code">${typeof IC === 'undefined' ? 'copy' : IC.copy}</button></div><pre><code>${esc(b.join('\n'))}</code></pre></div>`); continue; }
    if (/^#{1,6}\s/.test(l)) { const n = Math.min(3, l.match(/^#+/)[0].length); out.push(`<h${n}>${inline(l.replace(/^#+\s*/, ''), tickets)}</h${n}>`); i++; continue; }
    if (/^\s*[-*+]\s+/.test(l)) { const it = []; while (i < L.length && /^\s*[-*+]\s+/.test(L[i])) it.push(L[i++].replace(/^\s*[-*+]\s+/, '')); out.push(`<ul>${it.map((x) => `<li>${inline(x, tickets)}</li>`).join('')}</ul>`); continue; }
    if (/^\s*\d+[.)]\s+/.test(l)) { const it = []; while (i < L.length && /^\s*\d+[.)]\s+/.test(L[i])) it.push(L[i++].replace(/^\s*\d+[.)]\s+/, '')); out.push(`<ol>${it.map((x) => `<li>${inline(x, tickets)}</li>`).join('')}</ol>`); continue; }
    if (/^>/.test(l)) { const b = []; while (i < L.length && /^>/.test(L[i])) b.push(L[i++].replace(/^>\s?/, '')); out.push(`<blockquote>${inline(b.join(' '), tickets)}</blockquote>`); continue; }
    if (!l.trim()) { i++; continue; }
    const p = []; while (i < L.length && L[i].trim() && !block.test(L[i])) p.push(L[i++]);
    out.push(`<p>${inline(p.join('\n'), tickets).replace(/\n/g, '<br>')}</p>`);
  }
  return out.join('');
}

// ---------- render ----------
function render() {
  const r = cur();
  document.body.classList.toggle('busy', [...S.runs.values()].some((x) => x.status === 'running'));
  document.body.classList.toggle('rp', S.panel);
  document.body.classList.toggle('sidebar-shut', S.sidebarShut);
  $('#mockChip').hidden = !S.settings.mock;
  const ws = S.spaces.find((w) => w.dir === S.settings.dir);
  $('#wsBtn').innerHTML = `<span class="ic">${IC.grid}</span><span class="nm">${esc(ws?.name ?? base(S.settings.dir) ?? '')}</span><span class="cv">${IC.down}</span>`;
  $('#wsBtn').title = `${S.settings.dir ?? ''} · switch workspace`;
  renderHarnessMeters();
  renderOrgStatusPill(r);
  renderChatTree(); renderRunbar(); renderThread(); renderComposer();
  if (S.panel) { renderPanelHeader(); renderPanel(); }
}

/** Per-harness live capacity meters right in the top bar; 1 click opens the full Harness Usage inspector. */
function harnessSummary() {
  const byH = new Map();
  for (const a of S.accounts.values()) {
    if (!byH.has(a.harness)) byH.set(a.harness, []);
    byH.get(a.harness).push(a);
  }
  const order = ['claude', 'codex', 'antigravity', 'opencode', 'gemini'];
  return [...byH.entries()].sort((a, b) => (order.indexOf(a[0]) + 99) % 100 - (order.indexOf(b[0]) + 99) % 100).map(([hn, accts]) => {
    const enabled = accts.filter((a) => a.enabled !== false);
    const ready = enabled.filter((a) => a.authed !== false && !(a.status === 'limited' && a.limitedUntil > Date.now()));
    const limited = enabled.filter((a) => a.status === 'limited' && a.limitedUntil > Date.now());
    const load = enabled.reduce((n, a) => n + (a.load || 0), 0);
    const tokens = accts.reduce((n, a) => n + (a.usage?.tokens || 0), 0);
    const cost = accts.reduce((n, a) => n + (a.usage?.cost || 0), 0);
    const quotas = enabled.map((a) => a.quota?.used).filter((u) => typeof u === 'number');
    const avgUsed = quotas.length ? quotas.reduce((s, u) => s + u, 0) / quotas.length : null;
    const free = enabled.some((a) => a.quota?.free);
    return { hn, accts, enabled, ready, limited, load, tokens, cost, avgUsed, free };
  });
}

function renderHarnessMeters() {
  const el = $('#harnessMeters');
  if (!el) return;
  const list = harnessSummary();
  if (!list.length) { el.hidden = true; return; }
  el.hidden = false;
  el.setAttribute('aria-pressed', String(S.panel && S.tab === 'usage'));
  el.innerHTML = list.map((g) => {
    const pct = g.avgUsed != null ? Math.max(0, Math.min(100, Math.round(g.avgUsed * 100))) : null;
    const off = g.enabled.length === 0;
    const hot = !off && g.limited.length === g.enabled.length;
    const warm = !off && !hot && ((pct != null && pct >= 75) || g.limited.length > 0);
    const cls = off ? 'off' : hot ? 'hot' : warm ? 'warm' : '';
    const meter = off
      ? '<span class="hm-v">off</span>'
      : pct != null
        ? `<span class="hm-bar"><i style="width:${pct}%"></i></span><span class="hm-v">${pct}%</span>`
        : g.free
          ? '<span class="hm-v">free</span>'
          : `<span class="hm-v">${g.ready.length}/${g.enabled.length}</span>`;
    return `<span class="hm-item ${cls}" data-harness="${esc(g.hn)}"><i class="hm-dot" style="background:${HCOLOR(g.hn)}"></i><span class="hm-n">${esc(short(g.hn))}</span>${meter}${g.load ? `<span class="hm-run">${g.load}</span>` : ''}</span>`;
  }).join('');
}

function renderOrgStatusPill(r) {
  const btn = $('#orgStatusBtn');
  const limited = [...S.accounts.values()].filter((a) => a.enabled !== false && a.status === 'limited' && a.limitedUntil > Date.now()).length;
  const live = r ? [...r.agents.values()].filter((a) => a.status === 'running').length : [...S.runs.values()].reduce((n, x) => n + [...x.agents.values()].filter((a) => a.status === 'running').length, 0);
  const cost = r ? (r.usage.cost ?? 0) : 0;
  const warn = limited > 0;
  btn.className = `status-pill${warn ? ' warn' : ''}`;
  const label = warn
    ? `${limited} limited`
    : live > 0
      ? `${live} active${cost > 0 ? ` · $${cost.toFixed(2)}` : ''}`
      : r && cost > 0
        ? `$${cost.toFixed(2)}`
        : 'Menu';
  btn.innerHTML = `<span class="sdot${warn ? ' warn' : live > 0 ? ' live' : ''}"></span><span>${esc(label)}</span>${IC.down}`;
}

// ---------- workspaces (top switcher) and the current workspace's chats with their swarms ----------
async function loadSpaces() {
  try {
    const j = await call('GET', '/api/workspaces');
    S.spaces = j.workspaces; S.home = S.home ?? j.home;
    schedule();
  } catch { /* offline: the stream reconnects and asks again */ }
}
function chatsOf(dir) {
  const byId = new Map();
  for (const c of S.spaces.find((w) => w.dir === dir)?.chats ?? []) byId.set(c.id, { id: c.id, title: c.title || c.task, goal: c.task, named: !!c.title, pinned: !!c.pinned, t: c.t, status: null });
  for (const r of S.runs.values()) if (r.org && r.dir === dir) { const old = byId.get(r.id); byId.set(r.id, { id: r.id, title: r.title || old?.title || r.goal || r.task, goal: r.goal ?? r.task, named: !!(r.title || old?.named), pinned: r.pinned ?? old?.pinned ?? false, t: r.t, status: r.approval ? 'waiting' : r.status }); }
  return [...byId.values()].sort((a, b) => (b.pinned - a.pinned) || b.t - a.t);
}
async function useSpace(dir) {
  if (dir === S.settings.dir) return true;
  try { await cmd(`dir ${dir}`); return true; } catch (e) { toast(e.message); return false; }
}
async function newChat(dir = S.settings.dir) { select(null); await useSpace(dir); $('#input').focus(); }

// line icons (1.5px strokes, 16px grid)
const I = (d, extra = '') => `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"${extra}>${d}</svg>`;
const IC = {
  chev: I('<path d="M6 4l4 4-4 4"/>'),
  down: I('<path d="M4.5 6.5L8 10l3.5-3.5"/>'),
  plus: I('<path d="M8 3.5v9M3.5 8h9"/>'),
  x: I('<path d="M4.5 4.5l7 7M11.5 4.5l-7 7"/>'),
  check: I('<path d="M3.5 8.5l3 3 6-7"/>'),
  grid: I('<rect x="2.5" y="2.5" width="4.5" height="4.5" rx="1"/><rect x="9" y="2.5" width="4.5" height="4.5" rx="1"/><rect x="2.5" y="9" width="4.5" height="4.5" rx="1"/><rect x="9" y="9" width="4.5" height="4.5" rx="1"/>'),
  board: I('<rect x="2" y="2.5" width="12" height="11" rx="1.5"/><path d="M6 2.5v11M10 2.5v11"/>'),
  team: I('<circle cx="6" cy="5.5" r="2.2"/><path d="M2 13c.4-2.2 2-3.5 4-3.5s3.6 1.3 4 3.5"/><path d="M10.5 3.5a2 2 0 010 4M12 9.8c1.1.5 1.8 1.6 2 3.2"/>'),
  report: I('<path d="M4 1.8h5.2L12.5 5v8.2c0 .6-.4 1-1 1H4c-.6 0-1-.4-1-1V2.8c0-.6.4-1 1-1z"/><path d="M9 1.8V5h3.5M5.5 8.5h5M5.5 11h3.5"/>'),
  plug: I('<path d="M5.5 1.8v3M10.5 1.8v3M4 4.8h8v2.5a4 4 0 01-8 0V4.8zM8 11.3v3"/>'),
  classic: I('<path d="M2 4h12M2 8h12M2 12h7"/>'),
  gauge: I('<path d="M2.5 11a5.5 5.5 0 1111 0"/><path d="M8 11l2.6-3.2"/>'),
  more: I('<circle cx="3.5" cy="8" r=".9" fill="currentColor" stroke="none"/><circle cx="8" cy="8" r=".9" fill="currentColor" stroke="none"/><circle cx="12.5" cy="8" r=".9" fill="currentColor" stroke="none"/>'),
  pen: I('<path d="M10.5 3l2.5 2.5L6 12.5H3.5V10z"/>'),
  pin: I('<path d="M6 2.5h4M7 2.5v4L4.5 9h7L9 6.5v-4M8 9v4.5"/>'),
  dup: I('<rect x="5" y="5" width="8.5" height="8.5" rx="1.5"/><path d="M9.25 7.5v4M7.25 9.5h4"/><path d="M11 5V3.5c0-.6-.4-1-1-1H3.5c-.6 0-1 .4-1 1V10c0 .6.4 1 1 1H5"/>'),
  trash: I('<path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5"/>'),
  copy: I('<rect x="5" y="5" width="8.5" height="8.5" rx="1.5"/><path d="M11 5V3.5c0-.6-.4-1-1-1H3.5c-.6 0-1 .4-1 1V10c0 .6.4 1 1 1H5"/>'),
  refresh: I('<path d="M13 8a5 5 0 11-1.5-3.6M13 2.5v3h-3"/>'),
  folder: I('<path d="M1.75 4.25c0-.69.56-1.25 1.25-1.25h3.1l1.4 1.5H13c.69 0 1.25.56 1.25 1.25v6.5c0 .69-.56 1.25-1.25 1.25H3c-.69 0-1.25-.56-1.25-1.25v-8z"/>'),
  open: I('<path d="M2 5V3.5C2 2.7 2.7 2 3.5 2h3l1.5 1.5h4.5c.8 0 1.5.7 1.5 1.5V6M1.5 7h13l-1.3 6.2c-.1.5-.5.8-1 .8H3.8c-.5 0-.9-.3-1-.8L1.5 7z"/>'),
  term: I('<path d="M3 5l3 3-3 3M8 11h5"/>'),
  at: I('<circle cx="8" cy="8" r="2.6"/><path d="M10.6 8v1.2a1.9 1.9 0 003.8 0V8a6.4 6.4 0 10-2.5 5.1"/>'),
  sidebar: I('<rect x="2" y="2.5" width="12" height="11" rx="1.5"/><path d="M6 2.5v11"/>'),
  sliders: I('<path d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11"/><circle cx="5.5" cy="4.5" r="1.4" fill="var(--panel)"/><circle cx="10.5" cy="8" r="1.4" fill="var(--panel)"/><circle cx="7" cy="11.5" r="1.4" fill="var(--panel)"/>'),
  backArrow: I('<path d="M10 3.5L5.5 8 10 12.5"/>'),
};
/** A quick file finder: inserts @path into the message so the director knows which files you mean. */
async function openFilePick(anchor) {
  if (S.pop) { S.pop.el.remove(); const same = S.pop.anchor === anchor; S.pop = null; if (same) return; }
  const el = h('div', 'pop filepop');
  const q = h('input'); q.placeholder = 'Find a file…'; q.spellcheck = false;
  const list = h('div', 'flist');
  el.append(q, list);
  const st = { el, anchor, files: null };
  S.pop = st; document.body.append(el);
  const r = anchor.getBoundingClientRect();
  el.style.left = `${Math.max(8, r.left)}px`; el.style.bottom = `${window.innerHeight - r.top + 8}px`;
  const all = []; const walk = async (path, depth) => {
    if (depth > 3 || all.length > 1500) return;
    let entries = S.files.get(path);
    if (!entries) { try { entries = (await call('GET', `/api/files?path=${encodeURIComponent(path)}`)).entries; S.files.set(path, entries); } catch { return; } }
    for (const e of entries) { const full = path ? `${path}/${e.name}` : e.name; if (e.dir) { if (!e.name.startsWith('.')) await walk(full, depth + 1); } else all.push(full); }
  };
  const show = () => {
    const t = q.value.trim().toLowerCase();
    const hits = all.filter((f) => !t || f.toLowerCase().includes(t)).slice(0, 40);
    list.innerHTML = '';
    for (const f of hits) {
      const b = h('button', 'mi', `<span class="ic">${ICON.file}</span><span class="nm">${esc(f.split('/').pop())}</span><span class="pth">${esc(f)}</span>`); b.type = 'button';
      b.onclick = () => { const i = $('#input'); i.value = `${i.value}${i.value && !/\s$/.test(i.value) ? ' ' : ''}@${f} `; autosize(); el.remove(); S.pop = null; i.focus(); };
      list.append(b);
    }
    if (!hits.length) list.append(h('div', 'empty', all.length ? 'No match' : 'Loading files…'));
  };
  q.oninput = show; q.onkeydown = (e) => { if (e.key === 'Enter') list.querySelector('.mi')?.click(); if (e.key === 'Escape') { el.remove(); S.pop = null; } };
  show(); q.focus();
  await walk('', 0); show();
  setTimeout(() => document.addEventListener('pointerdown', function off(e) { if (!el.contains(e.target) && !anchor.contains(e.target)) { el.remove(); if (S.pop === st) S.pop = null; document.removeEventListener('pointerdown', off); } }), 0);
}

function wsMenu() {
  const old = $('.menu'); if (old) { old.remove(); return; }
  const m = h('div', 'menu'); m.setAttribute('role', 'menu');
  m.append(h('div', 'msect', 'Workspaces'));
  for (const w of S.spaces) {
    const b = h('button', `mi${w.dir === S.settings.dir ? ' on' : ''}`, `<span class="ic">${IC.folder}</span><span class="nm">${esc(w.name)}</span><span class="pth">${esc(home(w.dir))}</span><span class="n">${w.chats.length || ''}</span>${w.dir === S.settings.dir ? `<span class="ck">${IC.check}</span>` : ''}`);
    b.type = 'button'; b.setAttribute('role', 'menuitem');
    b.onclick = async () => { m.remove(); if (w.dir !== S.settings.dir) { select(null); await useSpace(w.dir); } };
    m.append(b);
  }
  m.append(h('div', 'msep'));
  const open = h('button', 'mi', `<span class="ic">${IC.open}</span><span class="nm">Open folder…</span>`); open.type = 'button';
  open.onclick = () => { m.remove(); openWorkspace(); };
  m.append(open);
  const cur = S.spaces.find((w) => w.dir === S.settings.dir);
  if (S.spaces.length > 1) {
    const forget = h('button', 'mi dim', `<span class="ic">${IC.x}</span><span class="nm">Remove other workspaces from this list…</span>`); forget.type = 'button';
    forget.onclick = () => { m.remove(); for (const w of S.spaces) if (w !== cur) cmd(`dir forget ${w.dir}`).catch(() => {}); };
    m.append(forget);
  }
  document.body.append(m);
  const r = $('#wsBtn').getBoundingClientRect();
  m.style.left = `${Math.max(8, r.left + r.width / 2 - 170)}px`; m.style.top = `${r.bottom + 6}px`;
  setTimeout(() => document.addEventListener('pointerdown', (e) => { if (!m.contains(e.target) && e.target.closest('#wsBtn') == null) m.remove(); }, { once: true }), 0);
}

function select(id) {
  S.current = id; S.ticket = null; S.agent = null; S.attemptIdx = null;
  S.view = null; S.actFilter = 'all'; S.actStream = ''; S.jump = true;
  if (id) localStorage.setItem('ratchet.org.current', id); else localStorage.removeItem('ratchet.org.current');
  schedule();
}

const STATUS_ORDER = { working: 0, rework: 1, review: 2, paused: 3, waiting: 3, queued: 4, accepted: 5, blocked: 6, rejected: 7, failed: 8, dropped: 9 };

/** Clean, flat list of chats in the current workspace (no 4-level swarm tree clutter). */
function renderChatTree() {
  const box = $('#chatTree');
  if (box.querySelector('input.ren')) return;
  box.innerHTML = '';
  const chats = chatsOf(S.settings.dir);
  if (!chats.length) { box.append(h('div', 'empty', 'No chats in this workspace yet.')); return; }
  for (const c of chats) {
    const r = S.runs.get(c.id);
    const on = c.id === S.current;
    const live = c.status === 'running';
    const needsN = r ? openNeeds(r).length + (r.approval ? 1 : 0) : 0;
    const row = h('div', `chat-row${on ? ' on' : ''}`);
    row.title = String(c.goal ?? c.title).slice(0, 400);
    const main = h('button', 'chat-main', `${glyph(c.status ?? 'idle')}${c.pinned ? `<span class="pinned" title="Pinned">${IC.pin}</span>` : ''}<span class="t">${esc(String(c.title).split('\n')[0])}</span>${needsN ? `<span class="nbadge" title="${needsN} needs your decision">${needsN}</span>` : `<span class="n">${live ? '' : ago(c.t)}</span>`}`);
    main.type = 'button';
    main.onclick = () => select(c.id);
    main.ondblclick = (e) => { e.preventDefault(); renameChat(c, row); };
    row.oncontextmenu = (e) => { e.preventDefault(); chatMenu(c, row, e); };
    const mb = h('button', 'nmore', IC.more); mb.type = 'button'; mb.title = 'Chat options'; mb.setAttribute('aria-label', 'Chat options');
    mb.onclick = (e) => { e.stopPropagation(); chatMenu(c, row); };
    row.append(main, mb);
    if (S.renaming === c.id) queueMicrotask(() => renameChat(c, row));
    box.append(row);
  }
}
async function chatAct(id, body) { try { await call('POST', '/api/org/chat', { runId: id, ...body }); return true; } catch (e) { toast(e.message); return false; } }
function renameChat(c, head) {
  const main = head.querySelector('.chat-main .t'); if (!main || head.querySelector('input.ren')) return;
  S.renaming = null;
  const inp = h('input', 'ren'); inp.value = String(c.title).split('\n')[0]; inp.spellcheck = false; inp.maxLength = 200;
  main.replaceWith(inp); inp.focus(); inp.select();
  let done = false;
  const finish = async (save) => {
    if (done) return; done = true;
    const v = inp.value.trim();
    const label = h('span', 't', esc(save && v ? v : String(c.title).split('\n')[0]));
    inp.replaceWith(label);
    if (save && v !== String(c.title).split('\n')[0]) await chatAct(c.id, { action: 'rename', title: v === String(c.goal).split('\n')[0] ? '' : v });
    schedule();
  };
  inp.onkeydown = (e) => { e.stopPropagation(); if (e.key === 'Enter') finish(true); if (e.key === 'Escape') finish(false); };
  inp.onclick = (e) => e.stopPropagation();
  inp.onblur = () => finish(true);
}
function chatMenu(c, head, at) {
  $('.menu')?.remove();
  const m = h('div', 'menu chatmenu'); m.setAttribute('role', 'menu');
  const item = (ic, label, fn, cls = '') => { const b = h('button', `mi ${cls}`, `<span class="ic">${ic}</span><span class="nm">${label}</span>`); b.type = 'button'; b.setAttribute('role', 'menuitem'); b.onclick = (e) => { e.stopPropagation(); fn(b); }; m.append(b); return b; };
  item(IC.pen, 'Rename', () => { m.remove(); renameChat(c, head); });
  item(IC.pin, c.pinned ? 'Unpin' : 'Pin to top', () => { m.remove(); chatAct(c.id, { action: 'pin', pinned: !c.pinned }); });
  item(IC.dup, 'Duplicate', async () => { m.remove(); select(null); $('#input').value = c.goal ?? c.title; autosize(); $('#input').focus(); });
  item(IC.copy, 'Copy goal', () => { m.remove(); navigator.clipboard?.writeText(c.goal ?? c.title).then(() => toast('Copied', false)); });
  if (c.status === 'running') item(IC.x, 'Stop', () => { m.remove(); call('POST', '/api/org/stop', { runId: c.id }).catch((e) => toast(e.message)); });
  m.append(h('div', 'msep'));
  let armed = false;
  item(IC.trash, 'Delete', async (b) => {
    if (!armed) { armed = true; b.querySelector('.nm').textContent = c.status === 'running' ? 'Stop and delete for good?' : 'Delete for good?'; b.classList.add('arm'); return; }
    m.remove();
    if (await chatAct(c.id, { action: 'delete' })) toast('Chat deleted', false);
  }, 'danger');
  document.body.append(m);
  const r = at ? { left: at.clientX, bottom: at.clientY } : head.querySelector('.nmore').getBoundingClientRect();
  m.style.left = `${Math.min(r.left, window.innerWidth - 250)}px`; m.style.top = `${Math.min(r.bottom + 4, window.innerHeight - m.offsetHeight - 8)}px`;
  setTimeout(() => document.addEventListener('pointerdown', function off(e) { if (!m.contains(e.target)) { m.remove(); document.removeEventListener('pointerdown', off); } }), 0);
  m.onkeydown = (e) => { if (e.key === 'Escape') m.remove(); };
}

function openPanel(tab, before, pushHistory = true) {
  if (pushHistory && S.panel && S.tab !== tab) S.panelHistory.push({ tab: S.tab, ticket: S.ticket, agent: S.agent, streamFocus: S.streamFocus, factive: S.factive });
  if (S.panelHistory.length > 12) S.panelHistory.shift();
  before?.(); S.tab = tab; S.panel = true;
  if (tab === 'team' && !S.roster) loadRoster();
  if (tab === 'files' && !S.files.has('')) loadDir('');
  schedule();
}
function closePanel() { S.panel = false; S.panelHistory = []; schedule(); }
function backPanel() {
  const prev = S.panelHistory.pop();
  if (!prev) return closePanel();
  Object.assign(S, prev); S.panel = true; schedule();
}
function openTicket(id, attemptNum = null) {
  openPanel('inspect', () => { S.ticket = id; S.agent = null; S.attemptIdx = attemptNum; S.agentFollow = true; });
}
function openAgent(id) {
  const r = cur();
  const m = /^(T\d+)\.(a|r)(\d+)/.exec(id ?? '');
  if (m && r?.tickets.has(m[1])) {
    openPanel('inspect', () => { S.ticket = m[1]; S.agent = id; S.attemptIdx = Number(m[3]); S.agentFollow = true; });
  } else {
    openPanel('inspect', () => { S.ticket = null; S.agent = id; S.attemptIdx = null; S.agentFollow = true; });
  }
}

const hasResearchState = (r) => !!(r && (r.streams.size || r.tickets.size || r.ledger?.milestones?.length || r.target || openNeeds(r).length || r.approval));
const activeView = (r) => (!r ? 'chat' : S.view ?? (hasResearchState(r) ? 'progress' : 'chat'));
const isLeadAnswering = (r) => !!(r && [...r.agents.values()].some((a) => a.status === 'running' && /^(chat\d+|desk)/.test(a.id)));

function renderRunbar() {
  const r = cur(); const bar = $('#runbar');
  bar.hidden = !r;
  $('#stopBtn').hidden = !r || r.status !== 'running';
  $('#resumeBtn').hidden = !r || !(['interrupted', 'stopped'].includes(r.status) && [...r.tickets.values()].some((t) => ['paused', 'working', 'rework', 'review', 'queued', 'waiting'].includes(t.status)));
  if (!r) return;
  const title = (r.title || r.goal || r.task).split('\n')[0];
  $('#chatTitle').textContent = title;
  $('#chatTitle').ondblclick = () => { const head = $('#chatTree .chat-row.on'); const c = chatsOf(S.settings.dir).find((x) => x.id === r.id); if (head && c) renameChat(c, head); };
  $('#chatTitle').title = r.goal ?? r.task;

  const v = activeView(r);
  const needsN = openNeeds(r).length + (r.approval ? 1 : 0);
  const evN = activityItems(r).length;
  const answering = isLeadAnswering(r);
  for (const b of document.querySelectorAll('#viewSwitch button')) {
    const k = b.dataset.view;
    b.setAttribute('aria-selected', String(k === v));
    if (k === 'progress') b.innerHTML = `Overview${needsN ? `<span class="vbadge warn">${needsN}</span>` : ''}`;
    else if (k === 'chat') b.innerHTML = `Chat${answering ? '<span class="vbadge acc">…</span>' : ''}`;
    else if (k === 'activity') b.innerHTML = `Log${evN ? `<span class="vbadge">${evN}</span>` : ''}`;
  }
}

/** The lead's milestones toward the goal; before its first ledger, the current workstreams stand in. */
function milestonesOf(r) {
  if (r.ledger?.milestones?.length) return r.ledger.milestones;
  const cyc = Math.max(0, ...[...r.streams.values()].map((s) => s.cycle ?? 0));
  return [...r.streams.values()].filter((s) => (s.cycle ?? cyc) === cyc).map((s) => {
    const ts = [...r.tickets.values()].filter((t) => t.stream === s.id);
    const acc = ts.filter((t) => t.status === 'accepted').length;
    return { title: s.title, state: s.status === 'complete' ? 'done' : ['failed', 'partial'].includes(s.status) ? 'blocked' : ['active', 'planning', 'reviewing'].includes(s.status) ? 'working' : 'todo', detail: ts.length ? `${acc} of ${ts.length} tasks accepted` : '', why: '' };
  });
}
/** Questions to you that nothing you said has answered yet. */
function openNeeds(r) {
  const chat = [...r.chat].sort((a, b) => a.t - b.t);
  return chat.filter((c, i) => c.needs && !chat.slice(i + 1).some((x) => x.from === 'user'));
}
const XI = {
  chev: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 6 8 9.5 11.5 6"/></svg>',
  check: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3.5 8.5 6.5 11.5 12.5 4.5"/></svg>',
  alert: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M8 2.5 14 13H2L8 2.5Z"/><path d="M8 6.5v3"/><path d="M8 11.4v.1"/></svg>',
  loop: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M13 8a5 5 0 1 1-1.5-3.6"/><path d="M13 2.5v2.5h-2.5"/></svg>',
  back: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M6 4.5 3 7.5l3 3"/><path d="M3.5 7.5H10a3 3 0 0 1 0 6H8"/></svg>',
  x: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M4.5 4.5l7 7M11.5 4.5l-7 7"/></svg>',
  dot: '<svg class="xi" viewBox="0 0 16 16"><circle cx="8" cy="8" r="2.5" fill="currentColor"/></svg>',
  play: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><path d="M5 3.5v9l7-4.5-7-4.5Z"/></svg>',
  read: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><path d="M2.5 4.5h4a1.5 1.5 0 0 1 1.5 1.5v6.5a1.5 1.5 0 0 0-1.5-1.5h-4Z"/><path d="M13.5 4.5h-4A1.5 1.5 0 0 0 8 6v6.5A1.5 1.5 0 0 1 9.5 11h4Z"/></svg>',
  edit: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><path d="M10.5 3 13 5.5 6 12.5H3.5V10Z"/></svg>',
  run: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3 4.5 6 7.5 3 10.5"/><path d="M7.5 11h5"/></svg>',
  clock: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><circle cx="8" cy="8" r="5.5"/><path d="M8 5v3l2 1.5"/></svg>',
  hand: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3 8h8"/><path d="M8.5 5 11.5 8 8.5 11"/><path d="M13.5 3.5v9"/></svg>',
  say: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><path d="M3 4.5h10v6H7l-3 2.5v-2.5H3Z"/></svg>',
  cloud: '<svg class="xi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><path d="M4.5 12.5a3 3 0 0 1-.3-6 4 4 0 0 1 7.6-1 2.75 2.75 0 0 1 .2 7Z"/></svg>',
};
function renderGoal(r, ms) {
  const g = $('#goal');
  g.hidden = !S.goalOpen || !ms.length;
  if (g.hidden) return;
  const L = r.ledger;
  const icon = { done: XI.check, working: XI.loop, blocked: XI.alert, todo: XI.dot };
  const label = (m) => (m.state === 'done' ? 'Done' : m.state === 'blocked' ? 'Blocked' : m.state === 'working' ? 'Working' : 'Not started');
  const tg = r.target;
  const list = (k, title) => (L?.[k]?.length ? `<section><h6>${title}</h6><ul>${L[k].map((x) => `<li>${esc(x)}</li>`).join('')}</ul></section>` : '');
  const ledger = L ? `${list('known', 'What we know')}${list('ruledOut', 'Ruled out')}${list('open', 'Still open')}` : '';
  g.innerHTML = `<div class="x-goalin">${ms.map((m) => `<div class="x-ms ${m.state}"><span class="x-g">${icon[m.state] ?? XI.dot}</span><div class="x-tx"><div class="x-mt"><span>${esc(m.title)}</span><span class="x-st">${label(m)}</span></div>${m.detail ? `<div class="x-md">${esc(m.detail)}</div>` : ''}${m.why ? `<div class="x-why">Lead: ${esc(m.why)}</div>` : ''}</div></div>`).join('')}${ledger ? `<div class="x-ledger">${ledger}</div>` : ''}${tg && (tg.goal != null || tg.start != null) ? goalMetric(tg) : ''}${L?.t ? `<div class="x-asof">Updated by the lead ${clock(L.t)}</div>` : ''}</div>`;
}
function goalMetric(tg) {
  const best = tg.best?.value ?? tg.start;
  const pct = tg.start != null && tg.goal != null && best != null && tg.goal !== tg.start ? Math.max(0, Math.min(1, (best - tg.start) / (tg.goal - tg.start))) : 0;
  return `<div class="x-metric"><span class="x-mn">${esc(tg.metric)}</span><b>${best ?? '—'}</b><span class="x-bar"><i style="width:${(pct * 100).toFixed(1)}%"></i></span><span>target <b>${tg.goal ?? '—'}</b></span></div>`;
}

// ---------- the chat ----------
function who(r, id) {
  if (!id) return '';
  if (['director', 'user', 'system', 'team', 'review'].includes(id)) return id === 'user' ? 'you' : id;
  if (/^S\d+$/.test(id)) return `lead ${id}`;
  const a = r.agents.get(id) ?? r.agents.get(`${id}~`);
  return a?.account ? `${id} · ${a.account.replace(/~$/, '')}` : id;
}
const KIND_LABEL = { brief: 'brief', plan: 'plan', submission: 'submitted', review: 'review', feedback: 'sent back', decision: 'decision', note: 'note' };
/** Fold a run of hand-offs into steps: one per ticket, one per workstream plan, the rest as notes. */
function stepsOf(r, msgs) {
  const steps = new Map();
  for (const m of msgs) {
    const key = m.ticket ? `t:${m.ticket}` : m.stream ? `s:${m.stream}` : `n:${m.id}`;
    if (!steps.has(key)) steps.set(key, { key, ticket: m.ticket, stream: m.stream, msgs: [] });
    steps.get(key).msgs.push(m);
  }
  return [...steps.values()];
}
const GLYPH = {
  ok: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 8.3l2.3 2.2 4.7-5"/></svg>',
  x: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M5.5 5.5l5 5M10.5 5.5l-5 5"/></svg>',
  pause: '<svg viewBox="0 0 16 16" fill="currentColor"><rect x="4.5" y="4" width="2.2" height="8" rx="0.6"/><rect x="9.3" y="4" width="2.2" height="8" rx="0.6"/></svg>',
  back: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M6 5L3.5 7.5 6 10"/><path d="M3.5 7.5H9a3 3 0 010 6H8"/></svg>',
  term: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3 5l3 3-3 3M8 11h5"/></svg>',
};
/** What a ticket or workstream is doing, as far as you can see: nothing is in flight in a chat that is not running. */
const IN_FLIGHT = ['working', 'rework', 'review', 'active', 'planning', 'running'];
const shown = (r, status) => (r && r.status !== 'running' && IN_FLIGHT.includes(status) ? 'paused' : status);
/** A checklist mark: done, in progress, sent back, failed, paused, waiting. */
function glyph(status) {
  if (status === 'paused') return `<span class="gl paused" title="Paused: the chat is not running">${GLYPH.pause}</span>`;
  if (['accepted', 'done', 'complete'].includes(status)) return `<span class="gl ok">${GLYPH.ok}</span>`;
  if (['rejected', 'failed', 'blocked', 'dropped'].includes(status)) return `<span class="gl bad">${GLYPH.x}</span>`;
  if (status === 'rework') return `<span class="gl warn">${GLYPH.back}</span>`;
  if (['working', 'review', 'active', 'running'].includes(status)) return '<span class="gl live"><i></i></span>';
  if (status === 'note') return '<span class="gl note"><i></i></span>';
  return '<span class="gl wait"><i></i></span>';
}
const pill = (text) => `<span class="pill">${GLYPH.term}<span>${esc(String(text).split('\n')[0].slice(0, 160))}</span></span>`;
function stepRow(r, st, gkey) {
  const key = `${gkey}|${st.key}`;
  const d = h('details', 'step'); d.open = S.openGroups.has(key);
  d.ontoggle = () => { if (d.open) S.openGroups.add(key); else S.openGroups.delete(key); };
  let head;
  if (st.ticket) {
    const t = r.tickets.get(st.ticket);
    const ag = [...r.agents.values()].filter((a) => a.id.startsWith(`${st.ticket}.`));
    const cmds = ag.reduce((n, a) => n + (a.tools ?? 0), 0);
    const reviews = st.msgs.filter((m) => m.kind === 'review' && m.verdict);
    const last = reviews.at(-1);
    const worker = ag.filter((a) => a.role !== 'reviewer').at(-1);
    head = `${glyph(t?.status)}<span class="t"><b>${esc(t?.title ?? st.ticket)}</b> <button type="button" class="cite" data-ticket="${esc(st.ticket)}">${esc(st.ticket)}</button></span><span class="meta"><span>${esc(ROLE_LABEL[t?.role ?? worker?.role] ?? '')}</span>${worker?.account ? `<span class="mono">${esc(worker.account.replace(/~$/, ''))}</span>` : ''}${cmds ? `<span>ran ${cmds} command${cmds === 1 ? '' : 's'}</span>` : ''}${reviews.length > 1 ? `<span>${reviews.length - 1}× sent back</span>` : ''}${last ? `<span class="kind ${last.verdict}">${esc(last.verdict === 'accept' ? 'accepted' : last.verdict === 'revise' ? 'sent back' : 'rejected')}</span>` : t ? `<span class="status ${t.status}">${esc(t.status)}</span>` : ''}</span>`;
  } else if (st.stream) {
    const s = r.streams.get(st.stream);
    const plans = st.msgs.filter((m) => m.kind === 'plan');
    const n = plans.reduce((k, m) => k + String(m.text).split('\n').filter((l) => /^T\d+/.test(l)).length, 0);
    head = `${glyph(s?.status === 'planning' ? 'working' : s?.status)}<span class="t"><b>${esc(s?.title ?? st.stream)}</b></span><span class="meta"><span>Lead</span>${n ? `<span>${n} ticket${n === 1 ? '' : 's'} written</span>` : ''}${st.msgs.some((m) => m.kind === 'brief') ? '<span>briefed</span>' : ''}${st.msgs.filter((m) => m.kind === 'review').map((m) => `<span>${esc(String(m.text).split(':')[0])}</span>`).join('')}</span>`;
  } else {
    const m = st.msgs[0];
    head = `${glyph('note')}<span class="t">${esc(String(m.text).split('\n')[0])}</span><span class="meta"><span>${esc(who(r, m.from))}</span></span>`;
  }
  d.append(h('summary', '', head));
  const body = h('div', 'sbody');
  for (const m of st.msgs) {
    const kind = m.kind === 'review' && m.verdict ? `<span class="kind ${m.verdict}">${m.verdict}</span>` : `<span class="kind">${KIND_LABEL[m.kind] ?? m.kind}</span>`;
    body.append(h('div', 'hand', `<div class="hh"><span>${esc(who(r, m.from))} → ${esc(who(r, m.to))}</span>${kind}<span class="tm">${clock(m.t)}</span></div><div class="md">${md(m.text, r.tickets)}</div>`));
  }
  if (st.ticket) {
    const tools = [...r.agents.values()].filter((a) => a.id.startsWith(`${st.ticket}.`)).flatMap((a) => a.logs.filter((l) => l.k === 'tool').map((l) => ({ a, l })));
    if (tools.length) body.append(h('div', 'cmds', tools.slice(-14).map(({ a, l }) => `<div><span class="who">${esc(a.id.split('.').pop())}</span>${esc(String(l.x).split('\n')[0].slice(0, 200))}</div>`).join('')));
  }
  d.append(body);
  return d;
}
function stepsBlock(r, msgs, gkey) {
  const steps = stepsOf(r, msgs);
  const d = h('details', 'steps'); d.open = S.openGroups.has(gkey);
  d.ontoggle = () => { if (d.open) S.openGroups.add(gkey); else S.openGroups.delete(gkey); };
  const roles = new Set(); for (const m of msgs) { const a = r.agents.get(m.from); if (a?.role) roles.add(a.role); if (/^S\d+$/.test(m.from)) roles.add('lead'); }
  const tickets = steps.filter((s) => s.ticket);
  const verdicts = (v) => msgs.filter((m) => m.kind === 'review' && m.verdict === v).length;
  const parts = [tickets.length && `${tickets.length} ticket${tickets.length === 1 ? '' : 's'}`, verdicts('accept') && `${verdicts('accept')} accepted`, verdicts('revise') && `${verdicts('revise')} sent back`, verdicts('reject') && `${verdicts('reject')} rejected`].filter(Boolean);
  d.append(h('summary', '', `${glyph(r.status === 'running' && !msgs.length ? 'working' : 'note')}<span>The team worked${parts.length ? ` · ${parts.join(' · ')}` : ` · ${msgs.length} hand-off${msgs.length === 1 ? '' : 's'}`}</span>`));
  const list = h('div', 'slist');
  for (const st of steps) list.append(stepRow(r, st, gkey));
  d.append(list);
  const wrap = h('div', 'stepsWrap'); wrap.append(d);
  const feed = milestones(r, msgs);
  if (feed) wrap.append(feed);
  return wrap;
}
/** What happened, readable without opening anything: verdicts, blockers and lead reviews, each in a line. */
function milestones(r, msgs) {
  const first = (x) => { const p = String(x ?? '').replace(/```[\s\S]*?```/g, ' ').replace(/[`*_#>]/g, '').replace(/\s+/g, ' ').trim(); const m = /^(.{15,240}?[.!?])(\s|$)/.exec(p); return m ? m[1] : p.slice(0, 240); };
  const items = [];
  for (const m of msgs) {
    const t = m.ticket ? r.tickets.get(m.ticket) : null;
    const name = t ? `<b>${esc(t.title)}</b> <button type="button" class="cite" data-ticket="${esc(t.id)}">${esc(t.id)}</button>` : '';
    if (m.kind === 'review' && m.verdict && t) {
      const v = { accept: ['ok', 'accepted'], revise: ['back', 'sent back'], reject: ['no', 'rejected'] }[m.verdict] ?? ['', m.verdict];
      items.push({ t: m.t, html: `<span class="mk ${v[0]}">${v[1]}</span>${name}<span class="why">${esc(first(m.text))}</span>` });
    } else if (m.kind === 'decision' && t) {
      items.push({ t: m.t, html: `<span class="mk no">${esc(t.status)}</span>${name}<span class="why">${esc(first(m.text))}</span>` });
    } else if (m.kind === 'review' && /^S\d+$/.test(m.from)) {
      const s = r.streams.get(m.from);
      items.push({ t: m.t, html: `<span class="mk lead">lead</span><b>${esc(s?.title ?? m.from)}</b><span class="why">${esc(first(m.text))}</span>` });
    } else if (m.kind === 'submission' && t) {
      items.push({ t: m.t, html: `<span class="mk sub">submitted</span>${name}<span class="why">${esc(first(m.text))}</span>` });
    } else if (m.kind === 'note' && t && /^Blocked/i.test(m.text ?? '')) {
      items.push({ t: m.t, html: `<span class="mk no">blocked</span>${name}<span class="why">${esc(first(String(m.text).replace(/^Blocked:\s*/i, '')))}</span>` });
    } else if (m.kind === 'note' && /^Merged /.test(m.text ?? '')) {
      items.push({ t: m.t, html: `<span class="mk ok">merged</span><span class="why">${esc(first(m.text))}</span>` });
    }
  }
  if (!items.length) return null;
  const box = h('div', 'feed');
  const shown = items.slice(-8);
  if (items.length > shown.length) box.append(h('div', 'more', `${items.length - shown.length} earlier: open the block above`));
  for (const it of shown) box.append(h('div', 'fi', `<span class="tm">${clock(it.t)}</span>${it.html}`));
  return box;
}

/** Where an agent's work runs, in a word. */
const placeOf = (a) => a?.where ?? (a?.logs?.some((l) => l.k === 'tool' && /\bcolab\b/i.test(l.x)) ? 'Colab' : a?.logs?.some((l) => l.k === 'tool' && /\bkaggle\s+(kernels|competitions)/i.test(l.x)) ? 'Kaggle' : null);
const firstOf = (x) => { const p = String(x ?? '').replace(/```[\s\S]*?```/g, ' ').replace(/[`*_#>]/g, '').replace(/\s+/g, ' ').trim(); const m = /^(.{15,240}?[.!?])(\s|$)/.exec(p); return m ? m[1] : p.slice(0, 240); };
const fmtNum = (v) => (Math.abs(v) >= 100 ? v.toFixed(1) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toPrecision(3)).replace(/\.?0+$/, '');
/** The number the goal is about: where it started, the best so far, the target. */
function goalCard(r) {
  const tg = r.target;
  const better = tg.better === 'lower' ? -1 : 1;
  const res = [...r.tickets.values()].flatMap((t) => (t.attempts ?? []).flatMap((a) => (a.results ?? []).map((x) => ({ ...x, t }))));
  const acc = res.filter((x) => x.t.status === 'accepted');
  const bestAcc = acc.reduce((b, x) => (!b || better * (x.value - b.value) > 0 ? x : b), null);
  const best = tg.best && (!bestAcc || better * (tg.best.value - bestAcc.value) >= 0) ? { value: tg.best.value, label: `${tg.best.ticket ?? ''}${tg.best.note ? ` · ${tg.best.note}` : ''}` } : bestAcc ? { value: bestAcc.value, label: `${bestAcc.t.id} · ${bestAcc.what}` } : null;
  const start = tg.start; const goal = tg.goal;
  const pct = start != null && goal != null && best && goal !== start ? Math.max(0, Math.min(1, (best.value - start) / (goal - start))) : 0;
  const d = h('div', 'goalcard');
  d.innerHTML = `<div class="gtop"><span class="gm">${esc(tg.metric)}</span><span class="gv"><span><small>start</small>${start != null ? fmtNum(start) : '—'}</span><span class="b"><small>best so far</small>${best ? fmtNum(best.value) : '—'}</span><span><small>target</small>${goal != null ? fmtNum(goal) : '—'}</span></span></div><div class="gbar"><i style="width:${(pct * 100).toFixed(1)}%"></i></div>${best ? `<div class="gnote">best: ${esc(best.label)}</div>` : ''}`;
  if (res.length) {
    const rows = [...res].sort((a, b) => better * (b.value - a.value)).slice(0, 8);
    const tb = h('div', 'gres');
    tb.innerHTML = rows.map((x) => { const base = x.baseline ?? start; const dv = base != null ? x.value - base : null; return `<div class="gr"><span class="w">${esc(x.what || x.t.title)} <button type="button" class="cite" data-ticket="${esc(x.t.id)}">${esc(x.t.id)}</button></span><span class="pl">${esc(x.where && x.where !== 'local' ? x.where : 'this machine')}</span><span class="v">${fmtNum(x.value)}</span><span class="dv ${dv == null ? '' : better * dv > 0 ? 'up' : better * dv < 0 ? 'down' : ''}">${dv == null ? '' : `${dv > 0 ? '+' : ''}${fmtNum(dv)}`}</span><span class="st ${x.t.status}">${esc(x.t.status === 'accepted' ? 'accepted' : x.t.status === 'review' ? 'in review' : x.t.status)}</span></div>`; }).join('');
    d.append(tb);
  }
  return d;
}
/** The conversation's middle: the lead's planning and reviews, and one live card per sub-agent's ticket. */
const TERM = new Set(['accepted', 'rejected', 'dropped', 'failed', 'blocked']);
/** A task that ended without mattering to you: dropped because a restart or another cycle replaced it. */
const quietDrop = (t) => t.status === 'dropped' && /superseded/.test(t.note ?? '');
function transcript(r, msgs, placed) {
  const frag = document.createDocumentFragment();
  // a finished task shows where it finished; one still going shows at the bottom, live
  if (!r._lastMsg) { r._lastMsg = new Map(); for (const m of r.msgs) if (m.ticket) r._lastMsg.set(m.ticket, m); }
  for (const m of msgs) {
    if (m.ticket) {
      const t = r.tickets.get(m.ticket);
      if (!t || placed.has(t.id) || !TERM.has(t.status) || quietDrop(t) || r._lastMsg.get(t.id) !== m) continue;
      placed.add(t.id);
      frag.append(ticketCard(r, t));
    } else if (m.kind === 'plan' && /^S\d+$/.test(m.from) && !/^Resumed:/.test(m.text ?? '')) {
      const s = r.streams.get(m.from);
      const n = String(m.text).split('\n').filter((l) => /^T\d+/.test(l)).length;
      frag.append(h('div', 'leadline', `<span class="mk lead">Lead</span><span><b>${esc(s?.title ?? m.from)}</b>: ${n ? `split it into ${n} task${n === 1 ? '' : 's'}` : esc(firstOf(m.text))}</span><span class="tm">${clock(m.t)}</span>`));
    } else if (m.kind === 'review' && /^S\d+$/.test(m.from) && !/^Resumed:/.test(m.text ?? '')) {
      const s = r.streams.get(m.from);
      frag.append(h('div', 'leadline', `<span class="mk lead">Lead</span><span><b>${esc(s?.title ?? m.from)}</b>: ${esc(firstOf(m.text))}</span><span class="tm">${clock(m.t)}</span>`));
    }
  }
  return frag;
}
const HSHORT = { antigravity: 'Antigravity', claude: 'Claude', codex: 'Codex', opencode: 'OpenCode', gemini: 'Gemini' };
/** One sub-agent's task, like an agent card in a Claude Code transcript: who, on what model, doing what, where, and how it ended. */
function ticketCard(r, t) {
  const ags = [...r.agents.values()].filter((a) => a.id.startsWith(`${t.id}.`));
  const workers = ags.filter((a) => /\.a\d+$/.test(a.id)); const reviewers = ags.filter((a) => /\.r\d+$/.test(a.id));
  const w = workers.at(-1); const rv = reviewers.at(-1);
  const live = ags.filter((a) => a.status === 'running').at(-1);
  const msgs = r.msgs.filter((m) => m.ticket === t.id);
  const lastRev = msgs.filter((m) => m.kind === 'review' && m.verdict).at(-1);
  const res = (t.attempts ?? []).at(-1)?.results ?? [];
  const model = (a) => (!a ? '' : a.model && new RegExp(`^${a.harness === 'antigravity' ? 'gemini' : a.harness}`, 'i').test(a.model) ? a.model : `${HSHORT[a.harness] ?? a.harness ?? ''}${a.model ? ` ${a.model}` : ''}`);
  const where = placeOf(live ?? w);
  const role = ROLE_LABEL[t.role] ?? t.role;
  let line = '';
  if (live && live === rv) line = `<span class="dim">${esc(model(rv))} is reviewing it against ${t.acceptance?.length ?? 0} criteria…</span>`;
  else if (live) {
    const tl = live.logs.filter((l) => l.k === 'tool'); let k = tl.length; while (k > 0 && /^(sleep\b|for i in .*sleep)/.test(String(tl[k - 1].x))) k--;
    const waitFrom = k < tl.length ? tl[k].t : null;
    const said = saying(live);
    line = `${waitFrom && Date.now() - waitFrom > 5 * 60000 ? `<span class="waitj">waiting on an outside job · ${dur(Date.now() - waitFrom)}</span>` : ''}${said ? esc(said) : `<span class="dim">${live.account ? 'starting…' : 'waiting for a free account'}</span>`}`;
  } else if (lastRev) line = `<span class="by">${esc(model(rv) || 'Reviewer')}:</span> ${esc(firstOf(lastRev.text))}`;
  else if ((t.status === 'waiting' || t.status === 'queued') && t.deps?.length) line = `<span class="dim">starts after</span> ${t.deps.map((d) => { const x = r.tickets.get(d); return x ? `${esc(x.title)} <span class="dim">(${esc(x.status)})</span>` : esc(d); }).join(', ')}`;
  else if (t.note) line = esc(firstOf(t.note));
  const verdict = { accepted: 'accepted', rework: 'sent back', rejected: 'rejected', blocked: 'blocked', dropped: 'dropped', failed: 'failed', review: 'in review', working: 'working', waiting: 'waiting', queued: 'queued', paused: 'paused' }[t.status] ?? t.status;
  const d = h('button', `tcard ${t.status}`);
  d.type = 'button';
  d.innerHTML = `${glyph(t.status)}<span class="tt"><span class="who"><b>${esc(role)}</b>${w ? `<span class="mdl">${esc(model(w))}</span>` : ''}</span><span class="ttl">${esc(t.title)}</span></span><span class="meta">${where ? `<span class="pl">${esc(where)}</span>` : ''}${live ? `<span data-since="${live.t}">${dur(Date.now() - live.t)}</span>` : ''}${(t.attempts?.length ?? 0) > 1 ? `<span>try ${t.attempts.length}</span>` : ''}<span class="st ${t.status}">${esc(verdict)}</span></span>${line ? `<span class="ln">${line}</span>` : ''}${res.length ? `<span class="rs">${res.slice(0, 3).map((x) => `<span>${esc(x.what || x.metric)} <b>${fmtNum(x.value)}</b>${x.baseline != null ? ` <small>(was ${fmtNum(x.baseline)})</small>` : ''}</span>`).join('')}</span>` : ''}`;
  d.onclick = () => (live ? openAgent(live.id) : openTicket(t.id));
  return d;
}
/** When an agent last did something you can see: a command, a message, a log line. */
const lastAt = (a) => a.logs.at(-1)?.t ?? a.t;
/** The first sentence of what an agent last said about its work, in its own words. */
function saying(a) {
  const t = a.logs.map((l) => (l.k === 'text' ? prose(l.x) : '')).filter(Boolean).at(-1);
  if (!t) return null;
  const plain = String(t).replace(/```[\s\S]*?```/g, ' ').replace(/[`*_#>]/g, '').replace(/\s+/g, ' ').trim();
  if (!plain || /^[{[]/.test(plain)) return null;
  const m = /^(.{20,220}?[.!?])(\s|$)/.exec(plain);
  return m ? m[1] : plain.slice(0, 200);
}
/** What an agent is doing, said plainly: its role's verb and its subject, or its own latest words. */
function doing(r, a) {
  const t = /^T\d+/.test(a.id) ? r.tickets.get(a.id.split('.')[0]) : null;
  const role = ROLE_LABEL[a.role] ?? a.role;
  if (/\.r\d+$/.test(a.id)) return { who: 'Reviewer', what: `checking ${t ? `“${t.title}”` : a.title ?? ''} against its criteria` };
  if (/^lead\./.test(a.id)) return { who: 'Lead', what: /review/i.test(a.title ?? '') ? `reviewing where ${a.title?.replace(/^Review\s*/i, '') ?? 'the workstream'} stands` : `writing tickets for ${a.title ?? 'the workstream'}` };
  if (/^plan/.test(a.id)) return { who: 'Director', what: 'planning the workstreams' };
  if (/^report/.test(a.id)) return { who: 'Director', what: 'writing the report' };
  if (/^(chat|desk)/.test(a.id)) return { who: 'Director', what: 'answering you' };
  return { who: role, what: t ? t.title : a.title ?? '' };
}
function liveBlock(r) {
  const running = [...r.agents.values()].filter((a) => a.status === 'running');
  const box = h('div', 'livebox');
  const waiting = running.filter((a) => !a.account).length;
  box.append(h('div', 'lhead', `<span class="spin"></span><span class="shimmer">${esc(r.phaseText ?? (running.length ? 'Working' : 'Thinking'))}</span>${running.length ? `<span class="n">${running.length - waiting} working${waiting ? ` · ${waiting} waiting for an account` : ''}</span>` : ''}`));
  // grouped by workstream, each with its progress, so you can see which line of work is moving
  const groups = new Map();
  // the tasks still going, as live cards; then the lead's and the director's own work
  const cyc = Math.max(0, ...[...r.streams.values()].map((s) => s.cycle ?? 0));
  const open = [...r.tickets.values()].filter((t) => !TERM.has(t.status) && (t.cycle ?? cyc) === cyc)
    .sort((a, b) => ['working', 'rework', 'review'].includes(b.status) - ['working', 'rework', 'review'].includes(a.status));
  for (const t of open) box.append(ticketCard(r, t));
  for (const a of running.filter((x) => !/^T\d+\./.test(x.id))) {
    const t = /^T\d+/.test(a.id) ? r.tickets.get(a.id.split('.')[0]) : null;
    const sid = t?.stream ?? (/^lead\.(S\d+)/.exec(a.id)?.[1]) ?? '';
    if (!groups.has(sid)) groups.set(sid, []);
    groups.get(sid).push(a);
  }
  let shown = 0;
  for (const [sid, list] of [...groups.entries()].sort((x, y) => (x[0] ? 1 : 0) - (y[0] ? 1 : 0) || x[0].localeCompare(y[0], undefined, { numeric: true }))) {
    const s = sid ? r.streams.get(sid) : null;
    if (s) {
      const ts = [...r.tickets.values()].filter((t) => t.stream === sid);
      const n = (st) => ts.filter((t) => st.includes(t.status)).length;
      box.append(h('div', 'lgroup', `<span class="t">${esc(s.title)}</span><span class="n">${n(['accepted'])}/${ts.length} accepted${n(['review']) ? ` · ${n(['review'])} in review` : ''}${n(['rework']) ? ` · ${n(['rework'])} being redone` : ''}</span>`));
    }
    for (const a of list) {
      if (shown++ >= 14) continue;
      const d = doing(r, a);
      const said = saying(a);
      const cmd = a.logs.filter((l) => l.k === 'tool').at(-1)?.x;
      // an agent whose recent commands are only sleeps is waiting on something outside: say so and for how long
      const tl = a.logs.filter((l) => l.k === 'tool'); let k = tl.length; while (k > 0 && /^(sleep\b|for i in .*sleep)/.test(String(tl[k - 1].x))) k--;
      const waitFrom = k < tl.length ? tl[k].t : null;
      const waitTag = waitFrom && Date.now() - waitFrom > 5 * 60000 ? `<span class="waitj">waiting on an outside job · ${dur(Date.now() - waitFrom)}</span>` : '';
      const row = h('button', 'lrow', `<span class="w"><b>${esc(d.who)}</b> ${esc(d.what)}</span>${a.account ? `<span class="mono acc">${esc(a.account.replace(/~$/, ''))}</span>` : ''}<span class="tm"><i class="act" data-act="${lastAt(a)}"></i><span data-since="${a.t}">${dur(Date.now() - a.t)}</span></span><span class="say">${waitTag}${said ? esc(said) : a.account ? '<span class="dim">starting…</span>' : '<span class="dim">waiting for a free account</span>'}</span>${cmd ? `<span class="now">${pill(cmd)}</span>` : ''}`);
      row.type = 'button'; row.title = 'Open its live log'; row.onclick = () => openAgent(a.id);
      box.append(row);
    }
  }
  if (shown > 14) box.append(h('div', 'note', `and ${shown - 14} more: the sidebar lists every agent`));
  return box;
}
const SUGGEST = ['Find and fix the failing tests', 'Review this codebase and list the riskiest parts', 'Research how to make this faster, then do it', 'Write a test suite for the core module'];
function renderThread() {
  const box = $('#thread'); const r = cur(); const center = $('#center');
  const prevScroll = box.scrollTop;
  const near = box.scrollHeight - box.scrollTop - box.clientHeight < 120;
  const v = activeView(r);
  const sameView = box.dataset.run === (r?.id ?? '') && box.dataset.view === v;
  center.classList.toggle('fresh', !r);
  box.innerHTML = '';
  box.dataset.run = r?.id ?? ''; box.dataset.view = v;
  const below = $('#below'); below.innerHTML = '';
  renderNow(r);
  if (!r) {
    const hero = h('div', 'hero');
    hero.innerHTML = `<svg class="mark big" viewBox="0 0 7 7" shape-rendering="crispEdges" aria-hidden="true"><rect x="1" y="0" width="1.02" height="1.02"/><rect x="3" y="0" width="1.02" height="1.02"/><rect x="5" y="0" width="1.02" height="1.02"/><rect x="0" y="1" width="1.02" height="1.02"/><rect x="1" y="1" width="1.02" height="1.02"/><rect x="2" y="1" width="1.02" height="1.02"/><rect x="3" y="1" width="1.02" height="1.02"/><rect x="4" y="1" width="1.02" height="1.02"/><rect x="5" y="1" width="1.02" height="1.02"/><rect x="6" y="1" width="1.02" height="1.02"/><rect x="0" y="2" width="1.02" height="1.02"/><rect x="1" y="2" width="1.02" height="1.02"/><rect x="5" y="2" width="1.02" height="1.02"/><rect x="6" y="2" width="1.02" height="1.02"/><rect x="1" y="3" width="1.02" height="1.02"/><rect x="5" y="3" width="1.02" height="1.02"/><rect x="0" y="4" width="1.02" height="1.02"/><rect x="1" y="4" width="1.02" height="1.02"/><rect x="5" y="4" width="1.02" height="1.02"/><rect x="6" y="4" width="1.02" height="1.02"/><rect x="0" y="5" width="1.02" height="1.02"/><rect x="1" y="5" width="1.02" height="1.02"/><rect x="2" y="5" width="1.02" height="1.02"/><rect x="3" y="5" width="1.02" height="1.02"/><rect x="4" y="5" width="1.02" height="1.02"/><rect x="5" y="5" width="1.02" height="1.02"/><rect x="6" y="5" width="1.02" height="1.02"/><rect x="1" y="6" width="1.02" height="1.02"/><rect x="3" y="6" width="1.02" height="1.02"/><rect x="5" y="6" width="1.02" height="1.02"/></svg><h1>What should the team work on?</h1><div class="tagline">LEAD + TEAM · IN <b>${esc(base(S.settings.dir).toUpperCase())}</b></div>`;
    box.append(hero);
    const chips = h('div', 'fresh-sugg');
    for (const s of SUGGEST) { const b = h('button', '', esc(s)); b.type = 'button'; b.onclick = () => { $('#input').value = s; autosize(); $('#input').focus(); }; chips.append(b); }
    below.append(chips);
    const chart = h('div', 'org-chart');
    for (const role of ['director', 'lead', 'researcher', 'engineer', 'reviewer']) chart.append(h('span', '', `<b>${ROLE_LABEL[role]}</b> ${rosterAccounts(role).length}`));
    const team = h('button', 'link', 'Set up the team'); team.type = 'button'; team.onclick = () => openPanel('team');
    chart.append(team); below.append(chart);
    $('#jump').hidden = true;
    return;
  }
  const wrap = h('div', 'view-wrap');
  if (v === 'progress') renderProgress(r, wrap);
  else if (v === 'activity') renderActivity(r, wrap);
  else renderChat(r, wrap);
  box.append(wrap);

  if (v === 'chat') {
    if (near || S.jump || !sameView) { box.scrollTop = box.scrollHeight; S.jump = false; }
    else box.scrollTop = prevScroll;
    $('#jump').hidden = box.scrollHeight - box.scrollTop - box.clientHeight < 120;
  } else {
    box.scrollTop = sameView ? prevScroll : 0;
    $('#jump').hidden = true;
  }
}

function approvalEl(r) {
  const card = h('div', 'approval-box');
  card.innerHTML = `<div class="ch">${r.approval.kind === 'plan' ? 'Approve the plan?' : 'Continue?'}</div><div class="md">${md(r.approval.text, r.tickets)}</div>`;
  const row = h('div', 'acts-row');
  const ok = h('button', 'btn ok', r.approval.kind === 'plan' ? 'Approve plan' : 'Continue'); ok.type = 'button';
  ok.onclick = () => call('POST', '/api/org/approve', { runId: r.id, ok: true }).catch((e) => toast(e.message));
  const no = h('button', 'btn', r.approval.kind === 'plan' ? 'Reply with changes' : 'Stop here'); no.type = 'button';
  no.onclick = () => { if (r.approval.kind === 'plan') { S.view = 'chat'; schedule(); $('#input').focus(); } else call('POST', '/api/org/approve', { runId: r.id, ok: false }).catch((e) => toast(e.message)); };
  row.append(ok, no); card.append(row);
  return card;
}

/** VIEW 1: PROGRESS — Research state at a glance: Needs You, Goal/Metric, Milestones/Workstreams, Living Knowledge Ledger. */
function renderProgress(r, wrap) {
  const needs = openNeeds(r);
  const openSet = new Set(needs.map((c) => c.id));
  if (needs.length || r.approval) {
    const sec = h('section', 'p-sect');
    sec.append(h('div', 'p-sh', `<span>Needs your decision</span><span class="sub">${needs.length + (r.approval ? 1 : 0)} open</span>`));
    if (r.approval) sec.append(approvalEl(r));
    for (const c of needs) sec.append(chatEl(r, c, openSet));
    wrap.append(sec);
  }

  // Goal & Metric Strip
  const tg = r.target;
  if (tg && (tg.goal != null || tg.start != null || tg.best != null)) {
    const better = tg.better === 'lower' ? -1 : 1;
    const allRes = [...r.tickets.values()].flatMap((t) => (t.attempts ?? []).flatMap((a) => (a.results ?? []).map((x) => ({ ...x, t }))));
    const accRes = allRes.filter((x) => x.t.status === 'accepted').sort((a, b) => better * (b.value - a.value));
    const bestVal = tg.best?.value ?? accRes[0]?.value ?? tg.start;
    const pct = tg.start != null && tg.goal != null && bestVal != null && tg.goal !== tg.start ? Math.max(0, Math.min(1, (bestVal - tg.start) / (tg.goal - tg.start))) : 0;
    const strip = h('div', 'metric-strip');
    strip.innerHTML = `<div class="metric-top"><span class="metric-name">${esc(tg.metric || 'Target metric')}</span><div class="metric-nums"><span>Start<b>${tg.start != null ? fmtV(tg.start) : '—'}</b></span><span class="best">Best<b>${bestVal != null ? fmtV(bestVal) : '—'}</b></span><span>Target<b>${tg.goal != null ? fmtV(tg.goal) : '—'}</b></span></div></div><div class="x-bar"><i style="width:${(pct * 100).toFixed(1)}%"></i></div>`;
    if (accRes.length) {
      const wins = h('div', 'metric-wins');
      for (const x of accRes.slice(0, 5)) {
        const baseV = x.baseline ?? tg.start;
        const dv = baseV != null ? x.value - baseV : null;
        const row = h('button', 'mwin', `<span class="mw-t">${esc(x.what || x.t.title)}</span><span class="x-tag">${esc(x.t.id)}</span><span class="mw-v">${fmtV(x.value)}</span><span class="mw-d ${dv == null ? '' : better * dv > 0 ? 'up' : better * dv < 0 ? 'down' : ''}">${dv == null ? '' : `${dv > 0 ? '+' : ''}${fmtV(dv)}`}</span>`);
        row.type = 'button'; row.onclick = () => openTicket(x.t.id);
        wins.append(row);
      }
      strip.append(wins);
    }
    wrap.append(strip);
  }

  // Workstreams & Milestones (expandable inline to see each workstream's tickets immediately)
  const ms = milestonesOf(r);
  const streams = [...r.streams.values()];
  const icon = { done: XI.check, working: XI.loop, blocked: XI.alert, todo: XI.dot };
  const label = (m) => (m.state === 'done' ? 'Done' : m.state === 'blocked' ? 'Blocked' : m.state === 'working' ? 'Working' : 'Not started');
  const msSec = h('section', 'p-sect');
  const doneN = ms.filter((m) => m.state === 'done').length;
  msSec.append(h('div', 'p-sh', `<span>Workstreams & milestones</span><span class="sub">${ms.length ? `${doneN} of ${ms.length} done` : esc(r.phaseText || 'Planning…')}</span>`));
  if (ms.length) {
    const list = h('div', 'ms-list');
    ms.forEach((m, idx) => {
      const st = streams.find((s) => s.title === m.title) ?? streams[idx];
      const stTickets = st ? [...r.tickets.values()].filter((t) => t.stream === st.id).sort((a, b) => (STATUS_ORDER[a.status] ?? 9) - (STATUS_ORDER[b.status] ?? 9) || a.id.localeCompare(b.id, undefined, { numeric: true })) : [];
      const expanded = st && S.openStreams.has(st.id);
      const item = h('div', `ms-item${expanded ? ' open' : ''}`);
      const row = h('div', `x-ms ${m.state}${stTickets.length ? ' click' : ''}`, `<span class="x-g">${icon[m.state] ?? XI.dot}</span><div class="x-tx"><div class="x-mt"><span>${esc(m.title)}</span><span class="x-st">${label(m)}${stTickets.length ? ` · ${stTickets.filter((t) => t.status === 'accepted').length}/${stTickets.length}` : ''}</span>${stTickets.length ? `<span class="ms-car">${IC.chev}</span>` : ''}</div>${m.detail ? `<div class="x-md">${esc(m.detail)}</div>` : ''}${m.why ? `<div class="x-why">Lead: ${esc(m.why)}</div>` : ''}</div>`);
      if (stTickets.length) {
        row.title = expanded ? 'Hide tasks' : 'Show tasks in this workstream';
        row.onclick = () => { if (S.openStreams.has(st.id)) S.openStreams.delete(st.id); else S.openStreams.add(st.id); schedule(); };
      }
      item.append(row);
      if (expanded && stTickets.length) {
        const sub = h('div', 'ms-tickets');
        for (const t of stTickets) {
          const last = t.attempts?.at(-1);
          const liveAg = [...r.agents.values()].filter((a) => a.id.startsWith(`${t.id}.`) && a.status === 'running').at(-1);
          const res = (last?.results ?? []).slice(0, 1).map((x) => `${x.baseline != null ? `${fmtV(x.baseline)} → ` : ''}${fmtV(x.value)}`).join('');
          const tr = h('button', 'ms-trow', `${glyph(shown(r, t.status))}<span class="ms-tid">${esc(t.id)}</span><span class="ms-tt">${esc(t.title)}</span>${res ? `<span class="x-num">${esc(res)}</span>` : ''}${liveAg ? `<span class="x-tag acc">${esc(HSHORT[liveAg.harness] ?? liveAg.harness ?? 'live')}</span>` : `<span class="ms-tst">${esc(t.status)}${t.score != null ? ` · ${t.score}/10` : ''}</span>`}`);
          tr.type = 'button'; tr.onclick = () => openTicket(t.id);
          sub.append(tr);
        }
        item.append(sub);
      }
      list.append(item);
    });
    msSec.append(list);
  } else {
    msSec.append(h('div', 'empty', r.status === 'running' ? 'The lead is planning the workstreams. Ask anything below.' : 'No workstreams yet.'));
  }
  wrap.append(msSec);

  // Living Knowledge Ledger (Confirmed / Ruled Out / Still Open)
  const L = r.ledger;
  const known = L?.known?.length ? L.known : [...r.tickets.values()].filter((t) => t.status === 'accepted').slice(-6).map((t) => {
    const last = t.attempts?.at(-1);
    const res = (last?.results ?? []).slice(0, 1).map((x) => `${x.what || x.metric}: ${x.baseline != null ? `${fmtV(x.baseline)} → ` : ''}${fmtV(x.value)}`).join('');
    return `${t.id} ${t.title}${res ? ` (${res})` : ''}`;
  });
  const ruledOut = L?.ruledOut?.length ? L.ruledOut : [...r.tickets.values()].filter((t) => ['rejected', 'failed'].includes(t.status)).slice(-6).map((t) => `${t.id} ${t.title}${t.note ? ` — ${firstSentence(t.note, 90)}` : ''}`);
  const stillOpen = L?.open?.length ? L.open : [...r.tickets.values()].filter((t) => ['blocked', 'working', 'rework', 'review'].includes(t.status)).slice(0, 6).map((t) => `${t.id} ${t.title} (${t.status})`);
  if (known.length || ruledOut.length || stillOpen.length) {
    const ledSec = h('section', 'p-sect');
    ledSec.append(h('div', 'p-sh', `<span>Knowledge ledger</span>${L?.t ? `<span class="sub">Updated ${clock(L.t)}</span>` : '<span class="sub">From task outcomes</span>'}`));
    const grid = h('div', 'x-ledger');
    const col = (title, items, cls = '') => {
      if (!items.length) return;
      grid.append(h('section', '', `<h6 class="${cls}">${title}</h6><ul>${items.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>`));
    };
    col('Confirmed', known, 'ok');
    col('Ruled out', ruledOut);
    col('Still open', stillOpen, 'warn');
    ledSec.append(grid);
    wrap.append(ledSec);
  }

  // Latest Lead Reply / Briefing preview so you never feel cut off from Chat
  const lastLead = [...r.chat].sort((a, b) => a.t - b.t).reverse().find((c) => c.from === 'director' && !c.note && !c.needs && (c.text || c.parts));
  if (lastLead) {
    const prevSec = h('section', 'p-sect');
    const goChat = h('button', 'link', 'Open in Chat →'); goChat.type = 'button'; goChat.onclick = () => { S.view = 'chat'; S.jump = true; schedule(); };
    const sh = h('div', 'p-sh', `<span>Latest from Lead · ${clock(lastLead.t)}</span>`); sh.append(goChat);
    prevSec.append(sh);
    const preview = lastLead.brief && lastLead.parts ? (lastLead.parts.where || lastLead.parts.next || '') : firstSentence(lastLead.text, 280);
    const card = h('div', 'lead-preview', `<div class="md">${md(preview, r.tickets)}</div>`);
    card.onclick = (e) => { if (!e.target.closest('a,button')) { S.view = 'chat'; S.jump = true; schedule(); } };
    prevSec.append(card);
    wrap.append(prevSec);
  }
}

/** VIEW 2: CHAT — Pure dialogue with the Lead (zero ticket/rework event spam) + compact top status strip. */
function renderChat(r, wrap) {
  // Compact 1-line status strip so research progress is always visible while chatting
  const ms = milestonesOf(r);
  const needs = openNeeds(r);
  const tg = r.target;
  if (ms.length || needs.length || tg) {
    const parts = [];
    if (ms.length) parts.push(`${ms.filter((m) => m.state === 'done').length} of ${ms.length} milestones`);
    if (tg && (tg.best?.value != null || tg.start != null)) parts.push(`Best ${fmtV(tg.best?.value ?? tg.start)}${tg.goal != null ? ` / ${fmtV(tg.goal)}` : ''}`);
    const strip = h('button', 'chat-ctx', `<span class="cc-tx">${esc(parts.join(' · ') || 'Run in progress')}</span>${needs.length ? `<span class="vbadge warn">${needs.length} needs you</span>` : ''}<span class="cc-go">Overview →</span>`);
    strip.type = 'button'; strip.onclick = () => { S.view = 'progress'; schedule(); };
    wrap.append(strip);
  }

  let day = '';
  const dayOf = (t) => { const d = new Date(t); const today = new Date(); const y = new Date(Date.now() - 86400000); return d.toDateString() === today.toDateString() ? 'Today' : d.toDateString() === y.toDateString() ? 'Yesterday' : d.toLocaleDateString([], { month: 'short', day: 'numeric' }); };
  const needsOpen = new Set(needs.map((c) => c.id));
  const chat = [...r.chat].sort((a, b) => a.t - b.t);
  let lastUserIdx = -1;
  chat.forEach((c, i) => { if (c.from === 'user') lastUserIdx = i; });
  const hasPending = S.pendingMsg?.runId === r.id;
  const answering = isLeadAnswering(r);
  const waitingForReply = hasPending || answering || (r.status === 'running' && lastUserIdx >= 0 && !chat.slice(lastUserIdx + 1).some((x) => x.from === 'director' && !x.note && !x.checkin));

  let count = 0;
  chat.forEach((c, idx) => {
    if (c.note && (/rejected the model/.test(c.text ?? '') || /^Picking up where we stopped/.test(c.text ?? ''))) return;
    if (c.checkin && chat.some((x) => x.brief)) return;
    const d = dayOf(c.t);
    if (d !== day) { day = d; wrap.append(h('div', 'x-day', `<span>${esc(d)}</span>`)); }
    wrap.append(chatEl(r, c, needsOpen));
    count++;
    if (!hasPending && idx === lastUserIdx && waitingForReply) {
      wrap.append(h('div', 'x-msg', `<span class="x-av">L</span><div class="x-tx"><div class="x-who"><b>Lead</b><span>reading the team’s state</span></div><div class="reply-wait"><span class="spin"></span><span>Preparing reply…</span></div></div>`));
    }
  });
  if (hasPending) {
    wrap.append(h('div', 'x-user', `<div>${esc(S.pendingMsg.text)}</div>`));
    wrap.append(h('div', 'x-msg', `<span class="x-av">L</span><div class="x-tx"><div class="x-who"><b>Lead</b><span>reading the team’s state</span></div><div class="reply-wait"><span class="spin"></span><span>Preparing reply…</span></div></div>`));
    count++;
  }
  if (!count) wrap.append(h('div', 'empty', 'Ask the lead a question about progress, or steer the team below.'));
  if (r.approval) wrap.append(approvalEl(r));
  if (r.status !== 'running' && r.endNote && !r.chat.some((c) => c.report)) wrap.append(h('div', 'endnote', esc(r.endNote)));
}

/** Collect all task/stream activity events for the Activity view. */
function activityItems(r) {
  const items = [];
  const msgs = [...r.msgs].sort((a, b) => a.t - b.t);
  const lastOf = new Map(); for (const m of msgs) if (m.ticket) lastOf.set(m.ticket, m);
  for (const m of msgs) {
    if (m.kind === 'review' && m.verdict === 'revise' && m.ticket) {
      const t = r.tickets.get(m.ticket); if (!t) continue;
      items.push({ t: m.t, cat: 'rework', stream: t.stream, el: () => evRow('back', 'warn', `<b>${esc(t.title)}</b> sent back: ${esc(firstSentence(m.text, 160))}`, m.t, t.id) });
    } else if (m.kind === 'review' && /^S\d+$/.test(m.from) && !/^Resumed:/.test(m.text ?? '')) {
      const s = r.streams.get(m.from);
      items.push({ t: m.t, cat: 'review', stream: m.from, el: () => evRow('dot', 'mute', `Lead reviewed <b>${esc(s?.title ?? m.from)}</b>: ${esc(firstSentence(m.text.replace(/^(complete|needs_?more|failed):\s*/i, ''), 200))}`, m.t) });
    }
  }
  for (const t of r.tickets.values()) {
    if (!['accepted', 'blocked', 'failed', 'rejected'].includes(t.status)) continue;
    const at = lastOf.get(t.id)?.t ?? t.created ?? 0;
    const last = t.attempts?.at(-1);
    const res = (last?.results ?? []).slice(0, 3).map((x) => `${esc(x.what || x.metric)} <span class="x-num">${x.baseline != null ? `${fmtV(x.baseline)} → ` : ''}${fmtV(x.value)}</span>`).join(' · ');
    const who = (() => { const w = [...r.agents.values()].filter((a) => a.id.startsWith(`${t.id}.a`)).at(-1); const rv = [...r.agents.values()].filter((a) => a.id.startsWith(`${t.id}.r`)).at(-1); return w ? `${ROLE_LABEL[t.role] ?? t.role} · ${HSHORT[w.harness] ?? w.harness ?? ''}${rv ? `, checked by ${HSHORT[rv.harness] ?? rv.harness}` : ''}` : ''; })();
    if (t.status === 'accepted') items.push({ t: at, cat: 'accepted', stream: t.stream, el: () => evRow('check', 'ok', `<b>${esc(t.title)}</b> — ${res || esc(firstSentence(last?.summary, 200))}`, at, t.id, who) });
    else if (t.status === 'blocked') items.push({ t: at, cat: 'blocked', stream: t.stream, el: () => evRow('alert', 'warn', `<b>${esc(t.title)}</b> blocked: ${esc(firstSentence(t.note || last?.summary, 200))}`, at, t.id) });
    else items.push({ t: at, cat: 'blocked', stream: t.stream, el: () => evRow('x', 'bad', `<b>${esc(t.title)}</b> ${t.status === 'rejected' ? 'rejected' : 'failed'}: ${esc(firstSentence(t.note || last?.summary, 200))}`, at, t.id) });
  }
  return items.sort((a, b) => b.t - a.t);
}

/** VIEW 3: ACTIVITY — Filterable chronological log of task verdicts, rework, and reviews. */
function renderActivity(r, wrap) {
  const all = activityItems(r);
  const bar = h('div', 'act-bar');
  const FILTERS = [['all', 'All'], ['accepted', 'Accepted'], ['rework', 'Sent back'], ['blocked', 'Blocked / Rejected']];
  for (const [k, label] of FILTERS) {
    const n = k === 'all' ? all.length : all.filter((x) => x.cat === k).length;
    const b = h('button', 'fchip', `${label}${n ? ` · ${n}` : ''}`);
    b.type = 'button'; b.setAttribute('aria-pressed', String(S.actFilter === k));
    b.onclick = () => { S.actFilter = k; schedule(); };
    bar.append(b);
  }
  if (r.streams.size > 1) {
    const sel = h('select'); sel.setAttribute('aria-label', 'Filter by workstream');
    sel.append(h('option', '', 'All workstreams')); sel.firstChild.value = '';
    for (const s of r.streams.values()) { const o = h('option', '', esc(s.title)); o.value = s.id; if (S.actStream === s.id) o.selected = true; sel.append(o); }
    sel.onchange = () => { S.actStream = sel.value; schedule(); };
    bar.append(sel);
  }
  wrap.append(bar);

  const filtered = all.filter((x) => (S.actFilter === 'all' || x.cat === S.actFilter) && (!S.actStream || x.stream === S.actStream));
  if (!filtered.length) { wrap.append(h('div', 'empty', all.length ? 'No events match this filter.' : 'Task verdicts, rework feedback and lead reviews will appear here as work completes.')); return; }
  const list = h('div', 'act-list');
  for (const it of filtered) list.append(it.el());
  wrap.append(list);
}

const PLAN_RE = /^\s*Plan:\s*\n(?:\s*[-*]\s*\[[ xX]\].*(?:\n|$))+/gm;
const prose = (x) => String(x ?? '').replace(PLAN_RE, '').trim();
const firstSentence = (x, max = 240) => { const p = prose(x).replace(/```[\s\S]*?```/g, ' ').replace(/[`*_#>]/g, '').replace(/\s+/g, ' ').trim(); const m = new RegExp(`^(.{12,${max}}?[.!?])(\\s|$)`).exec(p); return m ? m[1] : p.slice(0, max); };
const fmtV = (v) => (typeof v !== 'number' ? String(v) : Math.abs(v) >= 100 ? v.toFixed(1).replace(/\.0$/, '') : Math.abs(v) >= 1 ? String(+v.toFixed(2)) : String(+v.toPrecision(3)));
function evRow(icon, cls, html, t, ticket, hint) {
  const d = h('div', `x-ev${ticket ? ' link' : ''}`, `<span class="x-g ${cls}">${XI[icon]}</span><div class="x-tx">${html}</div><time>${clock(t)}</time>`);
  if (ticket) { d.title = `${hint ? `${hint}. ` : ''}Open in inspector`; d.onclick = (e) => { if (!e.target.closest('a,button')) openTicket(ticket); }; }
  return d;
}
function chatEl(r, c, open) {
  if (c.from === 'user') return h('div', 'x-user', `<div>${esc(c.text)}</div>`);
  const lead = (() => { const a = [...r.agents.values()].filter((x) => x.role === 'director' && x.harness).at(-1); return a ? HSHORT[a.harness] ?? a.harness : ''; })();
  if (c.needs) {
    const d = h('div', `x-needs${open.has(c.id) ? '' : ' answered'}`, `<span class="x-g warn">${XI.alert}</span><div class="x-tx"><div class="x-who"><b>${open.has(c.id) ? 'Needs you' : 'Answered'}</b><span>${clock(c.t)}</span></div><p>${esc(c.needs.question)}</p></div>`);
    if (open.has(c.id) && c.needs.options?.length) {
      const acts = h('div', 'x-acts');
      c.needs.options.forEach((o, i) => { const b = h('button', `x-btn${i === 0 ? ' pri' : ''}`, esc(o)); b.type = 'button'; b.onclick = () => send(`${o} (re: ${c.needs.question})`); acts.append(b); });
      d.querySelector('.x-tx').append(acts);
    }
    return d;
  }
  const d = h('div', `x-msg${c.error ? ' error' : ''}`);
  const label = c.report ? `Report · cycle ${c.cycle ?? 1}` : c.brief ? 'Briefing' : c.checkin ? 'Check-in' : lead;
  let body;
  if (c.brief && c.parts) body = `<div class="x-brief">${[['Where we stand', c.parts.where], ['Running now', c.parts.running], ['Stuck', c.parts.stuck], ['Next', c.parts.next]].filter(([, v]) => v).map(([k, v]) => `<section><h6>${k}</h6><p>${md(v, r.tickets)}</p></section>`).join('')}</div>`;
  else body = `<div class="md">${md(c.text, r.tickets)}</div>`;
  if (c.plan?.length) body += `<ol class="x-plan-list">${c.plan.map((w) => `<li><b>${esc(w.title)}</b><span>${esc(firstSentence(w.objective, 180))}</span></li>`).join('')}</ol>`;
  d.innerHTML = `<span class="x-av">L</span><div class="x-tx"><div class="x-who"><b>Lead</b><span>${esc([label, clock(c.t)].filter(Boolean).join(' · '))}</span>${c.report ? `<span class="verdict ${c.verdict}">${{ met: 'goal met', partial: 'partly met', not_met: 'not met' }[c.verdict] ?? ''}</span>` : ''}</div>${body}</div>`;
  const tools = h('div', 'tools');
  const cp = h('button', 'ib', IC.copy); cp.type = 'button'; cp.title = 'Copy'; cp.onclick = () => navigator.clipboard?.writeText(c.text).then(() => { cp.innerHTML = IC.check; setTimeout(() => { cp.innerHTML = IC.copy; }, 1200); });
  tools.append(cp);
  if (c.report) { const rp = h('button', 'ib', `${IC.report}<span>Open report</span>`); rp.type = 'button'; rp.onclick = () => openPanel('report'); tools.append(rp); }
  d.querySelector('.x-tx').append(tools);
  return d;
}

/** One plain line for an agent's latest action, from its own words or its last command. */
function nowOf(a) {
  const tl = a.logs.filter((l) => l.k === 'tool'); let k = tl.length;
  while (k > 0 && readable(tl[k - 1].x).kind === 'wait') k--;
  const waitFrom = k < tl.length ? tl[k].t : null;
  const waiting = waitFrom && Date.now() - waitFrom > 3 * 60000 ? Date.now() - waitFrom : 0;
  const said = a.logs.filter((l) => l.k === 'text').map((l) => firstSentence(l.x, 160)).filter(Boolean).at(-1);
  const step = tl.length ? readable(tl.at(-1).x).text : '';
  if (!a.account) {
    // not started yet: say why, from the line the scheduler wrote
    const why = a.logs.filter((l) => l.k === 'sys').map((l) => String(l.x)).at(-1) ?? '';
    const t = /memory/i.test(why) ? 'Queued: waiting for free memory'
      : /agents? (at once|running)|machine/i.test(why) ? `Queued: ${why.replace(/^waiting:?\s*/i, '')}`
      : /limited|until/i.test(why) ? `Queued: every account is rate-limited${/until (.+)$/.exec(why) ? ` until ${/until (.+)$/.exec(why)[1]}` : ''}`
      : 'Queued: waiting for a free account';
    return { waiting, text: t };
  }
  return { waiting, text: said || step || 'Starting…' };
}
function renderNow(r) {
  const box = $('#now');
  const live = r && r.status === 'running' ? [...r.agents.values()].filter((a) => a.status === 'running') : [];
  const sugg = r ? ['Where are we?', 'What is blocked?', 'What did we learn so far?'] : [];
  box.hidden = !r;
  if (!r) return;
  box.className = `x-now${S.nowOpen ? ' open' : ''}`;
  box.innerHTML = '';
  // a question only you can answer sits right above the message box, not lost in the chat
  const ask = openNeeds(r);
  if (ask.length) { const set = new Set(ask.map((c) => c.id)); const pin = h('div', 'x-pinask'); for (const c of ask.slice(-2)) pin.append(chatEl(r, c, set)); box.append(pin); }
  if (live.length) {
    const named = (a) => { const d = doing(r, a); return { who: d.who, what: d.what, model: HSHORT[a.harness] ?? a.harness ?? '' }; };
    const parts = live.slice(0, 3).map((a) => { const n = named(a); const w = nowOf(a); return `${esc(shortTitle(n.what))} <em class="${w.waiting ? 'warn' : ''}">${esc(n.model)} · ${w.waiting ? `waiting ${dur(w.waiting)}` : dur(Date.now() - a.t)}</em>`; });
    const cyc = Math.max(0, ...[...r.streams.values()].map((s) => s.cycle ?? 0));
    const queued = [...r.tickets.values()].filter((t) => ['queued', 'waiting'].includes(t.status) && (t.cycle ?? cyc) === cyc);
    const hasWarn = live.some((a) => nowOf(a).waiting);
    const line = h('button', 'x-nowline', `${hasWarn ? `<span class="gl warn">${XI.alert}</span>` : '<span class="spin"></span>'}<span class="x-nowtx"><b>${live.length} working</b> · ${parts.join(' · ')}${live.length > 3 ? ` · +${live.length - 3} more` : ''}</span><span class="x-nowmore">${queued.length ? `${queued.length} queued ` : ''}${XI.chev}</span>`);
    line.type = 'button'; line.onclick = () => { S.nowOpen = !S.nowOpen; schedule(); };
    box.append(line);
    if (S.nowOpen) {
      const body = h('div', 'x-nowbody');
      for (const a of live) {
        const n = named(a); const w = nowOf(a); const where = placeOf(a);
        const row = h('button', 'x-ag', `${w.waiting ? `<span class="gl warn">${XI.alert}</span>` : '<span class="spin"></span>'}<span class="x-agr">${esc(n.who)} <em>${esc(n.model)}</em></span><span class="x-aga">${w.waiting ? `<span class="warn">Waiting ${dur(w.waiting)}</span> — ` : ''}${esc(w.text)}</span><span class="x-tag${where ? ' acc' : ''}">${esc(where ?? 'This machine')}</span><time data-since="${a.t}">${dur(Date.now() - a.t)}</time>`);
        row.type = 'button'; row.title = `${n.who}: ${n.what}`; row.onclick = () => openAgent(a.id);
        body.append(row);
      }
      if (queued.length) body.append(h('div', 'x-next', `Next: ${queued.slice(0, 3).map((t) => `${esc(t.title)}${t.deps?.length ? ` <span class="x-mute">after ${esc(t.deps.map((d) => r.tickets.get(d)?.title ?? d).map(shortTitle).join(', '))}</span>` : ''}`).join(' · ')}${queued.length > 3 ? ` · +${queued.length - 3} more` : ''}`));
      box.append(body);
    }
  }
  const sg = h('div', 'x-sugg');
  for (const q of sugg) { const b = h('button', '', esc(q)); b.type = 'button'; b.onclick = () => { S.view = 'chat'; send(q); }; sg.append(b); }
  box.append(sg);
}
const shortTitle = (s) => { const w = String(s ?? '').split(/\s+/); return w.length > 7 ? `${w.slice(0, 7).join(' ')}…` : String(s ?? ''); };

/**
 * A command, said plainly: what kind of step it is and a short description. Reading, editing, running, waiting
 * and remote work (Colab, Kaggle) each read the way a person would describe them.
 */
function readable(raw) {
  const x = String(raw ?? '').trim();
  const tool = /^(Read|Write|Edit|MultiEdit|NotebookEdit|Grep|Glob|Fetch|Search|Subagent:|Plan:|Edit files?)\b\s*(.*)$/s.exec(x);
  if (tool) {
    const [, verb, rest] = tool; const obj = rest.split('\n')[0];
    if (verb === 'Read') return { kind: 'read', text: `Read ${obj}`, obj };
    if (/Edit|Write/.test(verb)) return { kind: 'edit', text: `${verb === 'Write' ? 'Wrote' : 'Edited'} ${obj}`, obj };
    if (verb === 'Grep' || verb === 'Glob' || verb === 'Search') return { kind: 'read', text: `Searched for ${obj}`, obj };
    if (verb === 'Fetch') return { kind: 'read', text: `Read the web page ${obj}`, obj };
    if (verb === 'Subagent:') return { kind: 'run', text: `Asked a helper to ${obj}`, obj };
    if (verb === 'Plan:') return { kind: 'plan', text: 'Updated its plan', obj };
  }
  const mcp = /^([A-Za-z][\w -]{0,40}): (\S.*)$/.exec(x.split('\n')[0]);
  if (mcp && !/\bcolab\b|\bkaggle\b/i.test(mcp[1]) && !/[|&;$=]/.test(mcp[1])) return { kind: 'run', text: `Used ${mcp[1]}: ${mcp[2].slice(0, 80)}`, obj: mcp[2] };
  // a shell line: drop the plumbing (cd, exports, variables, echo) and look at what it really runs
  const parts = x.replace(/<<'?(\w+)'?[\s\S]*?\n\1\b/g, '').split(/\s*(?:&&|\|\||;|\n)\s*/).map((p) => p.trim()).filter(Boolean)
    .filter((p) => !/^(cd|export|set|echo|printf|mkdir|true|:|T=|R=|P=|WT=|S=|\w+=\S*$)/.test(p));
  // (time X), time X, timeout 60 X, nice X, env A=1 X: the command is X
  const bare = (p) => { let q = p.replace(/^[({\s]+|[)}\s]+$/g, ''); for (let i = 0; i < 4; i++) q = q.replace(/^(?:time|nice(?:\s+-n\s*-?\d+)?|timeout\s+\S+|env(?:\s+\w+=\S+)+|stdbuf\s+\S+|\w+=\S+)\s+/, ''); return q; };
  const main = bare(parts.find((p) => !/^\(?\s*sleep\b/.test(p)) ?? parts[0] ?? x);
  const sleeps = parts.filter((p) => /^sleep\b/.test(p));
  const file = (s) => (/([\w./-]+\.(?:py|ipynb|md|json|txt|log|sh|js|mjs|ts|csv|yaml|yml|toml|npz|npy|cfg))/.exec(s)?.[1] ?? '').split('/').slice(-2).join('/');
  if (/\bcolab\b/i.test(x)) { const sub = /\bcolab\s+(\w+)/.exec(x)?.[1] ?? ''; return { kind: sleeps.length ? 'wait' : 'remote', text: sleeps.length ? 'Waited for the Colab job and checked on it' : sub === 'new' ? 'Asked Colab for a GPU' : sub === 'upload' ? 'Uploaded files to Colab' : sub === 'exec' ? 'Ran code on Colab' : sub === 'stop' ? 'Stopped its Colab session' : 'Checked Colab', where: 'Colab' }; }
  if (/\bkaggle\s+(kernels|competitions|datasets)\b/.test(x)) { const sub = /\bkaggle\s+\w+\s+(\w+)/.exec(x)?.[1] ?? ''; return { kind: sleeps.length ? 'wait' : 'remote', text: sleeps.length ? 'Waited for the Kaggle job and checked on it' : sub === 'push' ? 'Started a Kaggle notebook run' : sub === 'status' ? 'Checked the Kaggle run' : sub === 'output' ? 'Downloaded the Kaggle results' : sub === 'submit' ? 'Submitted to Kaggle' : 'Used Kaggle', where: 'Kaggle' }; }
  if (sleeps.length && (!main || main === sleeps[0] || /^(cat|tail|head|grep|ls|ps|nvidia-smi|test|\[)/.test(main))) return { kind: 'wait', text: `Waited and checked${file(main) ? ` ${file(main)}` : ' on a running job'}` };
  if (/^(pytest|python3? -m pytest|npm (run )?test|node --test|cargo test|go test)/.test(main) || /\bpytest\b/.test(main)) return { kind: 'test', text: 'Ran the tests' };
  if (/^(\S*python3?|\S*\.venv\/bin\/python|uv run|node|bash|sh|nice|timeout|time)\b/.test(main) && !/ - <</.test(raw) && !/-c ["']/.test(main)) {
    const f = file(main); return { kind: 'run', text: f ? `Ran ${f}` : `Ran ${main.split(/\s+/).filter((w) => !/^[<>|&]|^\d?>/.test(w)).slice(0, 3).join(' ')}` };
  }
  if (/python3? - <<|python3? -c|sed -i|apply_patch|\bpatch\b|tee |> ?[\w./-]+\.\w+/.test(raw)) { const f = file(raw); return { kind: 'edit', text: f ? `Edited ${f}` : 'Edited files', obj: f }; }
  if (/^(cat|sed -n|head|tail|less|wc|ls|find|tree|rg|grep|jq|file|stat|du)\b/.test(main)) { const f = file(main); return { kind: 'read', text: f ? `Looked at ${f}` : 'Looked around the files', obj: f }; }
  if (/^git\b/.test(main)) return { kind: 'read', text: 'Checked what changed (git)' };
  if (/^(pip|uv pip|conda|npm i|npm install)\b/.test(main)) return { kind: 'run', text: 'Installed packages' };
  if (/^(curl|wget)\b/.test(main)) return { kind: 'read', text: 'Downloaded a file' };
  if (/^(ps|pgrep|nvidia-smi|top|free|df|fuser|flock -n)\b/.test(main)) return { kind: 'read', text: 'Checked running processes' };
  if (/^flock\b/.test(main)) return { kind: 'run', text: `Took a shared lock and ran ${file(main) || main.split(/\s+/).slice(-1)[0]}` };
  return { kind: 'run', text: `Ran ${main.split(/\s+/).slice(0, 2).join(' ').slice(0, 60)}` };
}
const STEP_ICON = { read: 'read', edit: 'edit', run: 'run', test: 'check', wait: 'clock', remote: 'cloud', plan: 'loop' };
/** An agent's log as steps a person can follow: its own words, and its commands grouped into plain steps. */
function stepsOfAgent(a) {
  const out = [];
  for (const l of a.logs) {
    if (l.k === 'text') {
      const txt = prose(l.x);
      if (txt && !/^\s*[{[]/.test(txt)) out.push({ t: l.t, kind: 'say', text: txt.length > 420 ? `${txt.slice(0, 420)}…` : txt });
      continue;
    }
    if (l.k === 'err') { out.push({ t: l.t, kind: 'err', text: String(l.x) }); continue; }
    if (l.k === 'sys') { if (/^running on/.test(l.x)) out.push({ t: l.t, kind: 'start', text: `Started ${String(l.x).replace(/^running /, '')}` }); continue; }
    if (l.k !== 'tool') continue;
    const s = readable(l.x);
    const prev = out.at(-1);
    // the same kind of step in a row is one step: "Read 6 files", "Waited 4 times over 23 min"
    if (prev && prev.kind === s.kind && ['read', 'wait', 'edit', 'remote'].includes(s.kind) && (s.kind !== 'remote' || prev.text === s.text)) { prev.n += 1; prev.raw.push(l.x); prev.t1 = l.t; if (s.obj && !prev.objs.includes(s.obj)) prev.objs.push(s.obj); continue; }
    out.push({ t: l.t, t1: l.t, kind: s.kind, text: s.text, n: 1, raw: [l.x], objs: s.obj ? [s.obj] : [] });
  }
  for (const s of out) {
    if (s.n > 1) {
      if (s.kind === 'read') s.text = s.objs.length > 1 ? `Looked at ${s.objs.length} files` : `${s.text} and around it`;
      else if (s.kind === 'edit') s.text = s.objs.length > 1 ? `Edited ${s.objs.length} files` : s.text;
      else if (s.kind === 'wait') s.text = `${s.text.replace(/^Waited/, 'Waited')} · ${s.n}× over ${dur((s.t1 ?? s.t) - s.t)}`;
      else s.text = `${s.text} · ${s.n}×`;
    }
  }
  return out;
}
/** The agent's latest posted plan: "Plan:" then "- [x] done" / "- [ ] next" lines. */
function planOf(a) {
  for (let i = a.logs.length - 1; i >= 0; i--) {
    const l = a.logs[i];
    // Claude's to-do list and Codex's plan arrive as "Plan: ✓ done · next" tool lines
    if (l.k === 'tool' && /^Plan: /.test(l.x)) { const items = [...String(l.x).slice(6).matchAll(/([✓·])\s+([^✓·]+)/g)].map(([, c, t]) => ({ done: c === '✓', text: t.trim() })).filter((x) => x.text); if (items.length) return items; continue; }
    if (l.k !== 'text') continue;
    const m = /Plan:\s*\n((?:\s*[-*]\s*\[[ xX]\].*(?:\n|$))+)/.exec(String(l.x));
    if (m) return m[1].split('\n').map((x) => /\[([ xX])\]\s*(.+)/.exec(x)).filter(Boolean).map(([, c, s]) => ({ done: c !== ' ', text: s.trim() }));
  }
  return null;
}
function configSummary() {
  const mode = $('#mode').selectedOptions[0]?.textContent || 'Research';
  const size = $('#size').selectedOptions[0]?.textContent || 'Standard';
  const indep = $('#indep').value === 'plan' ? 'Approve plans' : 'Full auto';
  const bud = Number($('#budget').value);
  return `${mode} · ${size} · ${indep}${bud ? ` · $${bud}` : ''}`;
}
function renderComposer() {
  const r = cur();
  const fresh = !r;
  $('#configBtn').hidden = !fresh;
  if (fresh) {
    loadEstimate();
    $('#configBtn').innerHTML = `${IC.sliders}<span>${esc(configSummary())}</span>${IC.down}`;
  }
  $('#teamBtn').innerHTML = `${IC.team}<span>${esc(teamSummary())}</span>`;
  const canResume = !fresh && r.status !== 'running' && [...r.tickets.values()].some((t) => ['paused', 'working', 'rework', 'review', 'queued', 'waiting'].includes(t.status));
  $('#input').placeholder = fresh ? 'Describe the goal, @ a file or folder, / for commands…' : r.approval?.kind === 'plan' ? 'Tell the director what to change in the plan…' : r.status === 'running' ? 'Ask the lead a question, or steer the team…' : canResume ? 'Ask about it, or say continue to pick the work up again…' : 'Ask about the results, or ask for more work…';
  $('#composerHint').textContent = fresh ? ($('#estimate').textContent || '') : r.status === 'running' ? 'Questions are answered in Chat without interrupting workers' : canResume ? 'Say “continue” to resume unfinished tasks' : 'Questions are answered; ask for work to start another cycle';
  sendMode();
}

function openConfigPop(anchor) {
  if (S.pop) { S.pop.el.remove(); const same = S.pop.anchor === anchor; S.pop = null; if (same) return; }
  const el = h('div', 'pop cfgpop');
  const row = (label, selId) => {
    const src = $(selId);
    const r = h('label', 'cfr', `<span>${label}</span>`);
    const sel = h('select');
    for (const o of src.options) { const co = h('option', '', esc(o.textContent)); co.value = o.value; if (o.selected) co.selected = true; sel.append(co); }
    sel.onchange = () => { src.value = sel.value; src.dispatchEvent(new Event('change')); schedule(); };
    r.append(sel);
    return r;
  };
  el.append(row('Mode', '#mode'), row('Independence', '#indep'), row('Size', '#size'), row('Budget cap', '#budget'));
  if ($('#estimate').textContent) el.append(h('div', 'cfest', esc($('#estimate').textContent)));
  const st = { el, anchor };
  S.pop = st; document.body.append(el);
  const r = anchor.getBoundingClientRect();
  el.style.left = `${Math.max(8, Math.min(r.left, window.innerWidth - 320))}px`;
  el.style.bottom = `${window.innerHeight - r.top + 8}px`;
  setTimeout(() => document.addEventListener('pointerdown', function off(e) { if (!el.contains(e.target) && !anchor.contains(e.target)) { el.remove(); if (S.pop === st) S.pop = null; document.removeEventListener('pointerdown', off); } }), 0);
}

function openOrgStatus(anchor) {
  if (S.pop) { S.pop.el.remove(); const same = S.pop.anchor === anchor; S.pop = null; if (same) return; }
  const r = cur();
  const el = h('div', 'pop orgpop');
  if (r) {
    const live = [...r.agents.values()].filter((a) => a.status === 'running').length;
    const toks = (r.usage.tokens ?? 0) + [...r.agents.values()].reduce((n, a) => n + (a.status === 'running' ? a.live ?? 0 : 0), 0);
    el.append(h('dl', 'op-stats', `<div><dt>Agents</dt><dd>${live} / ${r.agents.size}</dd></div><div><dt>Tokens</dt><dd>${fmtTok(toks)}</dd></div><div><dt>Cost</dt><dd>$${(r.usage.cost ?? 0).toFixed(2)}</dd></div>`));
  }
  const add = (ic, label, sub, fn) => {
    const b = h('button', 'mi', `<span class="ic">${ic}</span><span class="nm">${esc(label)}</span><span class="pth">${esc(sub)}</span>`);
    b.type = 'button'; b.onclick = () => { el.remove(); S.pop = null; fn(); };
    el.append(b);
  };
  add(IC.gauge, 'Usage & quotas', `${S.accounts.size} accounts`, () => openUsagePanel());
  add(IC.team, 'Team & models', teamSummary(), () => openPanel('team'));
  add(IC.plug, 'Harnesses', 'Connect logins', () => openHarnesses());
  el.append(h('div', 'msep'));
  if (r) {
    add(IC.board, 'Tickets board', `${r.tickets.size} tasks`, () => openPanel('board'));
    add(IC.report, "Director's report", r.report ? 'Ready' : 'At cycle end', () => openPanel('report'));
  }
  add(IC.folder, 'Workspace files', base(S.settings.dir) ?? '', () => openPanel('files'));
  add(IC.classic, 'Classic swarm view', 'Legacy UI', () => { location.href = `/classic?t=${encodeURIComponent(token)}`; });
  const st = { el, anchor };
  S.pop = st; document.body.append(el);
  const rc = anchor.getBoundingClientRect();
  el.style.right = `${Math.max(8, window.innerWidth - rc.right)}px`;
  el.style.top = `${rc.bottom + 8}px`;
  setTimeout(() => document.addEventListener('pointerdown', function off(e) { if (!el.contains(e.target) && !anchor.contains(e.target)) { el.remove(); if (S.pop === st) S.pop = null; document.removeEventListener('pointerdown', off); } }), 0);
}

function fillModes() {
  const sel = $('#mode'); if (sel.options.length) return;
  for (const m of S.modes.length ? S.modes : [{ id: 'research', label: 'Research' }]) { const o = h('option', '', esc(m.label)); o.value = m.id; o.title = m.summary ?? ''; sel.append(o); }
}

// ---------- team: which harness plays each role, and on which model ----------
const TEAM_PRESETS = [
  ['Antigravity leads, Claude and Codex work', { director: ['antigravity'], lead: ['antigravity'], researcher: ['claude', 'codex'], engineer: ['claude', 'codex'], reviewer: ['claude', 'codex'] }],
  ['Claude leads, Codex builds', { director: ['claude'], lead: ['claude'], researcher: ['claude', 'antigravity'], engineer: ['codex'], reviewer: ['claude', 'antigravity'] }],
  ['Everyone does everything', { director: [], lead: [], researcher: [], engineer: [], reviewer: [] }],
];
/** The organisation at a glance: each role, the harnesses that play it, and who is working right now. */
function orgChart(R) {
  const box = h('div', 'orgchart');
  const running = [...S.runs.values()].flatMap((r) => [...(r.agents?.values?.() ?? [])]).filter((a) => a.status === 'running');
  const now = (role) => running.filter((a) => a.role === role).length;
  const node = (role) => {
    const rr = R.roles[role]; const fam = rr.accounts?.length ? [`${rr.accounts.length} pinned`] : rr.harnesses?.length ? rr.harnesses.map(short) : ['any harness'];
    const n = now(role);
    return h('div', `onode${n ? ' live' : ''}`, `<b>${ROLE_LABEL[role]}</b><span>${esc(fam.join(' · '))}</span>${n ? `<em>${n} working</em>` : ''}`);
  };
  const row = (...roles) => { const r = h('div', 'orow'); for (const x of roles) r.append(node(x)); return r; };
  box.append(row('director'), h('div', 'olink'), row('lead'), h('div', 'olink'), row('researcher', 'engineer'), h('div', 'olink'), row('reviewer'));
  return box;
}
const ROLE_ORDER = ['director', 'lead', 'researcher', 'engineer', 'reviewer'];
const ROLE_NOTE = { director: 'plans, decides, reports', lead: 'turns workstreams into tickets', researcher: 'reads, analyses, experiments', engineer: 'builds and measures', reviewer: 'checks work from another model family' };
S.models = new Map();
async function loadModels(hn) {
  if (S.models.has(hn)) return;
  S.models.set(hn, null);
  try { const j = await call('GET', `/api/models?harness=${encodeURIComponent(hn)}`); S.models.set(hn, j.models); } catch { S.models.set(hn, []); }
  schedule(); S.pop?.render?.();
  if (document.activeElement === $('#input') && caretToken()?.kind === '/') openSuggest(); // a /model list waiting on this harness
}
const families = () => [...new Set([...S.accounts.values()].filter((a) => a.enabled !== false).map((a) => a.harness))].sort((a, b) => ['antigravity', 'claude', 'codex', 'opencode'].indexOf(a) - ['antigravity', 'claude', 'codex', 'opencode'].indexOf(b));
const short = (hn) => ({ antigravity: 'Antigravity', claude: 'Claude', codex: 'Codex', opencode: 'OpenCode', gemini: 'Gemini' }[hn] ?? hn);
let saveT = null;
function saveTeam() {
  S.rosterDirty = true;
  clearTimeout(saveT);
  saveT = setTimeout(async () => {
    try { const j = await call('POST', '/api/org/roster', { roster: S.rosterDraft }); S.roster = j.roster; S.rosterDraft = structuredClone(j.roster); S.rosterDirty = false; schedule(); S.pop?.render?.(); }
    catch (e) { toast(e.message); }
  }, 350);
}
function teamSummary() {
  const R = S.rosterDraft; if (!R) return 'Team';
  const fam = (role) => (R.roles[role].harnesses?.length ? R.roles[role].harnesses : ['any']).map(short);
  const lead = [...new Set([...fam('director'), ...fam('lead')])].join(', ');
  const work = [...new Set([...fam('researcher'), ...fam('engineer')])].join(', ');
  return `${lead} ${lead.includes(',') ? 'lead' : 'leads'} · ${work} ${work.includes(',') ? 'work' : 'works'}`;
}
/** Role rows: harness chips (who may play it) and, per chosen harness, the model it runs. */
function roleEditor(box) {
  const R = S.rosterDraft;
  if (!R) { box.append(h('div', 'empty', 'Loading the team…')); loadRoster(); return; }
  const fams = families();
  if (!fams.length) { box.append(h('div', 'empty', 'No accounts connected yet. Use Harnesses in the top bar.')); return; }
  for (const role of ROLE_ORDER) {
    const rr = R.roles[role];
    rr.harnesses ??= []; rr.models ??= {}; rr.efforts ??= {};
    const row = h('div', 'rrow');
    const elig = [...S.accounts.values()].filter((a) => a.enabled !== false && a.authed !== false && (rr.accounts?.length ? rr.accounts.includes(a.id) : !rr.harnesses?.length || rr.harnesses.includes(a.harness))).length;
    row.append(h('div', 'rl', `<b>${ROLE_LABEL[role]}</b><small>${ROLE_NOTE[role]}</small><small class="elig">${elig} account${elig === 1 ? '' : 's'} can play it</small>`));
    const right = h('div', 'rr');
    const chips = h('div', 'hchips');
    const any = !rr.harnesses.length && !rr.accounts?.length;
    for (const hn of fams) {
      const on = rr.harnesses.includes(hn);
      const n = [...S.accounts.values()].filter((a) => a.harness === hn && a.enabled !== false).length;
      const c = h('button', 'hchip', `${esc(short(hn))}<span class="n">${n}</span>`); c.type = 'button'; c.setAttribute('aria-pressed', String(on));
      c.title = `${HLABEL[hn] ?? hn}: ${n} account${n === 1 ? '' : 's'}`;
      c.onclick = () => { rr.accounts = []; rr.harnesses = on ? rr.harnesses.filter((x) => x !== hn) : [...rr.harnesses, hn]; saveTeam(); schedule(); S.pop?.render?.(); };
      chips.append(c);
    }
    if (any) chips.append(h('span', 'anyn', 'any harness'));
    if (rr.accounts?.length) chips.append(h('span', 'anyn', `only ${esc(rr.accounts.join(', '))}`));
    right.append(chips);
    const shown = rr.harnesses.length ? rr.harnesses : [];
    if (shown.length) {
      const ms = h('div', 'mrow');
      for (const hn of shown) {
        loadModels(hn);
        const list = S.models.get(hn);
        const l = h('label', 'msel', `<span>${esc(short(hn))}</span>`);
        const sel = h('select');
        const cur = rr.models[hn] ?? '';
        const opts = [['', 'default model'], ...(list ?? []).map((m) => [m.id, m.label && m.label !== m.id ? `${m.label}` : m.id])];
        if (cur && !opts.some(([id]) => id === cur)) opts.push([cur, cur]);
        for (const [id, label] of opts) { const o = h('option', '', esc(label)); o.value = id; if (id === cur) o.selected = true; sel.append(o); }
        if (list === null) { const o = h('option', '', 'loading…'); o.disabled = true; sel.append(o); }
        sel.onchange = () => { if (sel.value) rr.models[hn] = sel.value; else delete rr.models[hn]; saveTeam(); S.pop?.render?.(); schedule(); };
        l.append(sel);
        // effort: Claude takes --effort, Codex a reasoning effort; agy puts it in the model name
        if (hn === 'claude' || hn === 'codex') {
          const m = (list ?? []).find((x) => x.id === cur);
          const levels = m ? m.efforts ?? [] : hn === 'claude' ? ['low', 'medium', 'high', 'xhigh', 'max'] : [...new Set((list ?? []).flatMap((x) => x.efforts ?? []))];
          if (levels.length) {
            const es = h('select', 'eff'); es.title = 'Reasoning effort';
            const ce = rr.efforts[hn] ?? '';
            for (const [id, label] of [['', 'default effort'], ...levels.map((e) => [e, `${e} effort`])]) { const o = h('option', '', esc(label)); o.value = id; if (id === ce) o.selected = true; es.append(o); }
            if (ce && !levels.includes(ce)) { const o = h('option', '', `${esc(ce)} effort`); o.value = ce; o.selected = true; es.append(o); }
            es.onchange = () => { if (es.value) rr.efforts[hn] = es.value; else delete rr.efforts[hn]; saveTeam(); };
            l.append(es);
          }
        }
        ms.append(l);
      }
      right.append(ms);
    }
    row.append(right);
    box.append(row);
  }
}
function openTeamPop(anchor) {
  if (S.pop) { S.pop.el.remove(); const same = S.pop.anchor === anchor; S.pop = null; if (same) return; }
  const el = h('div', 'pop teampop');
  const st = { el, anchor, render: () => {
    el.innerHTML = '';
    el.append(h('div', 'ph', '<b>Team</b><span>who plays each role, on which model</span>'));
    const box = h('div', 'roles'); roleEditor(box); el.append(box);
    const f = h('div', 'pf'); const more = h('button', 'link', 'Accounts, sub-agents and limits'); more.type = 'button'; more.onclick = () => { el.remove(); S.pop = null; openPanel('team'); };
    f.append(h('span', 'note', 'Saved for new agents. You can also just ask in the chat, e.g. "use Codex for reviewers".'), more); el.append(f);
  } };
  S.pop = st; st.render(); document.body.append(el);
  const r = anchor.getBoundingClientRect();
  el.style.left = `${Math.max(8, Math.min(r.left, window.innerWidth - 528))}px`;
  const above = r.top - 16; const under = window.innerHeight - r.bottom - 16;
  el.style.maxHeight = `${Math.max(240, above, under)}px`;
  if (above >= under) el.style.bottom = `${window.innerHeight - r.top + 8}px`; else el.style.top = `${r.bottom + 8}px`;
  setTimeout(() => document.addEventListener('pointerdown', function off(e) { if (!el.contains(e.target) && !anchor.contains(e.target)) { el.remove(); if (S.pop === st) S.pop = null; document.removeEventListener('pointerdown', off); } }), 0);
}

// ---------- contextual right inspector ----------
function renderPanelHeader() {
  const r = cur();
  $('#panelBack').hidden = S.panelHistory.length === 0;
  const acts = $('#panelActs'); acts.innerHTML = '';
  const tab = S.tab === 'ticket' || S.tab === 'agent' ? 'inspect' : S.tab;
  if (tab === 'inspect') {
    const t = S.ticket ? r?.tickets.get(S.ticket) : null;
    const a = S.agent ? (r?.agents.get(S.agent) ?? r?.agents.get(`${S.agent}~`)) : null;
    $('#panelTitle').textContent = t ? `Task ${t.id}` : a ? (ROLE_LABEL[a.role] ?? 'Agent') : 'Inspector';
    $('#panelSub').textContent = t ? (r?.streams.get(t.stream)?.title ?? ROLE_LABEL[t.role] ?? '') : a ? a.id.replace(/~$/, '') : '';
  } else if (tab === 'board') {
    const s = S.streamFocus ? r?.streams.get(S.streamFocus) : null;
    $('#panelTitle').textContent = s ? s.title : 'Tickets board';
    $('#panelSub').textContent = r ? `${r.tickets.size} tasks` : '';
  } else if (tab === 'team') {
    $('#panelTitle').textContent = 'Team & models';
    $('#panelSub').textContent = teamSummary();
  } else if (tab === 'files') {
    $('#panelTitle').textContent = S.factive ? S.factive.split('/').pop() : 'Workspace files';
    $('#panelSub').textContent = S.factive ?? (base(S.settings.dir) || '');
    const ref = h('button', 'icon', IC.refresh); ref.type = 'button'; ref.title = 'Refresh files';
    ref.onclick = () => { pathIdx = null; S.files.clear(); loadDir(''); for (const f of S.fopen) if (f) loadDir(f); $('#panel').dataset.file = '__stale'; schedule(); };
    acts.append(ref);
  } else if (tab === 'usage') {
    $('#panelTitle').textContent = 'Harness usage & quotas';
    $('#panelSub').textContent = `${S.accounts.size} accounts across ${harnessSummary().length} harnesses`;
    const ref = h('button', 'ghost', 'Refresh'); ref.type = 'button';
    ref.onclick = async () => { ref.textContent = 'Refreshing…'; ref.disabled = true; try { await call('POST', '/api/usage'); } catch (e) { toast(e.message); } ref.textContent = 'Refresh'; ref.disabled = false; schedule(); };
    const probe = h('button', 'ghost', 'Check Claude'); probe.type = 'button'; probe.title = 'Runs one tiny Haiku call per Claude account to read its quota';
    probe.onclick = async () => { probe.textContent = 'Checking…'; probe.disabled = true; try { await call('POST', '/api/usage?probe=1'); } catch (e) { toast(e.message); } probe.textContent = 'Check Claude'; probe.disabled = false; schedule(); };
    acts.append(ref, probe);
  } else if (tab === 'report') {
    $('#panelTitle').textContent = "Director's report";
    $('#panelSub').textContent = r?.report ? 'Latest cycle' : 'Pending';
  }
}

function openUsagePanel() {
  openPanel('usage');
  // Auto-refresh free-to-read harness quotas if any enabled non-Claude account has no reading yet
  const needsRead = [...S.accounts.values()].some((a) => a.enabled !== false && a.harness !== 'claude' && !a.quota);
  if (needsRead && !S.usageAutoProbed) {
    S.usageAutoProbed = true;
    call('POST', '/api/usage').catch(() => {});
  }
}

function renderPanel() {
  const p = $('#panel');
  const tab = S.tab === 'ticket' || S.tab === 'agent' ? 'inspect' : S.tab;
  if (tab === 'files' && p.dataset.tab === 'files' && p.dataset.file === (S.factive ?? '__tree')) return;
  const keep = p.dataset.tab === tab ? p.scrollTop : 0;
  if (tab === 'team' && p.dataset.tab === 'team' && p.contains(document.activeElement) && document.activeElement.tagName === 'INPUT') return;
  p.innerHTML = ''; p.dataset.tab = tab; delete p.dataset.file;
  ({ inspect: panelInspect, usage: panelUsage, board: panelBoard, team: panelTeam, files: panelFiles, report: panelReport })[tab](p);
  p.scrollTop = keep;
}

/** Toggle one or many accounts with instant optimistic UI feedback. */
async function toggleAccounts(accts, enable) {
  const prev = accts.map((a) => [a, a.enabled]);
  for (const a of accts) a.enabled = enable;
  schedule();
  try {
    await Promise.all(accts.map((a) => cmd(`account ${enable ? 'enable' : 'disable'} ${a.id}`)));
  } catch (e) {
    for (const [a, old] of prev) a.enabled = old;
    schedule();
    toast(e.message);
  }
}

/** First-class Harness Usage & Quotas view: every harness, every account, live quota bars, reset countdowns, load & session spend. */
function panelUsage(p) {
  const groups = harnessSummary();
  if (!groups.length) {
    p.append(h('div', 'empty', 'No accounts connected yet.'));
    const b = h('button', 'primary', 'Connect harnesses…'); b.type = 'button'; b.style.marginTop = '8px'; b.onclick = openHarnesses;
    p.append(b); return;
  }
  const all = [...S.accounts.values()];
  const totalReady = all.filter((a) => a.enabled !== false && a.authed !== false && !(a.status === 'limited' && a.limitedUntil > Date.now())).length;
  const totalRun = all.reduce((n, a) => n + (a.load || 0), 0);
  const totalLim = all.filter((a) => a.enabled !== false && a.status === 'limited' && a.limitedUntil > Date.now()).length;
  const totalTok = all.reduce((n, a) => n + (a.usage?.tokens || 0), 0);
  const totalCost = all.reduce((n, a) => n + (a.usage?.cost || 0), 0);

  p.append(h('dl', 'u-kpis', `
    <div><dt>Ready</dt><dd>${totalReady} / ${all.length}</dd></div>
    <div><dt>Running</dt><dd>${totalRun}</dd></div>
    <div><dt>Limited</dt><dd class="${totalLim ? 'warn' : ''}">${totalLim}</dd></div>
    <div><dt>Session</dt><dd>${fmtTok(totalTok)}${totalCost > 0 ? ` · $${totalCost.toFixed(2)}` : ''}</dd></div>
  `));

  for (const g of groups) {
    const anyOn = g.enabled.length > 0;
    const sec = h('section', `u-harness${anyOn ? '' : ' off'}`);
    sec.dataset.harness = g.hn;
    const sub = [
      `${g.ready.length}/${g.accts.length} ready`,
      g.load ? `${g.load} running` : '',
      g.limited.length ? `${g.limited.length} limited` : '',
      g.tokens ? `${fmtTok(g.tokens)} tok` : '',
      g.cost > 0 ? `$${g.cost.toFixed(2)}` : '',
    ].filter(Boolean).join(' · ');
    const head = h('div', 'uh-head', `<i class="hm-dot" style="background:${HCOLOR(g.hn)}"></i><b>${esc(HLABEL[g.hn] ?? g.hn)}</b><span>${esc(sub)}</span>`);
    const hsw = h('button', 'sw'); hsw.type = 'button'; hsw.setAttribute('role', 'switch'); hsw.setAttribute('aria-checked', String(anyOn));
    hsw.title = anyOn ? `Turn off all ${HLABEL[g.hn] ?? g.hn} accounts` : `Turn on all ${HLABEL[g.hn] ?? g.hn} accounts`;
    hsw.onclick = () => toggleAccounts(g.accts, !anyOn);
    head.prepend(hsw);
    sec.append(head);

    const sorted = [...g.accts].sort((a, b) => a.id.localeCompare(b.id, undefined, { numeric: true }));
    for (const a of sorted) {
      const lim = a.status === 'limited' && a.limitedUntil > Date.now();
      const row = h('div', `ua-row${a.enabled === false ? ' off' : ''}`);
      const top = h('div', 'ua-top');
      const sw = h('button', 'sw'); sw.type = 'button'; sw.setAttribute('role', 'switch'); sw.setAttribute('aria-checked', String(a.enabled !== false));
      sw.title = a.enabled !== false ? 'In use — click to turn off' : 'Off — click to turn on';
      sw.onclick = () => toggleAccounts([a], a.enabled === false);
      const stateTag = lim
        ? `<span class="x-tag warn">Limited · resets ${inTime(a.limitedUntil)}</span>`
        : a.authed === false
          ? '<span class="x-tag bad">Signed out</span>'
          : a.enabled === false
            ? '<span class="x-tag">Off</span>'
            : a.load
              ? `<span class="x-tag acc">${a.load} running</span>`
              : '<span class="x-tag ok">Ready</span>';
      top.append(sw, h('div', 'ua-id', `<b>${esc(a.id)}</b>${a.email || (a.label && a.label !== a.harness) ? `<small>${esc(a.email || a.label)}</small>` : ''}`), h('div', 'ua-st', stateTag));
      row.append(top);

      const q = a.quota;
      const body = h('div', 'ua-bars');
      if (q?.windows?.length) {
        for (const x of q.windows) {
          const pct = Math.max(0, Math.min(100, Math.round(x.used * 100)));
          const cls = x.blocked || pct >= 90 ? 'hot' : pct >= 70 ? 'warm' : 'ok';
          body.append(h('div', `ubar ${cls}`, `<span class="nm">${esc(x.name.replace(/_/g, ' '))}</span><span class="utr"><i style="width:${pct}%"></i></span><span class="pc">${pct}%</span><span class="rs">${x.resetsAt ? inTime(x.resetsAt) : ''}</span>`));
        }
      } else if (q?.free) {
        body.append(h('div', 'unote', `Free models · ${fmtTok(q.tokens)} tokens across ${q.sessions} sessions`));
      } else {
        body.append(h('div', 'unote', a.harness === 'claude' ? 'No quota reading yet — click “Check Claude” above or wait for its next call.' : 'No quota reading yet — click “Refresh” above.'));
      }
      const meta = [
        a.usage?.tokens ? `This session: ${fmtTok(a.usage.tokens)} tok${a.usage.cost ? ` · $${a.usage.cost.toFixed(2)}` : ''}` : '',
        a.slotCap ? `Max ${a.slotCap} concurrent` : '',
        a.badModels?.length ? `Rejected models: ${a.badModels.map((m) => m || 'default').join(', ')}` : '',
      ].filter(Boolean);
      if (meta.length) body.append(h('div', 'unote', esc(meta.join(' · '))));
      row.append(body);
      sec.append(row);
    }
    p.append(sec);
  }

  const foot = h('div', 'u-foot');
  const mg = h('button', 'btn', 'Manage harnesses & logins…'); mg.type = 'button'; mg.onclick = openHarnesses;
  foot.append(h('span', 'note', 'Accounts ≥90% are used last; limited accounts rejoin automatically when their window resets.'), mg);
  p.append(foot);
}

function acctChip(id, harness) { return id ? `<span class="acct" style="--c:${HCOLOR(harness ?? S.accounts.get(id)?.harness)}">${esc(id)}</span>` : '<span class="acct">unassigned</span>'; }

/** Unified Attempt-Centric Inspector: merges Task brief, Attempt switcher, Reviewer feedback, Agent plan, and plain-English steps. */
function panelInspect(p) {
  const r = cur();
  const t = S.ticket ? r?.tickets.get(S.ticket) : null;
  if (!t) return panelStandaloneAgent(p);

  const s = r.streams.get(t.stream);
  const attempts = t.attempts ?? [];
  const allAgents = [...r.agents.values()].filter((a) => a.id.startsWith(`${t.id}.`));
  const liveAgent = allAgents.filter((a) => a.status === 'running').at(-1);
  const maxTry = Math.max(attempts.length, ...allAgents.map((a) => Number(/\.(?:a|r)(\d+)/.exec(a.id)?.[1] ?? 0)), 1);
  const selN = S.attemptIdx && S.attemptIdx <= maxTry ? S.attemptIdx : maxTry;
  const att = attempts.find((x) => x.n === selN) ?? null;
  const prevAtt = selN > 1 ? attempts.find((x) => x.n === selN - 1) : null;
  const workerAg = allAgents.filter((a) => a.id === `${t.id}.a${selN}` || a.id === `${t.id}.a${selN}~`).at(-1)
    ?? allAgents.filter((a) => /\.a\d+/.test(a.id)).at(-1);
  const revAg = allAgents.filter((a) => a.id === `${t.id}.r${selN}` || a.id === `${t.id}.r${selN}~`).at(-1);
  const activeAg = (liveAgent && Number(/\.(?:a|r)(\d+)/.exec(liveAgent.id)?.[1] ?? 0) === selN) ? liveAgent : (workerAg ?? revAg);
  const live = !!(activeAg && activeAg.status === 'running' && r.status === 'running');
  const where = placeOf(activeAg);
  const w = activeAg ? nowOf(activeAg) : { waiting: 0, text: '' };

  // Header
  const head = h('div', 'x-ph');
  const statusCls = t.status === 'accepted' ? ' ok' : ['blocked', 'rework'].includes(t.status) ? ' warn' : ['rejected', 'failed'].includes(t.status) ? ' bad' : live ? ' acc' : '';
  head.innerHTML = `<div class="x-role">${esc([ROLE_LABEL[t.role] ?? t.role, activeAg?.model ?? HSHORT[activeAg?.harness] ?? activeAg?.harness, s?.title].filter(Boolean).join(' · '))}</div>
    <h3>${esc(t.title)}</h3>
    <div class="x-facts">
      <span class="x-tag${statusCls}">${esc(t.status)}</span>
      <span class="x-tag">${esc(t.id)}</span>
      ${where ? `<span class="x-tag acc">${esc(where)}</span>` : ''}
      ${activeAg ? `<span class="x-tag" ${live ? `data-since="${activeAg.t}"` : ''}>${dur((activeAg.t1 ?? Date.now()) - activeAg.t)}</span>` : ''}
      ${activeAg?.account ? `<span class="x-tag">${esc(activeAg.account.replace(/~$/, ''))}</span>` : ''}
      ${live && w.waiting ? `<span class="x-tag warn">Waiting ${dur(w.waiting)}</span>` : ''}
    </div>`;

  const acts = h('div', 'x-pacts');
  if (live && activeAg) {
    const hb = h('button', 'ghost', 'Hand over'); hb.type = 'button';
    hb.title = 'Stop this attempt and hand the work to another account';
    hb.onclick = () => call('POST', '/api/org/agent/handover', { runId: r.id, agentId: activeAg.id }).then(() => toast('Handing over to another account…', false)).catch((e) => toast(e.message));
    acts.append(hb);
  }
  if (activeAg?.logs?.length) {
    const cp = h('button', 'ghost', 'Copy log'); cp.type = 'button';
    cp.onclick = () => navigator.clipboard.writeText(activeAg.logs.map((l) => `${l.k === 'tool' ? '$ ' : l.k === 'err' ? '! ' : ''}${l.x}`).join('\n')).then(() => toast('Copied', false));
    acts.append(cp);
  }
  if (acts.children.length) head.append(acts);
  if (t.note) head.append(h('p', 'note', esc(t.note)));
  if (activeAg?.error && !live) head.append(h('div', 'agerr', esc(activeAg.error)));
  p.append(head);

  // Attempt switcher (shows immediately when >1 attempt exists)
  if (maxTry > 1) {
    const tabs = h('div', 'att-tabs'); tabs.setAttribute('role', 'tablist');
    for (let n = maxTry; n >= 1; n--) {
      const a = attempts.find((x) => x.n === n);
      const isLiveTry = liveAgent && Number(/\.(?:a|r)(\d+)/.exec(liveAgent.id)?.[1] ?? 0) === n;
      const stLabel = isLiveTry ? 'active' : a?.review?.verdict === 'accept' ? 'accepted' : a?.review?.verdict === 'revise' ? 'sent back' : a?.review?.verdict === 'reject' ? 'rejected' : '';
      const b = h('button', 'att-tab', `Attempt ${n}${stLabel ? ` <span class="x-mute">· ${esc(stLabel)}</span>` : ''}`);
      b.type = 'button'; b.setAttribute('aria-selected', String(n === selN));
      b.onclick = () => { S.attemptIdx = n; schedule(); };
      tabs.append(b);
    }
    p.append(tabs);
  }

  // Previous reviewer feedback right at the top when inspecting a rework attempt
  if (prevAtt?.review?.feedback) {
    p.append(h('div', 'fb-callout', `<div class="fb-h">Why attempt ${prevAtt.n} was sent back (${prevAtt.review.score}/10)</div><div class="md">${md(prevAtt.review.feedback, r.tickets)}</div>`));
  }

  // Current attempt summary & review (if finished)
  if (att) {
    if (att.summary) {
      p.append(h('div', 'x-said', `<div class="x-lbl">Attempt ${att.n} summary · ${esc(att.account ?? '')}</div><div class="md">${md(att.summary, r.tickets)}</div>`));
    }
    if (att.review) {
      p.append(h('div', 'x-said', `<div class="x-lbl">Review · <span class="kind ${att.review.verdict}">${esc(att.review.verdict)}</span> ${att.review.score}/10 · ${esc(att.review.account ?? '')}</div><div class="md">${md(att.review.feedback, r.tickets)}</div>`));
    }
  } else if (activeAg) {
    const said = activeAg.logs.filter((l) => l.k === 'text').map((l) => ({ t: l.t, x: prose(l.x) })).filter((l) => l.x && !/^\s*[{[]/.test(l.x)).at(-1);
    if (said) p.append(h('div', 'x-said', `<div class="x-lbl">In its own words · ${clock(said.t)}</div><div class="md">${md(said.x.length > 500 ? `${said.x.slice(0, 500)}…` : said.x, r.tickets)}</div>`));
  }

  // Agent's Plan checklist
  const plan = activeAg ? planOf(activeAg) : null;
  if (plan?.length) {
    const done = plan.filter((x) => x.done).length; const next = plan.findIndex((x) => !x.done);
    p.append(h('div', 'x-plan', `<div class="x-lbl">Plan · ${done} of ${plan.length}</div>${plan.map((x, i) => `<div class="x-pi ${x.done ? 'd' : i === next ? 'n' : ''}">${x.done ? XI.check : i === next ? XI.loop : XI.dot}<span>${esc(x.text)}</span></div>`).join('')}`));
  }

  // Grouped plain-English steps with commands behind toggle
  if (activeAg) {
    const raw = !!S.showRaw;
    const th = h('div', 'x-tlh', `<span class="x-lbl">What it did</span><label><input type="checkbox" ${raw ? 'checked' : ''}> Show commands</label>`);
    th.querySelector('input').onchange = (e) => { S.showRaw = e.target.checked; schedule(); };
    p.append(th);
    const box = h('div', `x-tl${raw ? ' raw' : ''}`);
    const steps = stepsOfAgent(activeAg).slice(-120);
    if (!steps.length) box.append(h('div', 'empty', live ? 'Starting…' : 'Nothing logged.'));
    for (const st of steps) {
      const ic = st.kind === 'say' ? 'say' : st.kind === 'err' ? 'alert' : st.kind === 'start' ? 'play' : STEP_ICON[st.kind] ?? 'run';
      const cls = st.kind === 'err' ? 'bad' : st.kind === 'wait' ? 'warn' : st.kind === 'test' ? 'ok' : 'mute';
      const row = h('div', `x-step ${st.kind}`);
      row.innerHTML = `<time>${clock(st.t)}</time><span class="x-g ${cls}">${XI[ic]}</span><div class="x-tx">${st.kind === 'say' ? `<div class="x-q md">${md(st.text, r.tickets)}</div>` : esc(st.text)}${st.raw ? `<pre class="x-raw">${esc(st.raw.slice(-6).join('\n').slice(0, 3000))}</pre>` : ''}</div>`;
      box.append(row);
    }
    if (live) box.append(h('div', 'x-step live', `<time></time><span class="x-g"><span class="spin"></span></span><div class="x-tx">${w.waiting ? `Waiting · ${dur(w.waiting)}` : 'Working…'}</div>`));
    p.append(box);
  }

  // Acceptance criteria & brief
  if (t.acceptance?.length) {
    const crit = (att ?? attempts.at(-1))?.review?.criteria ?? [];
    const ul = h('ul', 'crit');
    t.acceptance.forEach((a, i) => { const c = crit.find((x) => x.n === i + 1); ul.append(h('li', '', `<span class="m ${c ? (c.met ? 'y' : 'n') : ''}">${c ? (c.met ? '✓' : '✗') : '○'}</span><span>${esc(a)}${c?.note ? `<small>${esc(c.note)}</small>` : ''}</span>`)); });
    p.append(h('h4', '', 'Acceptance criteria'), ul);
  }
  if (t.brief) p.append(h('h4', '', 'Brief'), h('div', 'md', md(t.brief, r.tickets)));
  if (t.files?.length) p.append(h('div', 'kv', `<span>Files: <b class="mono">${t.files.map(esc).join(', ')}</b></span>`));

  // Manual override
  if (r.status === 'running' || ['rejected', 'blocked', 'failed'].includes(t.status)) {
    const act = h('div', 'actions');
    const note = h('input'); note.placeholder = 'Note for the author or reviewer'; note.id = 'ticketNote';
    const mk = (label, cls, action) => { const b = h('button', `btn ${cls}`, label); b.type = 'button'; b.onclick = () => call('POST', '/api/org/ticket', { runId: r.id, ticket: t.id, action, note: note.value.trim() }).then(() => toast({ accept: `${t.id}: accepted`, revise: `${t.id}: sent back with your note`, reject: `${t.id}: stopped and dropped` }[action] ?? `${t.id}: done`, false)).catch((e) => toast(e.message)); return b; };
    const busy = r.status === 'running' && ['working', 'rework', 'queued', 'waiting', 'review'].includes(t.status);
    // the reviewer decides; this is only for when you want to overrule it, so it stays folded away
    const fold = h('details', 'x-override'); fold.open = !!S.overrideOpen;
    fold.ontoggle = () => { S.overrideOpen = fold.open; };
    fold.append(h('summary', '', `Override${t.override ? ` · ${esc(t.override)}` : ''} <span class="x-mute">optional: the reviewer decides by itself</span>`));
    const p0 = p; p = fold; p0.append(fold);
    if (busy) {
      // unfinished: the three choices say what they do now
      const a1 = mk('Accept when done', 'ok', 'accept'); a1.title = 'Take what it hands in, skipping the review';
      const a2 = mk('Add note', '', 'revise'); a2.title = 'The reviewer reads your note with the submission';
      const a3 = mk('Stop task', 'bad', 'reject'); a3.title = 'Stop its agent now and drop the task';
      note.placeholder = 'A note for the reviewer (optional)';
      act.append(note, a1, a2, a3);
      p.append(act);
    } else {
      act.append(note, mk('Accept', 'ok', 'accept'), mk('Rework', '', 'revise'), mk('Reject', 'bad', 'reject'));
      p.append(act);
    }
  }
}

/** Standalone agent inspector (for Director or Lead agents not attached to a specific ticket). */
function panelStandaloneAgent(p) {
  const r = cur(); const a = r?.agents.get(S.agent) ?? r?.agents.get(`${S.agent}~`);
  if (!a) { p.append(h('div', 'empty', 'Click a working agent in the Now bar or any task to inspect it here.')); return; }
  const live = a.status === 'running' && r.status === 'running';
  const d = doing(r, a); const w = nowOf(a); const where = placeOf(a);
  const said = a.logs.filter((l) => l.k === 'text').map((l) => ({ t: l.t, x: prose(l.x) })).filter((l) => l.x && !/^\s*[{[]/.test(l.x)).at(-1);
  const head = h('div', 'x-ph');
  head.innerHTML = `<div class="x-role">${esc([d.who, a.model ?? HSHORT[a.harness] ?? a.harness].filter(Boolean).join(' · '))}</div><h3>${esc(d.what ?? a.title ?? a.id)}</h3>
    <div class="x-facts"><span class="x-tag${where ? ' acc' : ''}">${esc(where ?? 'This machine')}</span><span class="x-tag" ${live ? `data-since="${a.t}"` : ''}>${dur((a.t1 ?? Date.now()) - a.t)}</span>${a.account ? `<span class="x-tag">${esc(a.account.replace(/~$/, ''))}</span>` : ''}${live ? (w.waiting ? `<span class="x-tag warn">Waiting ${dur(w.waiting)}</span>` : '<span class="x-tag ok">Working</span>') : `<span class="x-tag">${esc(a.status)}</span>`}</div>
    ${said ? `<div class="x-said"><div class="x-lbl">In its own words · ${clock(said.t)}</div><div class="md">${md(said.x.length > 500 ? `${said.x.slice(0, 500)}…` : said.x, r.tickets)}</div></div>` : ''}`;
  const acts = h('div', 'x-pacts');
  if (live) {
    const b = h('button', 'ghost', 'Hand over'); b.type = 'button';
    b.onclick = () => call('POST', '/api/org/agent/handover', { runId: r.id, agentId: a.id }).then(() => toast('Handing over…', false)).catch((e) => toast(e.message));
    acts.append(b);
  }
  const cp = h('button', 'ghost', 'Copy log'); cp.type = 'button';
  cp.onclick = () => navigator.clipboard.writeText(a.logs.map((l) => `${l.k === 'tool' ? '$ ' : l.k === 'err' ? '! ' : ''}${l.x}`).join('\n')).then(() => toast('Copied', false));
  acts.append(cp); head.append(acts);
  if (a.error && !live) head.append(h('div', 'agerr', esc(a.error)));
  p.append(head);
  const raw = !!S.showRaw;
  const th = h('div', 'x-tlh', `<span class="x-lbl">What it did</span><label><input type="checkbox" ${raw ? 'checked' : ''}> Show commands</label>`);
  th.querySelector('input').onchange = (e) => { S.showRaw = e.target.checked; schedule(); };
  p.append(th);
  const box = h('div', `x-tl${raw ? ' raw' : ''}`);
  for (const st of stepsOfAgent(a).slice(-120)) {
    const ic = st.kind === 'say' ? 'say' : st.kind === 'err' ? 'alert' : st.kind === 'start' ? 'play' : STEP_ICON[st.kind] ?? 'run';
    const cls = st.kind === 'err' ? 'bad' : st.kind === 'wait' ? 'warn' : st.kind === 'test' ? 'ok' : 'mute';
    const row = h('div', `x-step ${st.kind}`);
    row.innerHTML = `<time>${clock(st.t)}</time><span class="x-g ${cls}">${XI[ic]}</span><div class="x-tx">${st.kind === 'say' ? `<div class="x-q md">${md(st.text, r.tickets)}</div>` : esc(st.text)}${st.raw ? `<pre class="x-raw">${esc(st.raw.slice(-6).join('\n').slice(0, 3000))}</pre>` : ''}</div>`;
    box.append(row);
  }
  if (live) box.append(h('div', 'x-step live', `<time></time><span class="x-g"><span class="spin"></span></span><div class="x-tx">${w.waiting ? `Waiting · ${dur(w.waiting)}` : 'Working…'}</div>`));
  p.append(box);
}

const COLUMNS = [['To do', ['queued', 'waiting', 'paused']], ['In progress', ['working', 'rework']], ['In review', ['review']], ['Accepted', ['accepted']], ['Rejected', ['rejected', 'failed', 'blocked']], ['Dropped', ['dropped']]];
function panelBoard(p) {
  const r = cur();
  if (!r || !r.tickets.size) { p.append(h('div', 'empty', 'Tickets show here as a board once leads write them: to do, in progress, in review, accepted, rejected.')); return; }
  let ts = [...r.tickets.values()];
  if (S.streamFocus && r.streams.has(S.streamFocus)) {
    const s = r.streams.get(S.streamFocus);
    const head = h('div', '', `<h3>${esc(s.title)} <span class="status ${s.status}">${esc(s.status)}</span></h3><p class="note" style="margin-top:4px">${esc(s.objective)}</p>${s.acceptance?.length ? `<ul class="note" style="padding-left:1.1em">${s.acceptance.map((a) => `<li>${esc(a)}</li>`).join('')}</ul>` : ''}${s.summary ? `<div class="md" style="font-size:13px;margin-top:6px">${md(s.summary, r.tickets)}</div>` : ''}`);
    const all = h('button', 'ghost', '← all workstreams'); all.type = 'button'; all.onclick = () => { S.streamFocus = null; schedule(); };
    p.append(all, head, h('div', '', '<br>'));
    ts = ts.filter((t) => t.stream === s.id);
  }
  const board = h('div', 'board');
  for (const [label, sts] of COLUMNS) {
    const items = ts.filter((t) => sts.includes(t.status)).sort((a, b) => (STATUS_ORDER[a.status] ?? 9) - (STATUS_ORDER[b.status] ?? 9));
    if (!items.length) continue;
    const col = h('div', 'col', `<h5><span>${label}</span><span>${items.length}</span></h5>`);
    for (const t of items) {
      const c = h('button', 'bcard', `<div><span class="id"><span class="dot ${t.status}"></span>${esc(t.id)} · ${esc(t.stream)}</span></div><div>${esc(t.title)}</div><div class="rl">${esc(ROLE_LABEL[t.role])}${t.attempts?.length > 1 ? ` · attempt ${t.attempts.length}` : ''}${t.score != null ? ` · ${t.score}/10` : ''}</div>`);
      c.type = 'button'; c.onclick = () => openTicket(t.id); col.append(c);
    }
    board.append(col);
  }
  p.append(board);
}

function rosterAccounts(role) {
  const rr = (S.rosterDraft ?? S.roster)?.roles?.[role];
  const all = [...S.accounts.values()].filter((a) => a.enabled !== false);
  return all.filter((a) => (rr?.accounts?.length ? rr.accounts.includes(a.id) : !rr?.harnesses?.length || rr.harnesses.includes(a.harness)));
}

function panelTeam(p) {
  if (!S.rosterDraft) { p.append(h('div', 'empty', 'Loading the team…')); loadRoster(); return; }
  const R = S.rosterDraft;
  p.append(h('div', 'thead', `<h3>Team</h3><p class="note">Who plays each role, on which model. Changes apply to agents started from now on; you can also ask in the chat ("make Claude opus the reviewer").</p>`));
  p.append(orgChart(R));
  const pre = h('div', 'presets', '<span>Presets</span>');
  for (const [label, map] of TEAM_PRESETS) {
    const b = h('button', 'chip', esc(label)); b.type = 'button';
    const cur = ROLE_ORDER.every((r) => JSON.stringify([...(R.roles[r].harnesses ?? [])].sort()) === JSON.stringify([...map[r]].sort()));
    b.setAttribute('aria-pressed', String(cur));
    b.onclick = () => { for (const r of ROLE_ORDER) { R.roles[r].harnesses = map[r].filter((hn) => families().includes(hn)); R.roles[r].accounts = []; } saveTeam(); schedule(); };
    pre.append(b);
  }
  p.append(pre);
  const roles = h('div', 'roles cards'); roleEditor(roles); p.append(roles);
  const adv = h('details', 'adv'); adv.append(h('summary', '', 'Specific accounts and sub-agents per role'));
  const accts = [...S.accounts.values()];
  for (const role of ROLE_ORDER) {
    const rr = R.roles[role];
    const box = h('div', 'role');
    box.append(h('div', 'rh', `<b>${ROLE_LABEL[role]}</b><small>${rr.accounts.length ? 'only these accounts' : 'any account of its harnesses'}</small>`));
    const picks = h('div', 'picks');
    for (const a of accts) {
      const on = rr.accounts.includes(a.id);
      const b = h('button', `pick${a.enabled === false || a.authed === false ? ' off' : ''}`, esc(a.id)); b.type = 'button'; b.setAttribute('aria-pressed', String(on));
      b.title = `${a.harness}${a.authed === false ? ' · signed out' : ''}`;
      b.onclick = () => { rr.accounts = on ? rr.accounts.filter((x) => x !== a.id) : [...rr.accounts, a.id]; saveTeam(); schedule(); };
      picks.append(b);
    }
    box.append(picks);
    if (role !== 'director' && role !== 'lead') {
      const opts = h('div', 'opts'); const sl = h('label', 'sel', '<span>Sub-agents</span>'); const n = h('input'); n.type = 'number'; n.min = 0; n.max = 8; n.value = rr.subagents;
      n.onchange = () => { rr.subagents = Number(n.value) || 0; saveTeam(); }; sl.append(n); opts.append(sl); box.append(opts);
    }
    adv.append(box);
  }
  p.append(adv);
  p.append(h('h4', '', 'Accounts'));
  const acctBox = h('div', 'accts'); accountRows(acctBox, { compact: true }); p.append(acctBox);
  const det = h('div', 'actions'); const db = h('button', 'btn', 'Detect and connect harnesses…'); db.type = 'button'; db.onclick = openHarnesses; det.append(db); p.append(det);
  p.append(h('h4', '', 'Limits'));
  const lim = h('div', 'limits');
  const LBL = { workstreams: 'Workstreams per cycle', tickets: 'Tickets per wave', rework: 'Rework attempts', waves: 'Follow-up waves', cycles: 'Cycles per goal', parallel: 'Parallel tickets per stream' };
  for (const [k, label] of Object.entries(LBL)) {
    const l = h('label', '', `<span>${label}</span>`); const n = h('input'); n.type = 'number'; n.min = 0; n.value = R.limits[k];
    n.onchange = () => { R.limits[k] = Number(n.value); saveTeam(); };
    l.append(n); lim.append(l);
  }
  p.append(lim);
}
async function loadRoster() {
  if (S.rosterLoading) return; S.rosterLoading = true;
  try { const j = await call('GET', '/api/org/roster'); S.roster = j.roster; S.rosterDraft = structuredClone(j.roster); S.roles = j.roles; S.harnesses = j.harnesses; schedule(); }
  catch (e) { toast(e.message); } finally { S.rosterLoading = false; }
}

function panelReport(p) {
  const r = cur();
  if (!r?.report) { p.append(h('div', 'empty', 'The director writes a report at the end of each cycle.')); return; }
  p.append(h('div', 'md', md(r.report, r.tickets)));
}

// ---------- files ----------
async function loadDir(path) {
  try { const j = await call('GET', `/api/files?path=${encodeURIComponent(path)}`); S.files.set(path, j.entries); renderFiles(); }
  catch (e) { S.files.set(path, []); renderFiles(); if (path) toast(e.message); }
}
const ICON = {
  chev: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M6 4l4 4-4 4"/></svg>',
  folder: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"><path d="M1.75 4.25c0-.69.56-1.25 1.25-1.25h3.1l1.4 1.5H13c.69 0 1.25.56 1.25 1.25v6.5c0 .69-.56 1.25-1.25 1.25H3c-.69 0-1.25-.56-1.25-1.25v-8z"/></svg>',
  file: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"><path d="M4 1.75h5l3.25 3.25v8.25c0 .55-.45 1-1 1H4c-.55 0-1-.45-1-1V2.75c0-.55.45-1 1-1z"/><path d="M9 1.75V5h3.25"/></svg>',
};
const EXT_TINT = { md: '#8b9cff', py: '#6fa8dc', js: '#d9c26b', mjs: '#d9c26b', ts: '#6fa8dc', tsx: '#6fa8dc', json: '#6cc59a', toml: '#c79a6b', yml: '#c79a6b', yaml: '#c79a6b', sh: '#6cc59a', cu: '#a08ce0', cpp: '#a08ce0', c: '#a08ce0', h: '#a08ce0', rs: '#d4896b', go: '#5fb3a6', html: '#d4896b', css: '#7fa6d9', ipynb: '#d9a35b', txt: '#8a8a93', csv: '#6cc59a', tsv: '#6cc59a', pdf: '#e27d7d', zip: '#8a8a93' };
function renderFiles(target) {
  const box = target ?? $('#fileTree'); if (!box) return;
  box.innerHTML = '';
  const walk = (path, into) => {
    const entries = S.files.get(path);
    if (!entries) { into.append(h('div', 'empty', 'Loading…')); return; }
    if (!entries.length) into.append(h('div', 'empty', path ? 'Empty' : 'Empty folder.'));
    for (const e of entries) {
      const full = path ? `${path}/${e.name}` : e.name;
      const open = S.fopen.has(full);
      const ext = e.name.includes('.') ? e.name.split('.').pop().toLowerCase() : '';
      const row = h('button', `frow${e.dir ? ' dir' : ''}${open ? ' open' : ''}${full === S.factive ? ' on' : ''}${e.name.startsWith('.') ? ' hid' : ''}`,
        `<span class="car">${e.dir ? ICON.chev : ''}</span><span class="ic" style="${e.dir ? '' : `color:${EXT_TINT[ext] ?? 'var(--text-3)'}`}">${e.dir ? ICON.folder : ICON.file}</span><span class="nm">${esc(e.name)}</span><span class="sz">${e.dir ? '' : fmtSize(e.size)}</span>`);
      row.type = 'button'; row.title = full;
      row.onclick = () => {
        if (e.dir) { if (open) S.fopen.delete(full); else { S.fopen.add(full); if (!S.files.has(full)) loadDir(full); } $('#panel').dataset.file = '__stale'; schedule(); }
        else openFile(full);
      };
      into.append(row);
      if (e.dir && open) { const kids = h('div', 'fkids'); walk(full, kids); into.append(kids); }
    }
  };
  walk('', box);
}
async function openFile(path) {
  if (!S.ftabs.includes(path)) S.ftabs.push(path);
  S.factive = path; S.tab = 'files'; S.panel = true;
  try { S.fcache.set(path, await call('GET', `/api/file?path=${encodeURIComponent(path)}`)); } catch (e) { S.fcache.set(path, { error: e.message }); }
  $('#panel').dataset.file = '__stale'; schedule();
}
function panelFiles(p) {
  p.dataset.file = S.factive ?? '__tree';
  if (S.ftabs.length) {
    const tabs = h('div', 'ftabs');
    const browse = h('button', !S.factive ? 'on' : '', 'Browse'); browse.type = 'button';
    browse.onclick = () => { S.factive = null; p.dataset.file = '__stale'; schedule(); };
    tabs.append(browse);
    for (const f of S.ftabs) {
      const b = h('button', f === S.factive ? 'on' : '', `<span>${S.fedit?.path === f && S.fedit.dirty ? '● ' : ''}${esc(f.split('/').pop())}</span><span class="x" aria-label="Close">×</span>`); b.type = 'button'; b.title = f;
      b.onclick = (ev) => {
        if (ev.target.classList.contains('x')) { S.ftabs = S.ftabs.filter((x) => x !== f); if (S.factive === f) S.factive = S.ftabs.at(-1) ?? null; }
        else S.factive = f;
        p.dataset.file = '__stale'; schedule();
      };
      tabs.append(b);
    }
    p.append(tabs);
  }
  if (!S.factive) {
    const tree = h('div', 'ftree'); tree.id = 'fileTree';
    renderFiles(tree); p.append(tree); return;
  }
  const f = S.fcache.get(S.factive);
  if (!f) { p.append(h('div', 'empty', 'Loading…')); return; }
  if (f.error || f.binary) { p.append(h('div', 'empty', esc(f.error ?? 'Binary file; not shown.'))); return; }
  const path = S.factive;
  const ed = S.fedit?.path === path ? S.fedit : null;
  const isNb = /\.ipynb$/i.test(path);
  // toolbar: edit / save / cancel, and why a file cannot be edited
  const bar = h('div', 'fbar');
  const canEdit = !f.truncated && f.size <= 2 * 1024 * 1024;
  bar.append(h('span', 'fpath', esc(path)));
  if (ed?.dirty) bar.append(h('span', 'fdirty', 'unsaved'));
  if (!canEdit) bar.append(h('span', 'note', 'too large to edit here'));
  else if (!ed && !isNb) { const b = h('button', 'ghost', 'Edit'); b.type = 'button'; b.onclick = () => { S.fedit = { path, text: f.text, dirty: false }; p.dataset.file = '__stale'; schedule(); }; bar.append(b); }
  else if (ed) {
    const cancel = h('button', 'ghost', ed.dirty ? 'Discard' : 'Done'); cancel.type = 'button';
    cancel.onclick = () => { S.fedit = null; p.dataset.file = '__stale'; schedule(); };
    const save = h('button', 'primary', 'Save'); save.type = 'button'; save.disabled = !ed.dirty;
    save.onclick = () => saveEdit();
    bar.append(cancel, save);
  }
  p.append(bar);
  if (isNb) { renderNotebook(p, f, path); return; }
  if (ed) {
    const ta = h('textarea', 'feditor'); ta.value = ed.text; ta.spellcheck = false;
    ta.oninput = () => { ed.text = ta.value; if (!ed.dirty) { ed.dirty = true; renderFileBar(); } };
    ta.onkeydown = (e) => {
      if (e.key === 'Tab') { e.preventDefault(); const a = ta.selectionStart; ta.setRangeText('    ', a, ta.selectionEnd, 'end'); ta.oninput(); }
      if ((e.ctrlKey || e.metaKey) && e.key === 's') { e.preventDefault(); saveEdit(); }
      if (e.key === 'Escape') e.stopPropagation();
    };
    p.append(ta);
    queueMicrotask(() => ta.focus());
    return;
  }
  const isMd = /\.md$/i.test(path);
  if (isMd) { const d = h('div', 'md'); d.style.marginTop = '12px'; d.innerHTML = md(f.text, cur()?.tickets); p.append(d); }
  else {
    const code = h('div', 'code'); code.style.marginTop = '8px';
    const lines = f.text.split('\n'); const cm = /\.(py|sh|toml|ya?ml|gitignore|env|r)$|^\./i.test(path.split('/').pop()) ? /^\s*#/ : /^\s*(\/\/|\/\*|\*)/;
    code.innerHTML = lines.map((l, i) => `<span class="ln">${i + 1}</span><span class="lc${cm.test(l) ? ' c' : ''}">${esc(l) || ' '}</span>`).join('');
    code.ondblclick = () => { if (canEdit) { S.fedit = { path, text: f.text, dirty: false }; p.dataset.file = '__stale'; schedule(); } };
    p.append(code);
  }
  if (f.truncated) p.append(h('p', 'note', `Showing the first 512 KB of ${fmtSize(f.size)}.`));
}
function renderFileBar() { const p = $('#panel'); const old = p.querySelector('.fbar .fdirty'); if (!old) { const s = h('span', 'fdirty', 'unsaved'); p.querySelector('.fbar .fpath')?.after(s); } const sv = p.querySelector('.fbar .primary'); if (sv) sv.disabled = false; const c = p.querySelector('.fbar .ghost'); if (c) c.textContent = 'Discard'; }
async function saveEdit() {
  const ed = S.fedit; if (!ed?.dirty) return;
  const f = S.fcache.get(ed.path);
  try {
    const j = await call('POST', '/api/file', { path: ed.path, text: ed.text, mtime: f?.mtime });
    S.fcache.set(ed.path, { ...f, text: ed.text, size: j.size, mtime: j.mtime });
    ed.dirty = false; toast(`Saved ${ed.path.split('/').pop()}`, false);
    if (/\.ipynb$/i.test(ed.path)) S.fedit = null;
  } catch (e) { toast(e.message); }
  $('#panel').dataset.file = '__stale'; schedule();
}

/** A notebook as cells: markdown rendered, code with its outputs; double-click a cell to edit its source. Saving keeps outputs. */
function renderNotebook(p, f, path) {
  let nb;
  try { nb = JSON.parse(S.fedit?.path === path && S.fedit.nb ? JSON.stringify(S.fedit.nb) : f.text); } catch { p.append(h('div', 'empty', 'This notebook is not valid JSON.')); return; }
  const lang = nb.metadata?.kernelspec?.language ?? nb.metadata?.language_info?.name ?? 'python';
  const src = (c) => (Array.isArray(c.source) ? c.source.join('') : String(c.source ?? ''));
  const box = h('div', 'nb');
  (nb.cells ?? []).forEach((c, i) => {
    const cell = h('div', `nbcell nb-${c.cell_type}`);
    const editing = S.fedit?.path === path && S.fedit.cell === i;
    const head = h('div', 'nbh', `<span>${c.cell_type === 'code' ? `[${c.execution_count ?? ' '}]` : c.cell_type}</span>`);
    cell.append(head);
    if (editing) {
      const ta = h('textarea', 'feditor nbedit'); ta.value = src(c); ta.spellcheck = false;
      ta.style.height = `${Math.min(600, 40 + 19 * ta.value.split('\n').length)}px`;
      ta.oninput = () => { const lines = ta.value.split('\n'); S.fedit.nb.cells[i].source = lines.map((l, k) => (k < lines.length - 1 ? `${l}\n` : l)).filter((l, k) => l !== '' || k < lines.length - 1); S.fedit.text = `${JSON.stringify(S.fedit.nb, null, 1)}\n`; if (!S.fedit.dirty) { S.fedit.dirty = true; renderFileBar(); } };
      ta.onkeydown = (e) => {
        if (e.key === 'Tab') { e.preventDefault(); ta.setRangeText('    ', ta.selectionStart, ta.selectionEnd, 'end'); ta.oninput(); }
        if ((e.ctrlKey || e.metaKey) && e.key === 's') { e.preventDefault(); saveEdit(); }
        if (e.key === 'Escape') e.stopPropagation();
      };
      cell.append(ta); queueMicrotask(() => ta.focus());
    } else if (c.cell_type === 'markdown') {
      const d = h('div', 'md'); d.innerHTML = md(src(c), cur()?.tickets); cell.append(d);
    } else {
      cell.append(h('pre', `nbsrc lang-${esc(lang)}`, esc(src(c)) || ' '));
    }
    if (c.cell_type === 'code' && !editing) for (const o of c.outputs ?? []) {
      const data = o.data ?? {};
      const img = data['image/png'] ?? data['image/jpeg'];
      if (img) { const im = h('img', 'nbimg'); im.src = `data:${data['image/png'] ? 'image/png' : 'image/jpeg'};base64,${String(Array.isArray(img) ? img.join('') : img).replace(/\s/g, '')}`; im.alt = 'cell output'; cell.append(im); continue; }
      const text = o.text ?? data['text/plain'] ?? (o.output_type === 'error' ? `${o.ename}: ${o.evalue}` : '');
      const t = Array.isArray(text) ? text.join('') : String(text ?? '');
      if (t) cell.append(h('pre', `nbout${o.output_type === 'error' || o.name === 'stderr' ? ' err' : ''}`, esc(t.length > 20000 ? `${t.slice(0, 20000)}\n…` : t.replace(/\x1b\[[0-9;]*m/g, ''))));
    }
    cell.ondblclick = () => { if (editing) return; if (!S.fedit || S.fedit.path !== path) S.fedit = { path, nb: JSON.parse(f.text), text: f.text, dirty: false }; S.fedit.cell = i; p.dataset.file = '__stale'; schedule(); };
    cell.title = editing ? '' : 'Double-click to edit this cell';
    box.append(cell);
  });
  if (!(nb.cells ?? []).length) box.append(h('div', 'empty', 'An empty notebook.'));
  p.append(box);
  p.append(h('p', 'note', 'Double-click a cell to edit its source. Outputs are kept as they are; run the notebook yourself (or ask the team) to refresh them.'));
}

// ---------- usage: quota of every account ----------
const inTime = (t) => { const m = Math.round((t - Date.now()) / 60000); return m <= 0 ? 'now' : m < 60 ? `${m}m` : m < 2880 ? `${Math.round(m / 60)}h` : `${Math.round(m / 1440)}d`; };
function usageRows(box) {
  const accts = [...S.accounts.values()].sort((a, b) => a.harness.localeCompare(b.harness) || a.id.localeCompare(b.id, undefined, { numeric: true }));
  if (!accts.length) { box.append(h('div', 'empty', 'No accounts yet.')); return; }
  let last = null;
  for (const a of accts) {
    if (a.harness !== last) { box.append(h('div', 'ug', esc(HLABEL[a.harness] ?? a.harness))); last = a.harness; }
    const q = a.quota;
    const row = h('div', `urow${a.enabled === false ? ' off' : ''}`);
    const state = a.status === 'limited' && a.limitedUntil > Date.now() ? `limited · back in ${inTime(a.limitedUntil)}` : a.authed === false ? 'signed out' : a.enabled === false ? 'not in use' : a.load ? `${a.load} running` : '';
    row.append(h('div', 'un', `<b>${esc(a.id)}</b>${a.label ? `<small>${esc(a.label)}</small>` : ''}${state ? `<span class="st">${esc(state)}</span>` : ''}${a.slotCap ? `<span class="st">max ${a.slotCap} at once</span>` : ''}`));
    const w = h('div', 'uw');
    if (q?.windows?.length) {
      for (const x of q.windows) {
        const pct = Math.max(0, Math.min(100, Math.round(x.used * 100)));
        w.append(h('div', `ubar${pct >= 90 ? ' hot' : pct >= 70 ? ' warm' : ''}`, `<span class="nm">${esc(x.name.replace(/_/g, ' '))}</span><span class="utr"><i style="width:${pct}%"></i></span><span class="pc">${pct}%</span><span class="rs">${x.resetsAt ? inTime(x.resetsAt) : ''}</span>`));
      }
    } else if (q?.free) w.append(h('div', 'unote', `free models · ${fmtTok(q.tokens)} tokens in ${q.sessions} sessions`));
    else w.append(h('div', 'unote', a.harness === 'claude' ? 'read after its next call, or Check Claude below' : 'no reading yet'));
    if (a.usage?.tokens) w.append(h('div', 'unote', `this session: ${fmtTok(a.usage.tokens)} tokens${a.usage.cost ? ` · $${a.usage.cost.toFixed(2)}` : ''}`));
    if (a.badModels?.length) w.append(h('div', 'unote', `rejected models: ${esc(a.badModels.map((m) => m || 'its default').join(', '))}`));
    row.append(w);
    box.append(row);
  }
}
function openUsage(anchor) {
  if (S.pop) { S.pop.el.remove(); const same = S.pop.anchor === anchor; S.pop = null; if (same) return; }
  const el = h('div', 'pop usagepop');
  const st = { el, anchor, render: () => {
    el.innerHTML = '';
    el.append(h('div', 'ph', '<b>Usage</b><span>quota used per account, and when each window resets</span>'));
    const box = h('div', 'urows'); usageRows(box); el.append(box);
    const f = h('div', 'pf');
    const ref = h('button', 'link', 'Refresh'); ref.type = 'button';
    ref.onclick = async () => { ref.textContent = 'Refreshing…'; try { await call('POST', '/api/usage'); } catch (e) { toast(e.message); } st.render(); };
    const probe = h('button', 'link', 'Check Claude'); probe.type = 'button'; probe.title = 'Runs one tiny Haiku call per Claude account to read its quota';
    probe.onclick = async () => { probe.textContent = 'Checking…'; try { await call('POST', '/api/usage?probe=1'); } catch (e) { toast(e.message); } st.render(); };
    f.append(h('span', 'note', 'Accounts at 90% or more are used last; a used-up account comes back when it resets.'), ref, probe);
    el.append(f);
  } };
  S.pop = st; st.render(); document.body.append(el);
  const r = anchor.getBoundingClientRect();
  el.style.right = `${Math.max(8, window.innerWidth - r.right)}px`; el.style.top = `${r.bottom + 8}px`;
  el.style.maxHeight = `${window.innerHeight - r.bottom - 24}px`;
  setTimeout(() => document.addEventListener('pointerdown', function off(e) { if (!el.contains(e.target) && !anchor.contains(e.target)) { el.remove(); if (S.pop === st) S.pop = null; document.removeEventListener('pointerdown', off); } }), 0);
}

// ---------- composer: / commands and @ paths ----------
/** Every file and folder of the workspace (folders end in /), read through /api/files and cached. */
let pathIdx = null; let pathIdxDir = null; let pathIdxP = null;
const SKIP_DIRS = new Set(['node_modules', '__pycache__', 'venv', '.venv', 'dist', 'build', 'target']);
function paths() {
  if (pathIdx && pathIdxDir === S.settings.dir) return Promise.resolve(pathIdx);
  if (pathIdxP && pathIdxDir === S.settings.dir) return pathIdxP;
  pathIdxDir = S.settings.dir;
  const out = [];
  const walk = async (path, depth) => {
    if (depth > 5 || out.length > 4000) return;
    let entries = S.files.get(path);
    if (!entries) { try { entries = (await call('GET', `/api/files?path=${encodeURIComponent(path)}`)).entries; S.files.set(path, entries); } catch { return; } }
    const dirs = [];
    for (const e of entries) {
      const full = path ? `${path}/${e.name}` : e.name;
      if (e.dir) { if (e.name.startsWith('.') || SKIP_DIRS.has(e.name)) continue; out.push(`${full}/`); dirs.push(full); } else out.push(full);
    }
    await Promise.all(dirs.map((d) => walk(d, depth + 1)));
  };
  pathIdxP = walk('', 0).then(() => { pathIdx = out; pathIdxP = null; return out; });
  return pathIdxP;
}
/** Rank paths for a query: name prefix, then name contains, then path contains; folders first on ties. */
function rankPaths(all, q) {
  q = q.toLowerCase();
  if (!q) return all.filter((p) => !p.slice(0, -1).includes('/')).sort((a, b) => b.endsWith('/') - a.endsWith('/') || a.localeCompare(b)).slice(0, 50);
  const score = (p) => {
    const low = p.toLowerCase(); const name = low.replace(/\/$/, '').split('/').pop();
    if (low.startsWith(q)) return 0; if (name.startsWith(q)) return 1; if (name.includes(q)) return 2; if (low.includes(q)) return 3;
    let i = 0; for (const ch of low) if (ch === q[i]) i++; return i === q.length ? 4 : 9; // subsequence
  };
  return all.map((p) => [p, score(p)]).filter(([, s]) => s < 9).sort((a, b) => a[1] - b[1] || b[0].endsWith('/') - a[0].endsWith('/') || a[0].length - b[0].length).slice(0, 50).map(([p]) => p);
}

const ROLE_KEYS = ['director', 'lead', 'researcher', 'engineer', 'reviewer'];
const HARN_KEYS = ['antigravity', 'claude', 'codex', 'opencode'];
const modeNames = () => [...$('#mode').options].map((o) => o.value);
const COMMANDS = [
  { name: 'new', hint: 'Start a new chat', run: () => newChat() },
  { name: 'clear', hint: 'Start fresh: a new chat in this workspace', run: () => newChat() },
  { name: 'rename', args: '<name>', hint: 'Rename this chat', needsChat: true, run: (a, r) => a ? chatAct(r.id, { action: 'rename', title: a }) : toast('Usage: /rename <name>') },
  { name: 'pin', hint: 'Pin this chat to the top', needsChat: true, run: (a, r) => chatAct(r.id, { action: 'pin', pinned: true }) },
  { name: 'unpin', hint: 'Unpin this chat', needsChat: true, run: (a, r) => chatAct(r.id, { action: 'pin', pinned: false }) },
  { name: 'delete', hint: 'Delete this chat (run twice to confirm)', needsChat: true, run: async (a, r) => {
    if (S.armDelete !== r.id) { S.armDelete = r.id; setTimeout(() => { if (S.armDelete === r.id) S.armDelete = null; }, 6000); toast('Type /delete again within 6 seconds to delete this chat for good.', false); return; }
    S.armDelete = null; if (await chatAct(r.id, { action: 'delete' })) toast('Chat deleted', false);
  } },
  { name: 'btw', args: '<question>', hint: 'Ask the lead something on the side, without changing the work', needsChat: true, run: (a, r) => { if (!a) return toast('Type the question after /btw'); call('POST', '/api/org/say', { runId: r.id, text: a, aside: true }).catch((e) => toast(e.message)); } },
  { name: 'resume', hint: 'Continue an interrupted chat where it stopped', needsChat: true, run: (a, r) => call('POST', '/api/org/resume', { runId: r.id }).catch((e) => toast(e.message)) },
  { name: 'stop', args: '[all]', hint: 'Stop the running chat and every process its agents started; /stop all stops every chat', options: () => ['all'], run: (a, r) => {
    if (a === 'all') return call('POST', '/api/org/stop', { runId: 'all' }).then(() => toast('Stopped every chat', false)).catch((e) => toast(e.message));
    if (!r) return toast('/stop needs an open chat, or /stop all.');
    return call('POST', '/api/org/stop', { runId: r.id }).catch((e) => toast(e.message));
  } },
  { name: 'mode', args: '<mode>', hint: 'Mode for new chats', options: () => modeNames(), run: (a) => setSel('#mode', a, modeNames()) },
  { name: 'size', args: 'quick|standard|deep', hint: 'How big a new chat may grow', options: () => ['quick', 'standard', 'deep'], run: (a) => setSel('#size', a, ['quick', 'standard', 'deep']) },
  { name: 'plan', hint: 'Approve the director\'s plans before work starts', run: () => setSel('#indep', 'plan', ['plan']) },
  { name: 'auto', hint: 'Let the team work without asking', run: () => setSel('#indep', 'full', ['full']) },
  { name: 'team', hint: 'Who plays each role, on which model', run: () => openTeamPop($('#teamBtn')) },
  { name: 'model', args: '<role> <harness> <model>', hint: 'e.g. /model director antigravity gemini-pro-orchestrator', options: (a) => argOpts(a, 'model'), run: (a) => setRole(a, 'model') },
  { name: 'effort', args: '<role> <claude|codex> <level>', hint: 'e.g. /effort engineer codex high', options: (a) => argOpts(a, 'effort'), run: (a) => setRole(a, 'effort') },
  { name: 'cd', args: '<folder>', hint: 'Switch workspace', options: () => S.spaces.map((w) => w.dir), run: async (a) => { if (!a) return openWorkspace(); select(null); await useSpace(a.replace(/^~(?=\/|$)/, S.home ?? '~')); } },
  { name: 'board', hint: 'Open the board', run: () => openPanel('board') },
  { name: 'report', hint: 'Open the report', run: () => openPanel('report') },
  { name: 'files', hint: 'Open the files panel', run: () => openPanel('files') },
  { name: 'budget', args: '<dollars>', hint: 'Spending cap for this chat (or the next one); 0 removes it', run: async (a, r) => {
    const v = Math.max(0, Number(String(a).replace('$', '')) || 0);
    if (!r) { const sel = $('#budget'); if (![...sel.options].some((o) => Number(o.value) === v)) { const o = h('option', '', `$${v}`); o.value = String(v); sel.append(o); } sel.value = String(v); toast(v ? `Next chat capped at $${v}` : 'No budget for the next chat', false); return; }
    try { await call('POST', '/api/org/budget', { runId: r.id, budget: v }); toast(v ? `This chat is capped at $${v}` : 'Budget removed', false); } catch (e) { toast(e.message); }
  } },
  { name: 'notify', args: 'on|off', hint: 'Desktop notifications for approvals, finished chats and limits', options: () => ['on', 'off'], run: (a) => { const v = a === 'off' ? 'off' : 'on'; localStorage.setItem('ratchet.notify', v); if (v === 'on') { if ('Notification' in window) Notification.requestPermission().then((p) => toast(p === 'granted' ? 'Notifications on' : 'The browser blocked notifications', p !== 'granted')); } else toast('Notifications off', false); } },
  { name: 'usage', hint: 'Quota used per account', run: () => openUsagePanel() },
  { name: 'harnesses', hint: 'Connect and manage accounts', run: () => openHarnesses() },
  { name: 'copy', hint: 'Copy the director\'s last message', needsChat: true, run: (a, r) => { const m = [...(r.chat ?? [])].reverse().find((c) => c.from === 'director'); if (m) navigator.clipboard?.writeText(m.text).then(() => toast('Copied', false)); } },
  { name: 'help', hint: 'List the commands', run: () => openSuggest('/', true) },
];
function setSel(sel, v, ok) {
  v = String(v ?? '').trim().toLowerCase();
  if (!ok.includes(v)) return toast(`Choose one of: ${ok.join(', ')}`);
  $(sel).value = v; $(sel).dispatchEvent(new Event('change')); schedule(); toast(`${sel === '#indep' ? (v === 'plan' ? 'Plans need your approval' : 'The team works without asking') : `${sel.slice(1)}: ${v}`}`, false);
}
function argOpts(a, kind) {
  const w = a.split(/\s+/);
  if (w.length <= 1) return ROLE_KEYS;
  if (w.length === 2) return kind === 'effort' ? ['claude', 'codex'] : HARN_KEYS;
  const hn = w[1];
  if (kind === 'effort') return hn === 'claude' ? ['low', 'medium', 'high', 'xhigh', 'max'] : [...new Set((S.models.get(hn) ?? []).flatMap((m) => m.efforts ?? []))].concat(S.models.get(hn) ? [] : ['low', 'medium', 'high', 'xhigh']);
  loadModels(hn);
  return (S.models.get(hn) ?? []).map((m) => m.id);
}
async function setRole(a, kind) {
  const [role, hn, val] = a.split(/\s+/);
  if (!ROLE_KEYS.includes(role) || !hn || !val) return toast(`Usage: /${kind} <role> <harness> <${kind === 'model' ? 'model' : 'level'}>`);
  if (!S.rosterDraft) await loadRoster();
  const rr = S.rosterDraft.roles[role];
  rr.harnesses ??= []; rr.models ??= {}; rr.efforts ??= {};
  if (!rr.harnesses.includes(hn) && !rr.accounts?.length) rr.harnesses = [...rr.harnesses, hn];
  if (kind === 'model') rr.models[hn] = val; else rr.efforts[hn] = val;
  saveTeam(); toast(`${ROLE_LABEL[role]}: ${HLABEL[hn] ?? hn} ${kind === 'model' ? 'on' : 'at'} ${val}${kind === 'effort' ? ' effort' : ''}`, false);
}
/** Run a /command typed in the composer. Returns true when the text was a command. */
async function runCommand(text) {
  const m = /^\/(\S+)\s*([\s\S]*)$/.exec(text.trim());
  if (!m) return false;
  const c = COMMANDS.find((x) => x.name === m[1].toLowerCase());
  if (!c) { toast(`Unknown command /${m[1]}. Type / to see them.`); return true; }
  const r = cur();
  if (c.needsChat && !r) { toast(`/${c.name} needs an open chat.`); return true; }
  await c.run(m[2].trim(), r);
  return true;
}

/** The suggestion list above the composer, for "/" at the start and "@" anywhere. */
const SG = { el: null, items: [], i: 0, kind: null, from: 0 };
function closeSuggest() { SG.el?.remove(); SG.el = null; SG.items = []; SG.kind = null; }
function caretToken() {
  const t = $('#input'); const pos = t.selectionStart; const before = t.value.slice(0, pos);
  if (/^\/\S*(\s[^\n]*)?$/.test(before) && !before.includes('\n')) return { kind: '/', from: 0, q: before.slice(1) };
  const at = /(^|\s)@([^\s@]*)$/.exec(before);
  if (at) return { kind: '@', from: pos - at[2].length - 1, q: at[2] };
  return null;
}
async function openSuggest(force, help) {
  const tok = force === '/' ? { kind: '/', from: 0, q: help ? '' : $('#input').value.slice(1) } : caretToken();
  if (!tok) return closeSuggest();
  let items = [];
  if (tok.kind === '/') {
    const sp = tok.q.indexOf(' ');
    if (sp < 0) {
      const q = tok.q.toLowerCase();
      items = COMMANDS.filter((c) => c.name.startsWith(q) || (q.length > 1 && c.hint.toLowerCase().includes(q))).sort((a, b) => b.name.startsWith(q) - a.name.startsWith(q)).map((c) => ({ label: `/${c.name}${c.args ? ` <span class="arg">${esc(c.args)}</span>` : ''}`, hint: c.hint + (c.needsChat && !cur() ? ' (open a chat first)' : ''), value: `/${c.name}${c.args ? ' ' : ''}`, run: !c.args }));
    } else {
      const c = COMMANDS.find((x) => x.name === tok.q.slice(0, sp).toLowerCase());
      const arg = tok.q.slice(sp + 1); const words = arg.split(/\s+/); const last = words.at(-1).toLowerCase();
      const arity = c?.name === 'model' || c?.name === 'effort' ? 3 : 1;
      const opts = c?.options && words.length <= arity ? c.options(arg) : []; // stop once the arguments are complete
      const head = `/${c?.name} ${words.slice(0, -1).map((x) => `${x} `).join('')}`;
      items = opts.filter((o) => String(o).toLowerCase().includes(last) && String(o).toLowerCase() !== last).slice(0, 40).map((o) => ({ label: esc(o), hint: '', value: `${head}${o}`, run: false, space: true }));
    }
  } else {
    const all = await paths();
    if (caretToken()?.kind !== '@') return closeSuggest();
    items = rankPaths(all, tok.q).map((p) => ({ label: `<span class="ic">${p.endsWith('/') ? IC.folder : ICON.file}</span>${esc(p.replace(/\/$/, '').split('/').pop())}${p.endsWith('/') ? '/' : ''}`, hint: p, value: `@${p}`, path: true, dir: p.endsWith('/') }));
    if (!all.length) items = [{ label: 'Loading files…', hint: '', disabled: true }];
  }
  SG.kind = tok.kind; SG.from = tok.from; SG.items = items; SG.i = Math.min(SG.i, Math.max(0, items.length - 1));
  if (!items.length) return closeSuggest();
  if (!SG.el) { SG.el = h('div', 'suggest'); SG.el.setAttribute('role', 'listbox'); $('#composer').append(SG.el); }
  SG.el.innerHTML = '';
  SG.el.append(h('div', 'sgh', tok.kind === '/' ? 'Commands' : 'Files and folders'));
  items.forEach((it, i) => {
    const b = h('button', `sgi${i === SG.i ? ' on' : ''}${it.disabled ? ' dis' : ''}`, `<span class="sl">${it.label}</span><span class="sh">${esc(it.hint)}</span>`); b.type = 'button'; b.setAttribute('role', 'option');
    b.onmousedown = (e) => { e.preventDefault(); SG.i = i; acceptSuggest(); };
    SG.el.append(b);
  });
  SG.el.querySelector('.on')?.scrollIntoView({ block: 'nearest' });
}
function acceptSuggest() {
  const it = SG.items[SG.i]; if (!it || it.disabled) return;
  const t = $('#input'); const pos = t.selectionStart;
  if (SG.kind === '/') {
    t.value = it.space ? `${it.value} ` : it.value;
    t.setSelectionRange(t.value.length, t.value.length);
    if (it.run) { closeSuggest(); send(); return; }
  } else {
    const ins = it.dir ? it.value : `${it.value} `; // a folder keeps the list open so you can go deeper
    t.value = t.value.slice(0, SG.from) + ins + t.value.slice(pos);
    const c = SG.from + ins.length; t.setSelectionRange(c, c);
  }
  autosize(); t.focus();
  SG.i = 0; openSuggest();
}

// ---------- wiring ----------
const SEND_ICON = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 13V3M3.5 7.5 8 3l4.5 4.5"/></svg>';
const STOP_ICON = '<svg class="ring" viewBox="0 0 36 36" fill="none"><circle cx="18" cy="18" r="16" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-dasharray="26 100"/></svg><i class="sq"></i>';
/** While the open chat runs and the box is empty, the send button is a spinning stop button. */
function sendMode() {
  const b = $('#send'); const r = cur();
  const stop = !!r && r.status === 'running' && !$('#input').value.trim();
  if (b.classList.contains('stopping') === stop) return;
  b.classList.toggle('stopping', stop);
  b.innerHTML = stop ? STOP_ICON : SEND_ICON;
  b.setAttribute('aria-label', stop ? 'Stop' : 'Send');
  b.title = stop ? 'Stop this chat and everything its agents started' : '';
}
/** Send a message: what is in the box, or a given text (a suggestion or an answer button), which never means Stop. */
async function send(given) {
  if (given == null && $('#send').classList.contains('stopping')) { const r = cur(); if (r) call('POST', '/api/org/stop', { runId: r.id }).catch((e) => toast(e.message)); return; }
  const input = $('#input'); const text = String(given ?? input.value).trim(); if (!text) return;
  closeSuggest();
  if (text.startsWith('/') && !text.startsWith('//')) { input.value = ''; autosize(); await runCommand(text); return; }
  askNotify(); // first send is a click: the moment a browser allows asking
  const r = cur(); $('#send').disabled = true;
  try {
    if (!r) { const j = await call('POST', '/api/org/start', { goal: text, mode: $('#mode').value, independence: $('#indep').value, size: $('#size').value, budget: Number($('#budget').value) || 0 }); select(j.runId); }
    else { S.view = 'chat'; S.pendingMsg = { runId: r.id, text, t: Date.now() }; S.jump = true; schedule(); await call('POST', '/api/org/say', { runId: r.id, text }); }
    if (given == null) input.value = ''; S.jump = true; autosize();
  } catch (e) { S.pendingMsg = null; toast(e.message); } finally { $('#send').disabled = false; schedule(); }
}
function autosize() { const t = $('#input'); if (!t.value) { t.style.height = ''; return; } t.style.height = 'auto'; t.style.height = `${Math.min(t.scrollHeight, window.innerHeight * 0.3)}px`; }

$('#composer').addEventListener('submit', (e) => { e.preventDefault(); send(); });
$('#input').addEventListener('keydown', (e) => {
  if (SG.el && SG.items.length) {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); SG.i = (SG.i + (e.key === 'ArrowDown' ? 1 : -1) + SG.items.length) % SG.items.length; openSuggest(); return; }
    // Tab picks the highlighted suggestion; Enter picks it too, unless the text already is that suggestion (then it sends)
    const pick = SG.items[SG.i];
    if (e.key === 'Tab' || (e.key === 'Enter' && !e.shiftKey && !e.isComposing && pick && !pick.disabled && pick.value.trim() !== $('#input').value.trim())) { e.preventDefault(); acceptSuggest(); return; }
    if (e.key === 'Escape') { e.preventDefault(); closeSuggest(); return; }
  }
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
$('#input').addEventListener('input', () => { autosize(); SG.i = 0; openSuggest(); });
$('#input').addEventListener('click', () => openSuggest());
$('#input').addEventListener('blur', () => setTimeout(() => { if (document.activeElement !== $('#input')) closeSuggest(); }, 120));
$('#wsBtn').onclick = wsMenu;
$('#sidebarToggle').innerHTML = IC.sidebar;
const toggleSidebar = (shut = !S.sidebarShut) => { S.sidebarShut = shut; if (!DRAWER.matches) store('ratchet.org.sidebarShut', shut); schedule(); };
$('#sidebarToggle').onclick = () => toggleSidebar();
$('#scrim').onclick = () => toggleSidebar(true);
DRAWER.addEventListener('change', () => { S.sidebarShut = DRAWER.matches || stored('ratchet.org.sidebarShut', false); schedule(); });
// in the drawer, picking a chat or a tool closes it
$('.left').addEventListener('click', (e) => { if (DRAWER.matches && e.target.closest('.chat-main, .new-chat-btn, .foot-btn')) toggleSidebar(true); });
$('#harnessMeters').onclick = (e) => {
  const hn = e.target.closest('.hm-item')?.dataset.harness;
  if (S.panel && S.tab === 'usage' && !hn) return closePanel();
  openUsagePanel();
  if (hn) requestAnimationFrame(() => $(`#panel .u-harness[data-harness="${hn}"]`)?.scrollIntoView({ behavior: 'smooth', block: 'start' }));
};
$('#orgStatusBtn').onclick = (e) => openOrgStatus(e.currentTarget);
$('#configBtn').onclick = (e) => openConfigPop(e.currentTarget);
$('#teamBtn').onclick = (e) => openTeamPop(e.currentTarget);
$('#attachBtn').innerHTML = IC.at;
$('#attachBtn').onclick = () => { const t = $('#input'); const p = t.selectionStart ?? t.value.length; const pre = t.value.slice(0, p); const ins = `${pre && !/\s$/.test(pre) ? ' ' : ''}@`; t.value = pre + ins + t.value.slice(p); t.focus(); t.setSelectionRange(p + ins.length, p + ins.length); SG.i = 0; openSuggest(); };
$('#newChat').innerHTML = `${IC.plus}<span>New chat</span>`;
$('#newChat').onclick = () => newChat();
$('#usageDrawerBtn').innerHTML = `${IC.gauge}<span>Usage</span>`;
$('#usageDrawerBtn').onclick = () => (S.panel && S.tab === 'usage' ? closePanel() : openUsagePanel());
$('#filesDrawerBtn').innerHTML = `${IC.folder}<span>Files</span>`;
$('#filesDrawerBtn').onclick = () => (S.panel && S.tab === 'files' ? closePanel() : openPanel('files', () => { S.factive = null; }));
$('#harnessBtn').innerHTML = `${IC.plug}<span>Harnesses</span>`;
$('#harnessBtn').onclick = () => openHarnesses();
$('#panelBack').innerHTML = IC.backArrow;
$('#panelBack').onclick = backPanel;
$('#closePanel').innerHTML = IC.x;
$('#closePanel').onclick = closePanel;
$('#resumeBtn').onclick = () => { const r = cur(); if (r) call('POST', '/api/org/resume', { runId: r.id }).catch((e) => toast(e.message)); };
$('#stopBtn').onclick = () => { const r = cur(); if (r) call('POST', '/api/org/stop', { runId: r.id }).catch((e) => toast(e.message)); };
$('#jump').onclick = () => { const t = $('#thread'); t.scrollTo({ top: t.scrollHeight, behavior: 'smooth' }); };
$('#thread').addEventListener('scroll', () => { const t = $('#thread'); $('#jump').hidden = !cur() || activeView(cur()) !== 'chat' || t.scrollHeight - t.scrollTop - t.clientHeight < 120; }, { passive: true });
for (const b of document.querySelectorAll('#viewSwitch button[data-view]')) {
  b.onclick = () => { S.view = b.dataset.view; S.jump = b.dataset.view === 'chat'; schedule(); };
}
document.addEventListener('click', (e) => {
  const c = e.target.closest('.cite[data-ticket]'); if (c) { e.preventDefault(); openTicket(c.dataset.ticket); return; }
  const cb = e.target.closest('.cbcopy'); if (cb) navigator.clipboard?.writeText(cb.closest('.codeblk').querySelector('code').textContent).then(() => { cb.innerHTML = IC.check; setTimeout(() => { cb.innerHTML = IC.copy; }, 1200); });
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !S.dialog && S.panel) closePanel();
  if ((e.metaKey || e.ctrlKey) && e.key === '\\') { e.preventDefault(); toggleSidebar(); }
  if ((e.metaKey || e.ctrlKey) && cur() && ['1', '2', '3'].includes(e.key)) {
    e.preventDefault();
    S.view = { '1': 'progress', '2': 'chat', '3': 'activity' }[e.key];
    S.jump = S.view === 'chat'; schedule();
  }
});

// deep links: #tab=team, #ticket=T3, #run=<id>, #file=path, #open=workspace|harnesses
const hash = new URLSearchParams(location.hash.slice(1));
if (hash.get('run')) S.current = hash.get('run');
if (hash.get('tab')) { S.tab = hash.get('tab'); S.panel = true; }
if (hash.get('ticket')) { S.ticket = hash.get('ticket'); S.tab = 'ticket'; S.panel = true; }
if (hash.get('file')) openFile(hash.get('file'));
if (hash.get('open')) setTimeout(() => (hash.get('open') === 'workspace' ? openWorkspace() : openHarnesses()), 600);

// ---------- resizable sections ----------
const LAYOUT_KEY = 'ratchet.org.layout';
const layout = (() => { try { return JSON.parse(localStorage.getItem(LAYOUT_KEY) || '{}'); } catch { return {}; } })();
function applyLayout() {
  const st = document.documentElement.style;
  for (const k of ['wl', 'wr', 'hf']) { if (layout[k]) st.setProperty(`--${k}`, `${layout[k]}px`); else st.removeProperty(`--${k}`); }
}
function clampLayout(k, v) {
  const W = window.innerWidth; const left = $('.left').getBoundingClientRect();
  if (k === 'wl') return Math.max(200, Math.min(v, W - (S.panel ? (layout.wr ?? $('.right').offsetWidth) : 0) - 420));
  if (k === 'wr') return Math.max(280, Math.min(v, W - (layout.wl ?? left.width) - 380));
  return Math.max(38, Math.min(v, left.height - 7 - 90));
}
function initLayout() {
  applyLayout();
  for (const g of document.querySelectorAll('.gutter')) {
    const k = g.dataset.g; const vertical = g.classList.contains('v');
    const set = (v) => { layout[k] = Math.round(clampLayout(k, v)); applyLayout(); };
    const save = () => localStorage.setItem(LAYOUT_KEY, JSON.stringify(layout));
    g.addEventListener('pointerdown', (ev) => {
      ev.preventDefault(); g.setPointerCapture(ev.pointerId); g.classList.add('drag'); document.body.classList.add('resizing', vertical ? 'v' : 'h');
      const left = $('.left').getBoundingClientRect(); const app = $('#app').getBoundingClientRect();
      const move = (m) => {
        if (k === 'wl') set(m.clientX - app.left);
        else if (k === 'wr') set(app.right - m.clientX);
        else set(left.bottom - m.clientY - 3);
      };
      const up = () => { g.classList.remove('drag'); document.body.classList.remove('resizing', 'v', 'h'); g.removeEventListener('pointermove', move); save(); };
      g.addEventListener('pointermove', move); g.addEventListener('pointerup', up, { once: true }); g.addEventListener('pointercancel', up, { once: true });
    });
    g.addEventListener('dblclick', () => { delete layout[k]; applyLayout(); save(); });
    g.addEventListener('keydown', (ev) => {
      const cur = layout[k] ?? (k === 'wl' ? $('.left').offsetWidth : k === 'wr' ? $('.right').offsetWidth : $('.files').offsetHeight);
      const step = ev.shiftKey ? 64 : 16;
      const dir = { ArrowLeft: k === 'wr' ? 1 : -1, ArrowRight: k === 'wr' ? -1 : 1, ArrowUp: k === 'hf' ? 1 : -1, ArrowDown: k === 'hf' ? -1 : 1 }[ev.key];
      if (!dir || (vertical !== (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight'))) return;
      ev.preventDefault(); set(cur + dir * step); save();
    });
  }
  window.addEventListener('resize', () => { for (const k of Object.keys(layout)) layout[k] = Math.round(clampLayout(k, layout[k])); applyLayout(); });
}

// ---------- dialogs ----------
function dialog(kind, title, build) {
  closeDialog();
  const ov = h('div', 'overlay'); const d = h('div', 'dialog'); d.setAttribute('role', 'dialog'); d.setAttribute('aria-label', title);
  ov.append(d); document.body.append(ov);
  const close = h('button', 'icon', '×'); close.type = 'button'; close.setAttribute('aria-label', 'Close'); close.onclick = closeDialog;
  const state = { kind, el: ov, d, render: () => { d.innerHTML = ''; const head = h('header', '', `<h3>${esc(title)}</h3>`); head.append(close); d.append(head); build(d, state); } };
  S.dialog = state; state.render();
  ov.addEventListener('pointerdown', (e) => { if (e.target === ov) closeDialog(); });
  return state;
}
function closeDialog() { S.dialog?.el.remove(); S.dialog = null; }
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && S.dialog) { e.stopPropagation(); closeDialog(); } }, true);
const cmd = (line) => call('POST', '/api/cmd', { line });

// ---------- workspace picker ----------
function openWorkspace() {
  const st = { path: S.settings.dir, data: null, err: null };
  const load = async (p) => {
    try { const r = await fetch(`/api/ls?path=${encodeURIComponent(p)}&t=${encodeURIComponent(token)}`); const j = await r.json(); if (!r.ok) throw new Error(j.error || 'cannot open'); st.data = j; st.path = j.path; st.err = null; }
    catch (e) { st.err = e.message; }
    S.dialog?.kind === 'workspace' && S.dialog.render();
  };
  const choose = async (p) => {
    try { await cmd(`dir ${p}`); select(null); closeDialog(); $('#input').focus(); } catch (e) { toast(e.message); }
  };
  dialog('workspace', 'Workspace folder', (d) => {
    const bar = h('div', 'path'); const inp = h('input'); inp.value = st.path; inp.spellcheck = false; inp.setAttribute('aria-label', 'Folder path');
    inp.onkeydown = (e) => { if (e.key === 'Enter') { e.preventDefault(); load(inp.value.trim()); } };
    const up = h('button', 'btn', '↑'); up.type = 'button'; up.title = 'Parent folder'; up.onclick = () => st.data && load(st.data.parent);
    const go = h('button', 'btn', 'Go'); go.type = 'button'; go.onclick = () => load(inp.value.trim());
    bar.append(up, inp, go); d.append(bar);
    const list = h('div', 'list');
    if (st.err) list.append(h('div', 'empty', esc(st.err)));
    const recent = (S.settings.recent ?? []).filter((r) => r !== S.settings.dir);
    if (recent.length && st.path === S.settings.dir) {
      list.append(h('div', 'sect', 'Recent'));
      for (const r of recent) { const b = h('button', 'item', `<span class="ic" style="color:var(--text-3)">${ICON.folder}</span><span class="mono">${esc(r)}</span>`); b.type = 'button'; b.onclick = () => choose(r); list.append(b); }
    }
    if (st.data) {
      list.append(h('div', 'sect', st.data.dirs.length ? 'Folders' : 'No folders here'));
      for (const name of st.data.dirs) {
        const tags = st.data.meta?.[name] ?? [];
        const b = h('button', 'item', `<span class="ic" style="color:var(--text-3)">${ICON.folder}</span><span>${esc(name)}</span><span class="tag">${esc(tags.join(' · '))}</span>`);
        b.type = 'button'; b.onclick = () => load(`${st.data.path.replace(/\/$/, '')}/${name}`); b.ondblclick = () => choose(`${st.data.path.replace(/\/$/, '')}/${name}`);
        list.append(b);
      }
    } else if (!st.err) list.append(h('div', 'empty', 'Loading…'));
    d.append(list);
    const foot = h('footer', ''); const note = h('span', 'note', st.path === S.settings.dir ? 'Current workspace' : 'Click a folder to open it, double-click to use it');
    const mk = h('button', 'ghost', 'New folder…'); mk.type = 'button';
    mk.onclick = async () => { const name = prompt('New folder name'); if (!name?.trim()) return; try { await cmd(`dir mk ${st.path.replace(/\/$/, '')}/${name.trim()}`); closeDialog(); } catch (e) { toast(e.message); } };
    const use = h('button', 'primary', 'Use this folder'); use.type = 'button'; use.onclick = () => choose(st.path);
    foot.append(note, mk, use); d.append(foot);
    requestAnimationFrame(() => list.querySelector('.item')?.scrollIntoView({ block: 'nearest' }));
  });
  load(st.path);
}

// ---------- harnesses: detect, connect, sign in ----------
const HLABEL = { claude: 'Claude Code', codex: 'Codex', antigravity: 'Antigravity', opencode: 'OpenCode', gemini: 'Gemini CLI' };
const home = (p) => (p && S.home ? p.replace(S.home, '~') : p);
function acctState(a) {
  if (a.checking) return ['Checking…', ''];
  if (a.limitedUntil > Date.now()) return [`Limited until ${clock(a.limitedUntil)}`, 'warn'];
  if (a.authed === false) return [a.api ? a.authMessage ?? 'Key not accepted' : 'Signed out', 'bad'];
  if (a.api && !a.model) return ['Choose a default model', 'warn'];
  if (a.api && a.authed === true) return ['Ready', 'ok'];
  if (a.authed === true) return [a.email ? `Signed in · ${a.email}` : 'Signed in', 'ok'];
  return [a.authMessage ?? 'Not checked', ''];
}
function accountRows(box, { compact = false } = {}) {
  const accts = [...S.accounts.values()].sort((x, y) => x.harness.localeCompare(y.harness) || x.id.localeCompare(y.id, undefined, { numeric: true }));
  if (!accts.length) box.append(h('div', 'empty', 'No accounts yet.'));
  let group = null;
  for (const a of accts) {
    if (a.harness !== group) {
      group = a.harness;
      const mine = accts.filter((x) => x.harness === group);
      const on = mine.filter((x) => x.enabled !== false && x.authed !== false).length;
      const busy = mine.reduce((n, x) => n + (x.load || 0), 0);
      const hot = mine.filter((x) => x.quota?.used >= 0.9 || (x.status === 'limited' && x.limitedUntil > Date.now())).length;
      box.append(h('div', 'hgroup', `<b>${esc(HLABEL[group] ?? group)}</b><span>${on} of ${mine.length} ready${busy ? ` · ${busy} running` : ''}${hot ? ` · ${hot} near or at limit` : ''}</span>`));
    }
    const row = h('div', `arow${a.enabled === false ? ' off' : ''}`);
    const sw = h('button', 'sw'); sw.type = 'button'; sw.setAttribute('role', 'switch'); sw.setAttribute('aria-checked', String(a.enabled !== false)); sw.title = a.enabled !== false ? 'In use: click to keep work off it' : 'Not in use: click to use it';
    sw.onclick = () => cmd(`account ${a.enabled !== false ? 'disable' : 'enable'} ${a.id}`).catch((e) => toast(e.message));
    const [state, cls] = acctState(a);
    const who = h('div', 'who2', `<span class="acct" style="--c:${HCOLOR(a.harness)}">${esc(a.id)}</span>${a.label && a.label !== a.harness ? ` <span class="note">${esc(a.label)}</span>` : ''}<small><span class="st ${cls}">${esc(state)}</span> · ${esc(a.api ? `${a.baseUrl.replace(/^https?:\/\//, '')}${a.model ? ` · ${a.model}` : ''}` : home(a.configDir) || 'default login')}</small>`);
    const ops = h('div', 'ops');
    const mk = (label, fn, cls2 = '') => { const b = h('button', cls2, label); b.type = 'button'; b.onclick = fn; ops.append(b); return b; };
    if (['claude', 'codex', 'antigravity'].includes(a.harness) && a.configDir) mk('Sign in', () => { S.logins[a.id] = { text: '', url: null, done: false }; call('POST', '/api/login', { id: a.id }).catch((e) => toast(e.message)); S.dialog?.render(); schedule(); });
    if (a.api) mk('Edit', () => openEndpoint(a));
    if (a.api || ['claude', 'codex'].includes(a.harness)) mk('Check', () => cmd(`account probe ${a.id}`).catch((e) => toast(e.message))).disabled = !!a.checking;
    // two clicks instead of confirm(): some embedded browsers block native dialogs, which made Remove do nothing
    if (!compact) { const rm = mk('Remove', () => {
      if (rm.dataset.arm) { rm.disabled = true; rm.textContent = 'Removing…'; cmd(`account rm ${a.id}`).catch((e) => { toast(e.message); rm.disabled = false; }); return; }
      rm.dataset.arm = '1'; rm.textContent = 'Confirm remove'; rm.title = a.api ? 'Its key is deleted too' : 'Its login folder is left on disk';
      setTimeout(() => { if (rm.isConnected && !rm.disabled) { delete rm.dataset.arm; rm.textContent = 'Remove'; } }, 4000);
    }, 'danger'); }
    const q = a.quota;
    const meter = h('div', 'ameter');
    if (q?.windows?.length) for (const x of q.windows.slice(0, compact ? 2 : 4)) {
      const pct = Math.max(0, Math.min(100, Math.round(x.used * 100)));
      meter.append(h('div', `ubar${pct >= 90 ? ' hot' : pct >= 70 ? ' warm' : ''}`, `<span class="nm">${esc(x.name.replace(/_/g, ' '))}</span><span class="utr"><i style="width:${pct}%"></i></span><span class="pc">${pct}%</span><span class="rs">${x.resetsAt ? inTime(x.resetsAt) : ''}</span>`));
    } else if (q?.free) meter.append(h('div', 'unote', `free models · ${fmtTok(q.tokens)} tokens so far`));
    else meter.append(h('div', 'unote', a.api ? 'billed by the provider' : a.harness === 'claude' ? 'quota shows after its next call' : 'no quota reading yet'));
    const extra = [a.usage?.tokens ? `${fmtTok(a.usage.tokens)} tokens this session${a.usage.cost ? ` · $${a.usage.cost.toFixed(2)}` : ''}` : '', a.slotCap ? `runs at most ${a.slotCap} at once for now` : '', a.badModels?.length ? `rejected: ${a.badModels.map((m) => m || 'its default model').join(', ')}` : ''].filter(Boolean);
    if (extra.length) meter.append(h('div', 'unote', esc(extra.join(' · '))));
    who.append(meter);
    row.append(sw, who, ops);
    const L = S.logins[a.id];
    if (L && !(L.done && L.ok)) {
      const lg = h('div', 'login');
      if (L.url) lg.append(h('div', '', `<a href="${esc(L.url)}" target="_blank" rel="noopener noreferrer">Open the sign-in page ↗</a>`));
      if (L.text) lg.append(h('div', 'log', esc(L.text.trim().split('\n').slice(-6).join('\n'))));
      if (!L.done && a.harness === 'claude') {
        const r2 = h('div', 'row2'); const code = h('input'); code.placeholder = 'Paste the code from the browser';
        code.value = L.code ?? ''; code.oninput = () => { L.code = code.value; };
        const send = h('button', 'btn', 'Send'); send.type = 'button';
        send.onclick = () => { if (code.value.trim()) call('POST', '/api/login/input', { id: a.id, text: code.value.trim() }).catch((e) => toast(e.message)); };
        code.onkeydown = (e) => { if (e.key === 'Enter') send.onclick(); };
        r2.append(code, send); lg.append(r2);
      }
      if (L.done && !L.ok) lg.append(h('div', 'note', 'Sign-in did not finish. Try again, or sign in from a terminal.'));
      row.append(lg);
    }
    box.append(row);
  }
}
async function openHarnesses() {
  const st = { cands: null, picked: new Set(), err: null, busy: false };
  const load = async () => {
    try {
      const j = await call('GET', '/api/harnesses/detect');
      st.cands = j.candidates; st.harnesses = j.harnesses; S.home = j.home;
      st.picked = new Set(j.candidates.filter((c) => !c.account && c.signedIn !== false).map(key));
    } catch (e) { st.err = e.message; }
    S.dialog?.kind === 'harness' && S.dialog.render();
  };
  const key = (c) => `${c.harness}|${c.configDir ?? ''}`;
  dialog('harness', 'Harnesses and accounts', (d) => {
    const list = h('div', 'list');
    list.append(h('div', 'sect', 'Found on this machine'));
    if (st.err) list.append(h('div', 'empty', esc(st.err)));
    else if (!st.cands) list.append(h('div', 'empty', 'Looking for Claude Code, Codex, Antigravity, OpenCode and Gemini logins…'));
    else if (!st.cands.length) list.append(h('div', 'empty', S.settings.mock ? 'Detection is off with mock agents.' : 'No harness CLIs found. Install one, or add a fresh account below.'));
    for (const c of st.cands ?? []) {
      const on = st.picked.has(key(c));
      const b = h('button', `item cand${c.account ? ' done' : ''}`, `<span class="cb" aria-hidden="true">${c.account ? '✓' : on ? '✓' : ''}</span><span class="acct" style="--c:${HCOLOR(c.harness)}">${esc(HLABEL[c.harness] ?? c.harness)}</span><span class="mono">${esc(c.via.join(', '))}${c.configDir ? ` → ${esc(home(c.configDir))}` : ''}</span><span class="tag">${c.account ? `added as ${esc(c.account)}` : c.signedIn ? 'signed in' : c.signedIn === false ? 'needs sign-in' : 'login unknown'}</span>`);
      b.type = 'button'; b.disabled = !!c.account; b.setAttribute('aria-pressed', String(on || !!c.account));
      b.onclick = () => { if (on) st.picked.delete(key(c)); else st.picked.add(key(c)); S.dialog.render(); };
      list.append(b);
    }
    list.append(h('div', 'sect', 'Connected accounts'));
    const accts = h('div', 'accts'); accountRows(accts); list.append(accts);
    const add = h('div', 'addacct', '<span>Add a fresh account</span>');
    const sel = h('select'); for (const hn of (st.harnesses ?? S.harnesses ?? ['claude', 'codex', 'antigravity'])) { const o = h('option', '', esc(HLABEL[hn] ?? hn)); o.value = hn; sel.append(o); }
    const go = h('button', 'btn', 'Create and sign in'); go.type = 'button';
    go.onclick = async () => {
      const before = new Set(S.accounts.keys());
      try { await cmd(`account add ${sel.value}`); } catch (e) { return toast(e.message); }
      setTimeout(() => { const id = [...S.accounts.keys()].find((k) => !before.has(k)); if (id && ['claude', 'codex', 'antigravity'].includes(sel.value)) { S.logins[id] = { text: '', url: null, done: false }; call('POST', '/api/login', { id }).catch(() => {}); } }, 300);
    };
    add.append(sel, go); list.append(add);
    const api = h('div', 'addacct', '<span>Use a model through an API</span>');
    const ab = h('button', 'btn', 'Add API endpoint'); ab.type = 'button'; ab.onclick = () => openEndpoint();
    api.append(h('span', 'note', 'OpenAI- or Anthropic-compatible, hosted or on this machine'), ab); list.append(api);
    d.append(list);
    const foot = h('footer', '');
    const n = st.picked.size;
    foot.append(h('span', 'note', 'Wrappers such as claude2 are read for the config folder they point at; each folder is its own account.'));
    const skip = h('button', 'ghost', 'Done'); skip.type = 'button'; skip.onclick = () => { localStorage.setItem('ratchet.org.setupSeen', sig(st.cands)); closeDialog(); };
    const imp = h('button', 'primary', n ? `Connect ${n}` : 'Connect'); imp.type = 'button'; imp.disabled = !n || st.busy;
    imp.onclick = async () => {
      st.busy = true; S.dialog.render();
      try {
        const items = (st.cands ?? []).filter((c) => st.picked.has(key(c))).map((c) => ({ harness: c.harness, configDir: c.configDir }));
        const j = await call('POST', '/api/harnesses/import', { items });
        toast(`Connected ${j.added.length} account${j.added.length === 1 ? '' : 's'}`, false);
        await load();
      } catch (e) { toast(e.message); }
      st.busy = false; S.dialog?.render();
    };
    foot.append(skip, imp); d.append(foot);
  });
  load();
}
// ---------- models through an API: provider, key, model ----------
let presets = null;
async function openEndpoint(acct = null) {
  const st = { preset: acct ? null : 'openrouter', name: acct?.harness ?? '', url: acct?.baseUrl ?? '', api: acct?.api ?? 'openai', key: '', env: false, id: acct?.id ?? null, models: null, model: acct?.model ?? '', busy: false, err: null, note: null };
  try { presets ??= (await call('GET', '/api/harnesses/presets')).presets; } catch (e) { return toast(e.message); }
  if (acct) call('GET', `/api/models?harness=${encodeURIComponent(acct.harness)}`).then((j) => { st.models = j.models; fill($('#epmodels')); }).catch(() => {});
  const P = () => presets.find((p) => p.id === st.preset);
  const back = () => openHarnesses();
  const fill = (dl) => { if (!dl) return; dl.innerHTML = ''; for (const m of st.models ?? []) { const o = h('option'); o.value = m.id; if (m.label !== m.id) o.label = m.label; dl.append(o); } };
  const connectIt = async () => {
    st.busy = true; st.err = null; S.dialog.render();
    const p = P();
    try {
      const j = await call('POST', '/api/harnesses/endpoint', { id: st.id ?? undefined, name: p?.id ?? st.name.trim().toLowerCase(), baseUrl: (p ? p.baseUrl : st.url.trim()) || undefined, api: p?.api ?? st.api, key: st.key.trim() || undefined, keyEnv: st.env && p?.keyEnv ? p.keyEnv : undefined });
      st.id = j.id; st.name = j.harness; st.key = ''; st.models = j.models; S.models?.delete(j.harness); st.model ||= j.model ?? '';
      if (j.ok === false) st.err = j.message; else { st.done = true; st.note = j.message ?? (j.models.length ? `Connected. ${j.models.length} model${j.models.length === 1 ? '' : 's'} available.` : 'Connected.'); }
    } catch (e) { st.err = e.message; }
    st.busy = false; if (S.dialog?.kind === 'endpoint') S.dialog.render();
  };
  const finish = async () => {
    const m = st.model.trim(); if (!m) { st.err = 'Choose the model it should run.'; return S.dialog.render(); }
    try { await call('POST', '/api/account/model', { id: st.id, model: m }); } catch (e) { st.err = e.message; return S.dialog.render(); }
    toast(`${st.name} runs ${m}. Give it a role under Team.`, false); back();
  };
  dialog('endpoint', acct ? `Edit ${acct.id}` : 'Add an API endpoint', (d) => {
    const f = h('form', 'epform'); f.autocomplete = 'off';
    const field = (label, el, hint) => { const l = h('label', 'epf', `<span>${esc(label)}</span>`); l.append(el); if (hint) l.append(h('small', '', esc(hint))); f.append(l); return el; };
    const input = (k, ph, type = 'text') => { const i = h('input'); i.type = type; i.value = st[k]; i.placeholder = ph; i.spellcheck = false; i.autocomplete = type === 'password' ? 'new-password' : 'off'; i.oninput = () => { st[k] = i.value; }; return i; };
    const connected = !!st.done;
    const p = P();
    if (!connected) {
      if (!acct && !st.id) {
        const sel = h('select');
        for (const x of [...presets, { id: '', label: 'Another URL' }]) { const o = h('option', '', esc(x.label)); o.value = x.id; o.selected = (st.preset ?? '') === x.id; sel.append(o); }
        sel.onchange = () => { st.preset = sel.value || null; st.env = false; st.err = null; S.dialog.render(); };
        field('Provider', sel);
      }
      if (p) f.append(h('p', 'note mono', esc(p.baseUrl)));
      else {
        if (!st.id) field('Name', input('name', 'my-models'), 'Short name used for roles, for example my-models');
        field('Base URL', input('url', 'https://api.example.com/v1'), 'Plain http works for this machine and private networks only');
        const api = h('select'); for (const [v, t] of [['openai', 'OpenAI-compatible (chat completions)'], ['anthropic', 'Anthropic-compatible (messages)']]) { const o = h('option', '', t); o.value = v; o.selected = st.api === v; api.append(o); }
        api.onchange = () => { st.api = api.value; }; field('API style', api);
      }
      if (p?.envSet) { const l = h('label', 'epck'); const ck = h('input'); ck.type = 'checkbox'; ck.checked = st.env; ck.onchange = () => { st.env = ck.checked; S.dialog.render(); }; l.append(ck, h('span', '', `Use the key in <code>${esc(p.keyEnv)}</code>`)); f.append(l); }
      if (!p?.local && !st.env) field('API key', input('key', acct?.hasKey ? 'Leave empty to keep the current key' : p ? 'Paste the key' : 'Empty if it needs none', 'password'), 'Kept on this machine in a file only you can read');
    }
    if (connected || acct) {
      const inp = input('model', 'Model name'); inp.setAttribute('list', 'epmodels');
      const dl = h('datalist'); dl.id = 'epmodels'; fill(dl);
      field('Default model', inp, st.models?.length ? 'Type to search. A role can use another one, set under Team.' : 'This endpoint lists no models; type the name it expects.'); f.append(dl);
    }
    if (st.err) { const e = h('p', 'eperr', esc(st.err)); e.setAttribute('role', 'alert'); f.append(e); } else if (st.note) f.append(h('p', 'epok', esc(st.note)));
    d.append(f);
    const foot = h('footer', ''); const cancel = h('button', 'ghost', 'Back'); cancel.type = 'button'; cancel.onclick = back;
    const go = h('button', 'primary', st.busy ? 'Connecting…' : connected ? 'Use this model' : acct ? 'Save' : 'Connect'); go.type = 'button'; go.disabled = st.busy;
    const act = async () => {
      if (connected) return finish();
      if (!acct) return connectIt();
      if (st.key.trim() || st.url.trim() !== acct.baseUrl || st.api !== acct.api) { await connectIt(); if (st.err) return; }
      finish();
    };
    go.onclick = act; f.onsubmit = (e) => { e.preventDefault(); if (!st.busy) act(); };
    foot.append(h('span', 'note', ''), cancel, go); d.append(foot);
  });
}
const sig = (cands) => (cands ?? []).filter((c) => !c.account).map((c) => `${c.harness}|${c.configDir ?? ''}`).sort().join(',');
async function firstRunSetup() {
  if (S.settings.mock) return;
  try {
    const j = await call('GET', '/api/harnesses/detect');
    S.home = j.home;
    const fresh = sig(j.candidates);
    // open setup when nothing is connected, or when new logins appeared since you last closed it
    if (!S.accounts.size || (fresh && fresh !== localStorage.getItem('ratchet.org.setupSeen'))) openHarnesses();
  } catch { /* offline */ }
}

// start up last, once every function and constant above exists
connect(); loadRoster(); loadDir(''); initLayout();

$('#input').addEventListener('input', () => sendMode());

// times and activity dots move every second, without redrawing the page
setInterval(() => {
  const now = Date.now();
  for (const el of document.querySelectorAll('[data-since]')) { const t = Number(el.dataset.since); if (t) el.textContent = dur(now - t); }
  for (const el of document.querySelectorAll('.act[data-act]')) {
    const q = now - Number(el.dataset.act);
    el.className = `act ${q < 60000 ? 'on' : q < 300000 ? 'idle' : 'quiet'}`;
    el.title = q < 60000 ? 'active in the last minute' : `last activity ${dur(q)} ago${q >= 300000 ? ' (it may be waiting on a long command, or stuck: open it to see, Hand over if stuck)' : ''}`;
  }
}, 1000);
