import { spawn } from 'node:child_process';
import { readdirSync, readFileSync, statSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { randomUUID } from 'node:crypto';

export const LIMIT_RE = /(usage limit|(?:hit|reached) your (?:weekly |daily |session )?limit|limit reached|rate.?limit|quota|exceeded your|too many requests|\b429\b|credit balance|try again (?:in|at|later))/i;

/** Best-effort parse of "resets at 3pm" / "try again in 2 hours" into epoch ms. */
export function parseReset(text, now = Date.now()) {
  const rel = /(?:in|after)\s+(\d+)\s*(hour|hr|minute|min|day)s?/i.exec(text);
  if (rel) {
    const unit = rel[2].toLowerCase();
    const ms = unit.startsWith('d') ? 864e5 : unit.startsWith('h') ? 36e5 : 6e4;
    return now + Number(rel[1]) * ms;
  }
  // Provider reset messages can include a calendar date and an IANA time zone.
  const dated = /(?:resets?|reset)\s+(?:on\s+|at\s+)?(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{1,2}),?\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)(?:\s*\(([^)]+)\))?/i.exec(text);
  if (dated) {
    const month = ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'].indexOf(dated[1].toLowerCase());
    const day = Number(dated[2]); const hour = Number(dated[3]) % 12 + (dated[5].toLowerCase() === 'pm' ? 12 : 0); const minute = Number(dated[4] || 0);
    const zone = dated[6] || Intl.DateTimeFormat().resolvedOptions().timeZone;
    try {
      const fmt = new Intl.DateTimeFormat('en-US', { timeZone: zone, year: 'numeric', month: 'numeric', day: 'numeric', hour: 'numeric', minute: 'numeric', hourCycle: 'h23' });
      const parts = (time) => Object.fromEntries(fmt.formatToParts(time).filter((p) => p.type !== 'literal').map((p) => [p.type, Number(p.value)]));
      let year = parts(now).year;
      const convert = (y) => { const desired = Date.UTC(y, month, day, hour, minute); let guess = desired; for (let i = 0; i < 3; i++) { const p = parts(guess); guess += desired - Date.UTC(p.year, p.month - 1, p.day, p.hour, p.minute); } return guess; };
      let reset = convert(year); if (reset <= now) reset = convert(++year);
      return reset;
    } catch { /* Fall through to the generic time parser. */ }
  }
  const abs = /(\d{1,2})(?::(\d{2}))?\s*(am|pm)/i.exec(text);
  if (abs) {
    let h = Number(abs[1]) % 12;
    if (abs[3].toLowerCase() === 'pm') h += 12;
    const d = new Date(now);
    d.setHours(h, Number(abs[2] ?? 0), 0, 0);
    if (d.getTime() <= now) d.setDate(d.getDate() + 1);
    return d.getTime();
  }
  return now + 30 * 60 * 1000;
}

/**
 * Quota as {windows: [{name, used (0..1), resetsAt (ms)}], used (the fullest window), resetAt (that window's reset), blocked}.
 * Claude Code reports it on every call (rate_limit_event); Codex writes it to its session logs.
 */
export function claudeQuota(info) {
  const windows = Object.entries(info.unifiedWindows ?? {}).map(([name, w]) => ({ name, used: Number(w.utilization) || 0, resetsAt: (Number(w.resetsAt) || 0) * 1000, blocked: w.status === 'rejected' }));
  if (!windows.length && info.rateLimitType) windows.push({ name: info.rateLimitType, used: info.status === 'rejected' ? 1 : 0, resetsAt: (Number(info.resetsAt) || 0) * 1000, blocked: info.status === 'rejected' });
  return summarise(windows, info.status === 'rejected');
}
export function codexQuota(home) {
  try {
    const base = join(home, 'sessions');
    // newest rollout files: sessions/YYYY/MM/DD/rollout-*.jsonl; the latest one that carries rate limits wins
    const days = [];
    for (const y of readdirSync(base).filter((x) => /^\d+$/.test(x)).sort().slice(-2)) for (const m of readdirSync(join(base, y)).filter((x) => /^\d+$/.test(x)).sort().slice(-2)) for (const d of readdirSync(join(base, y, m)).filter((x) => /^\d+$/.test(x)).sort().slice(-2)) days.push(join(base, y, m, d));
    const files = days.slice(-3).flatMap((d) => readdirSync(d).filter((f) => f.endsWith('.jsonl')).map((f) => join(d, f))).map((f) => [f, statSync(f).mtimeMs]).sort((a, b) => b[1] - a[1]).slice(0, 6);
    let rl = null;
    for (const [f, mt] of files) {
      if (Date.now() - mt > 12 * 3600_000) break;
      const text = readFileSync(f, 'utf8');
      const at = text.lastIndexOf('"rate_limits":');
      if (at < 0) continue;
      const line = text.slice(text.lastIndexOf('\n', at) + 1, (text.indexOf('\n', at) + 1 || text.length + 1) - 1);
      const find = (o) => (o && typeof o === 'object' ? (o.rate_limits ?? Object.values(o).map(find).find(Boolean)) : null);
      try { rl = find(JSON.parse(line)); } catch { rl = null; }
      if (rl) break;
    }
    if (!rl) return null;
    const win = (w, name) => w && { name, used: (Number(w.used_percent) || 0) / 100, resetsAt: (Number(w.resets_at) || 0) * 1000, blocked: Number(w.used_percent) >= 100 };
    return summarise([win(rl.primary, `${Math.round((rl.primary?.window_minutes ?? 300) / 60)}h`), win(rl.secondary, 'weekly')].filter(Boolean), false);
  } catch { return null; }
}
function summarise(windows, blocked) {
  if (!windows.length) return null;
  const top = windows.reduce((a, b) => (b.used > a.used ? b : a));
  const hard = windows.find((w) => w.blocked);
  return { windows, used: top.used, resetAt: (hard ?? top).resetsAt, blocked: blocked || !!hard, t: Date.now() };
}

const short = (s, n = 200) => (s.length > n ? `${s.slice(0, n)}…` : s);

/** Paths inside the workspace, relative to it. */
const relPath = (p, cwd) => (cwd && String(p).startsWith(`${cwd}/`) ? String(p).slice(cwd.length + 1) : String(p));

/**
 * A shell command as you would have typed it: no `/bin/bash -lc "…"` wrapper, no leading `cd <workspace> &&`,
 * workspace paths relative. Kept whole (up to 2000 characters) so the agent panel can show all of it.
 */
export function tidyCmd(cmd, cwd) {
  let c = String(cmd ?? '').trim();
  const w = /^(?:\/(?:usr\/)?bin\/)?(?:ba|z)?sh\s+-l?c\s+([\s\S]+)$/.exec(c);
  if (w) {
    let inner = w[1].trim();
    if (inner.startsWith('"') && inner.endsWith('"')) inner = inner.slice(1, -1).replace(/\\(["\\$`])/g, '$1');
    else if (inner.startsWith("'") && inner.endsWith("'")) inner = inner.slice(1, -1).replace(/'\\''/g, "'");
    c = inner;
  }
  if (cwd) {
    const esc = cwd.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    c = c.replace(new RegExp(`^cd\\s+["']?${esc}["']?\\s*(?:&&|;)\\s*`), '');
    c = c.split(`${cwd}/`).join('').split(cwd).join('.');
  }
  return short(c, 2000);
}

/** A tool call in a few words: what it did, to what. */
export function toolLine(name, input, cwd) {
  const i = input ?? {};
  const n = String(name);
  if (n === 'Bash') return tidyCmd(i.command, cwd);
  if (['Read', 'Write', 'Edit', 'MultiEdit', 'NotebookEdit'].includes(n)) return `${n} ${relPath(i.file_path ?? i.notebook_path ?? i.path ?? '', cwd)}`;
  if (n === 'Grep') return `Grep ${JSON.stringify(i.pattern ?? '')}${i.path ? ` in ${relPath(i.path, cwd)}` : ''}`;
  if (n === 'Glob') return `Glob ${i.pattern ?? ''}`;
  if (n === 'WebFetch') return `Fetch ${i.url ?? ''}`;
  if (n === 'WebSearch') return `Search ${JSON.stringify(i.query ?? '')}`;
  if (n === 'Task' || n === 'Agent') return `Subagent: ${i.description ?? i.prompt ?? ''}`;
  if (n === 'TodoWrite') return `Plan: ${(i.todos ?? []).map((t) => `${t.status === 'completed' ? '✓' : '·'} ${t.content}`).join(' ')}`;
  const mcp = /^mcp__(.+?)__(.+)$/.exec(n);
  const v = i.command ?? i.file_path ?? i.path ?? i.pattern ?? i.query ?? i.url ?? i.description ?? '';
  return short(`${mcp ? `${mcp[1].replace(/[-_]/g, ' ')}: ${mcp[2].replace(/_/g, ' ')}` : n} ${relPath(String(v).replace(/\s+/g, ' '), cwd)}`.trim(), 600);
}

/**
 * Plain-text output arrives a line at a time; the log wants paragraphs. Lines are gathered until a blank line,
 * the end of a fenced block, or a second of quiet, and each paragraph is one entry (a code block stays whole).
 */
function paragraphs(onPara) {
  let buf = []; let fence = false; let timer = null;
  const flush = () => { clearTimeout(timer); timer = null; const t = buf.join('\n').trim(); buf = []; if (t) onPara(t); };
  const line = (l) => {
    if (/^\s*```/.test(l)) { fence = !fence; buf.push(l); if (!fence) flush(); return; }
    if (!fence && !l.trim()) { flush(); return; }
    buf.push(l);
    clearTimeout(timer); timer = setTimeout(flush, 1000);
  };
  return { line, flush };
}

function lineSplitter(onLine) {
  let buf = '';
  return (chunk) => {
    buf += chunk;
    let i;
    while ((i = buf.indexOf('\n')) >= 0) { onLine(buf.slice(0, i)); buf = buf.slice(i + 1); }
  };
}

/**
 * Run one agent turn on a real CLI. Resolves {ok, text, limited, resetAt, error}.
 * onLog({kind:'text'|'tool'|'err'|'sys', text})
 */
/**
 * Every process an agent starts, at any depth (its shell commands, test runs, builds, servers), inherits a tag in its
 * environment. Stopping the agent kills all of them, not just the CLI on top: SIGTERM, then SIGKILL after 3 s.
 */
export function reap(tag) {
  if (!existsSync('/proc/self/environ')) return 0; // without /proc only the CLI itself is stopped
  const needle = `RATCHET_AGENT=${tag}\0`;
  const found = [];
  for (const d of readdirSync('/proc')) {
    if (!/^\d+$/.test(d) || Number(d) === process.pid) continue;
    try { if (readFileSync(`/proc/${d}/environ`, 'latin1').includes(needle)) found.push(Number(d)); } catch { /* gone, or not ours */ }
  }
  for (const pid of found) { try { process.kill(pid, 'SIGTERM'); } catch { /* gone */ } }
  if (found.length) setTimeout(() => { for (const pid of found) { try { process.kill(pid, 'SIGKILL'); } catch { /* gone */ } } }, 3000).unref?.();
  return found.length;
}

export function runCli(opts) {
  const tag = randomUUID();
  const stop = () => reap(tag);
  opts.signal?.addEventListener('abort', stop, { once: true });
  return runTagged({ ...opts, env: { ...opts.env, RATCHET_AGENT: tag } }).finally(() => opts.signal?.removeEventListener('abort', stop));
}

function runTagged({ harness, account, env, cwd, prompt, mode, onLog, signal, addDirs = [] }) {
  // a model behind an API: Ratchet runs the agent loop itself
  if (account?.api) return import('./endpoints.mjs').then((m) => m.runEndpoint({ account, env, cwd, prompt, mode, onLog, signal, addDirs }));
  if (harness === 'codex') return runCodexSdk({ env, cwd, prompt, mode, onLog, signal, model: account?.model, effort: account?.effort, addDirs });
  if (TEXT[harness]) return runText(harness, { env, cwd, prompt, mode, onLog, signal, bin: account?.bin, model: account?.model });
  const cmd = account?.bin || 'claude';
  // agents start without the user's MCP servers: each would be another process per agent, for tools the work does not need
  const args = ['-p', '--output-format', 'stream-json', '--verbose', '--strict-mcp-config', ...(account?.model ? ['--model', account.model] : []), ...(account?.effort ? ['--effort', account.effort] : []),
    ...addDirs.flatMap((d) => ['--add-dir', d]),
    ...(mode === 'yolo' ? ['--dangerously-skip-permissions'] : ['--permission-mode', 'acceptEdits', '--allowedTools', 'Read Write Edit Glob Grep WebSearch WebFetch Bash Task'])];

  return new Promise((resolve) => {
    const childEnv = mergeEnv(env);
    delete childEnv.CLAUDECODE;
    delete childEnv.CLAUDE_CODE_ENTRYPOINT;
    const p = spawn(cmd, args, { cwd, env: childEnv, stdio: ['pipe', 'pipe', 'pipe'], signal });
    let final = '';
    let lastText = '';
    let errText = '';
    let isError = false;
    let usage = null; let lastMsgId = null;
    let quota = null;

    p.on('error', (e) => resolve({ ok: false, text: '', error: `spawn ${cmd}: ${e.message}`, limited: false }));
    p.stdin.on('error', () => {});
    p.stdin.end(prompt);

    p.stdout.setEncoding('utf8');
    p.stdout.on('data', lineSplitter((line) => {
      if (!line.trim()) return;
      let ev;
      try { ev = JSON.parse(line); } catch { onLog({ kind: 'sys', text: short(line) }); return; }
      {
        if (ev.type === 'assistant') {
          const u = ev.message?.usage;
          if (u && ev.message?.id !== lastMsgId) { lastMsgId = ev.message?.id; onLog({ kind: 'tokens', n: (u.input_tokens ?? 0) + (u.cache_creation_input_tokens ?? 0) + (u.output_tokens ?? 0) }); }
          for (const b of ev.message?.content ?? []) {
            if (b.type === 'text' && b.text?.trim()) { lastText = b.text; onLog({ kind: 'text', text: short(b.text.trim(), 4000) }); }
            else if (b.type === 'tool_use') { onLog({ kind: 'tool', text: toolLine(b.name, b.input, cwd) }); onLog({ kind: 'busy', on: true, id: b.id }); }
          }
        } else if (ev.type === 'user') {
          for (const b of ev.message?.content ?? []) if (b?.type === 'tool_result') onLog({ kind: 'busy', on: false, id: b.tool_use_id });
        } else if (ev.type === 'rate_limit_event' && ev.rate_limit_info) {
          quota = claudeQuota(ev.rate_limit_info);
        } else if (ev.type === 'result') {
          final = ev.result ?? lastText;
          isError = !!ev.is_error;
          if (ev.usage || ev.total_cost_usd != null) usage = { ...(ev.usage ?? {}), cost_usd: ev.total_cost_usd ?? 0 };
          if (isError) errText += `${ev.result ?? ''}\n`;
        }
      }
    }));

    p.stderr.setEncoding('utf8');
    p.stderr.on('data', (d) => { errText += d; });

    p.on('close', (code) => {
      const failed = code !== 0 || isError || (!final && !lastText);
      if (!failed) return resolve({ ok: true, text: final || lastText, usage, quota });
      const combined = `${errText}\n${final}`;
      const limited = LIMIT_RE.test(combined);
      resolve({ ok: false, usage, quota, text: final || lastText, limited, resetAt: limited ? (quota?.resetAt || parseReset(combined)) : 0, error: short(combined.trim() || `exit ${code}`, 500) });
    });
  });
}


/** Plain-text print-mode CLIs. `{prompt}` in args is replaced; envKey isolates an account's config dir (unverified for non-claude/codex). */
const BUILTIN_TEXT = {
  // auto mode allows shell commands, matching claude's Bash and codex's workspace-write sandbox
  antigravity: { cmd: 'agy', args: (p, yolo) => [...(yolo ? ['--dangerously-skip-permissions'] : ['--mode', 'accept-edits', '--settings', JSON.stringify({ permissions: { allow: ['command(*)'] } })]), `--print=${p}`] },
  gemini: { cmd: 'gemini', args: (p, yolo) => ['-p', p, ...(yolo ? ['--yolo'] : [])], envKey: 'GEMINI_CLI_HOME' },
  opencode: { cmd: 'opencode', args: (p) => ['run', p], envKey: 'XDG_CONFIG_HOME' },
};
function userHarnesses() {
  const f = join(process.env.RATCHET_HOME ?? join(homedir(), '.ratchet'), 'harnesses.json');
  if (!existsSync(f)) return {};
  try {
    return Object.fromEntries(Object.entries(JSON.parse(readFileSync(f, 'utf8'))).map(([k, d]) => [k, {
      cmd: d.cmd, envKey: d.envKey, args: (p, yolo) => [...d.args, ...(yolo ? d.yoloArgs ?? [] : [])].map((a) => a.replace('{prompt}', p)),
    }]));
  } catch { return {}; }
}
export const TEXT = { ...BUILTIN_TEXT, ...userHarnesses() };
/** process.env plus overrides; a null value removes the variable (used to hide the keyring from antigravity). */
export function mergeEnv(extra = {}) {
  const env = { ...process.env };
  for (const [k, v] of Object.entries(extra)) { if (v == null) delete env[k]; else env[k] = v; }
  return env;
}
export const HARNESSES = ['claude', 'codex', ...Object.keys(TEXT)];
export const ENV_KEY = { claude: 'CLAUDE_CONFIG_DIR', codex: 'CODEX_HOME', ...Object.fromEntries(Object.entries(TEXT).map(([k, d]) => [k, d.envKey])) };

function runText(name, { env, cwd, prompt, mode, onLog, signal, bin, model }) {
  const def = TEXT[name];
  let args = def.args(prompt, mode === 'yolo');
  // agy, gemini and opencode all take --model; opencode wants it after its subcommand
  if (model) args = name === 'opencode' ? [args[0], '--model', model, ...args.slice(1)] : ['--model', model, ...args];
  return new Promise((resolve) => {
    const p = spawn(bin || def.cmd, args, { cwd, env: mergeEnv(env), stdio: ['ignore', 'pipe', 'pipe'], signal });
    let out = ''; let err = '';
    p.on('error', (e) => resolve({ ok: false, text: '', error: `spawn ${def.cmd}: ${e.message}`, limited: false }));
    p.stdout.setEncoding('utf8');
    const para = paragraphs((t) => onLog({ kind: 'text', text: short(t, 4000) }));
    p.stdout.on('data', lineSplitter(para.line));
    p.on('close', () => para.flush());
    p.stdout.on('data', (d) => { out += d; });
    p.stderr.setEncoding('utf8');
    p.stderr.on('data', (d) => { err += d; });
    p.on('close', (code) => {
      if (code === 0 && out.trim()) return resolve({ ok: true, text: out });
      const combined = `${err}\n${out}`;
      const limited = LIMIT_RE.test(combined) || /capacity.?exhausted/i.test(combined);
      resolve({ ok: false, text: out, limited, resetAt: limited ? parseReset(combined) : 0, error: short(combined.trim() || `exit ${code}`, 500) });
    });
  });
}

/**
 * Every MCP server a Codex account would start (its config.toml and its plugins), switched off: a team of agents
 * each starting ten tool servers is most of the machine. Read once per account home, then cached.
 */
const NO_MCP = new Map();
export function codexNoMcp(env) {
  const home = env.CODEX_HOME ?? join(homedir(), '.codex');
  if (!NO_MCP.has(home)) {
    let names = [];
    try { names = [...readFileSync(join(home, 'config.toml'), 'utf8').matchAll(/^\[mcp_servers\.([\w-]+)\]\s*$/gm)].map((m) => m[1]); } catch { /* no config: nothing of the user's to switch off */ }
    // plugins bring servers of their own (a browser, computer use); off as one
    NO_MCP.set(home, [...new Set(names)].map((n) => `mcp_servers.${n}.enabled=false`).concat('features.plugins=false'));
  }
  return NO_MCP.get(home);
}

/** Codex via the official SDK (same engine Evidra uses). One thread per call. */
async function runCodexSdk({ env, cwd, prompt, mode, onLog, signal, model, effort, addDirs = [] }) {
  let final = ''; let errText = ''; let failed = false; let usage = null;
  try {
    const { Codex } = await import('@openai/codex-sdk');
    const childEnv = Object.fromEntries(Object.entries(mergeEnv(env)).filter(([, v]) => v != null));
    const codex = new Codex({ env: childEnv, configOverrides: codexNoMcp(childEnv) });
    const thread = codex.startThread({
      ...(model ? { model } : {}), ...(effort ? { modelReasoningEffort: effort } : {}), workingDirectory: cwd, ...(addDirs.length ? { additionalDirectories: addDirs } : {}), skipGitRepoCheck: true, approvalPolicy: 'never', networkAccessEnabled: true,
      sandboxMode: mode === 'yolo' ? 'danger-full-access' : 'workspace-write',
    });
    const { events } = await thread.runStreamed(prompt, { signal });
    for await (const ev of events) {
      const it = ev.item;
      if (ev.type === 'item.started' && it?.type === 'command_execution') onLog({ kind: 'busy', on: true, id: it.id });
      if (ev.type === 'item.completed' && it?.type === 'command_execution') onLog({ kind: 'busy', on: false, id: it.id });
      if (ev.type === 'item.completed' && it) {
        if (it.type === 'agent_message') { final = it.text ?? ''; onLog({ kind: 'text', text: short(final.trim(), 4000) }); }
        else if (it.type === 'command_execution') onLog({ kind: 'tool', text: tidyCmd(it.command, cwd) });
        else if (it.type === 'web_search') onLog({ kind: 'tool', text: `Search ${JSON.stringify(it.query ?? '')}` });
        else if (it.type === 'file_change') onLog({ kind: 'tool', text: (it.changes ?? []).map((c) => `${c.kind === 'add' ? 'Write' : c.kind === 'delete' ? 'Delete' : 'Edit'} ${relPath(c.path, cwd)}`).join(', ') || 'Edit files' });
        else if (it.type === 'mcp_tool_call') onLog({ kind: 'tool', text: `${it.server ?? 'mcp'}: ${it.tool ?? ''}` });
        else if (it.type === 'todo_list') onLog({ kind: 'tool', text: `Plan: ${(it.items ?? []).map((t) => `${t.completed ? '✓' : '·'} ${t.text}`).join(' ')}` });
      } else if (ev.type === 'turn.completed' && ev.usage) {
        usage = { input_tokens: ev.usage.input_tokens ?? 0, output_tokens: ev.usage.output_tokens ?? 0, cache_read_input_tokens: ev.usage.cached_input_tokens ?? 0 };
      } else if (ev.type === 'turn.failed') { failed = true; errText += `${ev.error?.message ?? 'turn failed'}\n`; }
      else if (ev.type === 'error') { failed = true; errText += `${ev.message ?? 'error'}\n`; }
    }
  } catch (e) { failed = true; errText += `${e.message}\n`; }
  const quota = codexQuota(env?.CODEX_HOME ?? join(homedir(), '.codex'));
  if (!failed && final) return { ok: true, text: final, usage, quota };
  const limited = LIMIT_RE.test(errText);
  return { ok: false, usage, quota, text: final, limited, resetAt: limited ? (quota?.resetAt || parseReset(errText)) : 0, error: short(errText.trim() || 'no output', 500) };
}
