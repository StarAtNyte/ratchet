/**
 * Quota and usage for every account, read from each harness without spending quota where possible:
 * Codex from its session logs, Antigravity from `agy usage --json`, OpenCode from `opencode stats` (free models, tokens only),
 * Claude Code from the rate-limit event of its last call (or a tiny Haiku probe when asked).
 */
import { spawn } from 'node:child_process';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { existsSync } from 'node:fs';
import { codexQuota, claudeQuota } from './harness.mjs';

function run(bin, args, env = {}, ms = 30000, input = null) {
  return new Promise((resolve) => {
    let out = ''; let p;
    const e = { ...process.env, ...env };
    for (const [k, v] of Object.entries(env)) if (v === null) delete e[k];
    try { p = spawn(bin, args, { env: e, stdio: [input ? 'pipe' : 'ignore', 'pipe', 'ignore'] }); } catch { return resolve(''); }
    const t = setTimeout(() => p.kill('SIGKILL'), ms);
    p.stdout.on('data', (d) => { if (out.length < 500000) out += d; });
    if (input) { p.stdin.on('error', () => {}); p.stdin.end(input); }
    p.on('error', () => { clearTimeout(t); resolve(''); });
    p.on('close', () => { clearTimeout(t); resolve(out); });
  });
}

export function agyQuota(json) {
  const groups = json?.command?.data?.groups ?? [];
  const windows = [];
  for (const g of groups) for (const b of g.buckets ?? []) {
    windows.push({ name: `${String(g.name).replace(/ models?$/i, '')} · ${b.window === '5h' ? '5h' : b.window}`, used: 1 - (Number(b.remaining_fraction) || 0), resetsAt: b.reset_time ? Date.parse(b.reset_time) : 0, blocked: Number(b.remaining_fraction) <= 0 });
  }
  if (!windows.length) return null;
  // the Gemini group is what agy runs by default; it decides whether the account is nearly out
  const main = windows.filter((w) => /gemini/i.test(w.name));
  const pick = (main.length ? main : windows).reduce((a, b) => (b.used > a.used ? b : a));
  return { windows, used: pick.used, resetAt: pick.resetsAt, blocked: (main.length ? main : windows).some((w) => w.blocked), t: Date.now() };
}

export function opencodeStats(text) {
  const tokens = /([\d.]+)\s*([kmb])?\s*tokens/i.exec(text);
  const sessions = /(\d+)\s+sessions/i.exec(text);
  if (!tokens) return null;
  const mult = { k: 1e3, m: 1e6, b: 1e9 }[String(tokens[2] ?? '').toLowerCase()] ?? 1;
  return { windows: [], used: 0, resetAt: 0, blocked: false, free: true, tokens: Math.round(Number(tokens[1]) * mult), sessions: Number(sessions?.[1] ?? 0), t: Date.now() };
}

/** One account's quota now. probe: also spend a tiny Claude call to read Claude's windows. */
export async function readUsage(pool, a, { probe = false, mock = false } = {}) {
  if (mock) return { windows: [{ name: '5h', used: Math.random() * 0.6, resetsAt: Date.now() + 3 * 3600_000 }, { name: 'weekly', used: Math.random() * 0.5, resetsAt: Date.now() + 4 * 864e5 }], used: 0.4, resetAt: Date.now() + 3 * 3600_000, blocked: false, t: Date.now() };
  const env = pool.env(a);
  if (a.harness === 'codex') return codexQuota(a.configDir ?? join(homedir(), '.codex'));
  if (a.harness === 'antigravity') {
    try { return agyQuota(JSON.parse(await run(a.bin || 'agy', ['usage', '--json'], env, 20000))); } catch { return null; }
  }
  if (a.harness === 'opencode') {
    const bin = a.bin || (existsSync(join(homedir(), '.opencode', 'bin', 'opencode')) ? join(homedir(), '.opencode', 'bin', 'opencode') : 'opencode');
    return opencodeStats(await run(bin, ['stats'], env, 20000));
  }
  if (a.harness === 'claude' && probe) {
    const out = await run(a.bin || 'claude', ['-p', '--output-format', 'stream-json', '--verbose', '--model', 'haiku', '--max-turns', '1'], { ...env, CLAUDECODE: null, CLAUDE_CODE_ENTRYPOINT: null }, 60000, 'Reply with the single word ok.');
    for (const line of out.split('\n')) { try { const e = JSON.parse(line); if (e.type === 'rate_limit_event' && e.rate_limit_info) return claudeQuota(e.rate_limit_info); } catch { /* not json */ } }
  }
  return null;
}

/** Refresh every enabled account that can be read for free; Claude only on request (probe costs a tiny call). */
export async function refreshAll(pool, opts = {}) {
  const accts = pool.list().filter((a) => a.enabled !== false && (opts.probe || a.harness !== 'claude'));
  await Promise.all(accts.map(async (a) => { const q = await readUsage(pool, a, opts).catch(() => null); if (q) pool.setQuota(a, q); }));
  return pool.list().map((a) => ({ id: a.id, harness: a.harness, quota: a.quota ?? null }));
}
