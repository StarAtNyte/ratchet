/** Models each harness can run, for the role and model pickers. Read from the CLIs themselves where they can list them. */
import { spawn } from 'node:child_process';
import { readFileSync, existsSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { endpointModels } from './endpoints.mjs';

const CLAUDE_EFFORTS = ['low', 'medium', 'high', 'xhigh', 'max'];
const CLAUDE = [
  ['opus', 'Opus (latest)'], ['sonnet', 'Sonnet (latest)'], ['haiku', 'Haiku (latest)'],
  ['claude-fable-5-2', 'Claude Fable 5.2'], ['claude-opus-5-6', 'Claude Opus 5.6'], ['claude-sonnet-5-6', 'Claude Sonnet 5.6'], ['claude-haiku-5-5', 'Claude Haiku 5.5'],
];
const cache = new Map(); // harness -> { t, models }
const TTL = 10 * 60 * 1000;

function cli(bin, args, timeoutMs = 20000) {
  return new Promise((resolve) => {
    let out = '';
    let p;
    try { p = spawn(bin, args, { stdio: ['ignore', 'pipe', 'ignore'] }); } catch { return resolve(''); }
    const t = setTimeout(() => p.kill('SIGKILL'), timeoutMs);
    p.stdout.on('data', (d) => { if (out.length < 200000) out += d; });
    p.on('error', () => { clearTimeout(t); resolve(''); });
    p.on('close', () => { clearTimeout(t); resolve(out); });
  });
}

/** [{id, label}] for a harness; `accounts` gives config folders and binaries to read from. */
export async function listModels(harness, accounts = [], { mock = false } = {}) {
  if (harness === 'claude') return CLAUDE.map(([id, label]) => ({ id, label, efforts: id === 'haiku' || id.includes('haiku') ? [] : CLAUDE_EFFORTS }));
  if (mock) return { codex: [{ id: 'gpt-6.3-astra', label: 'GPT-6.3-Astra', efforts: ['low', 'medium', 'high', 'xhigh'] }], antigravity: [{ id: 'gemini-pro-orchestrator', label: 'Orchestrator (Carbon)' }], opencode: [{ id: 'opencode/big-pickle', label: 'opencode/big-pickle' }] }[harness] ?? [];
  const hit = cache.get(harness);
  if (hit && Date.now() - hit.t < TTL) return hit.models;
  const mine = accounts.filter((a) => a.harness === harness);
  const seen = new Map();
  const add = (id, label, efforts = []) => { if (id && /^[\w.:/#-]{1,128}$/.test(id) && !seen.has(id)) seen.set(id, { id, label: label || id, efforts }); };
  if (mine.some((a) => a.api)) {
    // every key of a provider may see different models
    const lists = await Promise.all(mine.map((a) => endpointModels(a).catch(() => [])));
    for (const l of lists) for (const m of l) if (!seen.has(m.id)) seen.set(m.id, m);
    for (const a of mine) if (a.model && !seen.has(a.model)) seen.set(a.model, { id: a.model, label: a.model, efforts: [] });
    const all = [...seen.values()];
    if (lists.some((l) => l.length)) cache.set(harness, { t: Date.now(), models: all });
    return all;
  }
  if (harness === 'codex') {
    for (const dir of new Set([join(homedir(), '.codex'), ...mine.map((a) => a.configDir).filter(Boolean)])) {
      try { for (const m of JSON.parse(readFileSync(join(dir, 'models_cache.json'), 'utf8')).models ?? []) add(m.slug, m.display_name, (m.supported_reasoning_levels ?? []).map((x) => x.effort).filter(Boolean)); } catch { /* no cache in this home */ }
      try { for (const m of readFileSync(join(dir, 'config.toml'), 'utf8').matchAll(/^model\s*=\s*"([^"]+)"/gm)) add(m[1]); } catch { /* no config */ }
    }
  } else if (harness === 'antigravity') {
    for (const line of (await cli(mine.find((a) => a.bin)?.bin ?? 'agy', ['models'])).split('\n')) { const [id, label] = line.split('\t'); if (label) add(id.trim(), label.trim()); }
  } else if (harness === 'opencode') {
    const bin = mine.find((a) => a.bin)?.bin ?? (existsSync(join(homedir(), '.opencode', 'bin', 'opencode')) ? join(homedir(), '.opencode', 'bin', 'opencode') : 'opencode');
    for (const line of (await cli(bin, ['models'])).split('\n')) add(line.trim());
  }
  const models = [...seen.values()];
  if (models.length) cache.set(harness, { t: Date.now(), models });
  return models;
}

/** Forget a harness's list, after its key or address changed. */
export const forgetModels = (harness) => cache.delete(harness);
