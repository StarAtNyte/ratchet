/**
 * Models reached through an HTTP API instead of a CLI: any OpenAI-compatible (/chat/completions) or
 * Anthropic-compatible (/v1/messages) endpoint, hosted or local.
 *
 * An API only returns text, so Ratchet runs the agent loop itself: the model gets a shell and file tools, Ratchet
 * runs what it calls and sends the results back until it answers without calling a tool.
 *
 * Each provider is its own harness name (openrouter, ollama, …), so roles, failover and independent review treat it
 * like any other family. Keys live in ~/.ratchet/keys.json (0600) or stay in an environment variable; they are never
 * sent to the page, written to a log or passed to the commands an agent runs.
 */
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, renameSync, mkdirSync, existsSync, realpathSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { isIP } from 'node:net';
import { join, resolve, dirname, relative, isAbsolute, basename } from 'node:path';
import { LIMIT_RE, parseReset, mergeEnv, tidyCmd, toolLine } from './harness.mjs';

export const PRESETS = {
  openai: { label: 'OpenAI API', api: 'openai', baseUrl: 'https://api.openai.com/v1', keyEnv: 'OPENAI_API_KEY' },
  anthropic: { label: 'Anthropic API', api: 'anthropic', baseUrl: 'https://api.anthropic.com', keyEnv: 'ANTHROPIC_API_KEY' },
  openrouter: { label: 'OpenRouter', api: 'openai', baseUrl: 'https://openrouter.ai/api/v1', keyEnv: 'OPENROUTER_API_KEY' },
  google: { label: 'Google AI Studio', api: 'openai', baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai', keyEnv: 'GEMINI_API_KEY' },
  deepseek: { label: 'DeepSeek', api: 'openai', baseUrl: 'https://api.deepseek.com/v1', keyEnv: 'DEEPSEEK_API_KEY' },
  groq: { label: 'Groq', api: 'openai', baseUrl: 'https://api.groq.com/openai/v1', keyEnv: 'GROQ_API_KEY' },
  mistral: { label: 'Mistral', api: 'openai', baseUrl: 'https://api.mistral.ai/v1', keyEnv: 'MISTRAL_API_KEY' },
  xai: { label: 'xAI', api: 'openai', baseUrl: 'https://api.x.ai/v1', keyEnv: 'XAI_API_KEY' },
  ollama: { label: 'Ollama (local)', api: 'openai', baseUrl: 'http://127.0.0.1:11434/v1', local: true },
  lmstudio: { label: 'LM Studio (local)', api: 'openai', baseUrl: 'http://127.0.0.1:1234/v1', local: true },
  vllm: { label: 'vLLM (local)', api: 'openai', baseUrl: 'http://127.0.0.1:8000/v1', local: true },
};
export const MODEL_ID = /^[a-zA-Z0-9~@][\w.:/@+~#-]{0,159}$/;

// ---------- keys ----------
const home = () => process.env.RATCHET_HOME ?? join(homedir(), '.ratchet');
const keyFile = () => join(home(), 'keys.json');
function readKeys() { try { return JSON.parse(readFileSync(keyFile(), 'utf8')) ?? {}; } catch { return {}; } }
export function setKey(id, key) {
  let all = {};
  // an unreadable key file is left alone rather than replaced: it may hold other providers' keys
  if (existsSync(keyFile())) { try { all = JSON.parse(readFileSync(keyFile(), 'utf8')) ?? {}; } catch { throw new Error(`${keyFile()} is not valid JSON; fix or remove it first`); } }
  if (key) all[id] = key; else if (id in all) delete all[id]; else return;
  mkdirSync(home(), { recursive: true });
  const tmp = `${keyFile()}.${process.pid}.tmp`;
  writeFileSync(tmp, JSON.stringify(all, null, 1), { mode: 0o600 });
  renameSync(tmp, keyFile());
}
export const keyOf = (a) => (a.keyEnv && process.env[a.keyEnv]) || readKeys()[a.id] || '';

/** Hosts where plain http is fine: this machine and private networks. */
export function isLocalHost(h) {
  h = h.replace(/^\[|\]$/g, '').toLowerCase();
  if (isIP(h) === 4) return /^(127|10)\.|^192\.168\.|^172\.(1[6-9]|2\d|3[01])\.|^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\./.test(h);
  return h === '::1' || h === 'localhost' || h.endsWith('.local') || h.endsWith('.localhost');
}

/** Check and normalise what the user typed for an endpoint. Throws with a sentence to show them. */
export function cleanEndpoint({ name, api, baseUrl, keyEnv, key, model, label }, taken = []) {
  const preset = PRESETS[name] ?? {};
  name = String(name ?? '').trim().toLowerCase();
  if (!/^[a-z][a-z0-9_-]{0,23}$/.test(name)) throw new Error('Give the endpoint a short name: letters, digits, - or _.');
  if (taken.includes(name)) throw new Error(`"${name}" is already the name of a CLI harness; choose another name.`);
  api = api || preset.api || 'openai';
  if (!['openai', 'anthropic'].includes(api)) throw new Error('The API style is openai or anthropic.');
  let u;
  try { u = new URL(String(baseUrl || preset.baseUrl || '').trim()); } catch { throw new Error('Enter the base URL, for example https://api.example.com/v1'); }
  if (!['https:', 'http:'].includes(u.protocol)) throw new Error('The base URL must start with https:// or http://');
  if (u.username || u.password || u.search || u.hash) throw new Error('The base URL cannot contain a login, query or fragment; the key has its own field.');
  if (u.protocol === 'http:' && !isLocalHost(u.hostname)) throw new Error('Plain http is only allowed for this machine or a private network; use https.');
  // people paste the full request URL; keep only the base
  let base = `${u.origin}${u.pathname}`.replace(/\/+$/, '').replace(/\/(chat\/completions|messages|models|responses)$/, '');
  if (api === 'anthropic') base = base.replace(/\/v1$/, '');
  keyEnv = String(keyEnv ?? '').trim() || null;
  if (keyEnv && !/^[A-Za-z_][A-Za-z0-9_]{0,63}$/.test(keyEnv)) throw new Error('The key variable must be an environment variable name.');
  key = String(key ?? '').trim();
  if (key && !/^[\x21-\x7e]{1,4096}$/.test(key)) throw new Error('The key contains spaces or unusual characters; paste it again.');
  model = String(model ?? '').trim() || null;
  if (model && !MODEL_ID.test(model)) throw new Error('Enter a valid model name.');
  return { name, api, baseUrl: base, keyEnv, key, model, label: String(label ?? '').trim().slice(0, 60) || preset.label || null };
}

// ---------- HTTP ----------
const firstParty = (a) => { try { return new URL(a.baseUrl).hostname === 'api.anthropic.com'; } catch { return false; } };
const url = (a, path) => (a.api === 'anthropic' ? `${a.baseUrl}/v1${path}` : `${a.baseUrl}${path}`);
function headers(a, key) {
  const h = { 'content-type': 'application/json' };
  if (a.api === 'anthropic') {
    // other servers that speak this API know the original version date
    h['anthropic-version'] = firstParty(a) ? '2026-10-21' : '2023-06-01';
    if (key) { h['x-api-key'] = key; if (!firstParty(a)) h.authorization = `Bearer ${key}`; }
  } else if (key) h.authorization = `Bearer ${key}`;
  return h;
}
const redact = (s, key) => { s = String(s ?? ''); return (key ? s.split(key).join('[key]') : s).replace(/\b(sk|key|gsk|xai)-[\w-]{12,}/g, '[key]'); };

class HttpError extends Error {
  constructor(status, body, res, key) {
    let msg = body;
    try { const j = JSON.parse(body); const e = Array.isArray(j) ? j[0]?.error : j.error; msg = (typeof e === 'string' ? e : e?.message) ?? j.message ?? body; if (e?.code && typeof e.code === 'string') msg += ` (${e.code})`; } catch { /* plain text */ }
    super(`${status} ${redact(msg, key).replace(/\s+/g, ' ').trim().slice(0, 400)}`);
    this.status = status;
    const ra = res?.headers.get('retry-after');
    this.retryMs = ra ? (Number.isFinite(Number(ra)) ? Number(ra) * 1000 : Math.max(0, Date.parse(ra) - Date.now())) || 0 : 0;
  }
}
const netError = (a, e) => new Error(`network error reaching ${new URL(a.baseUrl).host}: ${e?.cause?.code ?? e?.cause?.message ?? e?.message ?? e}`);

/** Models an endpoint offers: [{id, label, efforts, context}]. Throws HttpError / network errors. */
export async function endpointModels(a, { timeoutMs = 15000 } = {}) {
  const key = keyOf(a);
  let res;
  // redirects are refused: a key must only ever go to the host the user typed
  try { res = await fetch(`${url(a, '/models')}${a.api === 'anthropic' ? '?limit=1000' : ''}`, { headers: headers(a, key), redirect: 'error', signal: AbortSignal.timeout(timeoutMs) }); } catch (e) { throw netError(a, e); }
  const body = await res.text();
  if (!res.ok) throw new HttpError(res.status, body, res, key);
  let j; try { j = JSON.parse(body); } catch { throw new Error('the endpoint did not return a model list; check the base URL'); }
  const rows = Array.isArray(j) ? j : j.data ?? j.models ?? [];
  const out = [];
  for (const m of Array.isArray(rows) ? rows : []) {
    const id = String(m?.id ?? m?.name ?? '').replace(/^models\//, '');
    if (!MODEL_ID.test(id)) continue;
    // an agent needs a chat model that can call tools
    if (/embed|whisper|\btts\b|dall-e|moderation|transcribe|rerank/i.test(id)) continue;
    if (Array.isArray(m.supported_parameters) && !m.supported_parameters.includes('tools')) continue;
    const eff = m.capabilities?.effort;
    const efforts = eff?.supported ? ['low', 'medium', 'high', 'xhigh', 'max'].filter((x) => eff[x]?.supported) : (m.supported_parameters?.includes('reasoning_effort') || m.supported_parameters?.includes('reasoning')) ? ['low', 'medium', 'high'] : [];
    out.push({ id, label: String(m.display_name ?? (m.name && m.id ? m.name : id)).slice(0, 80), efforts, context: m.max_input_tokens ?? m.context_length ?? null });
  }
  return out;
}

/** Is the endpoint reachable and the key accepted? {ok: true|false|null, message, models}. Costs nothing. */
export async function probeEndpoint(a) {
  try {
    // OpenRouter lists its models without a key, so the key is checked separately
    if (new URL(a.baseUrl).hostname === 'openrouter.ai') {
      const key = keyOf(a);
      const r = await fetch(`${a.baseUrl}/key`, { headers: headers(a, key), redirect: 'error', signal: AbortSignal.timeout(15000) }).catch((e) => { throw netError(a, e); });
      if (!r.ok) throw new HttpError(r.status, await r.text(), r, key);
    }
    const models = await endpointModels(a);
    return { ok: true, message: null, models };
  } catch (e) {
    if (e.status === 401 || e.status === 403) return { ok: false, message: keyOf(a) ? 'The key was not accepted' : 'Needs an API key', models: [] };
    // some servers have no model list; the endpoint may still work
    if (e.status === 404 || e.status === 405) return { ok: null, message: 'No model list at this URL; type the model name yourself', models: [] };
    return { ok: null, message: e.message, models: [] };
  }
}

/** Server-sent events of a response body, parsed. */
async function* sse(res) {
  const dec = new TextDecoder(); let buf = '';
  const parse = (chunk) => { const d = chunk.split('\n').filter((l) => l.startsWith('data:')).map((l) => l.slice(5).trimStart()).join('\n'); if (!d || d === '[DONE]') return null; try { return JSON.parse(d); } catch { return null; } };
  for await (const c of res.body) {
    buf += dec.decode(c, { stream: true }).replace(/\r/g, '');
    let i;
    while ((i = buf.indexOf('\n\n')) >= 0) { const ev = parse(buf.slice(0, i)); buf = buf.slice(i + 2); if (ev) yield ev; }
  }
  const ev = parse(buf); if (ev) yield ev;
}
const streamError = (e, key) => new HttpError(Number(e?.status ?? e?.code) || (/overloaded/.test(e?.type) ? 529 : /rate_limit/.test(e?.type) ? 429 : 500), JSON.stringify({ error: e }), null, key);

// ---------- the two API styles: each keeps its own message history and only ever appends to it ----------
const TOOLS = [
  ['bash', 'Run a shell command in the workspace and return its output. State such as cd does not carry over between calls. Long output is shortened in the middle.', { command: { type: 'string', description: 'The command' }, timeout_sec: { type: 'integer', description: 'Stop it after this many seconds (default 600, at most 7200)' } }, ['command']],
  ['read_file', 'Read a text file, with line numbers.', { path: { type: 'string' }, offset: { type: 'integer', description: 'First line to read, from 1' }, limit: { type: 'integer', description: 'How many lines (default 1000)' } }, ['path']],
  ['write_file', 'Create a file or replace its whole content. Missing folders are created.', { path: { type: 'string' }, content: { type: 'string' } }, ['path', 'content']],
  ['edit_file', 'Replace one exact piece of text in a file. old_text must occur exactly once unless replace_all is true.', { path: { type: 'string' }, old_text: { type: 'string' }, new_text: { type: 'string' }, replace_all: { type: 'boolean' } }, ['path', 'old_text', 'new_text']],
].map(([name, description, properties, required]) => ({ name, description, schema: { type: 'object', properties, required, additionalProperties: false } }));

function openaiChat(a, system) {
  const messages = [{ role: 'system', content: system }];
  return {
    user: (text) => messages.push({ role: 'user', content: text }),
    results: (rs) => { for (const r of rs) messages.push({ role: 'tool', tool_call_id: r.id, content: r.text }); },
    body: (o) => ({
      model: a.model, messages, stream: true, tools: TOOLS.map((t) => ({ type: 'function', function: { name: t.name, description: t.description, parameters: t.schema } })),
      ...(o.usage ? { stream_options: { include_usage: true } } : {}), ...(o.effort ? { reasoning_effort: o.effort } : {}),
    }),
    path: '/chat/completions',
    async read(res, key, alive) {
      let text = ''; let reasoning = ''; const calls = []; let usage = null; let finish = null;
      for await (const ev of sse(res)) {
        alive();
        if (ev.error) throw streamError(ev.error, key);
        if (ev.usage) usage = ev.usage;
        const c = ev.choices?.[0]; if (!c) continue;
        if (c.finish_reason) finish = c.finish_reason;
        const d = c.delta ?? c.message ?? {};
        if (typeof d.content === 'string') text += d.content;
        if (typeof d.reasoning_content === 'string') reasoning += d.reasoning_content;
        for (const t of d.tool_calls ?? []) {
          // most servers index their calls; some send each one whole, without an index
          const i = t.index ?? (t.id && !calls.some((x) => x?.id === t.id) ? calls.length : Math.max(0, calls.length - 1));
          const cur = (calls[i] ??= { id: '', type: 'function', function: { name: '', arguments: '' } });
          if (t.id) cur.id = t.id;
          if (t.function?.name) cur.function.name = t.function.name;
          if (t.function?.arguments) cur.function.arguments += typeof t.function.arguments === 'string' ? t.function.arguments : JSON.stringify(t.function.arguments);
          if (t.extra_content) cur.extra_content = t.extra_content; // Gemini needs its thought signature back
        }
      }
      const tc = calls.filter((c) => c?.function.name);
      tc.forEach((c, i) => { c.id ||= `call_${Date.now().toString(36)}_${i}`; c.function.arguments ||= '{}'; });
      if (!finish && !text && !tc.length) throw new Error('network error: the response ended early');
      if (finish === 'length' && tc.length) tc.length = 0; // a call cut off in the middle must not run
      // servers replay the assistant turn and reject arguments that are not JSON
      const sent = tc.map((c) => { try { JSON.parse(c.function.arguments); return c; } catch { return { ...c, function: { ...c.function, arguments: '{}' } }; } });
      messages.push({ role: 'assistant', content: text || (sent.length ? null : ''), ...(reasoning && sent.length ? { reasoning_content: reasoning } : {}), ...(sent.length ? { tool_calls: sent } : {}) });
      const cached = usage?.prompt_tokens_details?.cached_tokens ?? usage?.prompt_cache_hit_tokens ?? 0;
      return {
        text, cut: finish === 'length', refused: finish === 'content_filter' ? 'content filter' : null, calls: tc.map((c) => ({ id: c.id, name: c.function.name, json: c.function.arguments })),
        usage: { input_tokens: Math.max(0, (usage?.prompt_tokens ?? 0) - cached), output_tokens: usage?.completion_tokens ?? 0, cache_read_input_tokens: cached, cost_usd: Number(usage?.cost) || 0 },
      };
    },
  };
}

function anthropicChat(a, system) {
  const messages = [];
  const fp = firstParty(a);
  return {
    user: (text) => messages.push({ role: 'user', content: [{ type: 'text', text }] }),
    results: (rs) => messages.push({ role: 'user', content: rs.map((r) => ({ type: 'tool_result', tool_use_id: r.id, content: r.text, ...(r.error ? { is_error: true } : {}) })) }),
    body: (o) => ({
      model: a.model, max_tokens: o.maxTokens, stream: true, messages,
      system: [{ type: 'text', text: system, cache_control: { type: 'ephemeral' } }],
      ...(fp ? { cache_control: { type: 'ephemeral' } } : {}), // the growing history is cached too, so each turn pays only for what is new
      tools: TOOLS.map((t) => ({ name: t.name, description: t.description, input_schema: t.schema })),
      ...(o.effort ? { output_config: { effort: o.effort } } : {}),
    }),
    path: '/messages',
    async read(res, key, alive) {
      const blocks = []; const json = []; let stop = null; const u = {}; let why = null;
      for await (const ev of sse(res)) {
        alive();
        if (ev.type === 'error') throw streamError(ev.error, key);
        if (ev.type === 'message_start') Object.assign(u, ev.message?.usage);
        else if (ev.type === 'content_block_start') { blocks[ev.index] = { ...ev.content_block }; json[ev.index] = ''; }
        else if (ev.type === 'content_block_delta') {
          const b = blocks[ev.index]; const d = ev.delta; if (!b) continue;
          if (d.type === 'text_delta') b.text = (b.text ?? '') + d.text;
          else if (d.type === 'thinking_delta') b.thinking = (b.thinking ?? '') + d.thinking;
          else if (d.type === 'signature_delta') b.signature = (b.signature ?? '') + d.signature;
          else if (d.type === 'input_json_delta') json[ev.index] += d.partial_json;
        } else if (ev.type === 'message_delta') { stop = ev.delta?.stop_reason ?? stop; why = ev.delta?.stop_details ?? why; Object.assign(u, ev.usage); }
      }
      if (!stop) throw new Error('network error: the response ended early');
      const content = blocks.filter(Boolean);
      const calls = [];
      blocks.forEach((b, i) => {
        if (b?.type !== 'tool_use') return;
        const raw = json[i] || JSON.stringify(b.input ?? {});
        try { b.input = JSON.parse(raw); } catch { b.input = {}; }
        calls.push({ id: b.id, name: b.name, json: raw });
      });
      // calls run only when the model stopped to make them; at any other stop they may be cut short
      const kept = stop === 'tool_use' ? content : content.filter((b) => b.type !== 'tool_use');
      if (kept.length) messages.push({ role: 'assistant', content: kept }); // thinking blocks go back exactly as they came
      return {
        text: content.filter((b) => b.type === 'text').map((b) => b.text).join('\n'), calls: stop === 'tool_use' ? calls : [], cut: stop === 'max_tokens' || stop === 'pause_turn',
        refused: stop === 'refusal' ? (why?.category ?? 'safety') : null,
        usage: { input_tokens: u.input_tokens ?? 0, output_tokens: u.output_tokens ?? 0, cache_read_input_tokens: u.cache_read_input_tokens ?? 0, cache_creation_input_tokens: u.cache_creation_input_tokens ?? 0 },
      };
    },
  };
}

// ---------- tools ----------
const OUT_MAX = 30000;
const middle = (s, n = OUT_MAX) => (s.length <= n ? s : `${s.slice(0, n * 0.4)}\n… ${s.length - n} characters left out …\n${s.slice(-n * 0.6)}`);

/** In auto mode files may only be written inside the workspace (and the folders a run adds); links are followed first. */
export function mayWrite(path, roots) {
  let at = path; const rest = [];
  while (!existsSync(at)) { rest.unshift(basename(at)); const up = dirname(at); if (up === at) break; at = up; }
  let real; try { real = join(realpathSync(at), ...rest); } catch { return false; }
  return roots.some((r) => { try { const rel = relative(realpathSync(r), real); return rel === '' || (!/^\.\.(\/|$)/.test(rel) && !isAbsolute(rel)); } catch { return false; } });
}

function bash(command, { cwd, env, signal, ms }) {
  return new Promise((done) => {
    let head = ''; let tail = ''; let cut = 0; let late = false; let ended = false;
    const p = spawn('bash', ['-c', command], { cwd, env, detached: true, stdio: ['ignore', 'pipe', 'pipe'] });
    const kill = (s) => { try { process.kill(-p.pid, s); } catch { /* gone */ } };
    const stop = () => { kill('SIGTERM'); setTimeout(() => kill('SIGKILL'), 3000).unref(); };
    const t = setTimeout(() => { late = true; stop(); }, ms);
    signal?.addEventListener('abort', stop, { once: true });
    // a chatty command must not fill memory: keep the start and the end
    const add = (d) => { if (head.length < OUT_MAX) { head += d; return; } tail += d; if (tail.length > OUT_MAX * 2) { cut += tail.length - OUT_MAX; tail = tail.slice(-OUT_MAX); } };
    for (const s of [p.stdout, p.stderr]) { s.setEncoding('utf8'); s.on('data', add); }
    const end = (code, sig) => {
      if (ended) return; ended = true; clearTimeout(t); signal?.removeEventListener('abort', stop);
      p.stdout.destroy(); p.stderr.destroy();
      const out = middle(`${head}${cut ? `\n… ${cut} characters left out …\n` : ''}${tail}`);
      done({ text: `${out}${out && !out.endsWith('\n') ? '\n' : ''}${late ? `[stopped after ${Math.round(ms / 1000)} s]` : `[exit ${code ?? sig}]`}`, error: late || code !== 0 });
    };
    p.on('error', (e) => end(e.message));
    p.on('close', end);
    // something left running in the background keeps the pipes open: the command itself is what counts
    p.on('exit', (code, sig) => setTimeout(() => end(code, sig), 300));
  });
}

export async function runTool(name, i, { cwd, env, mode, addDirs = [], signal }) {
  const def = TOOLS.find((t) => t.name === name);
  if (!def) return { text: `There is no tool called ${name}. Tools: ${TOOLS.map((t) => t.name).join(', ')}.`, error: true };
  if (!i || typeof i !== 'object' || Array.isArray(i)) return { text: 'The arguments must be a JSON object.', error: true };
  for (const k of def.schema.required) if (typeof i[k] !== 'string') return { text: `"${k}" is missing or is not text.`, error: true };
  try {
    if (name === 'bash') return await bash(i.command, { cwd, env, signal, ms: Math.max(1, Math.min(7200, Number(i.timeout_sec) || 600)) * 1000 });
    const path = resolve(cwd, i.path.replace(/^~(?=$|\/)/, homedir()));
    if (name === 'read_file') {
      if (statSync(path).size > 50e6) return { text: 'That file is over 50 MB; read part of it with bash (head, sed, grep).', error: true };
      const buf = readFileSync(path);
      if (buf.subarray(0, 8000).includes(0)) return { text: 'That is a binary file.', error: true };
      const lines = buf.toString('utf8').split('\n');
      const from = Math.max(1, Number(i.offset) || 1); const n = Math.max(1, Number(i.limit) || 1000);
      const part = lines.slice(from - 1, from - 1 + n).map((l, k) => `${from + k}\t${l.length > 2000 ? `${l.slice(0, 2000)}…` : l}`).join('\n');
      return { text: `${middle(part, OUT_MAX * 2)}${from - 1 + n < lines.length ? `\n[${lines.length} lines in all; continue with offset ${from + n}]` : ''}` || '(empty file)' };
    }
    if (mode !== 'yolo' && !mayWrite(path, [cwd, ...addDirs])) return { text: `${i.path} is outside the workspace; in auto mode files can only be written inside it.`, error: true };
    if (name === 'write_file') { mkdirSync(dirname(path), { recursive: true }); writeFileSync(path, i.content); return { text: `Wrote ${i.content.length} characters to ${i.path}.` }; }
    const old = readFileSync(path, 'utf8');
    const n = i.old_text ? old.split(i.old_text).length - 1 : 0;
    if (!n) return { text: 'old_text was not found in the file. Read the file again and copy the text exactly.', error: true };
    if (n > 1 && i.replace_all !== true) return { text: `old_text occurs ${n} times. Include more of the surrounding text, or set replace_all.`, error: true };
    writeFileSync(path, old.split(i.old_text).join(i.new_text));
    return { text: `Edited ${i.path} (${n} place${n === 1 ? '' : 's'}).` };
  } catch (e) { return { text: e.message, error: true }; }
}

// ---------- the agent loop ----------
const SYSTEM = (cwd, mode, addDirs) => `You are an autonomous agent working in ${cwd} on ${process.platform}. Nobody can answer questions while you work: decide, act, and check your own work.
Use the tools to look at real files and run real commands; never invent their output. Several independent calls can go in one turn. For the web, use curl through bash.
${mode === 'yolo' ? '' : `Only write files inside ${[cwd, ...addDirs].join(', ')}.\n`}Finish with your final answer as plain text without calling a tool, in exactly the format the task asks for.`;
const OVERFLOW_RE = /context.{0,20}(length|window|limit|size)|prompt is too long|too many (input )?tokens|maximum context|exceed.{0,30}context|input is too long/i;
const wait = (ms, signal) => new Promise((r) => { const t = setTimeout(r, ms); signal?.addEventListener('abort', () => { clearTimeout(t); r(); }, { once: true }); });
const clip = (s, n) => (s.length > n ? `${s.slice(0, n)}…` : s);
const SHOW = { bash: 'Bash', read_file: 'Read', write_file: 'Write', edit_file: 'Edit' };

export async function runEndpoint({ account: a, env, cwd, prompt, mode, onLog, signal, addDirs = [], maxTurns = 500, retryMs = 2000 }) {
  const key = keyOf(a);
  const usage = { input_tokens: 0, output_tokens: 0, cache_read_input_tokens: 0, cache_creation_input_tokens: 0, cost_usd: 0 };
  const fail = (error, extra = {}) => ({ ok: false, text: '', limited: false, resetAt: 0, usage, error: clip(redact(error, key), 500), ...extra });
  if (!a.model) return fail(`${a.id} needs a default model: choose one under Harnesses, or run  ratchet models use ${a.id} <model>`);
  if (!key && a.keyEnv) return fail(`401 authentication required: ${a.keyEnv} is not set for ${a.id}`);
  // the agent's own commands never see the key
  const childEnv = mergeEnv(env);
  for (const [k, v] of Object.entries(childEnv)) if (key && v === key) delete childEnv[k];

  const make = () => (a.api === 'anthropic' ? anthropicChat : openaiChat)(a, SYSTEM(cwd, mode, addDirs));
  let chat = make(); chat.user(prompt);
  const opt = { usage: true, effort: a.effort ?? null, maxTokens: 64000 };
  const trail = []; let restarts = 0; let cuts = 0; let last = '';

  const send = async () => {
    for (let tries = 0; ; tries++) {
      signal?.throwIfAborted();
      try {
        let res;
        try { res = await fetch(url(a, chat.path), { method: 'POST', headers: headers(a, key), body: JSON.stringify(chat.body(opt)), redirect: 'error', signal }); } catch (e) { if (signal?.aborted) throw e; throw netError(a, e); }
        if (!res.ok) throw new HttpError(res.status, await res.text(), res, key);
        // "alive" keeps the stall watchdog quiet while a long answer streams in
        return await chat.read(res, key, () => onLog({ kind: 'tokens', n: 0 }));
      } catch (e) {
        if (signal?.aborted) throw e;
        // optional fields a server does not know are dropped, and an output limit above the model's is lowered
        if (e.status === 400 || e.status === 422) {
          if (OVERFLOW_RE.test(e.message)) throw e;
          if (opt.effort && /effort|reasoning|output_config/i.test(e.message)) { opt.effort = null; continue; }
          if (opt.usage && /stream_options|include_usage/i.test(e.message)) { opt.usage = false; continue; }
          if (a.api === 'anthropic' && /max_tokens/i.test(e.message) && opt.maxTokens > 4096) { opt.maxTokens = Math.max(4096, opt.maxTokens >> 1); continue; }
          throw e;
        }
        const brief = e.status === 429 && !/quota|credit|billing|daily|per day/i.test(e.message);
        const passing = brief || e.status === 408 || e.status >= 500 || (!e.status && /network error|terminated|socket|ECONN/i.test(e.message));
        const pause = Math.max(e.retryMs || 0, retryMs * 2 ** tries);
        if (!passing || tries >= 4 || pause > 90_000) throw e;
        onLog({ kind: 'sys', text: `${clip(e.message, 160)}; trying again in ${Math.round(pause / 1000)} s` });
        await wait(pause, signal);
      }
    }
  };

  try {
    for (let turn = 0; turn < maxTurns; turn++) {
      let r;
      try { r = await send(); } catch (e) {
        if (!OVERFLOW_RE.test(e.message ?? '') || !trail.length || restarts >= 6) throw e;
        // the conversation no longer fits: start a new one that knows what was done
        restarts++;
        onLog({ kind: 'sys', text: 'the conversation outgrew the model’s context; continuing in a fresh one with a summary of the work so far' });
        chat = make();
        chat.user(`${prompt}\n\n---\nYou already worked on this and ran out of room. Continue from where you were; do not redo finished steps, but check anything that looks half-done.\nYour last actions:\n${trail.slice(-60).join('\n')}\n${last ? `Your last words:\n${clip(last, 3000)}\n` : ''}---`);
        continue;
      }
      for (const k of Object.keys(usage)) usage[k] += r.usage[k] ?? 0;
      onLog({ kind: 'tokens', n: r.usage.input_tokens + r.usage.output_tokens + (r.usage.cache_creation_input_tokens ?? 0) });
      if (r.refused) return fail(`${a.model} declined the task (${r.refused})`);
      if (r.text.trim()) { last = r.text.trim(); trail.push(clip(last.replace(/\s+/g, ' '), 300)); onLog({ kind: 'text', text: clip(last, 4000) }); }
      if (!r.calls.length) {
        if (r.cut && cuts++ < 5) { chat.user('Your reply was cut off. Continue exactly where it stopped; if you were about to call a tool, call it now with smaller arguments.'); continue; }
        if (!r.text.trim()) { if (cuts++ < 5) { chat.user('You sent an empty reply. Continue the task, or give your final answer.'); continue; } return fail('the model returned no text'); }
        return { ok: true, text: r.text, usage, quota: null };
      }
      const one = async (c) => {
        let input; try { input = JSON.parse(c.json); } catch { return { id: c.id, text: 'The arguments were not valid JSON. Send the call again.', error: true }; }
        const line = c.name === 'bash' ? tidyCmd(input?.command, cwd) : toolLine(SHOW[c.name] ?? c.name, input, cwd);
        trail.push(`$ ${clip(line, 300)}`); onLog({ kind: 'tool', text: line });
        onLog({ kind: 'busy', on: true, id: c.id });
        try { const out = await runTool(c.name, input, { cwd, env: childEnv, mode, addDirs, signal }); return { id: c.id, text: redact(out.text, key) || '(no output)', error: out.error }; }
        finally { onLog({ kind: 'busy', on: false, id: c.id }); }
      };
      // reads run together; anything that can change files runs in the order the model asked for
      const results = r.calls.every((c) => c.name === 'read_file') ? await Promise.all(r.calls.map(one)) : [];
      if (!results.length) for (const c of r.calls) { signal?.throwIfAborted(); results.push(await one(c)); }
      signal?.throwIfAborted();
      chat.results(results);
    }
    return fail(`no final answer after ${maxTurns} turns`);
  } catch (e) {
    if (signal?.aborted) return fail('stopped');
    const limited = e.status === 429 || e.status === 402 || e.status === 529 || (![400, 401, 403, 404, 422].includes(e.status) && LIMIT_RE.test(e.message ?? ''));
    const resetAt = limited ? (e.retryMs ? Date.now() + e.retryMs : parseReset(e.message)) : 0;
    return fail(e.status === 404 && !/model/i.test(e.message) ? `${e.message} (check the base URL and that model ${a.model} exists)` : e.message ?? String(e), { limited, resetAt, text: last });
  }
}
