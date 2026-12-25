import { homedir } from 'node:os';
import { join } from 'node:path';
import { existsSync, mkdirSync, readFileSync, writeFileSync, renameSync } from 'node:fs';
import { ENV_KEY, HARNESSES } from './harness.mjs';
import { detect, sameDir, hasLogin } from './detect.mjs';
import { cleanEndpoint, keyOf, setKey, probeEndpoint, MODEL_ID } from './endpoints.mjs';

export const HOME = process.env.RATCHET_HOME ?? join(homedir(), '.ratchet');
const FILE = join(HOME, 'accounts.json');


const fresh = (a) => ({ ...a, enabled: a.enabled !== false, status: a.limitedUntil > Date.now() ? 'limited' : 'idle', load: 0, limitedUntil: a.limitedUntil > Date.now() ? a.limitedUntil : 0, task: null, done: 0, failed: 0, authed: null, email: null, plan: null });

export function pub(a) {
  return {
    id: a.id, harness: a.harness, label: a.label ?? null, bin: a.bin ?? null, enabled: a.enabled !== false, model: a.model ?? null, status: a.status, load: a.load, limitedUntil: a.limitedUntil,
    task: a.task, done: a.done, failed: a.failed, authed: a.authed, quota: a.quota ?? null, usage: a.usage ?? null, slotCap: a.slotCapUntil > Date.now() ? a.slotCap : null, badModels: [...(a.badModels ?? [])], checking: !!a.checking, authMessage: a.authMessage ?? null, email: a.email, plan: a.plan, configDir: a.configDir,
    // an API endpoint says where it is and whether it has a key, never the key
    ...(a.api ? { api: a.api, baseUrl: a.baseUrl, keyEnv: a.keyEnv ?? null, hasKey: !!keyOf(a) } : {}),
  };
}

// Read only identity claims from the local Codex login; never publish tokens.
export function codexIdentity(configDir) {
  try {
    const auth = JSON.parse(readFileSync(join(configDir || process.env.CODEX_HOME || join(homedir(), '.codex'), 'auth.json'), 'utf8'));
    const token = auth.tokens?.id_token;
    if (typeof token !== 'string') return {};
    const claims = JSON.parse(Buffer.from(token.split('.')[1], 'base64url').toString('utf8'));
    const details = claims['https://api.openai.com/auth'] || {};
    return { email: typeof claims.email === 'string' ? claims.email : null, plan: typeof details.chatgpt_plan_type === 'string' ? details.chatgpt_plan_type : null };
  } catch { return {}; }
}

/** Registry of paid accounts plus their live runtime state. */
export class AccountPool {
  constructor(emit, { mock = false } = {}) {
    this.emit = emit;
    this.mock = mock;
    this.accounts = [];
    mkdirSync(HOME, { recursive: true });
    if (mock) {
      this.accounts = ['claude-1', 'claude-2', 'codex-1', 'codex-2', 'codex-3', 'antigravity-1']
        .map((id) => fresh({ id, harness: id.split('-')[0], configDir: null }));
    } else this.load();
  }

  load() {
    let saved;
    if (existsSync(FILE)) {
      saved = JSON.parse(readFileSync(FILE, 'utf8'));
      if (!Array.isArray(saved)) throw new Error(`Invalid account registry: ${FILE}`);
    } else {
      // first start: register every login already on this machine (wrappers like claude2, extra config folders, opencode)
      saved = [];
      const n = {};
      for (const c of detect()) {
        if (c.signedIn !== true) continue; // a CLI that is installed but not signed in is not an account yet
        n[c.harness] = (n[c.harness] ?? 0) + 1;
        saved.push({ id: `${c.harness}-${n[c.harness]}`, harness: c.harness, configDir: c.configDir, ...(c.label ? { label: c.label } : {}), ...(c.bin ? { bin: c.bin } : {}) });
      }
      this.writeRegistry(saved);
    }
    this.accounts = saved.map((entry) => { const a = fresh(entry); if (a.harness === 'codex') Object.assign(a, codexIdentity(a.configDir)); return a; });
  }

  writeRegistry(entries) {
    const temp = `${FILE}.${process.pid}.${Math.random().toString(36).slice(2)}.tmp`;
    writeFileSync(temp, JSON.stringify(entries, null, 2), { mode: 0o600 });
    renameSync(temp, FILE);
  }

  // Keep live state for known accounts while importing changes made by another instance.
  syncRegistry() {
    if (this.mock || !existsSync(FILE)) return;
    const saved = JSON.parse(readFileSync(FILE, 'utf8'));
    if (!Array.isArray(saved)) throw new Error(`Invalid account registry: ${FILE}`);
    const existing = new Map(this.accounts.map((a) => [a.id, a]));
    this.accounts = saved.map((entry) => {
      const a = existing.get(entry.id);
      if (a && a.harness === entry.harness && a.configDir === entry.configDir) { a.enabled = entry.enabled !== false; a.model = entry.model || null; a.label = entry.label ?? null; a.bin = entry.bin ?? null; if (entry.api) Object.assign(a, { api: entry.api, baseUrl: entry.baseUrl, keyEnv: entry.keyEnv ?? null }); a.limitedUntil = Math.max(a.limitedUntil || 0, entry.limitedUntil || 0); return a; }
      const restored = fresh(entry);
      if (restored.harness === 'codex') Object.assign(restored, codexIdentity(restored.configDir));
      return restored;
    });
  }

  save() {
    if (this.mock) return;
    this.writeRegistry(this.accounts.map(({ id, harness, configDir, enabled, limitedUntil, model, label, bin, api, baseUrl, keyEnv }) => ({ id, harness, configDir, ...(api ? { api, baseUrl, ...(keyEnv ? { keyEnv } : {}) } : {}), ...(label ? { label } : {}), ...(bin ? { bin } : {}), enabled: enabled !== false, model: model || null, limitedUntil: limitedUntil > Date.now() ? limitedUntil : 0 })));
  }

  list() { return this.accounts; }
  get(id) { return this.accounts.find((a) => a.id === id); }
  publish(a) { this.emit({ kind: 'account', account: { ...pub(a), hint: a.configDir ? this.loginHint(a) : '' } }); }
  publishAll() { this.syncRegistry(); this.accounts.forEach((a) => this.publish(a)); }

  add(harness) {
    this.syncRegistry();
    let i = this.accounts.filter((a) => a.harness === harness).length + 1;
    while (this.get(`${harness}-${i}`)) i++;
    const id = `${harness}-${i}`;
    const configDir = join(HOME, 'accounts', id);
    mkdirSync(configDir, { recursive: true });
    if (harness === 'antigravity') mkdirSync(join(configDir, 'run'), { recursive: true, mode: 0o700 });
    const a = fresh({ id, harness, configDir });
    this.accounts.push(a);
    this.save();
    this.publish(a);
    return a;
  }

  /** Register a login that already exists on this machine (a detected config folder or CLI). */
  addExisting({ harness, configDir = null, bin = null, label = null }) {
    this.syncRegistry();
    if (!HARNESSES.includes(harness)) throw new Error(`unknown harness ${harness}`);
    const dup = this.accounts.find((a) => a.harness === harness && sameDir(harness, a.configDir, configDir));
    if (dup) return dup;
    // a wrapper such as claude2 takes over a same-numbered account whose Ratchet-made folder was never signed in,
    // so claude-2 ends up pointing at ~/.claude-2 instead of a duplicate claude-4 appearing next to a dead claude-2
    const n = /(\d+)$/.exec(label ?? '')?.[1] ?? /(\d+)$/.exec(configDir ?? '')?.[1];
    const stale = n && this.get(`${harness}-${n}`);
    if (stale && stale.configDir && stale.configDir.startsWith(join(HOME, 'accounts')) && !hasLogin(harness, stale.configDir)) {
      Object.assign(stale, { configDir, label, bin, authed: null, email: null, plan: null });
      if (harness === 'codex') Object.assign(stale, codexIdentity(configDir));
      this.save();
      this.publish(stale);
      return stale;
    }
    let i = this.accounts.filter((a) => a.harness === harness).length + 1;
    while (this.get(`${harness}-${i}`)) i++;
    const a = fresh({ id: `${harness}-${i}`, harness, configDir, label, bin });
    if (harness === 'codex') Object.assign(a, codexIdentity(configDir));
    this.accounts.push(a);
    this.save();
    this.publish(a);
    return a;
  }

  /** Add an API endpoint, or change the one with this id. The key goes to its own file, never into the registry. */
  saveEndpoint(input, id = null) {
    this.syncRegistry();
    let a = id ? this.get(id) : null;
    if (id && !a?.api) throw new Error(`no such endpoint: ${id}`);
    // a change names only what is different; the provider name stays, since roles refer to it
    if (a) input = { api: a.api, baseUrl: a.baseUrl, keyEnv: a.keyEnv, label: a.label, ...Object.fromEntries(Object.entries(input).filter(([, v]) => v != null)), name: a.harness };
    const e = cleanEndpoint(input, HARNESSES);
    // one API style and URL per name: a role that picks this name must always get the same provider
    const kin = this.accounts.find((x) => x.harness === e.name && x !== a);
    if (kin && (kin.api !== e.api || kin.baseUrl !== e.baseUrl)) throw new Error(`"${e.name}" already points at ${kin.baseUrl}; give this endpoint another name.`);
    const fields = { api: e.api, baseUrl: e.baseUrl, keyEnv: e.keyEnv, model: e.model ?? a?.model ?? null, label: e.label };
    if (a) {
      // a stored key belongs to the host it was given for
      if (a.baseUrl !== e.baseUrl && !e.key && !this.mock) setKey(a.id, null);
      Object.assign(a, fields, { authed: null, authMessage: null });
    } else {
      let i = this.accounts.filter((x) => x.harness === e.name).length + 1;
      while (this.get(`${e.name}-${i}`)) i++;
      a = fresh({ id: `${e.name}-${i}`, harness: e.name, configDir: null, ...fields });
      this.accounts.push(a);
    }
    if (!this.mock && (e.key || !id)) setKey(a.id, e.key || null);
    this.save(); this.publish(a);
    return a;
  }

  /** Check an endpoint for free (it only lists models). */
  async probe(a) {
    a.checking = true; this.publish(a);
    const r = this.mock ? { ok: true, message: null, models: [] } : await probeEndpoint(a);
    a.checking = false; a.authed = r.ok; a.authMessage = r.message;
    // a server with a single model leaves nothing to choose
    if (!a.model && r.models.length === 1) { a.model = r.models[0].id; this.save(); }
    this.publish(a);
    return r;
  }

  remove(id) {
    this.syncRegistry();
    const i = this.accounts.findIndex((a) => a.id === id);
    if (i < 0) return false;
    if (this.accounts[i].api && !this.mock) setKey(id, null);
    this.accounts.splice(i, 1);
    this.save();
    this.emit({ kind: 'account.remove', id });
    return true;
  }

  setEnabled(id, enabled) {
    this.syncRegistry();
    const account = this.get(id);
    if (!account) return false;
    account.enabled = enabled;
    this.save();
    this.publish(account);
    return true;
  }

  setModel(id, model) {
    this.syncRegistry();
    const account = this.get(id);
    if (!account) return false;
    if (!account.api && !['claude', 'codex'].includes(account.harness)) throw new Error('Model selection is not supported for this provider');
    if (model && !MODEL_ID.test(model)) throw new Error('Enter a valid model name');
    account.model = model || null;
    this.save(); this.publish(account); return true;
  }

  env(a) {
    if (!a?.configDir) return {};
    // agy keeps its token in the system keyring; hiding the keyring makes it use a separate login
    if (a.harness === 'antigravity') return { HOME: a.configDir, XDG_RUNTIME_DIR: join(a.configDir, 'run'), DBUS_SESSION_BUS_ADDRESS: null };
    const key = ENV_KEY[a.harness];
    return key ? { [key]: a.configDir } : {};
  }

  loginHint(a) {
    if (a.api) return a.keyEnv ? `set ${a.keyEnv}` : `ratchet models key ${a.id}`;
    if (a.harness === 'claude') return `CLAUDE_CONFIG_DIR=${a.configDir} claude   # then run /login`;
    if (a.harness === 'antigravity') return a.configDir ? 'sign in from the account panel (Google sign-in)' : 'uses the Antigravity app sign-in on this machine';
    if (a.harness !== 'codex') return `${ENV_KEY[a.harness] ? ENV_KEY[a.harness] + '=' + a.configDir + ' ' : ''}${a.harness}   # sign in once; isolation for this harness is unverified`;
    return `CODEX_HOME=${a.configDir} codex login --device-auth`;
  }

  free(a, cap) {
    // an account that was rate-limited for running too many agents at once runs fewer for a while
    const c = a.slotCapUntil > Date.now() ? Math.min(cap, a.slotCap) : cap;
    return a.limitedUntil <= Date.now() && a.load < c;
  }

  /** Brief rate limit (too many requests at once): cool down a minute and run one agent fewer for 15 minutes. */
  throttle(a) {
    const account = this.get(a.id); if (!account) return;
    account.slotCap = Math.max(1, Math.min(account.slotCapUntil > Date.now() ? account.slotCap : 99, account.load + 1) - 1);
    account.slotCapUntil = Date.now() + 15 * 60_000;
    account.limitedUntil = Math.max(account.limitedUntil || 0, Date.now() + 60_000);
    account.status = 'limited';
    this.publish(account);
  }

  /** Latest quota reading from the harness; a blocked window marks the account limited until it resets. */
  setQuota(a, q) {
    const account = this.get(a.id); if (!account || !q) return;
    account.quota = q;
    if (q.blocked && q.resetAt > Date.now()) { this.markLimited(account, q.resetAt); return; }
    this.publish(account);
  }

  markLimited(a, resetAt) {
    this.syncRegistry();
    const account = this.get(a.id);
    if (!account) return;
    // a limited account stays in use: it is skipped until its reset time and comes back by itself
    account.limitedUntil = Math.max(account.limitedUntil || 0, resetAt);
    account.status = 'limited';
    this.save();
    this.publish(account);
  }

  refresh(a) {
    if (a.limitedUntil && a.limitedUntil <= Date.now()) a.limitedUntil = 0;
    a.status = a.limitedUntil ? 'limited' : a.load > 0 ? 'working' : 'idle';
  }
}
