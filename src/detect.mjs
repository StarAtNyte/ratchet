/**
 * Find the harnesses and logins already on this machine, so setup is one click:
 *  - CLIs on PATH and in common install folders (claude, codex, agy, opencode, gemini, with suffixes like claude2);
 *  - wrapper scripts that point a CLI at another config folder (exec env CLAUDE_CONFIG_DIR=~/.claude-2 claude "$@");
 *  - config folders in the home directory (~/.claude-3, ~/.codex-account-2, …).
 * Each candidate says whether a saved login exists. Nothing here runs a CLI or reads a token's value.
 */
import { homedir } from 'node:os';
import { join, delimiter, basename, resolve } from 'node:path';
import { readdirSync, statSync, readFileSync, existsSync, accessSync, constants, realpathSync } from 'node:fs';

const HOME = homedir();
const BIN = { claude: 'claude', codex: 'codex', agy: 'antigravity', opencode: 'opencode', gemini: 'gemini' };
const ENV_OF = { CLAUDE_CONFIG_DIR: 'claude', CODEX_HOME: 'codex', GEMINI_CLI_HOME: 'gemini' };
const DEFAULT_DIR = { claude: join(HOME, '.claude'), codex: join(HOME, '.codex') };
const NAME_RE = /^(claude|codex|agy|opencode|gemini)([-_]?[\w]{0,12})?$/;

const isExec = (p) => { try { accessSync(p, constants.X_OK); return statSync(p).isFile(); } catch { return false; } };
const expand = (v) => String(v).replace(/^["']|["']$/g, '').replace(/^~(?=$|\/)/, HOME).replace(/\$\{?HOME\}?/g, HOME);

/** Saved-login check by files only (no CLI call, no token read). null = unknown. */
export function hasLogin(harness, configDir) {
  const dir = configDir ?? DEFAULT_DIR[harness];
  try {
    if (harness === 'claude') {
      if (existsSync(join(dir, '.credentials.json'))) return true;
      // the default profile keeps its account in ~/.claude.json; other profiles inside their folder
      const meta = configDir ? join(dir, '.claude.json') : join(HOME, '.claude.json');
      return existsSync(meta) && /"oauthAccount"\s*:\s*\{/.test(readFileSync(meta, 'utf8').slice(0, 2_000_000));
    }
    if (harness === 'codex') return existsSync(join(dir, 'auth.json'));
    if (harness === 'opencode') return existsSync(join(HOME, '.local', 'share', 'opencode', 'auth.json')) ? true : null;
    if (harness === 'gemini') return existsSync(join(configDir ?? join(HOME, '.gemini'), 'oauth_creds.json')) || null;
  } catch { /* unreadable */ }
  return null;
}

/** Same account folder? null and the harness's default folder are the same login. */
export function sameDir(harness, a, b) {
  const norm = (d) => { if (!d) return DEFAULT_DIR[harness] ?? null; try { return realpathSync(d); } catch { return resolve(d); } };
  return norm(a) === norm(b);
}

function readWrapper(path) {
  try {
    if (statSync(path).size > 16384) return null;
    const text = readFileSync(path, 'utf8');
    if (!text.startsWith('#!')) return null;
    const env = {};
    for (const m of text.matchAll(/\b(CLAUDE_CONFIG_DIR|CODEX_HOME|GEMINI_CLI_HOME)=("[^"]*"|'[^']*'|[^\s;]+)/g)) env[m[1]] = expand(m[2]);
    const target = /exec\s+(?:env\s+(?:\w+=\S+\s+)*)?("[^"]+"|\S+)/.exec(text)?.[1]?.replace(/^"|"$/g, '');
    return { env, target: target ? expand(target) : null };
  } catch { return null; }
}

export function searchDirs() {
  const dirs = new Set((process.env.PATH ?? '').split(delimiter).filter(Boolean));
  for (const d of [join(HOME, '.local', 'bin'), join(HOME, '.opencode', 'bin'), join(HOME, '.bun', 'bin'), join(HOME, 'go', 'bin'), join(HOME, '.npm-global', 'bin'), '/usr/local/bin', '/opt/homebrew/bin']) dirs.add(d);
  return [...dirs];
}

/**
 * What to register on its own. By default only the plain CLIs with their own logins: claude, codex, agy and opencode.
 * Extra profiles (wrappers like claude2, folders like ~/.claude-3) are added by hand, or listed in
 * ~/.ratchet/detect.json: {"accounts":[{"harness":"claude","configDir":"~/.claude-2"},{"harness":"codex"},…]}
 * (a list replaces the default), or {"all":true} to find every profile on the machine.
 */
export function detectConfig(home = HOME) {
  try { return JSON.parse(readFileSync(join(process.env.RATCHET_HOME ?? join(home, '.ratchet'), 'detect.json'), 'utf8')); } catch { return {}; }
}

export function detect(opts = {}) {
  const cfg = opts.config ?? detectConfig(opts.home);
  const all = detectAll({ ...opts, extras: opts.all ?? cfg.all === true });
  if (Array.isArray(cfg.accounts)) {
    return cfg.accounts.filter((a) => a && typeof a.harness === 'string').map((a) => {
      const configDir = a.configDir ? expand(a.configDir) : null;
      const hit = all.find((c) => c.harness === a.harness && sameDir(a.harness, c.configDir, configDir));
      return { harness: a.harness, configDir, bin: a.bin ?? hit?.bin ?? null, via: hit?.via ?? [], signedIn: hasLogin(a.harness, configDir), label: a.label ?? hit?.label ?? (configDir ? basename(configDir).replace(/^\./, '') : a.harness) };
    });
  }
  return all;
}

/** Every harness login this machine has, deduplicated by (harness, config folder); extras off: plain CLIs only. */
function detectAll({ dirs = searchDirs(), home = HOME, extras = false } = {}) {
  const found = [];
  const bins = {};
  const add = (c) => {
    if (found.some((f) => f.harness === c.harness && sameDir(c.harness, f.configDir, c.configDir))) {
      const f = found.find((x) => x.harness === c.harness && sameDir(c.harness, x.configDir, c.configDir));
      if (c.via && !f.via.includes(c.via)) f.via.push(...[c.via].flat());
      return;
    }
    found.push({ ...c, via: [c.via].flat().filter(Boolean) });
  };
  const seen = new Set();
  for (const dir of dirs) {
    let names = [];
    try { names = readdirSync(dir); } catch { continue; }
    for (const name of names) {
      const m = NAME_RE.exec(name);
      if (!m || seen.has(name)) continue;
      const path = join(dir, name);
      if (!isExec(path)) continue;
      seen.add(name);
      const w = readWrapper(path);
      const envKey = w && Object.keys(w.env).find((k) => ENV_OF[k]);
      if (envKey && !extras) continue;
      if (envKey) {
        // a wrapper: the account is the folder it points at, run with the real CLI
        add({ harness: ENV_OF[envKey], configDir: w.env[envKey], bin: null, via: name });
        continue;
      }
      const harness = BIN[m[1]];
      if (!extras && harness === 'gemini') continue;
      if (!m[2]) { bins[harness] = path; add({ harness, configDir: null, bin: (process.env.PATH ?? '').split(delimiter).includes(dir) ? null : path, via: name }); }
    }
  }
  // config folders without a wrapper: ~/.claude-3, ~/.codex-account-2, …
  let homeNames = [];
  try { homeNames = readdirSync(home); } catch { /* none */ }
  for (const name of extras ? homeNames : []) {
    const m = /^\.(claude|codex)([-_.].+)$/.exec(name);
    if (!m) continue;
    const p = join(home, name);
    try { if (!statSync(p).isDirectory()) continue; } catch { continue; }
    if (m[1] === 'codex' && !existsSync(join(p, 'auth.json')) && !existsSync(join(p, 'config.toml'))) continue;
    if (m[1] === 'claude' && !existsSync(join(p, '.claude.json')) && !existsSync(join(p, '.credentials.json')) && !existsSync(join(p, 'settings.json'))) continue;
    if (!bins[m[1]] && !found.some((f) => f.harness === m[1])) continue; // the CLI itself is not installed
    add({ harness: m[1], configDir: p, bin: null, via: `~/${name}` });
  }
  return found.map((c) => ({ ...c, signedIn: hasLogin(c.harness, c.configDir), label: c.via[0] ?? c.harness }));
}
