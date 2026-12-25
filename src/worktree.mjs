/**
 * One isolated copy of the workspace per ticket. A ticket works on its own copy, taken when it starts (uncommitted
 * changes and earlier accepted tickets included); its changes reach the workspace only when it is accepted, and are
 * thrown away otherwise. The workspace is never left half-merged: a patch that does not apply cleanly, even with a
 * three-way merge, is refused and the copy is kept for you to look at.
 *
 * In a git repository the copies are git worktrees of it. Any other folder gets a private git store under
 * ~/.ratchet/shadow/ that tracks it from outside: nothing is written into the folder itself.
 *
 * Big things are not copied: ignored folders (data, virtualenvs, node_modules), files over 5 MB and folders with
 * thousands of files are linked into each copy instead, so agents can read them at no cost. Writes into linked
 * paths go straight to the workspace (outputs and caches); everything else is isolated.
 */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, realpathSync, statSync, symlinkSync, writeFileSync, lstatSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { createHash } from 'node:crypto';

const ID = { GIT_AUTHOR_NAME: 'Ratchet', GIT_AUTHOR_EMAIL: 'ratchet@localhost', GIT_COMMITTER_NAME: 'Ratchet', GIT_COMMITTER_EMAIL: 'ratchet@localhost' };
const git = (cwd, args, { env, input } = {}) => execFileSync('git', ['-c', 'core.hooksPath=/dev/null', '-c', 'core.quotepath=off', '-C', cwd, ...args], {
  encoding: 'utf8', input, env: { ...process.env, ...ID, ...env }, timeout: 300000, maxBuffer: 512 * 1024 * 1024, stdio: ['pipe', 'pipe', 'pipe'],
});
const home = () => process.env.RATCHET_HOME ?? join(homedir(), '.ratchet');
const tag = (dir) => `${basename(dir)}-${createHash('sha1').update(dir).digest('hex').slice(0, 8)}`;

const BIG_FILE = 5 * 1024 * 1024;
const BIG_DIR = 3000;
const SHADOW_EXCLUDE = ['.git/', '.ratchet/', '__pycache__/', '*.pyc', '.ipynb_checkpoints/', '.mypy_cache/', '.pytest_cache/', '.ruff_cache/', '.DS_Store',
  'node_modules/', '.venv/', 'venv/', '.env/', '.tox/', '.cache/', 'wandb/', 'mlruns/', 'lightning_logs/', '*.ckpt', '*.pt', '*.pth', '*.safetensors', '*.onnx'];
const NO_LINK = /(^|\/)(\.git|\.ratchet|__pycache__|\.ipynb_checkpoints|\.mypy_cache|\.pytest_cache|\.ruff_cache)(\/|$)|\.pyc$|\.DS_Store$/;

/** True when the folder is the top of a git work tree with at least one commit. */
export function isRepo(dir) {
  try { return git(dir, ['rev-parse', '--show-toplevel']).trim() === realpathSync(dir) && !!git(dir, ['rev-parse', '--verify', '-q', 'HEAD']).trim(); } catch { return false; }
}

/**
 * The git store for a workspace: the repository itself, or a private shadow store for a folder without git.
 * Returns { dir, env, shadow } or null when git is not available.
 */
export function repoFor(dir) {
  try { git(tmpdir(), ['--version']); } catch { return null; }
  dir = realpathSync(dir);
  if (isRepo(dir)) return { dir, env: {}, shadow: false };
  const gd = join(home(), 'shadow', `${tag(dir)}.git`);
  const env = { GIT_DIR: gd, GIT_WORK_TREE: dir };
  if (!existsSync(join(gd, 'HEAD'))) {
    mkdirSync(dirname(gd), { recursive: true });
    git(tmpdir(), ['init', '--bare', '-q', gd]);
    git(tmpdir(), ['--git-dir', gd, 'config', 'core.bare', 'false']);
    git(tmpdir(), ['--git-dir', gd, 'config', 'core.worktree', dir]);
    const root = git(dir, ['commit-tree', '4b825dc642cb6eb9a060e54bf8d69288fbee4904', '-m', 'ratchet: shadow root'], { env }).trim();
    git(dir, ['update-ref', 'refs/heads/ratchet', root], { env });
    git(dir, ['symbolic-ref', 'HEAD', 'refs/heads/ratchet'], { env });
  }
  writeFileSync(join(gd, 'info', 'exclude'), `${SHADOW_EXCLUDE.join('\n')}\n`);
  return { dir, env, shadow: true };
}

/**
 * Paths not to copy: untracked files over 5 MB and folders holding thousands of untracked files. Paths are
 * relative to the workspace; folders end in '/'.
 */
const heavyCache = new Map();
function heavy(repo) {
  const c = heavyCache.get(repo.dir);
  if (c && Date.now() - c.t < 120000) return c.list;
  const list = scanHeavy(repo);
  heavyCache.set(repo.dir, { t: Date.now(), list });
  return list;
}
function scanHeavy(repo) {
  const out = [];
  let list = [];
  try { list = git(repo.dir, ['ls-files', '-o', '--exclude-standard', '-z'], { env: repo.env }).split('\0').filter(Boolean); } catch { return out; }
  const per = new Map();
  for (const f of list) {
    const parts = f.split('/');
    for (let d = 1; d < Math.min(parts.length, 4); d++) { const k = `${parts.slice(0, d).join('/')}/`; per.set(k, (per.get(k) ?? 0) + 1); }
  }
  const bigDirs = [...per.entries()].filter(([, n]) => n > BIG_DIR).map(([k]) => k).sort((a, b) => a.length - b.length)
    .filter((k, i, all) => !all.slice(0, i).some((p) => k.startsWith(p)));
  out.push(...bigDirs);
  for (const f of list) {
    if (bigDirs.some((d) => f.startsWith(d))) continue;
    try { if (statSync(join(repo.dir, f)).size > BIG_FILE) out.push(f); } catch { /* gone */ }
  }
  return out;
}

// ---------- the user's own history: commits made as them, never as an agent ----------
/** git as the user: their name and email from their config, no identity of Ratchet's or an agent's. */
const ugit = (cwd, args, { input, timeout = 120000 } = {}) => {
  const env = { ...process.env };
  for (const k of Object.keys(env)) if (/^GIT_(AUTHOR|COMMITTER)_|^GIT_DIR$|^GIT_WORK_TREE$|^GIT_INDEX_FILE$/.test(k)) delete env[k];
  return execFileSync('git', ['-c', 'core.hooksPath=/dev/null', '-c', 'core.quotepath=off', '-C', cwd, ...args], { encoding: 'utf8', input, env, timeout, maxBuffer: 64 * 1024 * 1024, stdio: ['pipe', 'pipe', 'pipe'] });
};
/** A commit message with no co-author, sign-off or "generated with" lines: you are the only contributor. */
export function tidyMessage(m) {
  return String(m ?? '').split('\n')
    .filter((l) => !/^\s*(co-authored-by|signed-off-by|generated[- ]with|assisted[- ]by)\b/i.test(l) && !/🤖|generated (with|by) .*\b(claude|codex|gemini|antigravity|opencode|ai)\b/i.test(l))
    .join('\n').replace(/\n{3,}/g, '\n\n').trim() || 'Update';
}
const gitErr = (e) => String(e?.stderr || e?.message || e).split('\n').filter(Boolean).slice(-3).join(' ').slice(0, 300);

/** Commit these paths (only these: anything else you have changed stays as it is), as you. */
export function commitWork(repo, files, message) {
  if (!repo || repo.shadow) return { ok: false, skipped: 'not a git repository' };
  if (!files?.length) return { ok: false, skipped: 'nothing changed' };
  try {
    ugit(repo.dir, ['add', '-A', '--', ...files]);
    if (!ugit(repo.dir, ['diff', '--cached', '--name-only', '--', ...files]).trim()) return { ok: false, skipped: 'nothing changed' };
    ugit(repo.dir, ['commit', '-q', '-m', tidyMessage(message), '--', ...files]);
    return { ok: true, sha: ugit(repo.dir, ['rev-parse', '--short', 'HEAD']).trim() };
  } catch (e) { return { ok: false, error: gitErr(e) }; }
}

/** Commit everything in the workspace (what .gitignore leaves out stays out), as you. */
export function commitAll(dir, message) {
  try {
    ugit(dir, ['add', '-A']);
    if (!ugit(dir, ['diff', '--cached', '--name-only']).trim()) return { ok: false, skipped: 'nothing to commit' };
    ugit(dir, ['commit', '-q', '-m', tidyMessage(message)]);
    return { ok: true, sha: ugit(dir, ['rev-parse', '--short', 'HEAD']).trim(), files: ugit(dir, ['show', '--name-only', '--format=', 'HEAD']).trim().split('\n').filter(Boolean).length };
  } catch (e) { return { ok: false, error: gitErr(e) }; }
}

/** Push the current branch: to its upstream, or to origin (setting the upstream) when it has none yet. */
export function pushWork(dir) {
  try {
    let up = ''; try { up = ugit(dir, ['rev-parse', '--abbrev-ref', '--symbolic-full-name', '@{u}']).trim(); } catch { /* no upstream yet */ }
    if (!up) {
      const remotes = ugit(dir, ['remote']).trim().split('\n').filter(Boolean);
      if (!remotes.length) return { ok: false, skipped: 'no remote' };
      const r = remotes.includes('origin') ? 'origin' : remotes[0];
      ugit(dir, ['push', '-q', '-u', r, 'HEAD'], { timeout: 180000 });
      return { ok: true, to: r };
    }
    ugit(dir, ['push', '-q'], { timeout: 180000 });
    return { ok: true, to: up };
  } catch (e) { return { ok: false, error: gitErr(e) }; }
}

/**
 * Make the workspace a git repository with a first commit, as you. Big data, virtualenvs and dependency folders go
 * in .gitignore first, so the history holds the work, not gigabytes of data.
 */
export function initRepo(dir) {
  dir = realpathSync(dir);
  if (isRepo(dir)) return { ok: true, existed: true };
  try {
    try { ugit(dir, ['rev-parse', '--show-toplevel']); } catch { ugit(dir, ['init', '-q', '-b', 'main']); }
    const always = ['.ratchet/', '.venv/', 'venv/', 'node_modules/', '__pycache__/', '*.pyc', '.ipynb_checkpoints/', '.DS_Store', '.env'];
    const big = scanHeavy({ dir, env: {} });
    const gi = join(dir, '.gitignore');
    const had = existsSync(gi) ? readFileSync(gi, 'utf8') : '';
    const add = [...always, ...big.map((p) => `/${p}`)].filter((p) => !had.split('\n').includes(p));
    if (add.length) writeFileSync(gi, `${had}${had && !had.endsWith('\n') ? '\n' : ''}${had ? '\n' : ''}# kept out of git by Ratchet: data, environments, caches\n${add.join('\n')}\n`);
    const c = commitAll(dir, 'Initial commit');
    return { ok: c.ok || c.skipped === 'nothing to commit', sha: c.sha, files: c.files ?? 0, ignored: big, error: c.error };
  } catch (e) { return { ok: false, error: gitErr(e) }; }
}

/** A private GitHub repository for the workspace, through gh, pushed; null when gh is missing or not signed in. */
export function publishGithub(dir, name) {
  try { execFileSync('gh', ['auth', 'status'], { stdio: 'ignore', timeout: 20000 }); } catch { return { ok: false, error: 'the GitHub CLI (gh) is not installed or not signed in: run  gh auth login' }; }
  try {
    const out = execFileSync('gh', ['repo', 'create', name, '--private', '--source', dir, '--remote', 'origin', '--push'], { encoding: 'utf8', timeout: 300000, stdio: ['ignore', 'pipe', 'pipe'] });
    return { ok: true, url: (/https:\/\/github\.com\/\S+/.exec(out) ?? [''])[0] };
  } catch (e) { return { ok: false, error: gitErr(e) }; }
}

/** Leave paths out of `git add` through an ignore list (naming them in a pathspec fails when one is already ignored). */
function excludes(paths) {
  const f = join(tmpdir(), `ratchet-ex-${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  const esc = (p) => p.replace(/\/$/, '').replace(/([*?[\]\\!#])/g, '\\$1');
  writeFileSync(f, ['/.ratchet', ...paths.map((p) => `/${esc(p)}`)].join('\n') + '\n');
  return { args: ['-c', `core.excludesFile=${f}`], done: () => rmSync(f, { force: true }) };
}

/** A commit of the workspace as it is now (heavy paths left out), touching nothing in it. */
export function snapshot(repo, skip = []) {
  const idx = join(tmpdir(), `ratchet-idx-${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  try {
    const env = { ...repo.env, GIT_INDEX_FILE: idx };
    git(repo.dir, ['read-tree', 'HEAD'], { env });
    const ex = excludes(skip);
    try { git(repo.dir, [...ex.args, 'add', '-A', '--', '.'], { env }); } finally { ex.done(); }
    const tree = git(repo.dir, ['write-tree'], { env }).trim();
    return git(repo.dir, ['commit-tree', tree, '-p', 'HEAD', '-m', 'ratchet: workspace snapshot'], { env }).trim();
  } finally { rmSync(idx, { force: true }); }
}

export function treesRoot(repo) { return join(home(), 'worktrees', tag(repo.dir)); }

/** A fresh copy for a ticket, at a snapshot of the workspace. Returns { path, base, links }. */
export function open(repo, key) {
  const path = join(treesRoot(repo), key.replace(/[^\w.-]+/g, '_'));
  if (existsSync(path)) close(repo, path);
  mkdirSync(treesRoot(repo), { recursive: true });
  const big = heavy(repo);
  const base = snapshot(repo, big);
  git(repo.dir, ['worktree', 'add', '--detach', '-q', path, base], { env: repo.env });
  // what the copy does not hold is linked to the real thing: ignored paths and the heavy ones
  let ignored = [];
  try { ignored = git(repo.dir, ['ls-files', '-o', '-i', '--exclude-standard', '--directory', '-z'], { env: repo.env }).split('\0').filter(Boolean); } catch { /* none */ }
  const links = [...new Set([...ignored, ...big])].filter((p) => !NO_LINK.test(p.replace(/\/$/, ''))).slice(0, 2000);
  for (const p of links) {
    const rel = p.replace(/\/$/, '');
    const at = join(path, rel);
    try { lstatSync(at); continue; } catch { /* not there: link it */ }
    try { mkdirSync(dirname(at), { recursive: true }); symlinkSync(join(repo.dir, rel), at); } catch { /* skip */ }
  }
  return { path, base, links: [...new Set([...big, ...links])] }; // every path that is a link, never a change of the ticket's
}

/** The ticket's changes against where it started, as a binary-safe patch ('' when it changed nothing). */
export function changes(tree) {
  stage(tree);
  return git(tree.path, ['diff', '--cached', '--binary', tree.base]);
}
function stage(tree) {
  const ex = excludes(tree.links ?? []);
  try { git(tree.path, [...ex.args, 'add', '-A', '--', '.']); } finally { ex.done(); }
}

/** Files the ticket changed, for summaries. */
export function changedFiles(tree) {
  try { stage(tree); return git(tree.path, ['diff', '--cached', '--name-only', tree.base]).split('\n').filter(Boolean); } catch { return []; }
}

const queue = new Map();
/**
 * Bring a ticket's changes into the workspace. Merges for one workspace happen one at a time. A plain apply first;
 * if the workspace moved on underneath (another ticket touched the same file), a three-way merge in a scratch
 * copy, and only a clean result is applied. Returns { ok, files, conflict, threeWay }.
 */
/** File contents as bytes, or null when the file does not exist. */
const readOr = (p) => { try { return readFileSync(p); } catch { return null; } };
const baseOf = (repo, base, f) => { try { return execFileSync('git', ['-C', repo.dir, 'show', `${base}:${f}`], { env: { ...process.env, ...repo.env }, maxBuffer: 512 * 1024 * 1024, stdio: ['ignore', 'pipe', 'ignore'] }); } catch { return null; } };
const same = (a, b) => (a === null ? b === null : b !== null && a.equals(b));
const binary = (b) => b !== null && b.subarray(0, 8000).includes(0);
/**
 * A three-way merge, file by file, against what the ticket started from: a file only the ticket changed is taken,
 * one only the workspace changed is kept, and one both changed is merged line by line (git merge-file). Nothing is
 * written unless every file merges cleanly. Returns { ok, files, threeWay } or { ok: false, files, conflicts, conflict }.
 */
export function mergeFiles(repo, tree, files) {
  const out = []; const conflicts = [];
  for (const f of files) {
    const theirs = readOr(join(tree.path, f));
    const base = baseOf(repo, tree.base, f);
    const ours = readOr(join(repo.dir, f));
    if (same(theirs, base) || same(ours, theirs)) continue; // nothing to bring
    if (same(ours, base)) { out.push([f, theirs]); continue; } // only the ticket changed it
    if (theirs === null || ours === null || binary(theirs) || binary(ours) || binary(base)) { conflicts.push(f); continue; } // deleted on one side, or binary, and changed on the other
    const dir = mkdtempSync(join(tmpdir(), 'ratchet-merge-'));
    try {
      writeFileSync(join(dir, 'ours'), ours); writeFileSync(join(dir, 'base'), base ?? Buffer.alloc(0)); writeFileSync(join(dir, 'theirs'), theirs);
      try { out.push([f, execFileSync('git', ['merge-file', '-p', join(dir, 'ours'), join(dir, 'base'), join(dir, 'theirs')], { maxBuffer: 512 * 1024 * 1024, stdio: ['ignore', 'pipe', 'pipe'] })]); }
      catch (e) { if (e.status > 0) conflicts.push(f); else throw e; }
    } finally { rmSync(dir, { recursive: true, force: true }); }
  }
  if (conflicts.length) return { ok: false, files, conflicts, conflict: `both this ticket and the workspace changed the same lines of: ${conflicts.join(', ')}` };
  for (const [f, data] of out) {
    const p = join(repo.dir, f);
    if (data === null) rmSync(p, { force: true }); else { mkdirSync(dirname(p), { recursive: true }); writeFileSync(p, data); }
  }
  return { ok: true, files, threeWay: true };
}

export function merge(repo, tree, opts = {}) {
  const run = async () => {
    const r = await apply();
    if (r.ok && opts.commit && !repo.shadow && r.files?.length) {
      r.commit = commitWork(repo, r.files, opts.commit);
      if (r.commit.ok && opts.push) r.push = pushWork(repo.dir);
    }
    return r;
  };
  const apply = async () => {
    const patch = changes(tree);
    if (!patch.trim()) return { ok: true, files: [] };
    const files = changedFiles(tree);
    try { git(repo.dir, ['apply', '--whitespace=nowarn', '-'], { input: patch, env: repo.env }); return { ok: true, files }; } catch { /* the workspace moved on: merge file by file */ }
    return mergeFiles(repo, tree, files);
  };
  const prev = queue.get(repo.dir) ?? Promise.resolve();
  const next = prev.then(run, run);
  queue.set(repo.dir, next.catch(() => {}));
  return next;
}

export function close(repo, path) {
  try { git(repo.dir, ['worktree', 'remove', '--force', path], { env: repo.env }); } catch { rmSync(path, { recursive: true, force: true }); }
  try { git(repo.dir, ['worktree', 'prune'], { env: repo.env }); } catch { /* fine */ }
}
