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
import { existsSync, mkdirSync, rmSync, realpathSync, statSync, symlinkSync, writeFileSync, lstatSync } from 'node:fs';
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
export function merge(repo, tree) {
  const run = async () => {
    const patch = changes(tree);
    if (!patch.trim()) return { ok: true, files: [] };
    const files = changedFiles(tree);
    try { git(repo.dir, ['apply', '--whitespace=nowarn', '-'], { input: patch, env: repo.env }); return { ok: true, files }; } catch { /* try a three-way merge */ }
    const scratch = open(repo, `merge-${Date.now()}`);
    try {
      try { git(scratch.path, ['apply', '--3way', '--whitespace=nowarn', '-'], { input: patch }); } catch (e) {
        return { ok: false, files, conflict: String(e.stderr || e.message).split('\n').filter((l) => /conflict|error/i.test(l)).slice(0, 6).join('\n') || 'conflicting changes' };
      }
      const merged = changes(scratch);
      try { git(repo.dir, ['apply', '--whitespace=nowarn', '-'], { input: merged, env: repo.env }); return { ok: true, files, threeWay: true }; } catch (e) { return { ok: false, files, conflict: String(e.stderr || e.message).slice(0, 400) }; }
    } finally { close(repo, scratch.path); }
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
