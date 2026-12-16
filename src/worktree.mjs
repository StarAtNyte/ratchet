/**
 * One git worktree per ticket. A ticket works on its own copy of the workspace, taken when it starts (uncommitted
 * changes and earlier accepted tickets included); its changes reach the workspace only when it is accepted, and are
 * thrown away otherwise. The workspace is never left half-merged: a patch that does not apply cleanly, even with a
 * three-way merge, is refused and the worktree is kept for you to look at.
 */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, rmSync, realpathSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { basename, join } from 'node:path';
import { createHash } from 'node:crypto';

const ID = { GIT_AUTHOR_NAME: 'Ratchet', GIT_AUTHOR_EMAIL: 'ratchet@localhost', GIT_COMMITTER_NAME: 'Ratchet', GIT_COMMITTER_EMAIL: 'ratchet@localhost' };
const git = (cwd, args, { env, input } = {}) => execFileSync('git', ['-c', 'core.hooksPath=/dev/null', '-C', cwd, ...args], {
  encoding: 'utf8', input, env: { ...process.env, ...ID, ...env }, timeout: 120000, maxBuffer: 256 * 1024 * 1024, stdio: ['pipe', 'pipe', 'pipe'],
});

/** True when the folder is the top of a git work tree with at least one commit. */
export function isRepo(dir) {
  try { return git(dir, ['rev-parse', '--show-toplevel']).trim() === realpathSync(dir) && !!git(dir, ['rev-parse', '--verify', '-q', 'HEAD']).trim(); } catch { return false; }
}

/** A commit of the workspace exactly as it is now (tracked and untracked, .gitignore respected), touching nothing. */
export function snapshot(repo) {
  const idx = join(tmpdir(), `ratchet-idx-${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  try {
    const env = { GIT_INDEX_FILE: idx };
    git(repo, ['read-tree', 'HEAD'], { env });
    git(repo, ['add', '-A', '--', '.', ':(exclude).ratchet'], { env });
    const tree = git(repo, ['write-tree'], { env }).trim();
    return git(repo, ['commit-tree', tree, '-p', 'HEAD', '-m', 'ratchet: workspace snapshot'], { env }).trim();
  } finally { rmSync(idx, { force: true }); }
}

export function treesRoot(repo) {
  const home = process.env.RATCHET_HOME ?? join(homedir(), '.ratchet');
  return join(home, 'worktrees', `${basename(repo)}-${createHash('sha1').update(repo).digest('hex').slice(0, 8)}`);
}

/** A fresh worktree for a ticket, at a snapshot of the workspace. Returns { path, base }. */
export function open(repo, key) {
  const path = join(treesRoot(repo), key.replace(/[^\w.-]+/g, '_'));
  if (existsSync(path)) close(repo, path);
  mkdirSync(treesRoot(repo), { recursive: true });
  const base = snapshot(repo);
  git(repo, ['worktree', 'add', '--detach', '-q', path, base]);
  return { path, base };
}

/** The ticket's changes against where it started, as a binary-safe patch ('' when it changed nothing). */
export function changes(path, base) {
  git(path, ['add', '-A']);
  return git(path, ['diff', '--cached', '--binary', base]);
}

/** Files the ticket changed, for summaries. */
export function changedFiles(path, base) {
  try { git(path, ['add', '-A']); return git(path, ['diff', '--cached', '--name-only', base]).split('\n').filter(Boolean); } catch { return []; }
}

const queue = new Map();
/**
 * Bring a ticket's changes into the workspace. Merges for one workspace happen one at a time. A plain apply first;
 * if the workspace moved on underneath (another ticket touched the same file), a three-way merge in a scratch
 * worktree, and only a clean result is applied. Returns { ok, files, conflict }.
 */
export function merge(repo, path, base) {
  const run = async () => {
    const patch = changes(path, base);
    if (!patch.trim()) return { ok: true, files: [] };
    const files = changedFiles(path, base);
    try { git(repo, ['apply', '--whitespace=nowarn', '-'], { input: patch }); return { ok: true, files }; } catch { /* try a three-way merge */ }
    const scratch = open(repo, `merge-${Date.now()}`);
    try {
      try { git(scratch.path, ['apply', '--3way', '--whitespace=nowarn', '-'], { input: patch }); } catch (e) {
        return { ok: false, files, conflict: String(e.stderr || e.message).split('\n').filter((l) => /conflict|error/i.test(l)).slice(0, 6).join('\n') || 'conflicting changes' };
      }
      const merged = changes(scratch.path, scratch.base);
      try { git(repo, ['apply', '--whitespace=nowarn', '-'], { input: merged }); return { ok: true, files, threeWay: true }; } catch (e) { return { ok: false, files, conflict: String(e.stderr || e.message).slice(0, 400) }; }
    } finally { close(repo, scratch.path); }
  };
  const prev = queue.get(repo) ?? Promise.resolve();
  const next = prev.then(run, run);
  queue.set(repo, next.catch(() => {}));
  return next;
}

export function close(repo, path) {
  try { git(repo, ['worktree', 'remove', '--force', path]); } catch { rmSync(path, { recursive: true, force: true }); }
  try { git(repo, ['worktree', 'prune']); } catch { /* fine */ }
}
