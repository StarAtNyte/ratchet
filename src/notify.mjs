/** Desktop alerts for moments you should not miss: a plan waiting for approval, a chat finishing, every account limited. */
import { spawn } from 'node:child_process';
import { platform } from 'node:os';

/** The alert an event deserves, or null. Shared by the server (when no page is open) and the page. */
export function alertFor(e, runs) {
  if (e.restored) return null;
  const goal = (id) => String(runs?.get?.(id)?.title || runs?.get?.(id)?.task || '').split('\n')[0].slice(0, 80);
  if (e.kind === 'org.approval' && e.pending) return { title: 'Approval needed', body: `${goal(e.runId)}: ${e.card?.text ?? 'the director is waiting for you'}`, key: `ap|${e.runId}|${e.t}` };
  if (e.kind === 'run.end' && ['done', 'failed'].includes(e.status) && e.note !== 'answered') return { title: e.status === 'done' ? 'Chat finished' : 'Chat stopped on an error', body: goal(e.runId) || e.runId, key: `end|${e.runId}` };
  if (e.kind === 'pool.wait') return { title: 'Every account is limited', body: `Work waits until ${new Date(e.until).toLocaleTimeString()}.`, key: `wait|${Math.round(e.until / 60000)}` };
  return null;
}

const sent = new Map();
export function desktop({ title, body, key }) {
  if (key && sent.has(key)) return;
  if (key) { sent.set(key, Date.now()); if (sent.size > 500) sent.delete(sent.keys().next().value); }
  const [cmd, args] = platform() === 'darwin'
    ? ['osascript', ['-e', `display notification ${JSON.stringify(body)} with title ${JSON.stringify(`Ratchet: ${title}`)}`]]
    : ['notify-send', ['--app-name=Ratchet', `Ratchet: ${title}`, body]];
  try { const p = spawn(cmd, args, { stdio: 'ignore', detached: true }); p.on('error', () => {}); p.unref(); } catch { /* no notifier on this machine */ }
}
