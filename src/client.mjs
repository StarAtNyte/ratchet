/** Talk to the Ratchet server on this machine: find it, start it, call it, follow its events. */
import { readFileSync, existsSync, mkdirSync, openSync, rmSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

export const HOME = process.env.RATCHET_HOME ?? join(homedir(), '.ratchet');
export const urlFile = join(HOME, 'url');
const BIN = fileURLToPath(new URL('../bin/ratchet.mjs', import.meta.url));
const readUrl = () => { try { return readFileSync(urlFile, 'utf8').trim(); } catch { return ''; } };

/** The link of the running server, or null. */
export async function running() {
  const link = readUrl();
  if (!link) return null;
  try { const r = await fetch(new URL('/api/health', link), { signal: AbortSignal.timeout(1500) }); return r.ok ? link : null; } catch { return null; }
}

/** Start the server in the background, so it outlives this terminal. Returns its link. */
export async function start({ dir, port = 7777, mock = false }) {
  mkdirSync(HOME, { recursive: true });
  rmSync(urlFile, { force: true });
  const log = join(HOME, 'server.log');
  const out = openSync(log, 'a');
  const child = spawn(process.execPath, [BIN, dir, '--port', String(port), ...(mock ? ['--mock'] : []), '--foreground', '--no-open'], { cwd: dir, detached: true, stdio: ['ignore', out, out] });
  let gone = false; child.on('exit', () => { gone = true; }); child.on('error', () => { gone = true; });
  child.unref();
  for (let i = 0; i < 300 && !gone; i++) { if (existsSync(urlFile) && readUrl()) return { link: readUrl(), pid: child.pid }; await new Promise((r) => setTimeout(r, 50)); }
  const tail = (() => { try { return readFileSync(log, 'utf8').slice(-3000); } catch { return ''; } })();
  if (/EADDRINUSE/.test(tail)) throw new Error(`port ${port} is in use by another program. Choose another:  ratchet --port ${Number(port) + 1}`);
  throw new Error(`Ratchet did not start; see ${log}`);
}

export class Client {
  constructor(link) { const u = new URL(link); this.link = link; this.base = u.origin; this.token = u.searchParams.get('t') ?? ''; }

  async call(method, path, body) {
    let r;
    try { r = await fetch(this.base + path, { method, headers: { 'x-ratchet-token': this.token, 'content-type': 'application/json' }, body: body ? JSON.stringify(body) : undefined }); } catch { throw new Error('Ratchet is not answering. It may have been stopped; start it again with  ratchet'); }
    if (r.status === 204) return null;
    const text = await r.text();
    let j = null; try { j = JSON.parse(text); } catch { /* plain text */ }
    if (!r.ok) throw new Error(j?.error || text || `${r.status} ${r.statusText}`);
    return j;
  }

  /** Every event, past ones first, then {kind:'ready'}, then live ones. Reconnects until the signal aborts. */
  async follow(onEvent, { signal, onLost } = {}) {
    while (!signal?.aborted) {
      try {
        const r = await fetch(`${this.base}/api/events?lite=1`, { headers: { 'x-ratchet-token': this.token }, signal });
        if (!r.ok) throw new Error(`events: ${r.status}`);
        const dec = new TextDecoder(); let buf = '';
        for await (const c of r.body) {
          buf += dec.decode(c, { stream: true });
          let i;
          while ((i = buf.indexOf('\n\n')) >= 0) {
            const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
            if (!chunk.startsWith('data: ')) continue;
            const e = JSON.parse(chunk.slice(6));
            if (e.kind === 'batch') e.events.forEach(onEvent); else onEvent(e);
          }
        }
      } catch { /* closed; try again below */ }
      if (signal?.aborted) return;
      if (onLost && (await onLost()) === false) return;
      await new Promise((ok) => setTimeout(ok, 1000));
    }
  }
}
