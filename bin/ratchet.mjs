#!/usr/bin/env node
import { resolve, join } from 'node:path';
import { existsSync, statSync, readFileSync, writeFileSync, mkdirSync, rmSync } from 'node:fs';
import { execFileSync, spawn } from 'node:child_process';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';

const HOME = process.env.RATCHET_HOME ?? join(homedir(), '.ratchet');
const UNIT = join(homedir(), '.config', 'systemd', 'user', 'ratchet.service');
const args = process.argv.slice(2);
const flag = (n) => args.includes(n);
const val = (n, d) => { const i = args.indexOf(n); return i >= 0 ? args[i + 1] : d; };

if (flag('-v') || flag('--version')) {
  console.log(JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version);
  process.exit(0);
}
if (flag('-h') || flag('--help')) {
  console.log(`ratchet [folder]                     open Ratchet in the browser (the default)
ratchet cli [folder]                 the same chats in this terminal: type a goal, talk to the lead (also: ratchet tui)
ratchet run [options] "<goal>"       one goal without a prompt; prints the result, exit code 0 when it finished
        -m <mode>  --quick | --deep  --budget <usd>
ratchet models [add|use|key|rm|<name>]   models through API endpoints (OpenAI- or Anthropic-compatible, hosted or local)
ratchet team [role harness[:model]]  who plays which role
ratchet accounts | account ...       logins of the CLI harnesses
ratchet chats                        chats of every workspace
ratchet url | stop                   link to, or stop, the running Ratchet
ratchet service install|uninstall|status|restart|logs

  Both the terminal and the browser use one Ratchet in the background, so closing either does not stop your chats.
  It keeps going until you stop them, run  ratchet stop , or shut the computer down.

  folder        workspace the agents work in (default: the current folder)
  --port 7777   port of the local server
  --mock        simulated agents, burns no quota
  --no-open     do not launch the browser
  --foreground  stay attached to this terminal (logs here, Ctrl+C stops)`);
  process.exit(0);
}

const sh = (cmd, a, opts = {}) => execFileSync(cmd, a, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], ...opts });
const urlFile = join(HOME, 'url');

if (args[0] === 'url') {
  if (!existsSync(urlFile)) { console.error('Ratchet is not running (no url recorded). Start it with: ratchet  (browser)  or  ratchet cli  (terminal)'); process.exit(1); }
  console.log(readFileSync(urlFile, 'utf8').trim());
  process.exit(0);
}

if (args[0] === 'stop') {
  let pid = 0;
  try { pid = Number(readFileSync(join(HOME, 'pid'), 'utf8')); } catch { /* none */ }
  if (!pid) { console.log('Ratchet is not running'); process.exit(0); }
  try { process.kill(pid, 'SIGTERM'); console.log(`stopped Ratchet (pid ${pid})`); } catch { console.log('Ratchet was not running'); }
  rmSync(join(HOME, 'pid'), { force: true }); rmSync(urlFile, { force: true });
  process.exit(0);
}

if (args[0] === 'service') {
  const sub = args[1] ?? 'status';
  const systemctl = (...a) => sh('systemctl', ['--user', ...a]);
  try { sh('systemctl', ['--user', '--version']); } catch { console.error('systemd user services are not available on this machine'); process.exit(1); }
  if (sub === 'install') {
    const port = Number(val('--port', 7777));
    const bin = fileURLToPath(import.meta.url);
    mkdirSync(join(homedir(), '.config', 'systemd', 'user'), { recursive: true });
    writeFileSync(UNIT, `[Unit]
Description=Ratchet swarm research web terminal
After=default.target

[Service]
Type=simple
ExecStart=${process.execPath} ${bin} --service --no-open --port ${port}
Restart=on-failure
RestartSec=3
WorkingDirectory=${homedir()}
Environment=PATH=${process.env.PATH}

[Install]
WantedBy=default.target
`);
    systemctl('daemon-reload');
    systemctl('enable', '--now', 'ratchet.service');
    console.log(`installed and started: ${UNIT}`);
    console.log('Ratchet now runs in the background and starts again at every login.');
    console.log('To keep it running even while you are logged out:  loginctl enable-linger $USER');
    setTimeout(() => { try { console.log(`open: ${readFileSync(urlFile, 'utf8').trim()}`); } catch { console.log('open: run  ratchet url  in a moment'); } process.exit(0); }, 2500);
  } else if (sub === 'uninstall') {
    try { systemctl('disable', '--now', 'ratchet.service'); } catch { /* not installed */ }
    rmSync(UNIT, { force: true });
    systemctl('daemon-reload');
    console.log('removed the ratchet service');
    process.exit(0);
  } else if (sub === 'restart') {
    systemctl('restart', 'ratchet.service'); console.log('restarted'); process.exit(0);
  } else if (sub === 'logs') {
    spawn('journalctl', ['--user', '-u', 'ratchet.service', '-n', '100', '-f'], { stdio: 'inherit' });
  } else {
    try { console.log(systemctl('status', 'ratchet.service', '--no-pager', '-n', '5')); } catch (e) { console.log(e.stdout || 'not installed. Run: ratchet service install'); }
    process.exit(0);
  }
} else if (!flag('--service') && !flag('--foreground')) {
  // a client of the background server: the browser by default,  cli  (or  tui ) for this terminal
  const die = (e) => { console.error(e.message); process.exit(1); };
  const isDir = (d) => existsSync(d) && statSync(d).isDirectory();
  const port = Number(val('--port', 7777));
  const { main, openUrl, VERBS } = await import('../src/cli.mjs');
  if (VERBS.includes(args[0])) {
    // flags of a verb are its own; only the launcher's are taken out here
    const rest = args.slice(1).filter((a, i, l) => a !== '--mock' && a !== '--port' && l[i - 1] !== '--port');
    process.exitCode = await main({ verb: args[0], rest, dir: process.cwd(), port, mock: flag('--mock') }).catch(die);
    process.exit();
  }
  const term = ['cli', 'tui', 'term'].includes(args[0]);
  const web = !term;
  const want = (term || args[0] === 'web' ? args.slice(1) : args).filter((a, i, l) => !a.startsWith('-') && l[i - 1] !== '--port')[0];
  const dir = want ? resolve(want) : process.cwd();
  if (!isDir(dir)) die(new Error(`not a folder: ${dir}${want && !want.includes('/') ? `   (to start work:  ratchet run "${args.join(' ')}")` : ''}`));
  if (term) { await main({ dir, explicitDir: !!want, port, mock: flag('--mock') }).catch(die); process.exit(); }
  const { running, start } = await import('../src/client.mjs');
  let link = await running();
  if (link) console.log(`Ratchet is already running: ${link}${want ? '\nSwitch folders from inside the app, or run  ratchet stop  first.' : ''}`);
  else {
    const s = await start({ dir, port, mock: flag('--mock') }).catch(die); link = s.link;
    console.log(`Ratchet is running in the background (pid ${s.pid}).\n  open  ${link}\n  stop  ratchet stop\n  logs  ${join(HOME, 'server.log')}`);
  }
  if (!flag('--no-open')) openUrl(link);
} else {
  const { startServer } = await import('../src/server.mjs');
  const service = flag('--service');
  mkdirSync(HOME, { recursive: true });
  const positional = (['web', 'cli', 'tui', 'term'].includes(args[0]) ? args.slice(1) : args).filter((a, i, args) => !a.startsWith('--') && args[i - 1] !== '--port');
  writeFileSync(join(HOME, 'pid'), String(process.pid));
  let dir = positional[0] ? resolve(positional[0]) : process.cwd();
  if (service && !positional[0]) {
    // a service has no meaningful cwd: reopen the last workspace
    try { const last = JSON.parse(readFileSync(join(HOME, 'state.json'), 'utf8')).recent?.find((d) => existsSync(d)); if (last) dir = last; } catch { dir = homedir(); }
  }
  if (!existsSync(dir) || !statSync(dir).isDirectory()) { console.error(`not a folder: ${dir}`); process.exit(1); }
  await startServer({ dir, port: Number(val('--port', 7777)), mock: flag('--mock'), open: !flag('--no-open') && !service, stableToken: service });
}
