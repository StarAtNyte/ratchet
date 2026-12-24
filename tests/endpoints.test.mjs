import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdtempSync, readFileSync, writeFileSync, statSync, existsSync, symlinkSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const HOME = mkdtempSync(join(tmpdir(), 'ratchet-ep-'));
process.env.RATCHET_HOME = HOME;
writeFileSync(join(HOME, 'accounts.json'), '[]');
const { cleanEndpoint, isLocalHost, runEndpoint, runTool, endpointModels, mayWrite, setKey, keyOf } = await import('../src/endpoints.mjs');
const { AccountPool, pub } = await import('../src/accounts.mjs');
const { runCli } = await import('../src/harness.mjs');

const KEY = 'test-key-1234567890';
let server; let base; let handler; const seen = [];
before(async () => {
  server = createServer(async (req, res) => {
    let b = ''; for await (const c of req) b += c;
    const r = { url: req.url, headers: req.headers, body: b ? JSON.parse(b) : null }; seen.push(r);
    handler(r, res, seen.length);
  });
  await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
  base = `http://127.0.0.1:${server.address().port}`;
});
after(() => { server.closeAllConnections(); server.close(); });
const stream = (res, evs) => { res.writeHead(200, { 'content-type': 'text/event-stream' }); for (const e of evs) res.write(`data: ${JSON.stringify(e)}\n\n`); res.end('data: [DONE]\n\n'); };
const say = (res, text, finish = 'stop') => stream(res, [{ choices: [{ delta: { content: text } }] }, { choices: [{ delta: {}, finish_reason: finish }] }, { choices: [], usage: { prompt_tokens: 100, completion_tokens: 5, prompt_tokens_details: { cached_tokens: 40 } } }]);
const call = (res, name, args) => { const s = JSON.stringify(args); stream(res, [{ choices: [{ delta: { tool_calls: [{ index: 0, id: 'c1', function: { name, arguments: s.slice(0, 5) } }] } }] }, { choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: s.slice(5) } }] } }] }, { choices: [{ delta: {}, finish_reason: 'tool_calls' }] }]); };
const go = (extra = {}, acct = {}) => { const logs = []; seen.length = 0; const cwd = mkdtempSync(join(tmpdir(), 'ratchet-ws-')); return runEndpoint({ account: { id: 'x-1', harness: 'x', api: 'openai', baseUrl: `${base}/v1`, model: 'm', keyEnv: 'EP_KEY', ...acct }, env: {}, cwd, prompt: 'do it', mode: 'yolo', onLog: (l) => logs.push(l), retryMs: 1, ...extra }).then((r) => ({ r, logs, cwd })); };
process.env.EP_KEY = KEY;

test('endpoint input is checked and normalised', () => {
  assert.equal(cleanEndpoint({ name: 'openrouter' }).baseUrl, 'https://openrouter.ai/api/v1');
  assert.equal(cleanEndpoint({ name: 'mine', baseUrl: 'https://a.example/v1/chat/completions/' }).baseUrl, 'https://a.example/v1');
  assert.equal(cleanEndpoint({ name: 'mine', api: 'anthropic', baseUrl: 'https://a.example/v1/messages' }).baseUrl, 'https://a.example');
  assert.throws(() => cleanEndpoint({ name: 'mine', baseUrl: 'http://a.example/v1' }), /https/);
  assert.throws(() => cleanEndpoint({ name: 'mine', baseUrl: 'https://u:p@a.example/v1' }), /login/);
  assert.throws(() => cleanEndpoint({ name: 'mine', baseUrl: 'file:///etc/passwd' }), /https/);
  assert.throws(() => cleanEndpoint({ name: 'claude', baseUrl: 'https://a.example' }, ['claude']), /already/);
  assert.throws(() => cleanEndpoint({ name: 'openai', key: 'a b' }), /key/);
  assert.ok(isLocalHost('192.168.1.4') && isLocalHost('[::1]') && !isLocalHost('172.32.0.1') && !isLocalHost('10.evil.com'));
});

test('an OpenAI-style agent calls tools, sends results back and answers', async () => {
  handler = (r, res, n) => (n === 1 ? call(res, 'bash', { command: 'echo hi > a.txt; cat a.txt; echo "k=$EP_KEY"' }) : say(res, 'done'));
  const { r, logs, cwd } = await go();
  assert.equal(r.ok, true); assert.equal(r.text, 'done');
  assert.equal(readFileSync(join(cwd, 'a.txt'), 'utf8'), 'hi\n');
  assert.equal(seen[0].headers.authorization, `Bearer ${KEY}`);
  const msgs = seen[1].body.messages;
  assert.deepEqual(msgs.map((m) => m.role), ['system', 'user', 'assistant', 'tool']);
  assert.match(msgs[3].content, /hi\nk=\n\[exit 0\]/); // the command cannot see the key
  assert.equal(r.usage.input_tokens, 60); assert.equal(r.usage.cache_read_input_tokens, 40);
  assert.ok(logs.some((l) => l.kind === 'tool') && logs.filter((l) => l.kind === 'busy').length === 2);
});

test('an Anthropic-style agent replays thinking unchanged and returns tool results', async () => {
  handler = (r, res, n) => {
    if (n === 1) return stream(res, [
      { type: 'message_start', message: { usage: { input_tokens: 10, cache_read_input_tokens: 7 } } },
      { type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: '', signature: '' } },
      { type: 'content_block_delta', index: 0, delta: { type: 'signature_delta', signature: 'SIG' } }, { type: 'content_block_stop', index: 0 },
      { type: 'content_block_start', index: 1, content_block: { type: 'tool_use', id: 't1', name: 'write_file', input: {} } },
      { type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: '{"path":"b.txt",' } },
      { type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: '"content":"yo"}' } },
      { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 3 } }]);
    return stream(res, [{ type: 'message_start', message: { usage: { input_tokens: 1 } } }, { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } }, { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'ok' } }, { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 1 } }]);
  };
  const { r, cwd } = await go({}, { api: 'anthropic', baseUrl: base });
  assert.equal(r.text, 'ok'); assert.equal(readFileSync(join(cwd, 'b.txt'), 'utf8'), 'yo');
  assert.equal(seen[0].url, '/v1/messages'); assert.equal(seen[0].headers['x-api-key'], KEY);
  const [, asst, res] = seen[1].body.messages;
  assert.deepEqual(asst.content[0], { type: 'thinking', thinking: '', signature: 'SIG' });
  assert.deepEqual(asst.content[1].input, { path: 'b.txt', content: 'yo' });
  assert.equal(res.content[0].tool_use_id, 't1');
  assert.equal(r.usage.output_tokens, 4);
});

test('brief limits are retried; a used-up quota is reported as a limit; a bad key as signed out', async () => {
  handler = (r, res, n) => (n === 1 ? res.writeHead(429).end('{"error":{"message":"Too many requests"}}') : say(res, 'fine'));
  assert.equal((await go()).r.text, 'fine');
  handler = (r, res) => res.writeHead(429).end('{"error":{"message":"You exceeded your current quota","code":"insufficient_quota"}}');
  let { r } = await go(); assert.equal(r.limited, true); assert.ok(r.resetAt > Date.now()); assert.equal(seen.length, 1);
  handler = (q, res) => res.writeHead(401).end(`{"error":{"message":"Incorrect API key provided: ${KEY}"}}`);
  ({ r } = await go()); assert.equal(r.limited, false); assert.match(r.error, /^401/); assert.ok(!r.error.includes(KEY));
});

test('unknown optional fields are dropped, a full context starts over with a summary, a cut call does not run', async () => {
  handler = (r, res) => (r.body.stream_options ? res.writeHead(400).end('{"error":"unknown field stream_options"}') : say(res, 'a'));
  assert.equal((await go()).r.text, 'a');
  handler = (r, res, n) => (n === 1 ? call(res, 'bash', { command: 'echo step-one' }) : n === 2 ? res.writeHead(400).end('{"error":{"message":"maximum context length is 8192 tokens"}}') : say(res, 'b'));
  assert.equal((await go()).r.text, 'b');
  assert.equal(seen[2].body.messages.length, 2); assert.match(seen[2].body.messages[1].content, /\$ echo step-one/);
  handler = (r, res, n) => (n === 1 ? stream(res, [{ choices: [{ delta: { tool_calls: [{ index: 0, id: 'c', function: { name: 'bash', arguments: '{"command":"touch bad"}' } }] }, finish_reason: 'length' }] }]) : say(res, 'c'));
  const cut = await go(); assert.equal(cut.r.text, 'c'); assert.equal(existsSync(join(cut.cwd, 'bad')), false);
});

test('stopping an agent stops its command', async () => {
  handler = (r, res) => call(res, 'bash', { command: 'sleep 30' });
  const ac = new AbortController(); const t = Date.now(); setTimeout(() => ac.abort(), 400);
  const { r } = await go({ signal: ac.signal });
  assert.equal(r.ok, false); assert.equal(r.error, 'stopped'); assert.ok(Date.now() - t < 5000);
});

test('a redirect never carries the key to another host', async () => {
  handler = (r, res) => res.writeHead(307, { location: `${base}/elsewhere` }).end();
  const { r } = await go(); assert.equal(r.ok, false); assert.ok(!seen.some((s) => s.url === '/elsewhere'));
});

test('file tools: exact edits, and auto mode stays inside the workspace', async () => {
  const cwd = mkdtempSync(join(tmpdir(), 'ratchet-ws-')); const out = mkdtempSync(join(tmpdir(), 'ratchet-out-'));
  const t = (n, i, mode = 'auto') => runTool(n, i, { cwd, env: process.env, mode });
  await t('write_file', { path: 'd/f.txt', content: 'one two one' });
  assert.equal((await t('edit_file', { path: 'd/f.txt', old_text: 'one', new_text: '1' })).error, true);
  await t('edit_file', { path: 'd/f.txt', old_text: 'two', new_text: '$& 2' });
  assert.equal(readFileSync(join(cwd, 'd/f.txt'), 'utf8'), 'one $& 2 one');
  assert.match((await t('write_file', { path: join(out, 'x'), content: '' })).text, /outside/);
  symlinkSync(out, join(cwd, 'link')); assert.equal(mayWrite(join(cwd, 'link', 'x'), [cwd]), false);
  mkdirSync(join(cwd, '..cache')); assert.equal(mayWrite(join(cwd, '..cache', 'x'), [cwd]), true);
  assert.equal((await t('write_file', { path: join(out, 'x'), content: 'y' }, 'yolo')).error, undefined);
  assert.equal((await t('nope', {})).error, true); assert.equal((await t('bash', {})).error, true);
  const bg = Date.now(); assert.match((await t('bash', { command: 'sleep 20 & echo started' })).text, /started/); assert.ok(Date.now() - bg < 3000);
  const big = await t('bash', { command: 'seq 1 200000' }); assert.ok(big.text.length < 40000); assert.match(big.text, /200000\n\[exit 0\]$/);
});

test('registry: the key is stored apart, never published, and removed with the endpoint', async () => {
  handler = (r, res) => (r.url === '/v1/models' && r.headers.authorization === `Bearer ${KEY}` ? res.writeHead(200).end('{"data":[{"id":"good-model"},{"id":"text-embedding-3"},{"id":"no-tools","supported_parameters":["temperature"]}]}') : res.writeHead(401).end('{}'));
  const events = []; const pool = new AccountPool((e) => events.push(e));
  const a = pool.saveEndpoint({ name: 'mine', baseUrl: `${base}/v1`, key: KEY });
  assert.equal(a.id, 'mine-1');
  const r = await pool.probe(a);
  assert.equal(r.ok, true); assert.deepEqual(r.models.map((m) => m.id), ['good-model']); assert.equal(a.model, 'good-model');
  assert.ok(!readFileSync(join(HOME, 'accounts.json'), 'utf8').includes(KEY)); assert.ok(!JSON.stringify([events, pub(a)]).includes(KEY)); assert.equal(pub(a).hasKey, true);
  assert.equal(statSync(join(HOME, 'keys.json')).mode & 0o777, 0o600);
  const again = new AccountPool(() => {}).get('mine-1'); assert.equal(again.baseUrl, `${base}/v1`); assert.equal(again.api, 'openai'); assert.equal(keyOf(again), KEY);
  assert.equal(pool.saveEndpoint({ name: 'mine', baseUrl: `${base}/v1`, key: 'other' }).id, 'mine-2');
  assert.throws(() => pool.saveEndpoint({ name: 'mine', baseUrl: 'https://b.example/v1' }), /already points/);
  pool.remove('mine-2');
  pool.saveEndpoint({ baseUrl: 'https://b.example/v1' }, 'mine-1'); assert.equal(keyOf(a), ''); // the old host's key does not follow
  pool.remove('mine-1'); assert.equal(readFileSync(join(HOME, 'keys.json'), 'utf8').includes('mine'), false);
  setKey('z', 'k'); await assert.rejects(endpointModels({ id: 'none', api: 'openai', baseUrl: `${base}/v1` }), /401/);
});

test('the runner sends endpoint accounts to the API loop', async () => {
  handler = (r, res) => say(res, 'via runCli'); seen.length = 0;
  const r = await runCli({ harness: 'mine', account: { id: 'm-1', api: 'openai', baseUrl: `${base}/v1`, model: 'm', keyEnv: 'EP_KEY' }, env: {}, cwd: HOME, prompt: 'x', mode: 'yolo', onLog: () => {} });
  assert.equal(r.text, 'via runCli');
});
