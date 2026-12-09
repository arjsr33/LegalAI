/** Exercise the serverless transport through real ephemeral HTTP connections. */
import assert from 'node:assert/strict';
import { once } from 'node:events';
import http from 'node:http';
import test from 'node:test';
import express from 'express';
import { createAccess, hashPassword } from '../src/access.mjs';
import { createVercelGateway, readProxyConfig, validateProxyConfig } from '../src/vercel-proxy.mjs';

const SECRET = 'proxy-fixture-key-'.repeat(4);
const ORIGIN = 'https://legal.example.com';
const PASSWORD = 'not-a-real-password-fixture';
const PASSWORD_HASH = await hashPassword(PASSWORD, '01'.repeat(16));
function deferred() { let resolve; const promise = new Promise(yes => { resolve = yes; }); return { promise, resolve }; }
async function listen(t, handler) {
  const server = typeof handler.listen === 'function' ? handler.listen(0, '127.0.0.1') : http.createServer(handler).listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => new Promise(resolve => { server.closeAllConnections(); server.close(resolve); }));
  return { server, base: `http://127.0.0.1:${server.address().port}` };
}
async function fixture(t, handler, options = {}) {
  const engine = await listen(t, handler);
  const gateway = await listen(t, createVercelGateway({ configuration: { engineOrigin: engine.base, proxySecret: SECRET, allowedOrigins: [ORIGIN] },
    allowHttpLoopbackForTests: true, ...options }));
  return { ...gateway, engine, request: (path, init) => fetch(gateway.base + path, init) };
}
async function body(request) { const chunks = []; for await (const chunk of request) chunks.push(chunk); return Buffer.concat(chunks); }
async function raw(base, path, options = {}) {
  return new Promise((resolve, reject) => {
    const upstream = new URL(base);
    const request = http.request({ hostname: upstream.hostname, port: upstream.port, path, ...options }, response => {
      const chunks = [];
      response.on('data', chunk => chunks.push(chunk));
      response.once('error', reject);
      response.once('end', () => resolve({ status: response.statusCode, headers: response.headers, body: Buffer.concat(chunks) }));
    });
    request.once('error', reject);
    request.end(options.body);
  });
}
async function within(promise, ms = 2000) {
  let timer;
  try { return await Promise.race([promise, new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('Expected HTTP event did not arrive')), ms); })]); }
  finally { clearTimeout(timer); }
}

test('Vercel entrypoint imports without MongoDB and production config has no HTTP test escape', async () => {
  const { default: app } = await import('../app.mjs');
  assert.equal(typeof app, 'function');
  assert.deepEqual(readProxyConfig({ VPS_API_URL: 'https://engine.example.com', VPS_PROXY_SECRET: SECRET, ALLOWED_FRONTEND_ORIGINS: ORIGIN }),
    { engineOrigin: 'https://engine.example.com', proxySecret: SECRET, allowedOrigins: ORIGIN });
  const baseConfig = { engineOrigin: 'https://engine.example.com', proxySecret: SECRET, allowedOrigins: [ORIGIN] };
  assert.equal(validateProxyConfig(baseConfig).origin, 'https://engine.example.com');
  for (const engineOrigin of ['http://engine.example.com', 'http://127.0.0.1:1234', 'https://localhost',
    'https://engine.example.com/path', 'https://user:password@engine.example.com', 'https://engine.example.com?x=1', 'https://engine.example.com#x']) {
    assert.throws(() => validateProxyConfig({ ...baseConfig, engineOrigin }), engineOrigin);
  }
  for (const proxySecret of [undefined, '', 'too-short', SECRET + '\n']) assert.throws(() => validateProxyConfig({ ...baseConfig, proxySecret }));
  for (const allowedOrigins of [undefined, [], '*', 'https://*.example.com', 'http://legal.example.com', ORIGIN + '/',
    ORIGIN + '/path', ORIGIN + '?x=1', 'https://user:password@legal.example.com']) {
    assert.throws(() => validateProxyConfig({ ...baseConfig, allowedOrigins }));
  }
  assert.throws(() => createVercelGateway({ timeoutMs: 300_000 }));
});

test('missing private settings fail closed with no upstream attempt or leaked metadata', async t => {
  let requests = 0;
  const { base } = await listen(t, createVercelGateway({ configuration: {}, fetchImpl: () => { requests++; throw new Error('unreachable'); } }));
  for (const path of ['/', '/api/session', '/api/health']) {
    const response = await fetch(base + path);
    assert.equal(response.status, 503); assert.match(response.headers.get('cache-control'), /no-store/);
    assert.ok(!JSON.stringify(await response.json()).includes(SECRET));
  }
  assert.equal(requests, 0);
});

test('allowed browsers can preflight and read configuration or connection errors while unlisted origins cannot', async t => {
  let attempts = 0;
  const { base } = await listen(t, createVercelGateway({ configuration: { allowedOrigins: [ORIGIN] },
    fetchImpl: () => { attempts++; throw new Error('Must not run without private settings'); } }));
  const preflight = await fetch(base + '/api/answer', { method: 'OPTIONS', headers: { origin: ORIGIN,
    'access-control-request-method': 'POST', 'access-control-request-headers': 'Content-Type' } });
  assert.equal(preflight.status, 204); assert.equal(preflight.headers.get('access-control-allow-origin'), ORIGIN);
  assert.equal(preflight.headers.get('access-control-allow-credentials'), 'true');
  assert.match(preflight.headers.get('access-control-allow-methods'), /POST/);
  const response = await fetch(base + '/api/answer', { method: 'POST', headers: { origin: ORIGIN,
    'content-type': 'application/json' }, body: '{"question":"refund"}' });
  assert.equal(response.status, 503); assert.equal(response.headers.get('access-control-allow-origin'), ORIGIN);
  assert.equal(response.headers.get('access-control-allow-credentials'), 'true');
  assert.match(response.headers.get('vary'), /Origin/);
  assert.match((await response.json()).detail, /not configured/);
  for (const path of ['/api/session', '/api/answer']) {
    const rejected = await fetch(base + path, { headers: { origin: 'https://attacker.example' } });
    assert.equal(rejected.status, 403); assert.equal(rejected.headers.get('access-control-allow-origin'), null);
    assert.equal(rejected.headers.get('access-control-allow-credentials'), null);
  }
  for (const headers of [
    { origin: 'https://attacker.example', 'access-control-request-method': 'POST' },
    { origin: ORIGIN, 'access-control-request-method': 'PUT' },
    { origin: ORIGIN, 'access-control-request-method': 'POST', 'access-control-request-headers': 'X-Bla-Proxy-Key' },
    { 'access-control-request-method': 'POST' },
  ]) {
    const rejected = await fetch(base + '/api/answer', { method: 'OPTIONS', headers });
    assert.equal(rejected.status, 403); assert.equal(rejected.headers.get('access-control-allow-methods'), null);
  }
  assert.equal(attempts, 0);
  const broken = await fixture(t, (request, response) => request.socket.destroy());
  const unavailable = await broken.request('/api/health', { headers: { origin: ORIGIN } });
  assert.equal(unavailable.status, 503); assert.equal(unavailable.headers.get('access-control-allow-origin'), ORIGIN);
  assert.equal(unavailable.headers.get('access-control-allow-credentials'), 'true');
  assert.match((await unavailable.json()).detail, /did not complete/);
});

test('allowed browsers can read a proxy timeout and upstream CORS cannot broaden the allowlist', async t => {
  const closed = deferred();
  const slow = await fixture(t, (request, response) => { response.once('close', closed.resolve); }, { timeoutMs: 60 });
  const timedOut = await slow.request('/api/answer', { headers: { origin: ORIGIN } });
  assert.equal(timedOut.status, 504); assert.equal(timedOut.headers.get('access-control-allow-origin'), ORIGIN);
  assert.equal(timedOut.headers.get('access-control-allow-credentials'), 'true');
  assert.match((await timedOut.json()).detail, /time limit/); await within(closed.promise);
  let upstreamCalls = 0;
  const permissive = await fixture(t, (request, response) => {
    upstreamCalls++;
    response.writeHead(200, { 'access-control-allow-origin': '*', 'access-control-allow-credentials': 'true', vary: 'Accept-Encoding' });
    response.end('fixture');
  });
  const allowed = await permissive.request('/api/health', { headers: { origin: ORIGIN } });
  assert.equal(allowed.headers.get('access-control-allow-origin'), ORIGIN); assert.equal(await allowed.text(), 'fixture');
  assert.match(allowed.headers.get('vary'), /Origin/); assert.match(allowed.headers.get('vary'), /Accept-Encoding/);
  const rejected = await permissive.request('/api/health', { headers: { origin: 'https://attacker.example' } });
  assert.equal(rejected.status, 403); assert.equal(rejected.headers.get('access-control-allow-origin'), null);
  assert.equal(upstreamCalls, 1);
});

test('JSON methods, exact query, cookies and browser Origin reach only the fixed engine', async t => {
  const seen = [];
  const { request } = await fixture(t, async (request, response) => {
    seen.push({ method: request.method, url: request.url, headers: request.headers, body: await body(request) });
    response.setHeader('Content-Type', 'application/json'); response.end('{"saved":true}');
  });
  const payload = JSON.stringify({ notes: 'An actual UTF-8 note: ₹ and Kannada ಕನ್ನಡ', url: 'https://attacker.example' });
  for (const method of ['POST', 'PATCH', 'DELETE']) {
    const response = await request('/api/workspace?target=https%3A%2F%2Fattacker.example%2Fapi%2Fsecret&x=1', { method,
      headers: { 'content-type': 'application/json', cookie: 'fixture=session', origin: ORIGIN,
        authorization: 'must-not-be-forwarded', 'x-bla-proxy-key': 'client-spoof' }, body: payload });
    assert.equal(response.status, 200); assert.deepEqual(await response.json(), { saved: true });
  }
  assert.equal(seen.length, 3);
  for (const entry of seen) {
    assert.equal(entry.headers['x-bla-proxy-key'], SECRET);
    assert.equal(entry.headers.authorization, undefined);
    assert.equal(entry.headers.origin, ORIGIN); assert.equal(entry.headers.cookie, 'fixture=session');
    assert.match(entry.headers.host, /^127\.0\.0\.1:/);
    assert.equal(entry.url, '/api/workspace?target=https%3A%2F%2Fattacker.example%2Fapi%2Fsecret&x=1');
    assert.equal(entry.body.toString(), payload);
  }
});

test('separate Set-Cookie lines, including an Expires comma, survive the transport', async t => {
  const cookies = ['first=one; Path=/; HttpOnly; Secure; Expires=Wed, 21 Oct 2037 07:28:00 GMT', 'second=two; Path=/; HttpOnly; Secure; SameSite=Lax'];
  const { request } = await fixture(t, (request, response) => {
    response.setHeader('Set-Cookie', cookies); response.end('ok');
  });
  const response = await request('/api/session');
  assert.deepEqual(response.headers.getSetCookie(), cookies); assert.equal(await response.text(), 'ok');
});

test('canonical public login, session, CORS and logout remain required behind the transport key', async t => {
  const access = createAccess({ mode: 'public', allowedOrigins: [ORIGIN], passwordHash: PASSWORD_HASH,
    sessionSecret: 'session-fixture-'.repeat(4), proxySecret: SECRET });
  const engine = express();
  engine.use('/api', access.requireProxy, access.originPolicy);
  engine.use(express.json({ limit: '1mb' })); access.routes(engine);
  engine.use('/api', access.requireSession);
  engine.get('/api/workspace', (request, response) => response.json({ private: true }));
  const { request, engine: upstream } = await fixture(t, engine);
  const direct = (path, options) => fetch(upstream.base + path, options);
  for (const path of ['/api/session', '/api/workspace']) {
    assert.equal((await direct(path)).status, 403);
    assert.equal((await direct(path, { headers: { 'x-bla-proxy-key': 'wrong' } })).status, 403);
  }
  assert.equal((await direct('/api/session', { method: 'POST', headers: { origin: ORIGIN, 'content-type': 'application/json' }, body: JSON.stringify({ password: PASSWORD }) })).status, 403);
  assert.equal((await direct('/api/session', { method: 'OPTIONS', headers: { origin: ORIGIN, 'access-control-request-method': 'POST' } })).status, 403);
  assert.equal((await direct('/api/workspace', { headers: { 'x-bla-proxy-key': SECRET } })).status, 401);
  assert.equal((await request('/api/workspace')).status, 401);
  const preflight = await request('/api/session', { method: 'OPTIONS', headers: { origin: ORIGIN,
    'access-control-request-method': 'POST', 'access-control-request-headers': 'Content-Type' } });
  assert.equal(preflight.status, 204); assert.equal(preflight.headers.get('access-control-allow-origin'), ORIGIN);
  assert.equal(preflight.headers.get('access-control-allow-credentials'), 'true');
  const login = await request('/api/session', { method: 'POST', headers: { origin: ORIGIN, 'content-type': 'application/json' }, body: JSON.stringify({ password: PASSWORD }) });
  assert.equal(login.status, 200); assert.equal((await login.json()).authenticated, true);
  const cookie = login.headers.getSetCookie()[0].split(';')[0];
  assert.match(login.headers.get('set-cookie'), /HttpOnly; Secure; SameSite=Lax/);
  const authorized = await request('/api/workspace', { headers: { cookie, origin: ORIGIN } });
  assert.equal(authorized.status, 200); assert.equal(authorized.headers.get('access-control-allow-origin'), ORIGIN);
  assert.deepEqual(await authorized.json(), { private: true });
  assert.equal((await direct('/api/workspace', { headers: { cookie } })).status, 403);
  assert.equal((await request('/api/session', { method: 'DELETE', headers: { cookie } })).status, 403);
  assert.equal((await request('/api/session', { method: 'DELETE', headers: { cookie, origin: 'https://attacker.example' } })).status, 403);
  const logout = await request('/api/session', { method: 'DELETE', headers: { cookie, origin: ORIGIN } });
  assert.equal(logout.status, 200); assert.match(logout.headers.get('set-cookie'), /Max-Age=0/);
  assert.equal((await request('/api/workspace', { headers: { cookie } })).status, 401);
});

test('PDF byte ranges, embedding policy, HEAD and export filenames survive without stale lengths', async t => {
  const bytes = Buffer.from([37, 80, 68, 70, 0, 255, 254, 128, 13, 10]);
  const seen = [];
  const { request } = await fixture(t, (request, response) => {
    seen.push({ method: request.method, range: request.headers.range });
    response.writeHead(206, { 'content-type': 'application/pdf', 'content-length': bytes.length,
      'content-range': 'bytes 0-9/100', 'accept-ranges': 'bytes',
      'content-disposition': 'attachment; filename="evidence.pdf"',
      'content-security-policy': `frame-ancestors 'self' ${ORIGIN}`,
      'cross-origin-resource-policy': 'cross-origin' });
    response.end(request.method === 'HEAD' ? undefined : bytes);
  });
  const response = await request('/api/documents/doc_aaaaaaaaaaaaaaaaaaaa/pdf', { headers: { range: 'bytes=0-9' } });
  assert.equal(response.status, 206); assert.deepEqual(Buffer.from(await response.arrayBuffer()), bytes);
  assert.equal(response.headers.get('content-range'), 'bytes 0-9/100'); assert.equal(response.headers.get('accept-ranges'), 'bytes');
  assert.equal(response.headers.get('content-disposition'), 'attachment; filename="evidence.pdf"');
  assert.equal(response.headers.get('cross-origin-resource-policy'), 'cross-origin');
  assert.equal(response.headers.get('content-security-policy'), `frame-ancestors 'self' ${ORIGIN}`);
  assert.equal(response.headers.get('x-frame-options'), null);
  const head = await request('/api/export', { method: 'HEAD', headers: { range: 'bytes=0-9' } });
  assert.equal(head.status, 206); assert.equal(await head.text(), '');
  assert.deepEqual(seen, [{ method: 'GET', range: 'bytes=0-9' }, { method: 'HEAD', range: 'bytes=0-9' }]);
});

test('NDJSON streams its first chunk before the engine completes and preserves the terminal event', async t => {
  const release = deferred(); let finished = false;
  const first = '{"type":"progress","message":"Reading evidence"}\n';
  const last = '{"type":"done","answer":{"status":"insufficient_evidence"}}\n';
  const { request } = await fixture(t, async (request, response) => {
    response.writeHead(200, { 'content-type': 'application/x-ndjson', 'cache-control': 'public, max-age=1000' });
    response.write(first); await release.promise; finished = true; response.end(last);
  });
  const response = await request('/api/answer', { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{"question":"refund"}' });
  const reader = response.body.getReader();
  assert.equal(new TextDecoder().decode((await reader.read()).value), first); assert.equal(finished, false);
  assert.match(response.headers.get('cache-control'), /private, no-store, no-transform/);
  assert.equal(response.headers.get('x-accel-buffering'), 'no');
  release.resolve(); const chunks = [];
  for (;;) { const next = await reader.read(); if (next.done) break; chunks.push(Buffer.from(next.value)); }
  assert.equal(Buffer.concat(chunks).toString(), last); assert.equal(finished, true);
});

test('redirects never contact their destination and invalid routes, methods and oversized bodies stay bounded', async t => {
  let externalHits = 0; let engineHits = 0;
  const external = await listen(t, (request, response) => { externalHits++; response.end('not allowed'); });
  const { request, base } = await fixture(t, (request, response) => {
    engineHits++; response.writeHead(302, { location: external.base + '/private' }); response.end();
  });
  const redirected = await request('/api/redirect'); assert.equal(redirected.status, 502);
  assert.equal(redirected.headers.get('location'), null); assert.equal(externalHits, 0);
  assert.equal(engineHits, 1);
  for (const route of ['/anything', '//attacker.example/api/steal', '/apiary']) assert.equal((await request(route)).status, 404);
  assert.equal((await request('/api/workspace', { method: 'PUT', body: '{}' })).status, 405);
  assert.equal((await raw(base, '/api/%2e%2e/escape')).status, 400);
  assert.equal((await request('/api/workspace', { method: 'POST', headers: { 'content-type': 'application/json' }, body: 'x'.repeat(1024 * 1024 + 1) })).status, 413);
  assert.equal((await raw(base, '/api/workspace', { method: 'GET', headers: { 'content-length': '3' }, body: 'bad' })).status, 400);
  assert.equal(engineHits, 1); assert.equal(externalHits, 0);
});

test('a browser disconnect cancels the upstream engine HTTP connection', async t => {
  const closed = deferred();
  const { request } = await fixture(t, (request, response) => {
    response.once('close', closed.resolve);
    response.writeHead(200, { 'content-type': 'application/x-ndjson' }); response.write('{"type":"progress"}\n');
  });
  const controller = new AbortController(); const response = await request('/api/answer', { signal: controller.signal });
  await response.body.getReader().read(); controller.abort(); await within(closed.promise);
});

test('the elapsed time limit cancels a silent engine with a 504 and a streaming engine with an explicit error', async t => {
  const silentClosed = deferred();
  const silent = await fixture(t, (request, response) => { response.once('close', silentClosed.resolve); }, { timeoutMs: 60 });
  const failed = await silent.request('/api/answer'); assert.equal(failed.status, 504);
  assert.match((await failed.json()).detail, /time limit/); await within(silentClosed.promise);
  const streamClosed = deferred();
  const stream = await fixture(t, (request, response) => {
    response.once('close', streamClosed.resolve);
    response.writeHead(200, { 'content-type': 'application/x-ndjson' }); response.write('{"type":"progress"}\n');
    const heartbeat = setInterval(() => response.write('{"type":"progress"}\n'), 10);
    response.once('close', () => clearInterval(heartbeat));
  }, { timeoutMs: 60 });
  const response = await stream.request('/api/answer'); const events = (await response.text()).trim().split('\n').map(JSON.parse);
  assert.equal(events[0].type, 'progress'); assert.equal(events.at(-1).type, 'error');
  assert.match(events.at(-1).message, /time limit/); assert.ok(!events.some(event => event.type === 'done'));
  await within(streamClosed.promise);
});
