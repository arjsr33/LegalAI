/** Isolated public-mode checks: no server credentials or external services. */
import assert from 'node:assert/strict';
import { once } from 'node:events';
import test from 'node:test';
import { createApp } from '../src/app.mjs';
import { hashPassword, readAccessConfig, validateAccessConfig } from '../src/access.mjs';

const ORIGIN = 'https://legal.example.com';
const PASSWORD = 'fixture-password-for-tests';
const PASSWORD_HASH = await hashPassword(PASSWORD, '00'.repeat(16));
const CONFIG = { mode: 'public', allowedOrigins: [ORIGIN], passwordHash: PASSWORD_HASH, sessionSecret: 'session-fixture-'.repeat(4) };
const PREVIEW_PASSWORD = 'separate-preview-fixture-password';
const PREVIEW_PASSWORD_HASH = await hashPassword(PREVIEW_PASSWORD, '11'.repeat(16));
const PROXY_SECRET = 'test-only-proxy-secret-'.repeat(3);
const PROXY_HEADER = { 'x-bla-proxy-key': PROXY_SECRET };
const DOCUMENT = 'doc_aaaaaaaaaaaaaaaaaaaa';

// The routes under test need only workspace initialization and empty reads.
function fixtureDb() {
  const workspace = { title: 'Shared fixture', notes: '', updated_at: '2026-11-27' };
  return { command: async () => ({ ok: 1 }), collection(name) {
    return { updateOne: async () => {}, createIndex: async () => {},
      findOne: async () => name === 'workspaces' ? workspace : null,
      countDocuments: async () => 0,
      find: () => ({ sort() { return this; }, toArray: async () => [] }) };
  } };
}

async function fixture(t, override = {}) {
  const upstream = [];
  const app = await createApp({ db: fixtureDb(), accessConfig: { ...CONFIG, ...override },
    fetchImpl: async url => {
      upstream.push(String(url));
      if (String(url).endsWith('/pdf')) return new Response('%PDF-1.4 fixture', { headers: { 'content-type': 'application/pdf' } });
      if (url.pathname === '/api/scenario') return Response.json({ total: 0, results: [] });
      return Response.json({ status: 'ready', documents: 1 });
    } });
  const server = app.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => new Promise(resolve => { server.closeAllConnections(); server.close(resolve); }));
  const base = `http://127.0.0.1:${server.address().port}`;
  const request = (route, options = {}) => fetch(base + route, options);
  const login = (password = PASSWORD, headers = {}, preview = undefined) => request('/api/session', { method: 'POST',
    headers: { origin: ORIGIN, 'content-type': 'application/json', ...headers }, body: JSON.stringify({ password, preview }) });
  return { request, login, upstream };
}

function sessionCookie(response) { return response.headers.get('set-cookie')?.split(';')[0]; }

test('public settings fail closed and only exact HTTPS frontend origins are accepted', () => {
  assert.deepEqual(readAccessConfig({}), { mode: 'local', allowedOrigins: [], answerPreview: '1' });
  assert.equal(readAccessConfig({ BLA_ANSWER_PREVIEW: '0' }).answerPreview, '0');
  assert.throws(() => readAccessConfig({ BLA_ANSWER_PREVIEW: 'yes' }), /must be 0 or 1/);
  for (const config of [
    { ...CONFIG, mode: 'unknown' }, { ...CONFIG, allowedOrigins: [] },
    { ...CONFIG, passwordHash: 'not-a-password-hash' }, { ...CONFIG, sessionSecret: 'short' },
    { ...CONFIG, answerPreview: '1' },
    { ...CONFIG, answerPreview: '1', previewPasswordHash: PREVIEW_PASSWORD_HASH },
    { ...CONFIG, answerPreview: '1', proxySecret: PROXY_SECRET },
    { ...CONFIG, previewPasswordHash: 'invalid-preview-hash' },
    { ...CONFIG, previewPasswordHash: PASSWORD_HASH, proxySecret: PROXY_SECRET },
    { ...CONFIG, proxySecret: 'short' }, { ...CONFIG, proxySecret: 'bad\n'.repeat(20) },
    ...['*', 'https://*.example.com', 'http://legal.example.com', 'https://legal.example.com/',
      'https://legal.example.com/path', 'https://user:password@legal.example.com', 'https://legal.example.com?x=1',
      'https://legal.example.com#fragment'].map(origin => ({ ...CONFIG, allowedOrigins: [origin] })),
  ]) assert.throws(() => validateAccessConfig(config));
  assert.deepEqual(validateAccessConfig({ ...CONFIG, allowedOrigins: `${ORIGIN}, ${ORIGIN}` }).allowedOrigins, [ORIGIN]);
  const hostedPreview = readAccessConfig({
    BLA_DEPLOYMENT: 'public', ALLOWED_FRONTEND_ORIGINS: ORIGIN,
    BLA_PASSWORD_HASH: PASSWORD_HASH, BLA_SESSION_SECRET: CONFIG.sessionSecret,
    BLA_ANSWER_PREVIEW: '1', BLA_PREVIEW_PASSWORD_HASH: PREVIEW_PASSWORD_HASH, BLA_PROXY_SECRET: PROXY_SECRET,
  });
  assert.equal(hostedPreview.answerPreview, '1');
  assert.equal(hostedPreview.previewPasswordHash, PREVIEW_PASSWORD_HASH);
});

test('an optional VPS transport key covers session routes and remains additional to browser authentication', async t => {
  const proxySecret = 'test-only-proxy-secret-'.repeat(3);
  const { request, login, upstream } = await fixture(t, { proxySecret });
  assert.equal((await request('/api/session')).status, 403);
  assert.equal((await login()).status, 403);
  assert.equal((await request('/api/health', { headers: { 'x-bla-proxy-key': proxySecret } })).status, 401);
  assert.equal((await request('/api/session', { method: 'OPTIONS', headers: { origin: ORIGIN, 'access-control-request-method': 'POST' } })).status, 403);
  const response = await login(PASSWORD, { 'x-bla-proxy-key': proxySecret });
  assert.equal(response.status, 200);
  const cookie = sessionCookie(response);
  assert.equal((await request('/api/workspace', { headers: { cookie } })).status, 403);
  assert.equal((await request('/api/workspace', { headers: { cookie, 'x-bla-proxy-key': proxySecret } })).status, 200);
  assert.equal(upstream.length, 0);
});

test('public reads and source PDFs require a valid server session before reaching Python', async t => {
  const { request, upstream } = await fixture(t);
  const status = await request('/api/session');
  assert.deepEqual(await status.json(), { authentication_required: true, authenticated: false,
    workspace: 'Shared demonstration workspace', deployment: 'public', answer_preview_enabled: false });
  for (const route of ['/api/health', '/api/workspace', '/api/search?q=refund', `/api/documents/${DOCUMENT}/pdf`, '/api/export']) {
    assert.equal((await request(route)).status, 401, route);
  }
  assert.equal(upstream.length, 0);
});

test('the public workspace serves scenario search without contacting the Qwen preview', async t => {
  const { request, login, upstream } = await fixture(t);
  const response = await login();
  const cookie = sessionCookie(response);
  assert.equal((await response.json()).answer_preview_enabled, false);
  const headers = { cookie, origin: ORIGIN, 'content-type': 'application/json' };
  const model = await request('/api/answer/model', { headers });
  assert.deepEqual(await model.json(), { available: false, models: [] });
  const denied = await request('/api/answer', { method: 'POST', headers,
    body: JSON.stringify({ question: 'What about a refund?' }) });
  assert.equal(denied.status, 403);
  assert.equal((await denied.json()).detail, 'AI explanations are unavailable in this workspace');
  assert.deepEqual(upstream, []);
  assert.equal((await request('/api/scenario?q=refund', { headers })).status, 200);
  assert.deepEqual(upstream, ['http://127.0.0.1:8000/api/scenario?q=refund']);
});

test('a local preview retains the existing answer route and can be switched off', async t => {
  for (const [answerPreview, enabled] of [['1', true], ['0', false]]) {
    const { request, upstream } = await fixture(t, { mode: 'local', answerPreview });
    const session = await (await request('/api/session')).json();
    assert.equal(session.authenticated, true);
    assert.equal(session.answer_preview_enabled, enabled);
    const reply = await request('/api/answer', { method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ question: 'What about a refund?' }) });
    assert.equal(reply.status, enabled ? 200 : 403);
    assert.deepEqual(upstream, enabled ? ['http://127.0.0.1:8000/api/answer'] : []);
    await reply.text();
  }
});

test('hosted answers require the separate preview credential and live server session', async t => {
  const { request, login, upstream } = await fixture(t, {
    answerPreview: '1', previewPasswordHash: PREVIEW_PASSWORD_HASH, proxySecret: PROXY_SECRET,
  });
  const answer = headers => request('/api/answer', { method: 'POST',
    headers: { origin: ORIGIN, 'content-type': 'application/json', ...headers },
    body: JSON.stringify({ question: 'What about a refund?' }) });
  assert.equal((await login(PREVIEW_PASSWORD, {}, true)).status, 403);
  assert.equal((await answer(PROXY_HEADER)).status, 401);
  const loggedOut = await request('/api/session', { headers: PROXY_HEADER });
  assert.equal((await loggedOut.json()).answer_preview_enabled, false);

  const demo = await login(PASSWORD, PROXY_HEADER);
  const demoHeaders = { ...PROXY_HEADER, cookie: sessionCookie(demo) };
  assert.equal((await demo.json()).answer_preview_enabled, false);
  const demoModel = await request('/api/answer/model', { headers: demoHeaders });
  assert.deepEqual(await demoModel.json(), { available: false, models: [] });
  assert.equal((await answer({ ...demoHeaders, 'x-bla-preview': 'true' })).status, 403);
  assert.equal((await login(PASSWORD, demoHeaders, true)).status, 401);
  assert.equal((await login(PREVIEW_PASSWORD, PROXY_HEADER)).status, 401);
  assert.equal((await login(PREVIEW_PASSWORD, PROXY_HEADER, 'true')).status, 422);
  assert.deepEqual(upstream, []);

  const maintainer = await login(PREVIEW_PASSWORD, PROXY_HEADER, true);
  assert.equal(maintainer.status, 200);
  const cookie = sessionCookie(maintainer);
  assert.equal((await maintainer.json()).answer_preview_enabled, true);
  assert.equal((await (await request('/api/session', { headers: { ...PROXY_HEADER, cookie } })).json()).answer_preview_enabled, true);
  assert.equal((await request('/api/answer/model', { headers: { ...PROXY_HEADER, cookie } })).status, 200);
  const allowed = await answer({ ...PROXY_HEADER, cookie });
  assert.equal(allowed.status, 200);
  assert.match(allowed.headers.get('content-type'), /application\/x-ndjson/);
  await allowed.text();
  const [payload, signature] = cookie.split('=')[1].split('.');
  const forgedCookie = `__Host-bla_session=${Buffer.from(JSON.stringify({
    ...JSON.parse(Buffer.from(payload, 'base64url').toString('utf8')), preview: true,
  })).toString('base64url')}.${signature}`;
  assert.equal((await answer({ ...PROXY_HEADER, cookie: forgedCookie })).status, 401);
  const logout = await request('/api/session', { method: 'DELETE', headers: { ...PROXY_HEADER, origin: ORIGIN, cookie } });
  assert.equal((await logout.json()).answer_preview_enabled, false);
  assert.equal((await answer({ ...PROXY_HEADER, cookie })).status, 401);
  assert.deepEqual(upstream, ['http://127.0.0.1:8000/api/answer/model', 'http://127.0.0.1:8000/api/answer']);
});

test('a dormant preview or separately salted copy of the demo password cannot grant preview access', async t => {
  const reusedHash = await hashPassword(PASSWORD, '22'.repeat(16));
  for (const [answerPreview, previewPasswordHash, expected] of [
    ['0', PREVIEW_PASSWORD_HASH, 403],
    ['1', reusedHash, 401],
  ]) {
    const { login, upstream } = await fixture(t, { answerPreview, previewPasswordHash, proxySecret: PROXY_SECRET });
    const password = answerPreview === '0' ? PREVIEW_PASSWORD : PASSWORD;
    const rejected = await login(password, PROXY_HEADER, true);
    assert.equal(rejected.status, expected);
    assert.equal(sessionCookie(rejected), undefined);
    const demo = await login(PASSWORD, PROXY_HEADER);
    assert.equal((await demo.json()).answer_preview_enabled, false);
    assert.deepEqual(upstream, []);
  }
});

test('credentialed preflight allows exact frontend origins and bounded headers without authentication', async t => {
  const { request } = await fixture(t);
  const allowed = await request('/api/answer', { method: 'OPTIONS', headers: { origin: ORIGIN,
    'access-control-request-method': 'POST', 'access-control-request-headers': 'Content-Type' } });
  assert.equal(allowed.status, 204);
  assert.equal(allowed.headers.get('access-control-allow-origin'), ORIGIN);
  assert.equal(allowed.headers.get('access-control-allow-credentials'), 'true');
  assert.match(allowed.headers.get('vary'), /Origin/);
  assert.notEqual(allowed.headers.get('access-control-allow-origin'), '*');
  for (const headers of [
    { origin: 'https://attacker.example', 'access-control-request-method': 'POST' },
    { origin: ORIGIN, 'access-control-request-method': 'TRACE' },
    { origin: ORIGIN, 'access-control-request-method': 'POST', 'access-control-request-headers': 'X-Unsafe-Header' },
    { 'access-control-request-method': 'POST' },
  ]) {
    const rejected = await request('/api/answer', { method: 'OPTIONS', headers });
    assert.equal(rejected.status, 403);
    assert.notEqual(rejected.headers.get('access-control-allow-origin'), '*');
  }
});

test('password login issues an opaque host-only secure cookie and protects same-site PDF embedding', async t => {
  const { request, login } = await fixture(t);
  const response = await login();
  assert.equal(response.status, 200);
  const setCookie = response.headers.get('set-cookie');
  assert.match(setCookie, /^__Host-bla_session=/);
  for (const attribute of ['Path=/', 'HttpOnly', 'Secure', 'SameSite=Lax', 'Max-Age=28800']) assert.ok(setCookie.includes(attribute));
  assert.ok(!setCookie.includes('Domain='));
  assert.ok(!setCookie.includes(PASSWORD));
  assert.ok(!JSON.stringify(await response.json()).includes(PASSWORD_HASH));
  const cookie = sessionCookie(response);
  const status = await request('/api/session', { headers: { cookie, origin: ORIGIN } });
  assert.equal((await status.json()).authenticated, true);
  const health = await request('/api/health', { headers: { cookie, origin: ORIGIN } });
  assert.equal(health.status, 200); assert.equal((await health.json()).local_only, false);
  assert.match(health.headers.get('cache-control'), /no-store/);
  assert.equal(health.headers.get('access-control-allow-origin'), ORIGIN);
  const pdf = await request(`/api/documents/${DOCUMENT}/pdf`, { headers: { cookie } });
  assert.equal(pdf.status, 200); assert.match(await pdf.text(), /^%PDF/);
  assert.equal(pdf.headers.get('cross-origin-resource-policy'), 'cross-origin');
  assert.equal(pdf.headers.get('x-frame-options'), null);
  assert.match(pdf.headers.get('content-security-policy'), /frame-ancestors 'self' https:\/\/legal\.example\.com/);
});

test('all public mutations require an allowed browser Origin, including login and logout', async t => {
  const { request, login } = await fixture(t);
  const response = await login(); const cookie = sessionCookie(response);
  for (const headers of [{ cookie }, { cookie, origin: 'https://attacker.example' }]) {
    assert.equal((await request('/api/session', { method: 'DELETE', headers })).status, 403);
    assert.equal((await request('/api/workspace', { method: 'PATCH', headers: { ...headers, 'content-type': 'application/json' }, body: '{}' })).status, 403);
  }
  assert.equal((await login(PASSWORD, { origin: 'https://attacker.example' })).status, 403);
  const noOrigin = await request('/api/session', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ password: PASSWORD }) });
  assert.equal(noOrigin.status, 403);
});

test('tampered and expired cookies are rejected and logout revokes replay of the original cookie', async t => {
  let clock = Date.now();
  const { request, login } = await fixture(t, { now: () => clock });
  const cookie = sessionCookie(await login());
  const tampered = cookie.slice(0, -1) + (cookie.endsWith('a') ? 'b' : 'a');
  assert.equal((await request('/api/workspace', { headers: { cookie: tampered } })).status, 401);
  const loggedOut = await request('/api/session', { method: 'DELETE', headers: { cookie, origin: ORIGIN } });
  assert.equal(loggedOut.status, 200); assert.match(loggedOut.headers.get('set-cookie'), /Max-Age=0/);
  assert.equal((await request('/api/workspace', { headers: { cookie } })).status, 401);
  const expiring = sessionCookie(await login());
  clock += 8 * 60 * 60 * 1000 + 1;
  assert.equal((await request('/api/workspace', { headers: { cookie: expiring } })).status, 401);
});

test('repeated failed logins are globally bounded and recover after the cooldown', async t => {
  let clock = Date.now();
  const { login } = await fixture(t, { now: () => clock });
  for (let index = 0; index < 5; index++) assert.equal((await login('wrong-password')).status, 401);
  const limited = await login();
  assert.equal(limited.status, 429); assert.equal(limited.headers.get('retry-after'), '60');
  clock += 60_001;
  assert.equal((await login()).status, 200);
});

test('local mode keeps the existing password-free workspace and remote-origin write guard', async t => {
  const { request } = await fixture(t, { mode: 'local' });
  assert.equal((await request('/api/workspace')).status, 200);
  const session = await (await request('/api/session')).json();
  assert.equal(session.authentication_required, false); assert.equal(session.authenticated, true);
  assert.equal((await request('/api/session', { method: 'POST', headers: { origin: 'https://attacker.example', 'content-type': 'application/json' }, body: '{}' })).status, 403);
});
