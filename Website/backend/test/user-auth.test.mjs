/** Unit and gateway-to-VPS integration tests for invite-code bcrypt + JWT user auth. */
import assert from 'node:assert/strict';
import { once } from 'node:events';
import test from 'node:test';
import express from 'express';
import bcrypt from 'bcryptjs';
import { createAccess, hashPassword } from '../src/access.mjs';
import { createVercelGateway } from '../src/vercel-proxy.mjs';
import { extractDbName } from '../src/user-auth.mjs';

const SECRET = 'proxy-fixture-key-'.repeat(4);
const JWT_SECRET = 'jwt-signing-fixture-secret-'.repeat(3);
const INVITE = 'test-invite-2026';
const ORIGIN = 'https://legal.example.com';
const DEMO_HASH = await hashPassword('demo-fixture-password', '11'.repeat(16));
const PREVIEW_HASH = await hashPassword('preview-fixture-password', '22'.repeat(16));

function memoryUserStore() {
  const rows = new Map();
  let nextId = 1;
  return {
    rows,
    async findByUsername(username) {
      return rows.get(username) ?? null;
    },
    async createUser({ username, name, password_hash, role = 'member', preview_access = true }) {
      if (rows.has(username)) {
        const err = new Error('duplicate');
        err.code = 'DUPLICATE_USERNAME';
        throw err;
      }
      const user = { id: `user_${nextId++}`, username, name, password_hash, role, preview_access };
      rows.set(username, user);
      return user;
    },
    async touchLogin(username) {
      const u = rows.get(username);
      if (u) u.touched = (u.touched || 0) + 1;
    },
  };
}

async function listen(t, app) {
  const server = app.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => new Promise(resolve => { server.closeAllConnections(); server.close(resolve); }));
  return `http://127.0.0.1:${server.address().port}`;
}

async function setupStack(t) {
  const access = createAccess({
    mode: 'public',
    allowedOrigins: [ORIGIN],
    passwordHash: DEMO_HASH,
    previewPasswordHash: PREVIEW_HASH,
    sessionSecret: 'session-fixture-secret-'.repeat(3),
    proxySecret: SECRET,
    answerPreview: '1',
  });
  const engineApp = express();
  engineApp.use(express.json());
  engineApp.use('/api', access.requireProxy, access.originPolicy);
  access.routes(engineApp);
  engineApp.use('/api', access.requireSession);
  engineApp.get('/api/stats', (_req, res) => res.json({ judgments: 52 }));
  engineApp.post('/api/answer', (req, res) => {
    if (!access.canUseAnswerPreview(req)) return res.status(403).json({ detail: 'forbidden' });
    return res.json({ ok: true, question: req.body.question });
  });
  const engineBase = await listen(t, engineApp);

  const store = memoryUserStore();
  const gatewayApp = createVercelGateway({
    configuration: { engineOrigin: engineBase, proxySecret: SECRET, allowedOrigins: [ORIGIN] },
    allowHttpLoopbackForTests: true,
    userAuthConfig: { mongodbUri: 'mongodb://memory.invalid/test', inviteCode: INVITE, jwtSecret: JWT_SECRET, dbName: 'test' },
    userStore: store,
    bcryptRounds: 4,
  });
  const gatewayBase = await listen(t, gatewayApp);
  return { engineBase, gatewayBase, store };
}

test('extractDbName parses URI database path and falls back cleanly', () => {
  assert.equal(extractDbName('mongodb+srv://u:p@cluster0.example.mongodb.net/'), 'bharat_legal_ai');
  assert.equal(extractDbName('mongodb+srv://u:p@cluster0.example.mongodb.net/custom_db?retryWrites=true'), 'custom_db');
});

test('invite-code registration hashes password with bcrypt, issues JWT, and bridges VPS access + preview', async t => {
  const { engineBase, gatewayBase, store } = await setupStack(t);

  // 1. Unauthenticated /api/session reports account_auth_enabled: true
  const preSession = await fetch(gatewayBase + '/api/session', { headers: { origin: ORIGIN } });
  assert.equal(preSession.status, 200);
  const preJson = await preSession.json();
  assert.equal(preJson.authenticated, false);
  assert.equal(preJson.account_auth_enabled, true);

  // 2. Reject missing Origin, invalid username, and wrong invite code
  const noOrigin = await fetch(gatewayBase + '/api/auth/register', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ name: 'Arjun K', username: 'arjun_k', password: 'StrongPassword123', invite_code: INVITE }),
  });
  assert.equal(noOrigin.status, 403);

  const badUsername = await fetch(gatewayBase + '/api/auth/register', {
    method: 'POST',
    headers: { origin: ORIGIN, 'content-type': 'application/json' },
    body: JSON.stringify({ name: 'Arjun K', username: 'bad user!', password: 'StrongPassword123', invite_code: INVITE }),
  });
  assert.equal(badUsername.status, 422);

  const badInvite = await fetch(gatewayBase + '/api/auth/register', {
    method: 'POST',
    headers: { origin: ORIGIN, 'content-type': 'application/json' },
    body: JSON.stringify({ name: 'Arjun K', username: 'arjun_k', password: 'StrongPassword123', invite_code: 'wrong-code' }),
  });
  assert.equal(badInvite.status, 403);
  assert.equal(store.rows.size, 0);

  // 3. Register with valid invite code -> 201 + bcrypt hash + JWT cookie
  const reg = await fetch(gatewayBase + '/api/auth/register', {
    method: 'POST',
    headers: { origin: ORIGIN, 'content-type': 'application/json' },
    body: JSON.stringify({ name: 'Arjun K', username: 'Arjun_K', password: 'StrongPassword123', invite_code: INVITE }),
  });
  assert.equal(reg.status, 201);
  const regCookie = reg.headers.getSetCookie().find(c => c.startsWith('bla_jwt='))?.split(';')[0];
  assert.ok(regCookie, 'JWT cookie must be set');
  const regBody = await reg.json();
  assert.equal(regBody.authenticated, true);
  assert.equal(regBody.answer_preview_enabled, true);
  assert.equal(regBody.user.username, 'arjun_k');
  assert.equal(regBody.user.email, undefined);
  assert.ok(regBody.token);
  assert.equal(regBody.user.password_hash, undefined);

  const stored = store.rows.get('arjun_k');
  assert.ok(stored && stored.password_hash.startsWith('$2'));
  assert.notEqual(stored.password_hash, 'StrongPassword123');
  assert.equal(await bcrypt.compare('StrongPassword123', stored.password_hash), true);

  // 4. Duplicate username rejected (409)
  const dup = await fetch(gatewayBase + '/api/auth/register', {
    method: 'POST',
    headers: { origin: ORIGIN, 'content-type': 'application/json' },
    body: JSON.stringify({ name: 'Arjun K', username: 'arjun_k', password: 'StrongPassword123', invite_code: INVITE }),
  });
  assert.equal(dup.status, 409);

  // 5. Wrong password rejected (401); valid login succeeds (200)
  const badLogin = await fetch(gatewayBase + '/api/auth/login', {
    method: 'POST',
    headers: { origin: ORIGIN, 'content-type': 'application/json' },
    body: JSON.stringify({ username: 'arjun_k', password: 'WrongPassword123' }),
  });
  assert.equal(badLogin.status, 401);

  const login = await fetch(gatewayBase + '/api/auth/login', {
    method: 'POST',
    headers: { origin: ORIGIN, 'content-type': 'application/json' },
    body: JSON.stringify({ username: 'ARJUN_K', password: 'StrongPassword123' }),
  });
  assert.equal(login.status, 200);
  const loginCookie = login.headers.getSetCookie().find(c => c.startsWith('bla_jwt='))?.split(';')[0];
  assert.ok(loginCookie);

  // 6. Authenticated /api/session, /api/stats, and /api/answer succeed via VPS bridge
  const sess = await fetch(gatewayBase + '/api/session', { headers: { origin: ORIGIN, cookie: loginCookie } });
  assert.equal(sess.status, 200);
  const sessJson = await sess.json();
  assert.equal(sessJson.authenticated, true);
  assert.equal(sessJson.answer_preview_enabled, true);
  assert.equal(sessJson.user.username, 'arjun_k');

  const stats = await fetch(gatewayBase + '/api/stats', { headers: { origin: ORIGIN, cookie: loginCookie } });
  assert.equal(stats.status, 200);
  assert.deepEqual(await stats.json(), { judgments: 52 });

  const ans = await fetch(gatewayBase + '/api/answer', {
    method: 'POST',
    headers: { origin: ORIGIN, cookie: loginCookie, 'content-type': 'application/json' },
    body: JSON.stringify({ question: 'What did Pioneer Urban hold?' }),
  });
  assert.equal(ans.status, 200);
  assert.equal((await ans.json()).ok, true);

  // 7. Forged x-bla-jwt-* headers cannot bypass gateway or direct VPS engine
  const spoofGateway = await fetch(gatewayBase + '/api/stats', {
    headers: { origin: ORIGIN, 'x-bla-jwt-verified': '1', 'x-bla-jwt-sub': 'attacker', 'x-bla-jwt-preview': '1' },
  });
  assert.equal(spoofGateway.status, 401);

  const spoofEngineDirect = await fetch(engineBase + '/api/stats', {
    headers: { origin: ORIGIN, 'x-bla-jwt-verified': '1', 'x-bla-jwt-sub': 'attacker', 'x-bla-jwt-preview': '1' },
  });
  assert.equal(spoofEngineDirect.status, 403);

  // 8. Logout clears JWT cookie
  const logout = await fetch(gatewayBase + '/api/session', {
    method: 'DELETE',
    headers: { origin: ORIGIN, cookie: loginCookie },
  });
  assert.equal(logout.status, 200);
  assert.match(logout.headers.getSetCookie().join(';'), /bla_jwt=;.*Max-Age=0/);
});
