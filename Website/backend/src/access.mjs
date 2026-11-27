/** Access control for the single shared, public demonstration workspace. */
import { createHmac, randomBytes, scrypt as derive, timingSafeEqual } from 'node:crypto';
import { promisify } from 'node:util';

const scrypt = promisify(derive);
const COOKIE = '__Host-bla_session';
const SESSION_SECONDS = 8 * 60 * 60;
const HASH_PATTERN = /^scrypt\$([a-f0-9]{32})\$([a-f0-9]{128})$/;
const LOCAL_HOSTS = new Set(['127.0.0.1', 'localhost', '[::1]']);
const MUTATING = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);
const METHODS = new Set(['GET', 'HEAD', 'POST', 'PATCH', 'DELETE', 'OPTIONS']);
const REQUEST_HEADERS = new Set(['content-type', 'range']);

function problem(response, status, detail) {
  return response.status(status).json({ detail });
}

export function validateAccessConfig(config = {}) {
  const mode = config.mode ?? 'local';
  if (!['local', 'public'].includes(mode)) throw new Error('BLA_DEPLOYMENT must be local or public');
  if (mode === 'local') return { mode, allowedOrigins: [] };
  const rawOrigins = Array.isArray(config.allowedOrigins) ? config.allowedOrigins : String(config.allowedOrigins ?? '').split(',');
  const allowedOrigins = [...new Set(rawOrigins.map(value => String(value).trim()).filter(Boolean))];
  if (!allowedOrigins.length) throw new Error('Public mode requires ALLOWED_FRONTEND_ORIGINS');
  for (const origin of allowedOrigins) {
    let value;
    try { value = new URL(origin); } catch { throw new Error('Frontend origins must be exact HTTPS origins'); }
    if (value.protocol !== 'https:' || value.origin !== origin || value.username || value.password || value.hostname.includes('*')) {
      throw new Error('Frontend origins must be exact HTTPS origins without paths, credentials or wildcards');
    }
  }
  if (typeof config.passwordHash !== 'string' || !HASH_PATTERN.test(config.passwordHash)) {
    throw new Error('Public mode requires a valid BLA_PASSWORD_HASH');
  }
  if (typeof config.sessionSecret !== 'string' || Buffer.byteLength(config.sessionSecret) < 32) {
    throw new Error('Public mode requires BLA_SESSION_SECRET with at least 32 bytes');
  }
  return { ...config, mode, allowedOrigins };
}

export function readAccessConfig(environment = process.env) {
  return validateAccessConfig({ mode: environment.BLA_DEPLOYMENT ?? 'local',
    allowedOrigins: environment.ALLOWED_FRONTEND_ORIGINS,
    passwordHash: environment.BLA_PASSWORD_HASH, sessionSecret: environment.BLA_SESSION_SECRET });
}

/** Suitable for an interactive setup helper: do not pass a password on a command line. */
export async function hashPassword(password, salt = randomBytes(16).toString('hex')) {
  if (typeof password !== 'string' || password.length < 8 || password.length > 256 || !/^[a-f0-9]{32}$/.test(salt)) {
    throw new Error('Use a demonstration password of 8–256 characters');
  }
  const derived = await scrypt(password, salt, 64, { maxmem: 64 * 1024 * 1024 });
  return `scrypt$${salt}$${derived.toString('hex')}`;
}

export function createAccess(configuration = {}) {
  const config = validateAccessConfig(configuration);
  const publicMode = config.mode === 'public';
  const allowed = new Set(config.allowedOrigins);
  const now = config.now ?? Date.now;
  const sessions = new Map();
  const failures = [];
  let pendingLogins = 0;
  const signature = value => createHmac('sha256', config.sessionSecret).update(value).digest('base64url');

  function prune() {
    const time = now();
    for (const [id, expires] of sessions) if (expires <= time) sessions.delete(id);
    while (failures.length && failures[0] <= time - 60_000) failures.shift();
  }
  function session(request) {
    const value = String(request.headers.cookie ?? '').split(';').map(part => part.trim())
      .find(part => part.startsWith(COOKIE + '='))?.slice(COOKIE.length + 1);
    if (!value || value.length > 1024) return null;
    const parts = value.split('.');
    if (parts.length !== 2 || !/^[A-Za-z0-9_-]+$/.test(parts[0]) || !/^[A-Za-z0-9_-]{43}$/.test(parts[1])) return null;
    const expected = Buffer.from(signature(parts[0]));
    const supplied = Buffer.from(parts[1]);
    if (expected.length !== supplied.length || !timingSafeEqual(expected, supplied)) return null;
    let data;
    try { data = JSON.parse(Buffer.from(parts[0], 'base64url').toString('utf8')); } catch { return null; }
    if (data.v !== 1 || typeof data.id !== 'string' || !Number.isSafeInteger(data.exp) || data.exp <= now() || sessions.get(data.id) !== data.exp) return null;
    return data;
  }
  function cookie(response, value, maxAge = SESSION_SECONDS) {
    response.setHeader('Set-Cookie', `${COOKIE}=${value}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=${maxAge}`);
  }
  function status(request) {
    prune();
    return { authentication_required: publicMode, authenticated: !publicMode || Boolean(session(request)),
      workspace: publicMode ? 'Shared demonstration workspace' : 'Local shared workspace',
      deployment: config.mode };
  }
  function originPolicy(request, response, next) {
    if (!publicMode) {
      if (MUTATING.has(request.method) && request.headers.origin) {
        try {
          if (!LOCAL_HOSTS.has(new URL(request.headers.origin).hostname)) return problem(response, 403, 'Research edits are accepted only from the local website');
        } catch { return problem(response, 403, 'Invalid request origin'); }
      }
      return next();
    }
    response.setHeader('Cache-Control', 'private, no-store');
    response.vary('Origin');
    const origin = request.headers.origin;
    if (origin && !allowed.has(origin)) return problem(response, 403, 'This frontend origin is not allowed');
    if (origin) {
      response.setHeader('Access-Control-Allow-Origin', origin);
      response.setHeader('Access-Control-Allow-Credentials', 'true');
      response.setHeader('Access-Control-Expose-Headers', 'Content-Disposition, Content-Range, Accept-Ranges');
    }
    if (MUTATING.has(request.method) && !origin) return problem(response, 403, 'An allowed frontend Origin is required');
    if (request.method === 'OPTIONS') {
      const method = request.headers['access-control-request-method'];
      const headers = String(request.headers['access-control-request-headers'] ?? '').split(',').map(value => value.trim().toLowerCase()).filter(Boolean);
      if (!origin || !METHODS.has(method) || headers.some(value => !REQUEST_HEADERS.has(value))) {
        return problem(response, 403, 'This browser preflight is not allowed');
      }
      response.setHeader('Access-Control-Allow-Methods', 'GET, HEAD, POST, PATCH, DELETE, OPTIONS');
      response.setHeader('Access-Control-Allow-Headers', 'Content-Type, Range');
      response.setHeader('Access-Control-Max-Age', '600');
      return response.status(204).end();
    }
    next();
  }
  function requireSession(request, response, next) {
    prune();
    if (!publicMode || session(request)) return next();
    problem(response, 401, 'Sign in to the shared demonstration workspace');
  }
  function routes(app) {
    app.get('/api/session', (request, response) => response.json(status(request)));
    app.post('/api/session', async (request, response) => {
      if (!publicMode) return response.json(status(request));
      prune();
      if (failures.length + pendingLogins >= 5 || pendingLogins >= 2) {
        response.setHeader('Retry-After', '60');
        return problem(response, 429, 'Too many sign-in attempts. Wait one minute and retry.');
      }
      const body = request.body;
      if (!body || typeof body !== 'object' || Array.isArray(body) || Object.keys(body).some(key => key !== 'password') ||
          typeof body.password !== 'string' || !body.password.length || body.password.length > 256) {
        return problem(response, 422, 'Supply only the demonstration password');
      }
      pendingLogins += 1;
      try {
        const [, salt, expected] = HASH_PATTERN.exec(config.passwordHash);
        const supplied = await scrypt(body.password, salt, 64, { maxmem: 64 * 1024 * 1024 });
        if (!timingSafeEqual(Buffer.from(expected, 'hex'), supplied)) {
          failures.push(now());
          return problem(response, 401, 'Incorrect demonstration password');
        }
        const id = randomBytes(24).toString('base64url');
        const expires = now() + SESSION_SECONDS * 1000;
        // Keep server state bounded and make logout/restarts revoke these sessions.
        while (sessions.size >= 128) sessions.delete(sessions.keys().next().value);
        sessions.set(id, expires);
        const payload = Buffer.from(JSON.stringify({ v: 1, id, exp: expires })).toString('base64url');
        cookie(response, payload + '.' + signature(payload));
        response.json({ authentication_required: true, authenticated: true, workspace: 'Shared demonstration workspace', deployment: 'public' });
      } finally { pendingLogins -= 1; }
    });
    app.delete('/api/session', (request, response) => {
      if (publicMode) {
        const old = session(request);
        if (old) sessions.delete(old.id);
        cookie(response, '', 0);
      }
      response.json({ authentication_required: publicMode, authenticated: !publicMode, deployment: config.mode });
    });
  }
  return { publicMode, allowedOrigins: config.allowedOrigins, originPolicy, requireSession, routes };
}
