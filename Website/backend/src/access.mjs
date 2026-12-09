/** Access control for the demonstration workspace and private answer preview. */
import { createHash, createHmac, randomBytes, scrypt as derive, timingSafeEqual } from 'node:crypto';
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
  const answerPreview = config.answerPreview ?? (mode === 'local' ? '1' : '0');
  if (!['0', '1'].includes(answerPreview)) throw new Error('BLA_ANSWER_PREVIEW must be 0 or 1');
  if (mode === 'local') return { mode, allowedOrigins: [], answerPreview };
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
  if (config.previewPasswordHash !== undefined && (typeof config.previewPasswordHash !== 'string' ||
      !HASH_PATTERN.test(config.previewPasswordHash) || config.previewPasswordHash === config.passwordHash)) {
    throw new Error('BLA_PREVIEW_PASSWORD_HASH must be a valid hash for a separate preview password');
  }
  if (typeof config.sessionSecret !== 'string' || Buffer.byteLength(config.sessionSecret) < 32) {
    throw new Error('Public mode requires BLA_SESSION_SECRET with at least 32 bytes');
  }
  if (config.proxySecret !== undefined && (typeof config.proxySecret !== 'string' ||
      Buffer.byteLength(config.proxySecret) < 32 || Buffer.byteLength(config.proxySecret) > 256 || /[\r\n]/.test(config.proxySecret))) {
    throw new Error('BLA_PROXY_SECRET must contain 32–256 bytes without line breaks');
  }
  if (answerPreview === '1' && (!config.previewPasswordHash || !config.proxySecret)) {
    throw new Error('Hosted Qwen preview requires BLA_PREVIEW_PASSWORD_HASH and BLA_PROXY_SECRET');
  }
  return { ...config, mode, allowedOrigins, answerPreview };
}

export function readAccessConfig(environment = process.env) {
  return validateAccessConfig({ mode: environment.BLA_DEPLOYMENT ?? 'local',
    allowedOrigins: environment.ALLOWED_FRONTEND_ORIGINS,
    passwordHash: environment.BLA_PASSWORD_HASH, sessionSecret: environment.BLA_SESSION_SECRET,
    proxySecret: environment.BLA_PROXY_SECRET, answerPreview: environment.BLA_ANSWER_PREVIEW,
    previewPasswordHash: environment.BLA_PREVIEW_PASSWORD_HASH });
}

/** Suitable for an interactive setup helper: do not pass a password on a command line. */
export async function hashPassword(password, salt = randomBytes(16).toString('hex')) {
  if (typeof password !== 'string' || password.length < 8 || password.length > 256 || !/^[a-f0-9]{32}$/.test(salt)) {
    throw new Error('Use a demonstration password of 8–256 characters');
  }
  const derived = await scrypt(password, salt, 64, { maxmem: 64 * 1024 * 1024 });
  return `scrypt$${salt}$${derived.toString('hex')}`;
}

async function matchesPassword(password, passwordHash) {
  const [, salt, expected] = HASH_PATTERN.exec(passwordHash);
  const supplied = await scrypt(password, salt, 64, { maxmem: 64 * 1024 * 1024 });
  return timingSafeEqual(Buffer.from(expected, 'hex'), supplied);
}

export function createAccess(configuration = {}) {
  const config = validateAccessConfig(configuration);
  const publicMode = config.mode === 'public';
  const answerPreviewEnabled = config.answerPreview === '1';
  const allowed = new Set(config.allowedOrigins);
  const now = config.now ?? Date.now;
  const sessions = new Map();
  const failures = [];
  let pendingLogins = 0;
  const signature = value => createHmac('sha256', config.sessionSecret).update(value).digest('base64url');
  const keyDigest = config.proxySecret ? createHash('sha256').update(config.proxySecret).digest() : null;

  function requireProxy(request, response, next) {
    if (!keyDigest) return next();
    const supplied = request.headers['x-bla-proxy-key'];
    if (typeof supplied !== 'string' || Buffer.byteLength(supplied) > 256 ||
        !timingSafeEqual(keyDigest, createHash('sha256').update(supplied).digest())) {
      return problem(response, 403, 'This endpoint requires the configured application gateway');
    }
    request._blaProxyVerified = true;
    next();
  }

  function prune() {
    const time = now();
    for (const [id, entry] of sessions) if (entry.expires <= time) sessions.delete(id);
    while (failures.length && failures[0] <= time - 60_000) failures.shift();
  }
  function session(request) {
    const value = String(request.headers.cookie ?? '').split(';').map(part => part.trim())
      .find(part => part.startsWith(COOKIE + '='))?.slice(COOKIE.length + 1);
    if (value && value.length <= 1024) {
      const parts = value.split('.');
      if (parts.length === 2 && /^[A-Za-z0-9_-]+$/.test(parts[0]) && /^[A-Za-z0-9_-]{43}$/.test(parts[1])) {
        const expected = Buffer.from(signature(parts[0]));
        const supplied = Buffer.from(parts[1]);
        if (expected.length === supplied.length && timingSafeEqual(expected, supplied)) {
          let data;
          try { data = JSON.parse(Buffer.from(parts[0], 'base64url').toString('utf8')); } catch { data = null; }
          if (data && data.v === 1 && typeof data.id === 'string' && Number.isSafeInteger(data.exp) && data.exp > now()) {
            const saved = sessions.get(data.id);
            if (saved && saved.expires === data.exp) {
              return { id: data.id, preview: saved.preview };
            }
          }
        }
      }
    }
    // Accept gateway-verified JWT identity ONLY after cryptographic X-Bla-Proxy-Key verification.
    if (request._blaProxyVerified === true && request.headers['x-bla-jwt-verified'] === '1') {
      const sub = request.headers['x-bla-jwt-sub'];
      if (typeof sub === 'string' && /^[A-Za-z0-9_.:-]{1,128}$/.test(sub)) {
        return {
          id: `jwt:${sub}`,
          preview: answerPreviewEnabled && request.headers['x-bla-jwt-preview'] === '1',
        };
      }
    }
    return null;
  }
  function cookie(response, value, maxAge = SESSION_SECONDS) {
    response.setHeader('Set-Cookie', `${COOKIE}=${value}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=${maxAge}`);
  }
  function status(request) {
    prune();
    const active = session(request);
    return { authentication_required: publicMode, authenticated: !publicMode || Boolean(active),
      workspace: publicMode ? 'Shared demonstration workspace' : 'Local shared workspace',
      deployment: config.mode, answer_preview_enabled: answerPreviewEnabled && (!publicMode || active?.preview === true) };
  }
  function canUseAnswerPreview(request) {
    return answerPreviewEnabled && (!publicMode || session(request)?.preview === true);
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
      if (!body || typeof body !== 'object' || Array.isArray(body) ||
          Object.keys(body).some(key => key !== 'password' && key !== 'preview') ||
          ('preview' in body && typeof body.preview !== 'boolean') ||
          typeof body.password !== 'string' || !body.password.length || body.password.length > 256) {
        return problem(response, 422, 'Supply a password and, optionally, a boolean preview request');
      }
      const preview = body.preview === true;
      if (preview && !answerPreviewEnabled) return problem(response, 403, 'Qwen preview sign-in is unavailable');
      pendingLogins += 1;
      try {
        const demoMatches = await matchesPassword(body.password, config.passwordHash);
        // Confirm that a separately salted copy of the demo password cannot grant preview access.
        const previewMatches = preview && await matchesPassword(body.password, config.previewPasswordHash);
        if (preview ? !previewMatches || demoMatches : !demoMatches) {
          failures.push(now());
          return problem(response, 401, preview ? 'Incorrect preview password' : 'Incorrect demonstration password');
        }
        const id = randomBytes(24).toString('base64url');
        const expires = now() + SESSION_SECONDS * 1000;
        const previous = session(request);
        if (previous) sessions.delete(previous.id);
        // Keep server state bounded and make logout/restarts revoke these sessions.
        while (sessions.size >= 128) sessions.delete(sessions.keys().next().value);
        sessions.set(id, { expires, preview });
        const payload = Buffer.from(JSON.stringify({ v: 1, id, exp: expires })).toString('base64url');
        cookie(response, payload + '.' + signature(payload));
        response.json({ ...status(request), authenticated: true, answer_preview_enabled: preview });
      } finally { pendingLogins -= 1; }
    });
    app.delete('/api/session', (request, response) => {
      if (publicMode) {
        const old = session(request);
        if (old) sessions.delete(old.id);
        cookie(response, '', 0);
      }
      response.json({ authentication_required: publicMode, authenticated: !publicMode, deployment: config.mode,
        answer_preview_enabled: !publicMode && answerPreviewEnabled });
    });
  }
  return { publicMode, canUseAnswerPreview, allowedOrigins: config.allowedOrigins, requireProxy, originPolicy, requireSession, routes };
}
