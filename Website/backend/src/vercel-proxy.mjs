/** Serverless HTTP gateway with MongoDB/bcrypt/JWT invite-code auth and VPS research forwarding. */
import express from 'express';
import helmet from 'helmet';
import { once } from 'node:events';
import { createUserAuth, readUserAuthConfig } from './user-auth.mjs';

const METHODS = new Set(['GET', 'HEAD', 'POST', 'PATCH', 'DELETE', 'OPTIONS']);
const MUTATING = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);
const PREFLIGHT_HEADERS = new Set(['content-type', 'range', 'authorization']);
const REQUEST_HEADERS = ['accept', 'content-type', 'cookie', 'origin', 'range', 'if-range',
  'if-none-match', 'if-modified-since', 'access-control-request-method', 'access-control-request-headers'];
const RESPONSE_HEADERS = ['content-type', 'content-disposition', 'content-range', 'accept-ranges',
  'etag', 'last-modified', 'vary', 'content-security-policy', 'x-content-type-options',
  'cross-origin-resource-policy', 'referrer-policy', 'x-frame-options', 'retry-after'];
const LOOPBACK = new Set(['127.0.0.1', 'localhost', '[::1]']);

function validateFrontendOrigins(raw) {
  const origins = [...new Set((Array.isArray(raw) ? raw : String(raw ?? '').split(','))
    .map(value => String(value).trim()).filter(Boolean))];
  if (!origins.length) throw new Error('Configure ALLOWED_FRONTEND_ORIGINS for the Vercel gateway');
  for (const origin of origins) {
    let url;
    try { url = new URL(origin); } catch { throw new Error('Frontend origins must be exact HTTPS origins'); }
    if (url.protocol !== 'https:' || url.origin !== origin || url.username || url.password || url.hostname.includes('*')) {
      throw new Error('Frontend origins must be exact HTTPS origins without paths, credentials or wildcards');
    }
  }
  return origins;
}

export function validateProxyConfig(configuration = {}, { allowHttpLoopbackForTests = false } = {}) {
  const allowedOrigins = validateFrontendOrigins(configuration.allowedOrigins);
  const origin = configuration.engineOrigin;
  const secret = configuration.proxySecret;
  if (typeof origin !== 'string' || typeof secret !== 'string') {
    throw new Error('Configure the private VPS origin and connection key');
  }
  let url;
  try { url = new URL(origin); } catch { throw new Error('The VPS origin must be an exact HTTPS origin'); }
  const loopbackTest = allowHttpLoopbackForTests && LOOPBACK.has(url.hostname) && url.protocol === 'http:';
  if ((!loopbackTest && url.protocol !== 'https:') || (!allowHttpLoopbackForTests && LOOPBACK.has(url.hostname)) ||
      url.username || url.password || url.pathname !== '/' || url.search || url.hash || origin.includes('?') || origin.includes('#')) {
    throw new Error('The VPS origin must be an exact HTTPS origin without credentials, paths or query parameters');
  }
  if (Buffer.byteLength(secret) < 32 || Buffer.byteLength(secret) > 256 || /[\r\n]/.test(secret)) {
    throw new Error('The private VPS connection key must contain 32–256 bytes without line breaks');
  }
  return { origin: url.origin, secret, allowedOrigins };
}

export function readProxyConfig(environment = process.env) {
  return { engineOrigin: environment.VPS_API_URL, proxySecret: environment.VPS_PROXY_SECRET,
    allowedOrigins: environment.ALLOWED_FRONTEND_ORIGINS };
}

export function createVercelGateway({ app = express(), configuration = readProxyConfig(), fetchImpl = fetch,
  timeoutMs = 280_000, allowHttpLoopbackForTests = false,
  userAuthConfig = readUserAuthConfig(), userStore = null, bcryptRounds } = {}) {
  if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 290_000) {
    throw new Error('The gateway timeout must stay below the 300-second deployment limit');
  }
  let destination;
  let allowedOrigins = new Set();
  // Keep valid CORS settings available even when private upstream settings fail.
  try { allowedOrigins = new Set(validateFrontendOrigins(configuration.allowedOrigins)); } catch { /* deny browser origins */ }
  try { destination = validateProxyConfig(configuration, { allowHttpLoopbackForTests }); } catch { /* fail closed below */ }
  const userAuth = createUserAuth({
    configuration: userAuthConfig,
    userStore,
    secureCookie: !allowHttpLoopbackForTests,
    ...(bcryptRounds ? { bcryptRounds } : {}),
  });
  app.disable('x-powered-by');
  // The canonical gateway supplies the PDF frame policy. Both gateways enforce
  // the same explicit frontend allowlist, including on transport failures.
  app.use(helmet({ contentSecurityPolicy: false, xFrameOptions: false,
    crossOriginEmbedderPolicy: false, crossOriginResourcePolicy: false }));
  app.use((request, response, next) => {
    response.setHeader('Cache-Control', 'private, no-store, no-transform');
    response.setHeader('CDN-Cache-Control', 'no-store');
    response.setHeader('Vercel-CDN-Cache-Control', 'no-store');
    next();
  });
  app.get('/', (request, response) => response.status(destination ? 200 : 503).json({
    application: 'Bharat Legal AI serverless gateway',
    status: destination ? 'configured' : 'configuration_required',
    scope: 'API transport only; model and research services run on the VPS',
  }));
  app.use((request, response, next) => {
    const relative = request.originalUrl;
    if (typeof relative !== 'string' || !/^\/api(?:[/?]|$)/.test(relative)) {
      return response.status(404).json({ detail: 'API route not found' });
    }
    response.vary('Origin');
    const origin = request.headers.origin;
    if (origin && !allowedOrigins.has(origin)) {
      return response.status(403).json({ detail: 'This frontend origin is not allowed' });
    }
    if (origin) {
      response.setHeader('Access-Control-Allow-Origin', origin);
      response.setHeader('Access-Control-Allow-Credentials', 'true');
      response.setHeader('Access-Control-Expose-Headers', 'Content-Disposition, Content-Range, Accept-Ranges');
    }
    if (!METHODS.has(request.method)) {
      response.setHeader('Allow', [...METHODS].join(', '));
      return response.status(405).json({ detail: 'This API method is not supported' });
    }
    if (/[\\\u0000-\u0020#]/.test(relative)) return response.status(400).json({ detail: 'Invalid API path' });
    const fixedOrigin = destination?.origin ?? 'https://unconfigured.invalid';
    const target = new URL(relative, fixedOrigin);
    if (target.origin !== fixedOrigin || (target.pathname !== '/api' && !target.pathname.startsWith('/api/'))) {
      return response.status(400).json({ detail: 'Invalid API path' });
    }
    if (request.method === 'OPTIONS') {
      const method = request.headers['access-control-request-method'];
      const headers = String(request.headers['access-control-request-headers'] ?? '').split(',')
        .map(value => value.trim().toLowerCase()).filter(Boolean);
      if (!origin || !METHODS.has(method) || headers.some(value => !PREFLIGHT_HEADERS.has(value))) {
        return response.status(403).json({ detail: 'This browser preflight is not allowed' });
      }
      response.setHeader('Access-Control-Allow-Methods', [...METHODS].join(', '));
      response.setHeader('Access-Control-Allow-Headers', 'Content-Type, Range, Authorization');
      response.setHeader('Access-Control-Max-Age', '600');
      return response.status(204).end();
    }
    if (!destination) return response.status(503).json({ detail: 'The private VPS gateway connection is not configured' });
    request.vpsTarget = target;
    next();
  });
  app.use(express.raw({ type: () => true, limit: '1mb', inflate: false }));
  app.use(async (request, response, next) => {
    const pathname = request.vpsTarget.pathname;
    if (pathname.startsWith('/api/auth/')) {
      if (MUTATING.has(request.method) && !allowedOrigins.has(request.headers.origin)) {
        return response.status(403).json({ detail: 'An allowed frontend Origin is required' });
      }
      if (pathname === '/api/auth/register' && request.method === 'POST') {
        return userAuth.handleRegister(request, response);
      }
      if (pathname === '/api/auth/login' && request.method === 'POST') {
        return userAuth.handleLogin(request, response);
      }
      if (pathname === '/api/auth/logout' && request.method === 'POST') {
        return userAuth.handleLogout(request, response);
      }
      if (pathname === '/api/auth/me' && request.method === 'GET') {
        return userAuth.handleMe(request, response);
      }
      return response.status(404).json({ detail: 'Auth route not found' });
    }
    if (userAuth.enabled && pathname === '/api/session') {
      if (request.method === 'GET') {
        const claims = userAuth.verifyRequest(request);
        if (claims) return response.status(200).json(userAuth.sessionPayload(claims));
      } else if (request.method === 'DELETE') {
        if (!allowedOrigins.has(request.headers.origin)) {
          return response.status(403).json({ detail: 'An allowed frontend Origin is required' });
        }
        const hasLegacySession = String(request.headers.cookie ?? '').includes('__Host-bla_session=');
        if (!hasLegacySession) {
          return userAuth.handleLogout(request, response);
        }
        request._clearJwtCookie = true;
      }
    }
    next();
  });
  app.use(async (request, response) => {
    if (['GET', 'HEAD'].includes(request.method) && request.body?.length) {
      return response.status(400).json({ detail: 'Read requests cannot include a body' });
    }
    const abort = new AbortController();
    let timedOut = false;
    const timeout = setTimeout(() => { timedOut = true; abort.abort(); }, timeoutMs);
    timeout.unref?.();
    const disconnected = () => { if (!response.writableFinished) abort.abort(); };
    request.once('aborted', disconnected);
    response.once('close', disconnected);
    let upstream;
    try {
      const headers = new Headers({ 'x-bla-proxy-key': destination.secret, 'accept-encoding': 'identity' });
      for (const key of REQUEST_HEADERS) {
        const value = request.headers[key];
        if (typeof value === 'string') headers.set(key, value);
      }
      if (userAuth.enabled) {
        const claims = userAuth.verifyRequest(request);
        if (claims) {
          headers.set('x-bla-jwt-verified', '1');
          headers.set('x-bla-jwt-sub', claims.sub);
          headers.set('x-bla-jwt-preview', claims.preview ? '1' : '0');
        }
      }
      upstream = await fetchImpl(request.vpsTarget, { method: request.method, headers,
        body: request.body?.length ? request.body : undefined, signal: abort.signal, redirect: 'manual' });
      if (upstream.status >= 300 && upstream.status < 400 && upstream.status !== 304) {
        await upstream.body?.cancel();
        return response.status(502).json({ detail: 'The private VPS returned an unexpected redirect' });
      }
      if (userAuth.enabled && request.vpsTarget.pathname === '/api/session' && request.method === 'GET' && upstream.status === 200) {
        const sessionData = await upstream.json();
        return response.status(200).json({ ...sessionData, account_auth_enabled: true });
      }
      response.status(upstream.status);
      for (const key of RESPONSE_HEADERS) {
        const value = upstream.headers.get(key);
        if (value !== null) {
          if (key === 'vary') response.vary(value);
          else response.setHeader(key, value);
        }
      }
      const cookies = upstream.headers.getSetCookie();
      if (request._clearJwtCookie) {
        cookies.push(`${userAuth.cookieName}=; Path=/; HttpOnly; Max-Age=0; SameSite=Lax${allowHttpLoopbackForTests ? '' : '; Secure'}`);
      }
      if (cookies.length) response.setHeader('Set-Cookie', cookies);
      response.setHeader('X-Accel-Buffering', 'no');
      response.flushHeaders();
      if (request.method !== 'HEAD' && upstream.body) {
        for await (const chunk of upstream.body) {
          if (!response.write(Buffer.from(chunk))) await once(response, 'drain', { signal: abort.signal });
        }
      } else await upstream.body?.cancel();
      response.end();
    } catch {
      if (response.destroyed || response.writableEnded) return;
      const detail = timedOut ? 'The VPS response exceeded the gateway time limit; retry with a narrower request' : 'The private VPS connection did not complete';
      if (!response.headersSent) response.status(timedOut ? 504 : 503).json({ detail });
      else if (String(response.getHeader('content-type')).includes('application/x-ndjson')) {
        response.end(JSON.stringify({ type: 'error', message: detail }) + '\n');
      } else response.destroy();
    } finally {
      clearTimeout(timeout);
      request.off('aborted', disconnected);
      response.off('close', disconnected);
    }
  });
  app.use((error, request, response, next) => {
    if (response.headersSent) return next(error);
    const status = error.status === 413 ? 413 : error.status === 415 ? 415 : 400;
    response.status(status).json({ detail: status === 413 ? 'The API body exceeds 1 MB' : 'Invalid API request body' });
  });
  return app;
}
