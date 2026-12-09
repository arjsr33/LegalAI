/** MongoDB-backed user registration (invite-code gated), bcrypt password hashing and JWT auth. */
import { createHash, createHmac, timingSafeEqual } from 'node:crypto';
import bcrypt from 'bcryptjs';
import jwt from 'jsonwebtoken';
import { MongoClient } from 'mongodb';

const BCRYPT_ROUNDS = 12;
const JWT_ISSUER = 'bharat-legal-ai';
const JWT_AUDIENCE = 'bharat-legal-ai-web';
const JWT_TTL_SECONDS = 7 * 24 * 60 * 60;
const USERNAME_PATTERN = /^[a-z0-9][a-z0-9._-]{1,30}[a-z0-9]$/;
const SUB_PATTERN = /^[A-Za-z0-9_.:-]{1,128}$/;
// Precomputed valid bcrypt hash used to equalize response time on unknown usernames.
const DUMMY_BCRYPT_HASH = '$2b$12$C6UzMDM.H6dfI/f/IKcEeO6q8x2r9Z2L7T6H9P2M8J5Q3W1Y4X7K2';

const cachedClients = new Map();

function scrubSecrets(text) {
  return String(text ?? '').replace(/mongodb(?:\+srv)?:\/\/[^\s'"]+/gi, '[redacted-mongodb-uri]');
}

function logDbError(action, error) {
  console.error(`[user-auth] ${action} db error:`, error?.name || 'Error', error?.code ?? '', scrubSecrets(error?.message));
}

function sha256Digest(value) {
  return createHash('sha256').update(String(value), 'utf8').digest();
}

function safeEquals(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string') return false;
  return timingSafeEqual(sha256Digest(a), sha256Digest(b));
}

export function extractDbName(uri, fallback = 'bharat_legal_ai') {
  try {
    const parsed = new URL(uri);
    const cleaned = parsed.pathname.replace(/^\/+/, '').trim();
    return cleaned || fallback;
  } catch {
    return fallback;
  }
}

export function readUserAuthConfig(environment = process.env) {
  const mongodbUri = typeof environment.MONGODB_URI === 'string' ? environment.MONGODB_URI.trim() : '';
  const inviteCode = typeof environment.INVITE_CODE === 'string' ? environment.INVITE_CODE.trim() : '';
  let jwtSecret = typeof environment.JWT_SECRET === 'string' ? environment.JWT_SECRET.trim() : '';
  if (!jwtSecret && typeof environment.VPS_PROXY_SECRET === 'string' && Buffer.byteLength(environment.VPS_PROXY_SECRET) >= 32) {
    // Domain-separated signing key fallback when JWT_SECRET is not separately specified.
    jwtSecret = createHmac('sha256', environment.VPS_PROXY_SECRET).update('bharat-legal-ai-jwt-v1').digest('hex');
  }
  const dbName = typeof environment.MONGODB_AUTH_DB === 'string' && environment.MONGODB_AUTH_DB.trim()
    ? environment.MONGODB_AUTH_DB.trim()
    : (mongodbUri ? extractDbName(mongodbUri) : 'bharat_legal_ai');
  return { mongodbUri, inviteCode, jwtSecret, dbName };
}

export function createMongoUserStore(uri, dbName = 'bharat_legal_ai', collectionName = 'users') {
  if (!uri || !/^mongodb(?:\+srv)?:\/\//.test(uri)) {
    throw new Error('MONGODB_URI must be a valid mongodb:// or mongodb+srv:// connection string');
  }
  const cacheKey = `${uri}::${dbName}::${collectionName}`;
  async function getCollection() {
    let entry = cachedClients.get(cacheKey);
    if (!entry) {
      const client = new MongoClient(uri, {
        maxPoolSize: 5,
        serverSelectionTimeoutMS: 8000,
        connectTimeoutMS: 8000,
      });
      const ready = client.connect().then(async connected => {
        const collection = connected.db(dbName).collection(collectionName);
        await collection.dropIndex('unique_user_email').catch(() => {});
        await collection.createIndex({ username: 1 }, { unique: true, name: 'unique_user_username' });
        return collection;
      }).catch(error => {
        cachedClients.delete(cacheKey);
        throw error;
      });
      entry = { client, ready };
      cachedClients.set(cacheKey, entry);
    }
    return entry.ready;
  }

  return {
    async findByUsername(username) {
      const col = await getCollection();
      const doc = await col.findOne({ username });
      if (!doc) return null;
      return {
        id: String(doc._id),
        username: doc.username,
        name: doc.name,
        password_hash: doc.password_hash,
        role: doc.role || 'member',
        preview_access: doc.preview_access !== false,
        created_at: doc.created_at,
        last_login_at: doc.last_login_at,
      };
    },
    async createUser({ username, name, password_hash, role = 'member', preview_access = true }) {
      const col = await getCollection();
      const now = new Date();
      try {
        const result = await col.insertOne({
          username,
          name,
          password_hash,
          role,
          preview_access,
          created_at: now,
          last_login_at: now,
        });
        return {
          id: String(result.insertedId),
          username,
          name,
          role,
          preview_access,
          created_at: now,
          last_login_at: now,
        };
      } catch (error) {
        if (error?.code === 11000) {
          const dup = new Error('This username is already taken');
          dup.code = 'DUPLICATE_USERNAME';
          throw dup;
        }
        throw error;
      }
    },
    async touchLogin(username) {
      const col = await getCollection();
      await col.updateOne({ username }, { $set: { last_login_at: new Date() } }).catch(() => {});
    },
  };
}

export function createUserAuth({
  configuration = readUserAuthConfig(),
  userStore = null,
  secureCookie = true,
  bcryptRounds = BCRYPT_ROUNDS,
  now = Date.now,
} = {}) {
  const cookieName = secureCookie ? '__Host-bla_jwt' : 'bla_jwt';
  const hasStore = Boolean(userStore || configuration?.mongodbUri);
  const hasSecret = typeof configuration?.jwtSecret === 'string' && Buffer.byteLength(configuration.jwtSecret) >= 32;
  const enabled = hasStore && hasSecret;
  const inviteCode = typeof configuration?.inviteCode === 'string' ? configuration.inviteCode.trim() : '';
  let resolvedStore = userStore;
  const failures = [];

  function getStore() {
    if (!resolvedStore && configuration?.mongodbUri) {
      resolvedStore = createMongoUserStore(configuration.mongodbUri, configuration.dbName || 'bharat_legal_ai');
    }
    return resolvedStore;
  }

  function pruneFailures() {
    const cutoff = now() - 60_000;
    while (failures.length && failures[0] <= cutoff) failures.shift();
  }

  function isRateLimited() {
    pruneFailures();
    return failures.length >= 10;
  }

  function recordFailure() {
    pruneFailures();
    failures.push(now());
  }

  function signToken(user) {
    return jwt.sign(
      {
        sub: String(user.id),
        username: user.username,
        name: user.name,
        role: user.role || 'member',
        preview: user.preview_access !== false,
      },
      configuration.jwtSecret,
      {
        algorithm: 'HS256',
        issuer: JWT_ISSUER,
        audience: JWT_AUDIENCE,
        expiresIn: JWT_TTL_SECONDS,
      },
    );
  }

  function extractToken(request) {
    const authHeader = request.headers?.authorization;
    if (typeof authHeader === 'string' && authHeader.startsWith('Bearer ')) {
      const bearer = authHeader.slice(7).trim();
      if (bearer && bearer.length <= 2048) return bearer;
    }
    const rawCookies = String(request.headers?.cookie ?? '');
    for (const part of rawCookies.split(';')) {
      const trimmed = part.trim();
      if (trimmed.startsWith(cookieName + '=')) {
        const value = trimmed.slice(cookieName.length + 1).trim();
        if (value && value.length <= 2048) return value;
      }
    }
    return null;
  }

  function verifyRequest(request) {
    if (!hasSecret) return null;
    const token = extractToken(request);
    if (!token) return null;
    try {
      const payload = jwt.verify(token, configuration.jwtSecret, {
        algorithms: ['HS256'],
        issuer: JWT_ISSUER,
        audience: JWT_AUDIENCE,
      });
      if (!payload || typeof payload !== 'object' || typeof payload.sub !== 'string' || !SUB_PATTERN.test(payload.sub)) {
        return null;
      }
      return {
        sub: payload.sub,
        username: typeof payload.username === 'string' ? payload.username : '',
        name: typeof payload.name === 'string' ? payload.name : '',
        role: typeof payload.role === 'string' ? payload.role : 'member',
        preview: payload.preview === true,
      };
    } catch {
      return null;
    }
  }

  function formatCookie(token, maxAge = JWT_TTL_SECONDS) {
    const parts = [`${cookieName}=${token}`, 'Path=/', 'HttpOnly', `Max-Age=${maxAge}`, 'SameSite=Lax'];
    if (secureCookie) {
      parts.push('Secure');
    }
    return parts.join('; ');
  }

  function setAuthCookie(response, token) {
    response.setHeader('Set-Cookie', formatCookie(token, JWT_TTL_SECONDS));
  }

  function clearAuthCookie(response) {
    response.setHeader('Set-Cookie', formatCookie('', 0));
  }

  function publicUser(claimsOrUser) {
    return {
      id: String(claimsOrUser.id ?? claimsOrUser.sub),
      username: claimsOrUser.username,
      name: claimsOrUser.name,
      role: claimsOrUser.role || 'member',
    };
  }

  function sessionPayload(claims) {
    return {
      authentication_required: true,
      authenticated: true,
      deployment: 'public',
      answer_preview_enabled: claims.preview === true,
      auth_method: 'jwt',
      account_auth_enabled: true,
      user: publicUser(claims),
    };
  }

  function parseJsonBody(request) {
    if (!request.body || !request.body.length) return null;
    try {
      const parsed = JSON.parse(Buffer.isBuffer(request.body) ? request.body.toString('utf8') : String(request.body));
      return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : null;
    } catch {
      return null;
    }
  }

  function normalizeUsername(raw) {
    if (typeof raw !== 'string') return '';
    const username = raw.trim().toLowerCase();
    if (!username || !USERNAME_PATTERN.test(username)) return '';
    return username;
  }

  function validatePassword(raw) {
    if (typeof raw !== 'string') return 'Password is required';
    if (raw.length < 8) return 'Password must be at least 8 characters';
    if (Buffer.byteLength(raw, 'utf8') > 72) return 'Password must be at most 72 bytes';
    return null;
  }

  async function handleRegister(request, response) {
    if (!enabled || !inviteCode) {
      return response.status(503).json({ detail: 'User registration is not configured on this gateway' });
    }
    if (isRateLimited()) {
      response.setHeader('Retry-After', '60');
      return response.status(429).json({ detail: 'Too many authentication attempts. Wait one minute and retry.' });
    }
    const body = parseJsonBody(request);
    if (!body) return response.status(400).json({ detail: 'Invalid JSON request body' });

    const name = typeof body.name === 'string' ? body.name.trim() : '';
    const username = normalizeUsername(body.username);
    const password = body.password;
    const suppliedInvite = typeof body.invite_code === 'string'
      ? body.invite_code.trim()
      : (typeof body.inviteCode === 'string' ? body.inviteCode.trim() : '');

    if (name.length < 2 || name.length > 100) {
      return response.status(422).json({ detail: 'Enter your name (2–100 characters)' });
    }
    if (!username) {
      return response.status(422).json({ detail: 'Enter a valid username (3–32 characters: letters, numbers, ".", "_" or "-")' });
    }
    const passwordError = validatePassword(password);
    if (passwordError) {
      return response.status(422).json({ detail: passwordError });
    }
    if (!suppliedInvite || !safeEquals(suppliedInvite, inviteCode)) {
      recordFailure();
      return response.status(403).json({ detail: 'Invalid invite code' });
    }

    try {
      const store = getStore();
      const existing = await store.findByUsername(username);
      if (existing) {
        return response.status(409).json({ detail: 'This username is already taken' });
      }
      const password_hash = await bcrypt.hash(password, bcryptRounds);
      const created = await store.createUser({
        username,
        name,
        password_hash,
        role: 'member',
        preview_access: true,
      });
      const token = signToken(created);
      setAuthCookie(response, token);
      return response.status(201).json({
        authentication_required: true,
        authenticated: true,
        deployment: 'public',
        answer_preview_enabled: true,
        auth_method: 'jwt',
        account_auth_enabled: true,
        user: publicUser(created),
        token,
      });
    } catch (error) {
      if (error?.code === 'DUPLICATE_USERNAME') {
        return response.status(409).json({ detail: 'This username is already taken' });
      }
      logDbError('register', error);
      return response.status(503).json({ detail: 'User database is temporarily unavailable; please retry' });
    }
  }

  async function handleLogin(request, response) {
    if (!enabled) {
      return response.status(503).json({ detail: 'Account sign-in is not configured on this gateway' });
    }
    if (isRateLimited()) {
      response.setHeader('Retry-After', '60');
      return response.status(429).json({ detail: 'Too many authentication attempts. Wait one minute and retry.' });
    }
    const body = parseJsonBody(request);
    if (!body) return response.status(400).json({ detail: 'Invalid JSON request body' });

    const username = normalizeUsername(body.username);
    const password = typeof body.password === 'string' ? body.password : '';
    if (!username || !password || Buffer.byteLength(password, 'utf8') > 72) {
      recordFailure();
      return response.status(401).json({ detail: 'Invalid username or password' });
    }

    try {
      const store = getStore();
      const user = await store.findByUsername(username);
      const hashToCheck = user?.password_hash || DUMMY_BCRYPT_HASH;
      const matched = await bcrypt.compare(password, hashToCheck);
      if (!user || !matched) {
        recordFailure();
        return response.status(401).json({ detail: 'Invalid username or password' });
      }
      await store.touchLogin(username);
      const token = signToken(user);
      setAuthCookie(response, token);
      return response.status(200).json({
        authentication_required: true,
        authenticated: true,
        deployment: 'public',
        answer_preview_enabled: user.preview_access !== false,
        auth_method: 'jwt',
        account_auth_enabled: true,
        user: publicUser(user),
        token,
      });
    } catch (error) {
      logDbError('login', error);
      return response.status(503).json({ detail: 'User database is temporarily unavailable; please retry' });
    }
  }

  function handleLogout(_request, response) {
    clearAuthCookie(response);
    return response.status(200).json({
      authentication_required: true,
      authenticated: false,
      deployment: 'public',
      answer_preview_enabled: false,
      account_auth_enabled: enabled,
    });
  }

  function handleMe(request, response) {
    const claims = verifyRequest(request);
    if (!claims) return response.status(401).json({ detail: 'Sign in required' });
    return response.status(200).json(sessionPayload(claims));
  }

  return {
    enabled,
    cookieName,
    verifyRequest,
    setAuthCookie,
    clearAuthCookie,
    sessionPayload,
    handleRegister,
    handleLogin,
    handleLogout,
    handleMe,
  };
}
