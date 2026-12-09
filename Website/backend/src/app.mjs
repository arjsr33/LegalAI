/** Express gateway: immutable Python evidence reads, MongoDB website writes. */

import express from 'express';
import helmet from 'helmet';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { MongoWorkspace, ROLES, originalPrediction } from './workspace.mjs';
import { createAccess, readAccessConfig } from './access.mjs';

const PASSAGE_ID = /^doc_[a-f0-9]{20}:p\d{4}:s\d{6}$/;

class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

function integer(value, fallback, maximum) {
  if (value === undefined) return fallback;
  if (!/^\d+$/.test(String(value))) throw new ApiError(422, 'Expected a nonnegative integer');
  const number = Number(value);
  if (!Number.isSafeInteger(number) || number > maximum) throw new ApiError(422, 'Query value exceeds its limit');
  return number;
}

function fields(body, allowed) {
  if (!body || typeof body !== 'object' || Array.isArray(body) || Object.keys(body).some(key => !allowed.includes(key))) {
    throw new ApiError(422, 'Unexpected request fields');
  }
}

function checkedPassageId(value) {
  if (typeof value !== 'string' || !PASSAGE_ID.test(value)) throw new ApiError(422, 'Invalid source passage identifier');
  return value;
}

export async function createApp({ db, pythonBaseUrl = 'http://127.0.0.1:8000', staticRoot, fetchImpl = fetch, accessConfig = readAccessConfig() }) {
  const access = createAccess(accessConfig);
  const pythonUrl = new URL(pythonBaseUrl);
  if (!['127.0.0.1', 'localhost', '[::1]'].includes(pythonUrl.hostname)) throw new Error('Python evidence service must be local');
  const workspace = new MongoWorkspace(db);
  await workspace.initialize();
  const app = express();
  app.disable('x-powered-by');
  app.use(helmet({ crossOriginEmbedderPolicy: false, xFrameOptions: access.publicMode ? false : { action: 'sameorigin' }, contentSecurityPolicy: { directives: {
    defaultSrc: ["'self'"], scriptSrc: ["'self'"], styleSrc: ["'self'", "'unsafe-inline'"],
    imgSrc: ["'self'", 'data:'], fontSrc: ["'self'", 'data:'], connectSrc: ["'self'"],
    frameSrc: ["'self'"], frameAncestors: ["'self'", ...access.allowedOrigins], objectSrc: ["'none'"], upgradeInsecureRequests: null,
  } } }));
  app.use('/api', access.requireProxy, access.originPolicy);
  app.use(express.json({ limit: '1mb' }));
  access.routes(app);
  app.use('/api', access.requireSession);

  async function pythonResponse(relative, options = {}, timeoutMs = 20000) {
    let response;
    try {
      response = await fetchImpl(new URL(relative, pythonUrl), { ...options, signal: AbortSignal.timeout(timeoutMs) });
    } catch {
      throw new ApiError(503, 'The local evidence service is unavailable. Start the project services and retry.');
    }
    if (!response.ok) {
      let message = 'Evidence request failed';
      try { const data = await response.json(); message = typeof data.detail === 'string' ? data.detail : message; } catch {}
      throw new ApiError(response.status, message);
    }
    return response;
  }
  const pythonJson = async relative => (await pythonResponse(relative)).json();
  async function resolvePassage(identifier) {
    checkedPassageId(identifier);
    const [documentId, page] = identifier.split(':');
    const result = await pythonJson(`/api/documents/${encodeURIComponent(documentId)}/passages?page=${Number(page.slice(1))}&limit=2000`);
    const passage = result.passages.find(item => item.passage_id === identifier);
    if (!passage) throw new ApiError(404, 'Source passage not found');
    return originalPrediction(passage);
  }
  async function mergeDocumentPassages(documentId, query = new URLSearchParams()) {
    const role = query.get('role');
    if (role && !ROLES.includes(role)) throw new ApiError(422, 'Unknown rhetorical role');
    const limit = integer(query.get('limit') ?? undefined, 1000, 2000);
    query.delete('role'); query.set('limit', '2000');
    const data = await pythonJson(`/api/documents/${encodeURIComponent(documentId)}/passages?${query}`);
    let passages = await workspace.overlay(data.passages);
    if (role) passages = passages.filter(passage => passage.role === role);
    return { ...data, passages: passages.slice(0, limit) };
  }

  app.get('/api/health', async (request, response) => {
    await db.command({ ping: 1 });
    const source = await pythonJson('/api/health');
    response.json({ application: 'Bharat Legal AI', status: source.status, local_only: !access.publicMode,
      deployment: access.publicMode ? 'public' : 'local', workspace: 'Shared demonstration workspace',
      persistence: 'MongoDB', gateway: 'Express', evidence_service: source.status });
  });
  app.get('/api/stats', async (request, response) => {
    const [stats, edits] = await Promise.all([pythonJson('/api/stats'), workspace.counts()]);
    response.json({ ...stats, ...edits, persistence: 'MongoDB', gateway: 'Express' });
  });
  app.get('/api/model', async (request, response) => response.json({ ...(await pythonJson('/api/model')),
    services: {
      website: 'React 19 and Tailwind CSS v4',
      gateway: 'Express with Helmet',
      authentication: 'MongoDB Atlas · bcrypt (cost 12) · HS256 JWT',
      persistence: 'MongoDB',
      evidence_index: 'Read-only SQLite FTS5 + all-MiniLM-L6-v2 ONNX',
      classifier: 'Local CPU role_v2 (LinearSVC)',
      generative: 'Qwen3.5-4B (Q4_K_M) + v3 LoRA via llama.cpp b12810',
    } }));
  app.get('/api/search', async (request, response) => {
    const query = new URLSearchParams(new URL(request.originalUrl, 'http://local').search);
    const role = query.get('role');
    if (role && !ROLES.includes(role)) throw new ApiError(422, 'Unknown rhetorical role');
    const limit = integer(query.get('limit') ?? undefined, 20, 100);
    const offset = integer(query.get('offset') ?? undefined, 0, 100000);
    if (limit < 1) throw new ApiError(422, 'Search limit must be positive');
    query.delete('role');
    if (!role) {
      const result = await pythonJson(`/api/search?${query}`);
      return response.json({ ...result, results: await workspace.overlay(result.results) });
    }
    // Role filters must use Mongo overrides, never legacy SQLite corrections.
    query.set('limit', '100'); query.set('offset', '0');
    let result, all = [];
    for (let page = 0; page < 500; page += 1) {
      query.set('offset', String(page * 100));
      result = await pythonJson(`/api/search?${query}`);
      all.push(...result.results);
      if (all.length >= result.total || result.results.length === 0) break;
      if (page === 499) throw new ApiError(422, 'Narrow the search before filtering by role');
    }
    const filtered = (await workspace.overlay(all)).filter(passage => passage.role === role);
    response.json({ query: result.query, total: filtered.length, results: filtered.slice(offset, offset + limit) });
  });
  app.get('/api/scenario/model', async (request, response) => response.json(await pythonJson(request.originalUrl)));
  app.get('/api/answer/model', async (request, response) => {
    response.json(access.canUseAnswerPreview(request) ? await pythonJson(request.originalUrl) : { available: false, models: [] });
  });
  app.post('/api/answer', async (request, response) => {
    if (!access.canUseAnswerPreview(request)) throw new ApiError(403, 'AI explanations are unavailable in this workspace');
    fields(request.body, ['question', 'category', 'date_from', 'date_to']);
    const upstream = await pythonResponse('/api/answer', {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(request.body),
    }, 600000);
    response.setHeader('content-type', 'application/x-ndjson');
    response.setHeader('cache-control', 'no-store, no-transform');
    response.setHeader('x-accel-buffering', 'no');
    response.flushHeaders();
    const stream = Readable.fromWeb(upstream.body);
    response.on('close', () => stream.destroy());
    stream.on('error', () => response.destroy());
    stream.pipe(response);
  });
  app.get('/api/scenario', async (request, response) => {
    const query = new URLSearchParams(new URL(request.originalUrl, 'http://local').search);
    const role = query.get('role');
    if (role && !ROLES.includes(role)) throw new ApiError(422, 'Unknown rhetorical role');
    const limit = integer(query.get('limit') ?? undefined, 20, 100);
    const offset = integer(query.get('offset') ?? undefined, 0, 100000);
    if (limit < 1) throw new ApiError(422, 'Search limit must be positive');
    query.delete('role');
    // Apply the user's reviewed roles only after semantic ranking. The Python
    // index never learns from, or filters on, legacy SQLite workspace edits.
    if (role) { query.set('limit', '5000'); query.set('offset', '0'); }
    const result = await pythonJson(`/api/scenario?${query}`);
    if (role && result.total > result.results.length) throw new ApiError(422, 'Narrow the scenario category or dates before filtering by role');
    const passages = await workspace.overlay(result.results);
    if (!role) return response.json({ ...result, results: passages });
    const filtered = passages.filter(passage => passage.role === role);
    response.json({ ...result, total: filtered.length, results: filtered.slice(offset, offset + limit) });
  });
  app.get('/api/documents', async (request, response) => response.json(await pythonJson(request.originalUrl)));
  app.get('/api/documents/:identifier/passages', async (request, response) => {
    response.json(await mergeDocumentPassages(request.params.identifier, new URLSearchParams(new URL(request.originalUrl, 'http://local').search)));
  });
  app.get('/api/documents/:identifier/pages/:number', async (request, response) => response.json(await pythonJson(request.originalUrl)));
  app.get('/api/documents/:identifier/pdf', async (request, response) => {
    if (access.publicMode) response.setHeader('Cross-Origin-Resource-Policy', 'cross-origin');
    const upstream = await pythonResponse(request.originalUrl, { headers: request.headers.range ? { Range: request.headers.range } : {} });
    for (const name of ['content-type', 'content-disposition', 'content-length', 'content-range', 'accept-ranges', 'etag', 'last-modified']) {
      if (upstream.headers.has(name)) response.setHeader(name, upstream.headers.get(name));
    }
    response.status(upstream.status).send(Buffer.from(await upstream.arrayBuffer()));
  });
  app.get('/api/documents/:identifier', async (request, response) => response.json(await pythonJson(request.originalUrl)));
  app.get('/api/workspace', async (request, response) => response.json(await workspace.workspace()));
  app.patch('/api/workspace', async (request, response) => {
    fields(request.body, ['title', 'notes']);
    const update = {};
    if ('title' in request.body) {
      if (typeof request.body.title !== 'string' || !request.body.title.trim() || request.body.title.length > 200) throw new ApiError(422, 'Title must contain 1–200 characters');
      update.title = request.body.title;
    }
    if ('notes' in request.body) {
      if (typeof request.body.notes !== 'string' || request.body.notes.length > 100000) throw new ApiError(422, 'Research notes exceed their limit');
      update.notes = request.body.notes;
    }
    response.json(await workspace.update(update));
  });
  app.post('/api/workspace/pins', async (request, response) => {
    fields(request.body, ['passage_id']);
    response.json(await workspace.pin(await resolvePassage(request.body.passage_id)));
  });
  app.delete('/api/workspace/pins/:identifier', async (request, response) => {
    response.json(await workspace.unpin(checkedPassageId(request.params.identifier)));
  });
  app.post('/api/corrections', async (request, response) => {
    fields(request.body, ['passage_id', 'role']);
    const passage = await resolvePassage(request.body.passage_id);
    const role = request.body.role ?? null;
    if (role !== null && (!ROLES.includes(role) || passage.region !== 'judgment')) throw new ApiError(422, 'Corrections require a judgment-body passage and a valid role');
    response.json(await workspace.correct(passage, role));
  });
  app.get('/api/compare', async (request, response) => {
    if (typeof request.query.document_ids !== 'string') throw new ApiError(422, 'Select documents to compare');
    const ids = [...new Set(request.query.document_ids.split(',').map(value => value.trim()).filter(Boolean))];
    if (!ids.length || ids.length > 3) throw new ApiError(422, 'Select between one and three documents');
    const cases = await Promise.all(ids.map(async id => {
      const data = await mergeDocumentPassages(id);
      return { document: data.document, roles: Object.fromEntries(ROLES.map(role => [role, data.passages.filter(p => p.role === role).slice(0, 3)])) };
    }));
    response.json({ cases });
  });
  app.get('/api/export', async (request, response) => {
    const format = request.query.format ?? 'pdf';
    if (!['pdf', 'html'].includes(format)) throw new ApiError(422, 'Export format must be pdf or html');
    const packet = await workspace.workspace();
    if (packet.pins.length > 200) throw new ApiError(422, 'Export at most 200 pinned passages at a time');
    const payload = { title: packet.title, notes: packet.notes,
      pins: packet.pins.map(pin => ({ passage_id: pin.passage_id, corrected_role: pin.corrected_role })) };
    const upstream = await pythonResponse(`/api/export/render?format=${format}`, {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(payload),
    });
    response.setHeader('content-type', upstream.headers.get('content-type') ?? 'application/octet-stream');
    response.setHeader('content-disposition', `attachment; filename="bharat-research-packet.${format}"`);
    response.send(Buffer.from(await upstream.arrayBuffer()));
  });
  app.use('/api', (request, response) => response.status(404).json({ detail: 'API route not found' }));
  if (staticRoot && existsSync(staticRoot)) app.use(express.static(staticRoot));
  app.use((request, response) => {
    const index = staticRoot && path.join(staticRoot, 'index.html');
    if (request.method === 'GET' && index && existsSync(index)) return response.sendFile(index);
    response.status(503).type('text').send('Build the React website first with npm run build.');
  });
  app.use((error, request, response, next) => {
    const status = error.status ?? (error.type === 'entity.too.large' ? 413 : 500);
    response.status(status).json({ detail: status >= 500 ? 'A local service could not complete the request.' : error.message });
  });
  return app;
}
