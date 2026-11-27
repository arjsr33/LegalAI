import assert from 'node:assert/strict';
import { once } from 'node:events';
import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { MongoClient } from 'mongodb';
import { createApp } from '../src/app.mjs';
import { MongoWorkspace } from '../src/workspace.mjs';

class MemoryDb {
  constructor() { this.collections = new Map(); }
  collection(name) {
    if (!this.collections.has(name)) this.collections.set(name, new Map());
    const data = this.collections.get(name);
    const matches = (row, filter) => Object.entries(filter).every(([key, expected]) => {
      if (expected && typeof expected === 'object' && '$in' in expected) return expected.$in.includes(row[key]);
      if (expected && typeof expected === 'object' && '$ne' in expected) return row[key] !== expected.$ne;
      return row[key] === expected;
    });
    return {
      createIndex: async () => 'fixture_index',
      findOne: async filter => structuredClone([...data.values()].find(row => matches(row, filter)) ?? null),
      updateOne: async (filter, update, options = {}) => {
        let value = [...data.values()].find(row => matches(row, filter));
        if (!value && !options.upsert) return;
        if (!value) value = { ...filter, ...structuredClone(update.$setOnInsert ?? {}) };
        Object.assign(value, structuredClone(update.$set ?? {}));
        for (const [key, item] of Object.entries(update.$push ?? {})) value[key] = [...(value[key] ?? []), structuredClone(item)];
        data.set(value._id, value);
      },
      deleteOne: async filter => { for (const [id, row] of data) if (matches(row, filter)) data.delete(id); },
      countDocuments: async filter => [...data.values()].filter(row => matches(row, filter)).length,
      find: filter => ({ sort() { return this; }, async toArray() { return structuredClone([...data.values()].filter(row => matches(row, filter))); } }),
    };
  }
  async command() { return { ok: 1 }; }
}

const documentId = 'doc_aaaaaaaaaaaaaaaaaaaa';
const document = { id: documentId, title: 'Fixture consumer case', category: 'housing', date: '2019-04-02', kind: 'judgment', local_pdf: 'data/raw/fixture.pdf' };
const passages = [
  { passage_id: `${documentId}:p0001:s000001`, document_id: documentId, text: 'Refund was ordered.', predicted_role: 'RPC', corrected_role: 'RATIO', role: 'RATIO', region: 'judgment', page_number: 1, document },
  { passage_id: `${documentId}:p0001:s000002`, document_id: documentId, text: 'The buyer paid money.', predicted_role: 'FAC', corrected_role: null, role: 'FAC', region: 'judgment', page_number: 1, document },
  { passage_id: `${documentId}:p0001:s000003`, document_id: documentId, text: 'Report summary.', predicted_role: null, corrected_role: 'ANALYSIS', role: 'ANALYSIS', region: 'report_material', page_number: 1, document },
];

async function fixture(t) {
  const db = new MemoryDb();
  const requests = [];
  const folder = await mkdtemp(path.join(os.tmpdir(), 'bharat-express-'));
  await writeFile(path.join(folder, 'index.html'), '<html><title>React fixture</title><div id="root"></div></html>');
  t.after(() => rm(folder, { recursive: true, force: true }));
  const fetchImpl = async (input, options = {}) => {
    const url = new URL(input); requests.push({ url, options });
    if (url.pathname === '/api/health') return Response.json({ status: 'ready', local_only: true });
    if (url.pathname === '/api/stats') return Response.json({ documents: 1, judgments: 1, statutes: 0, corrections: 99 });
    if (url.pathname === '/api/model') return Response.json({ model: { name: 'fixture' } });
    if (url.pathname === '/api/answer') {
      assert.equal(options.method,'POST');
      assert.deepEqual(JSON.parse(options.body),{question:'The product failed',category:'goods_warranty'});
      return new Response('{"type":"token","text":"Fixture draft [S1]"}\n{"type":"done","citation_check":{"identifiers_valid":true}}\n');
    }
    if (url.pathname === '/api/scenario') {
      assert.equal(url.searchParams.has('role'), false);
      const offset = Number(url.searchParams.get('offset') ?? 0), limit = Number(url.searchParams.get('limit') ?? 20);
      return Response.json({ query: url.searchParams.get('q'), total: url.searchParams.get('q') === 'too many' ? 5001 : passages.length,
        results: [...passages].reverse().map(p => ({ ...p, semantic_similarity: 0.6 })).slice(offset, offset + limit),
        retrieval: { method: 'semantic', fine_tuned_on_this_corpus: false } });
    }
    if (url.pathname === '/api/search') {
      assert.equal(url.searchParams.has('role'), false);
      const q = url.searchParams.get('q') ?? '';
      const matched = q === 'nonexistent' ? [] : passages;
      const offset = Number(url.searchParams.get('offset') ?? 0), limit = Number(url.searchParams.get('limit') ?? 20);
      return Response.json({ query: q, total: matched.length, results: matched.slice(offset, offset + limit) });
    }
    if (url.pathname.endsWith('/passages')) {
      assert.equal(url.searchParams.has('role'), false);
      return Response.json({ document, passages });
    }
    if (url.pathname === '/api/export/render') {
      const body = JSON.parse(options.body);
      assert.deepEqual(Object.keys(body).sort(), ['notes', 'pins', 'title']);
      assert.ok(body.pins.every(pin => Object.keys(pin).sort().join(',') === 'corrected_role,passage_id'));
      return new Response(url.searchParams.get('format') === 'pdf' ? '%PDF-1.4 fixture' : '<html>source-linked packet</html>',
        { headers: { 'content-type': url.searchParams.get('format') === 'pdf' ? 'application/pdf' : 'text/html' } });
    }
    return Response.json(document);
  };
  const app = await createApp({ db, fetchImpl, staticRoot: folder });
  const server = app.listen(0, '127.0.0.1'); await once(server, 'listening');
  t.after(() => new Promise(resolve => { server.closeAllConnections(); server.close(resolve); }));
  const base = `http://127.0.0.1:${server.address().port}`;
  const json = async (route, options = {}) => {
    const response = await fetch(base + route, { ...options, headers: { 'content-type': 'application/json', ...options.headers } });
    return { response, body: await response.json() };
  };
  return { app, db, requests, base, json };
}

test('Helmet headers, local service health and Mongo-only stats are exposed', async t => {
  const { json } = await fixture(t);
  const { response, body } = await json('/api/health');
  assert.equal(response.status, 200); assert.equal(body.persistence, 'MongoDB');
  assert.match(response.headers.get('content-security-policy'), /script-src 'self'/);
  assert.equal(response.headers.get('x-content-type-options'), 'nosniff');
  assert.equal((await json('/api/stats')).body.corrections, 0);
});

test('search strips legacy SQLite overrides and returns actual empty results', async t => {
  const { json } = await fixture(t);
  const result = (await json('/api/search?q=refund')).body;
  assert.equal(result.results[0].predicted_role, 'RPC');
  assert.equal(result.results[0].role, 'RPC'); assert.equal(result.results[0].corrected_role, null);
  assert.equal(result.results[2].role, null);
  assert.equal((await json('/api/search?q=nonexistent')).body.total, 0);
});

test('Mongo corrections affect filters and comparison while original predictions remain', async t => {
  const { json, db, requests } = await fixture(t);
  const change = await json('/api/corrections', { method: 'POST', body: JSON.stringify({ passage_id: passages[0].passage_id, role: 'RATIO' }) });
  assert.equal(change.body.role, 'RATIO'); assert.equal(change.body.predicted_role, 'RPC');
  const filtered = (await json('/api/search?role=RATIO&limit=10')).body;
  assert.equal(filtered.total, 1); assert.equal(filtered.results[0].passage_id, passages[0].passage_id);
  const comparison = (await json(`/api/compare?document_ids=${documentId}`)).body;
  assert.equal(comparison.cases[0].roles.RATIO[0].passage_id, passages[0].passage_id);
  await json('/api/corrections', { method: 'POST', body: JSON.stringify({ passage_id: passages[0].passage_id, role: null }) });
  assert.equal((await json('/api/search?role=RATIO')).body.total, 0);
  assert.equal((await db.collection('corrections').findOne({ _id: passages[0].passage_id })).history.length, 2);
  assert.equal(requests.filter(request => request.options.method && request.options.method !== 'GET').length, 0);
});

test('scenario retrieval preserves semantic rank and applies Mongo reviews before pagination', async t => {
  const { json, requests } = await fixture(t);
  const unfiltered = (await json('/api/scenario?q=my%20home%20is%20unfinished&limit=2')).body;
  assert.deepEqual(unfiltered.results.map(p => p.passage_id), [passages[2].passage_id, passages[1].passage_id]);
  assert.equal(unfiltered.results[0].corrected_role, null);
  assert.equal(unfiltered.results[0].semantic_similarity, 0.6);
  assert.equal(unfiltered.retrieval.method, 'semantic');
  await json('/api/corrections', { method: 'POST', body: JSON.stringify({ passage_id: passages[1].passage_id, role: 'RPC' }) });
  const filtered = (await json('/api/scenario?q=my%20home%20is%20unfinished&role=RPC&limit=1&offset=1')).body;
  assert.equal(filtered.total, 2);
  assert.equal(filtered.results[0].passage_id, passages[0].passage_id);
  assert.equal(filtered.results[0].role, 'RPC');
  assert.equal(filtered.results[0].predicted_role, 'RPC');
  assert.equal(filtered.retrieval.fine_tuned_on_this_corpus, false);
  assert.ok(requests.some(r => r.url.pathname === '/api/scenario' && r.url.searchParams.get('limit') === '5000'));
  assert.equal((await json('/api/scenario?q=issue&role=UNKNOWN')).response.status, 422);
  assert.equal((await json('/api/scenario?q=issue&limit=0')).response.status, 422);
  assert.equal((await json('/api/scenario?q=too%20many&role=RPC')).response.status, 422);
});

test('answer drafts stream through the local gateway without accepting fabricated source payloads', async t => {
  const {json,base}=await fixture(t);
  const response=await fetch(base+'/api/answer',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({question:'The product failed',category:'goods_warranty'})});
  assert.equal(response.status,200);assert.match(response.headers.get('content-type'),/application\/x-ndjson/);
  assert.match(response.headers.get('cache-control'),/no-store/);
  assert.match(response.headers.get('cache-control'),/no-transform/);
  assert.equal(response.headers.get('x-accel-buffering'),'no');
  const events=(await response.text()).trim().split('\n').map(line=>JSON.parse(line));
  assert.deepEqual(events.map(event=>event.type),['token','done']);
  assert.equal((await json('/api/answer',{method:'POST',body:JSON.stringify({question:'My case',sources:['fake']})})).response.status,422);
});

test('Mongo notes and idempotent pins persist through a second workspace instance; exports send IDs only', async t => {
  const { json, db, requests, base } = await fixture(t);
  await json('/api/workspace', { method: 'PATCH', body: JSON.stringify({ title: 'Research draft', notes: 'Review the original page.' }) });
  for (let i = 0; i < 2; i++) await json('/api/workspace/pins', { method: 'POST', body: JSON.stringify({ passage_id: passages[0].passage_id }) });
  const reconnected = new MongoWorkspace(db); const packet = await reconnected.workspace();
  assert.equal(packet.notes, 'Review the original page.'); assert.equal(packet.pins.length, 1);
  for (const format of ['html', 'pdf']) {
    const response = await fetch(base + '/api/export?format=' + format);
    assert.equal(response.status, 200);
    assert.match(response.headers.get('content-disposition'), /attachment/);
    const text = await response.text();
    assert.ok(format === 'pdf' ? text.startsWith('%PDF-') : text.includes('source-linked packet'));
  }
  const writes = requests.filter(request => request.options.method === 'POST');
  assert.equal(writes.length, 2); assert.ok(writes.every(request => request.url.pathname === '/api/export/render'));
});

test('non-judgment corrections and remote-origin writes are rejected', async t => {
  const { json } = await fixture(t);
  assert.equal((await json('/api/corrections', { method: 'POST', body: JSON.stringify({ passage_id: passages[2].passage_id, role: 'ANALYSIS' }) })).response.status, 422);
  assert.equal((await json('/api/workspace', { method: 'PATCH', headers: { origin: 'https://unrelated.example' }, body: JSON.stringify({ notes: 'must not be saved' }) })).response.status, 403);
  assert.equal((await json('/api/workspace')).body.notes, '');
});

test('React history fallback serves local built entry and API errors stay JSON', async t => {
  const { base, json } = await fixture(t);
  const response = await fetch(base + '/case/' + documentId);
  assert.equal(response.status, 200); assert.match(await response.text(), /React fixture/);
  assert.equal((await json('/api/nonexistent')).response.status, 404);
});

test('real MongoDB round-trip keeps website edits independent of SQLite', { skip: !process.env.MONGO_TEST_URI }, async () => {
  const client = new MongoClient(process.env.MONGO_TEST_URI, { serverSelectionTimeoutMS: 3000 });
  const name = `bharat_test_${process.pid}_${Date.now()}`;
  assert.ok(name.startsWith('bharat_test_'));
  let connected = false;
  try {
    await client.connect(); connected = true; const db = client.db(name); const first = new MongoWorkspace(db);
    await first.initialize(); await first.update({ notes: 'isolated real Mongo persistence check' });
    await first.pin(passages[0]); await first.correct(passages[0], 'RATIO');
    const packet = await new MongoWorkspace(db).workspace();
    assert.equal(packet.notes, 'isolated real Mongo persistence check');
    assert.equal(packet.pins.length, 1); assert.equal(packet.pins[0].role, 'RATIO');
    assert.equal(packet.pins[0].predicted_role, 'RPC');
  } finally {
    if (connected) await client.db(name).dropDatabase();
    await client.close();
  }
});
