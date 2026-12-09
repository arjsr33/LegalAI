/** Optional isolated MongoDB + real immutable Python evidence integration. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import test from 'node:test';
import { MongoClient } from 'mongodb';
import { createApp } from '../src/app.mjs';

const enabled = Boolean(process.env.MONGO_TEST_URI && process.env.PYTHON_TEST_URL);

test('real gateway persists Mongo edits, resolves source exports and never writes the SQLite workspace', { skip: !enabled }, async () => {
  const source = process.env.PYTHON_TEST_URL;
  const client = new MongoClient(process.env.MONGO_TEST_URI, { serverSelectionTimeoutMS: 3000 });
  const databaseName = `bharat_test_gateway_${process.pid}_${Date.now()}`;
  assert.ok(databaseName.startsWith('bharat_test_gateway_'));
  const snapshot = async () => createHash('sha256').update(JSON.stringify(await (await fetch(source + '/api/workspace')).json())).digest('hex');
  const sqliteBefore = await snapshot();
  let server, restartedServer, connected = false;
  try {
    await client.connect(); connected = true;
    const app = await createApp({ db: client.db(databaseName), pythonBaseUrl: source });
    server = app.listen(0, '127.0.0.1'); await once(server, 'listening');
    const base = `http://127.0.0.1:${server.address().port}`;
    const request = async (route, method = 'GET', payload) => {
      const response = await fetch(base + route, { method,
        headers: payload ? { 'content-type': 'application/json' } : {}, body: payload ? JSON.stringify(payload) : undefined });
      assert.equal(response.status, 200, route);
      return response;
    };
    const search = await (await request('/api/search?q=refund&category=housing&limit=20')).json();
    const passage = search.results.find(row => row.region === 'judgment' && row.predicted_role);
    assert.ok(passage);
    const reviewedRole = passage.predicted_role === 'RATIO' ? 'FAC' : 'RATIO';
    await request('/api/workspace', 'PATCH', { title: 'Isolated gateway integration packet', notes: '<script>do not execute</script>' });
    await request('/api/workspace/pins', 'POST', { passage_id: passage.passage_id });
    const corrected = await (await request('/api/corrections', 'POST', { passage_id: passage.passage_id, role: reviewedRole })).json();
    assert.equal(corrected.role, reviewedRole); assert.equal(corrected.predicted_role, passage.predicted_role);
    const filtered = await (await request(`/api/search?q=refund&category=housing&role=${reviewedRole}&limit=100`)).json();
    assert.ok(filtered.results.some(row => row.passage_id === passage.passage_id));
    const workspace = await (await request('/api/workspace')).json();
    assert.equal(workspace.pins.length, 1); assert.equal(workspace.pins[0].role, reviewedRole);
    const html = await (await request('/api/export?format=html')).text();
    assert.ok(html.includes('&lt;script&gt;')); assert.ok(html.includes(passage.document.title));
    assert.ok(html.includes('#page=' + passage.page_number));
    const pdf = Buffer.from(await (await request('/api/export?format=pdf')).arrayBuffer());
    assert.equal(pdf.subarray(0, 5).toString(), '%PDF-');
    assert.equal(await snapshot(), sqliteBefore, 'SQLite research notes/pins/corrections must not be changed by gateway writes');
    const appAfterRestart = await createApp({ db: client.db(databaseName), pythonBaseUrl: source });
    restartedServer = appAfterRestart.listen(0, '127.0.0.1'); await once(restartedServer, 'listening');
    const restored = await (await fetch(`http://127.0.0.1:${restartedServer.address().port}/api/workspace`)).json();
    assert.equal(restored.title, 'Isolated gateway integration packet');
    assert.equal(restored.pins.length, 1); assert.equal(restored.pins[0].role, reviewedRole);
  } finally {
    if (restartedServer) await new Promise(resolve => { restartedServer.closeAllConnections(); restartedServer.close(resolve); });
    if (server) await new Promise(resolve => { server.closeAllConnections(); server.close(resolve); });
    if (connected) await client.db(databaseName).dropDatabase();
    await client.close();
  }
});
