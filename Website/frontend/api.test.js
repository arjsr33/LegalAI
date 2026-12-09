import assert from 'node:assert/strict';
import {once} from 'node:events';
import http from 'node:http';
import test from 'node:test';
import {createApiClient, normalizeApiOrigin} from './src/api.js';

test('API origins require HTTPS or explicit loopback development and contain no embedded data', () => {
  assert.equal(normalizeApiOrigin(''), '');
  assert.equal(normalizeApiOrigin(' https://API.example.com:443/ '), 'https://api.example.com');
  assert.equal(normalizeApiOrigin('http://127.0.0.1:3000'), 'http://127.0.0.1:3000');
  assert.equal(normalizeApiOrigin('http://[::1]:3000'), 'http://[::1]:3000');
  for (const value of ['http://api.example.com', '//api.example.com', 'ftp://api.example.com', 'https://a:b@api.example.com', 'https://api.example.com/api', 'https://api.example.com?key=value', 'https://api.example.com#fragment', 'https://api.example.com?', 'https://api.example.com#', 42]) {
    assert.throws(() => normalizeApiOrigin(value), /origin|HTTPS/);
  }
});

test('API URLs consistently target the API origin for JSON, PDF and export without changing frontend routes', () => {
  const {apiURL} = createApiClient('https://api.example.com');
  assert.equal(apiURL('/api/scenario?q=flat%20refund&category=housing'), 'https://api.example.com/api/scenario?q=flat%20refund&category=housing');
  assert.equal(apiURL('/api/documents/doc_abc/pdf') + '#page=7', 'https://api.example.com/api/documents/doc_abc/pdf#page=7');
  assert.equal(apiURL('/api/export?format=pdf'), 'https://api.example.com/api/export?format=pdf');
  assert.equal(createApiClient().apiURL('/api/workspace'), '/api/workspace');
  for (const value of ['https://elsewhere.example/api/stats', '//elsewhere.example/api/stats', '/research', '/api/../outside', '/api/%2e%2e/outside', '/api\\outside', '/api/stats#fragment', '/api/stats#', '/api/stats\n']) {
    assert.throws(() => apiURL(value), /API requests/);
  }
});

test('credentials are always included and an unauthorized response signals session expiry', async () => {
  const calls = []; let expired = 0;
  const client = createApiClient('https://api.example.com', {
    fetchImpl: async (url, options) => {calls.push({url, options}); return new Response('', {status: 401});},
    onUnauthorized: () => expired++,
  });
  const controller = new AbortController();
  await client.apiFetch('/api/workspace', {method: 'PATCH', body: '{"notes":"pending"}', signal: controller.signal, credentials: 'omit'});
  assert.equal(calls[0].url, 'https://api.example.com/api/workspace');
  assert.equal(calls[0].options.credentials, 'include');
  assert.equal(calls[0].options.body, '{"notes":"pending"}');
  assert.equal(calls[0].options.signal, controller.signal);
  assert.equal(expired, 1);
});

test('a rejected maintainer sign-in does not signal that the existing session expired', async () => {
  let expired = 0;
  const client = createApiClient('https://api.example.com', {
    fetchImpl: async () => new Response('', {status: 401}),
    onUnauthorized: () => expired++,
  });
  const response = await client.apiFetch('/api/session', {
    method: 'POST', body: JSON.stringify({password: 'invalid-preview-fixture', preview: true}),
  });
  assert.equal(response.status, 401);
  const loginResp = await client.apiFetch('/api/auth/login', {
    method: 'POST', body: JSON.stringify({username: 'arjun_k', password: 'wrong'}),
  });
  assert.equal(loginResp.status, 401);
  assert.equal(expired, 0);
});

test('export transport reaches a separate real HTTP service and preserves binary response bytes', async t => {
  const expected = Buffer.from('%PDF-1.4\nseparate API fixture\n');
  const server = http.createServer((request, response) => {
    assert.equal(request.url, '/api/export?format=pdf');
    response.writeHead(200, {'content-type': 'application/pdf', 'content-disposition': 'attachment; filename="packet.pdf"'});
    response.end(expected);
  });
  server.listen(0, '127.0.0.1'); await once(server, 'listening');
  t.after(() => new Promise(resolve => {server.closeAllConnections(); server.close(resolve);}));
  const client = createApiClient(`http://127.0.0.1:${server.address().port}`);
  const response = await client.apiFetch('/api/export?format=pdf');
  assert.equal(response.headers.get('content-type'), 'application/pdf');
  assert.deepEqual(Buffer.from(await response.arrayBuffer()), expected);
});
