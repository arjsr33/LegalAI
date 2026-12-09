import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, stat } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { readAccessConfig } from '../src/access.mjs';

const script = fileURLToPath(new URL('../../../scripts/create_demo_access.mjs', import.meta.url));

test('setup reads a password from stdin, writes private settings and refuses to overwrite them', async t => {
  const folder = await mkdtemp(path.join(os.tmpdir(), 'bharat-access-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const output = path.join(folder, 'access.env');
  const password = 'Test-only-password-not-a-real-secret';
  const args = [script, '--output', output, '--origin', 'https://legal.example.com'];
  const result = spawnSync(process.execPath, args, { input: password + '\n', encoding: 'utf8' });
  assert.equal(result.status, 0, result.stderr);
  assert.ok(!result.stdout.includes(password));
  assert.ok(!result.stderr.includes(password));
  const contents = await readFile(output, 'utf8');
  assert.ok(!contents.includes(password));
  assert.equal((await stat(output)).mode & 0o077, 0);
  const environment = Object.fromEntries(contents.trim().split('\n').map(line => {
    const at = line.indexOf('=');
    return [line.slice(0, at), line.slice(at + 1).replace(/^'|'$/g, '')];
  }));
  const config = readAccessConfig(environment);
  assert.equal(config.mode, 'public');
  assert.equal(config.allowedOrigins[0], 'https://legal.example.com');
  assert.match(config.passwordHash, /^scrypt\$/);
  assert.equal(config.sessionSecret.length, 64);
  assert.equal(config.proxySecret, undefined);
  const repeat = spawnSync(process.execPath, args, { input: 'another-test-password\n', encoding: 'utf8' });
  assert.notEqual(repeat.status, 0);
  assert.match(repeat.stderr, /already exists/);
  assert.equal(await readFile(output, 'utf8'), contents);
});

test('the optional Vercel key is independent, private and accepted by canonical access validation', async t => {
  const folder = await mkdtemp(path.join(os.tmpdir(), 'bharat-vercel-access-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const output = path.join(folder, 'access.env');
  const result = spawnSync(process.execPath, [script, '--output', output, '--origin', 'https://legal.example.com', '--vercel-proxy'],
    { input: 'test-only-password\n', encoding: 'utf8' });
  assert.equal(result.status, 0, result.stderr);
  const contents = await readFile(output, 'utf8');
  const environment = Object.fromEntries(contents.trim().split('\n').map(line => {
    const at = line.indexOf('='); return [line.slice(0, at), line.slice(at + 1).replace(/^'|'$/g, '')];
  }));
  const config = readAccessConfig(environment);
  assert.match(config.proxySecret, /^[a-f0-9]{64}$/);
  assert.notEqual(config.proxySecret, config.sessionSecret);
  assert.ok(!result.stdout.includes(config.proxySecret)); assert.ok(!result.stderr.includes(config.proxySecret));
  assert.equal((await stat(output)).mode & 0o077, 0);
});

test('setup rejects password command-line arguments and untrusted frontend origins', () => {
  for (const args of [
    ['--password', 'should-never-be-an-argument'],
    ['--output', '/unused/access.env', '--origin', 'https://*.example.com'],
  ]) {
    const result = spawnSync(process.execPath, [script, ...args], { input: 'test-only-password\n', encoding: 'utf8' });
    assert.notEqual(result.status, 0);
    assert.ok(!result.stderr.includes('test-only-password'));
  }
});
