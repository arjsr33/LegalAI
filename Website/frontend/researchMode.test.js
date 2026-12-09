import assert from 'node:assert/strict';
import test from 'node:test';
import { researchMode } from './src/researchMode.js';

test('evidence-only and older sessions default to similar passages even in an answer link', () => {
  for (const capability of [false, undefined, 'true']) {
    assert.equal(researchMode(null, capability), 'scenario');
    assert.equal(researchMode('answer', capability), 'scenario');
    assert.equal(researchMode('keyword', capability), 'keyword');
  }
});

test('a private preview keeps all three research modes and defaults to AI explanation', () => {
  assert.equal(researchMode(null, true), 'answer');
  assert.equal(researchMode('answer', true), 'answer');
  assert.equal(researchMode('scenario', true), 'scenario');
  assert.equal(researchMode('keyword', true), 'keyword');
});
