import assert from 'node:assert/strict';
import test from 'node:test';
import { parseCitedLine } from './src/citationParts.js';

test('splits single, comma, semicolon, and conjunction multi-citation blocks', () => {
  assert.deepEqual(parseCitedLine('See [S1] and **Order** [S1, S2] and [S2; S3] and [S1 and S4].'), [
    { type: 'text', text: 'See ' },
    { type: 'citations', ids: ['S1'], raw: '[S1]' },
    { type: 'text', text: ' and ' },
    { type: 'strong', text: 'Order' },
    { type: 'text', text: ' ' },
    { type: 'citations', ids: ['S1', 'S2'], raw: '[S1, S2]' },
    { type: 'text', text: ' and ' },
    { type: 'citations', ids: ['S2', 'S3'], raw: '[S2; S3]' },
    { type: 'text', text: ' and ' },
    { type: 'citations', ids: ['S1', 'S4'], raw: '[S1 and S4]' },
    { type: 'text', text: '.' },
  ]);
});

test('leaves non-citation brackets untouched as plain text', () => {
  assert.deepEqual(parseCitedLine('Plain [note] and [OUT_OF_SCOPE] stay text.'), [
    { type: 'text', text: 'Plain [note] and [OUT_OF_SCOPE] stay text.' },
  ]);
});
