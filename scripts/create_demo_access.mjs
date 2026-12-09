#!/usr/bin/env node
/** Generate server-only demo access settings; never accept passwords in argv. */
import { randomBytes } from 'node:crypto';
import { open, rm } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { hashPassword, validateAccessConfig } from '../Website/backend/src/access.mjs';

async function readPassword() {
  process.stdin.setEncoding('utf8');
  if (!process.stdin.isTTY) {
    let value = '';
    for await (const part of process.stdin) {
      value += part;
      if (value.length > 258) throw new Error('Password exceeds 256 characters');
    }
    value = value.replace(/\r?\n$/, '');
    if (/[\r\n]/.test(value)) throw new Error('Supply one password line on stdin');
    return value;
  }
  process.stderr.write('Demonstration password (8–256 characters; input hidden): ');
  return new Promise((resolve, reject) => {
    let value = '';
    const finish = (error) => {
      process.stdin.off('data', receive);
      process.stdin.setRawMode(false);
      process.stdin.pause();
      process.stderr.write('\n');
      error ? reject(error) : resolve(value);
    };
    const receive = data => {
      for (const character of data) {
        if (character === '\u0003') return finish(new Error('Cancelled'));
        if (character === '\r' || character === '\n') return finish();
        if (character === '\u007f' || character === '\b') { value = [...value].slice(0, -1).join(''); continue; }
        if (character === '\u0015') { value = ''; continue; }
        if (character < ' ') continue;
        value += character;
        if (value.length > 256) return finish(new Error('Password exceeds 256 characters'));
      }
    };
    process.stdin.setRawMode(true);
    process.stdin.on('data', receive);
    process.stdin.resume();
  });
}

export async function main(args = process.argv.slice(2)) {
  let output;
  let withProxy = false;
  const origins = [];
  for (let index = 0; index < args.length; index++) {
    if (args[index] === '--output' && args[index + 1]) output = args[++index];
    else if (args[index] === '--origin' && args[index + 1]) origins.push(args[++index]);
    else if (args[index] === '--vercel-proxy') withProxy = true;
    else throw new Error('Usage: node scripts/create_demo_access.mjs --output /private/path/access.env --origin https://legal.example.com [--vercel-proxy]');
  }
  if (!output || !origins.length) throw new Error('An output path and at least one --origin are required');
  // Validate nonsecret arguments before prompting for sensitive input.
  const secret = randomBytes(32).toString('hex');
  const placeholder = 'scrypt$' + '00'.repeat(16) + '$' + '00'.repeat(64);
  const config = validateAccessConfig({ mode: 'public', allowedOrigins: origins, passwordHash: placeholder, sessionSecret: secret });
  const passwordHash = await hashPassword(await readPassword());
  const filename = path.resolve(output);
  const handle = await open(filename, 'wx', 0o600);
  let safe = false;
  try {
    await handle.chmod(0o600);
    if (((await handle.stat()).mode & 0o077) !== 0) throw new Error('The output filesystem cannot enforce private mode-0600 permissions');
    const settings = ['BLA_DEPLOYMENT=public', 'BLA_API_ONLY=1',
      'ALLOWED_FRONTEND_ORIGINS=' + config.allowedOrigins.join(','),
      "BLA_PASSWORD_HASH='" + passwordHash + "'", "BLA_SESSION_SECRET='" + secret + "'",
      ...(withProxy ? ["BLA_PROXY_SECRET='" + randomBytes(32).toString('hex') + "'"] : []), ''];
    await handle.writeFile(settings.join('\n'), 'utf8');
    safe = true;
  } finally {
    await handle.close();
    if (!safe) await rm(filename, { force: true });
  }
  process.stdout.write('Wrote private server access settings to ' + filename + '\n');
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(error => {
    const message = error.code === 'EEXIST' ? 'The output file already exists; it has not been changed.' : error.message;
    process.stderr.write(message + '\n');
    process.exitCode = 1;
  });
}
