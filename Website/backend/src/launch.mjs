/** Own only processes started here; reuse existing healthy loopback services. */

import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, statfs, writeFile } from 'node:fs/promises';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { MongoClient } from 'mongodb';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const python = path.join(root, '.venv/bin/python');
const mongoUri = 'mongodb://127.0.0.1:27018';

async function ready(url, marker) {
  try {
    const response = await fetch(url, { signal: AbortSignal.timeout(1000) });
    if (!response.ok) return false;
    const data = await response.json();
    return marker(data);
  } catch { return false; }
}

async function mongoReady() {
  const client = new MongoClient(mongoUri, { serverSelectionTimeoutMS: 800, connectTimeoutMS: 800 });
  try { await client.connect(); await client.db('admin').command({ ping: 1 }); return true; }
  catch { return false; }
  finally { await client.close(); }
}

function occupied(port) {
  return new Promise(resolve => {
    const connection = net.connect({ host: '127.0.0.1', port });
    connection.setTimeout(700);
    connection.once('connect', () => { connection.destroy(); resolve(true); });
    connection.once('error', () => resolve(false));
    connection.once('timeout', () => { connection.destroy(); resolve(false); });
  });
}

export async function run({ development = false } = {}) {
  const children = [];
  let shuttingDown = false;
  async function shutdown() {
    if (shuttingDown) return;
    shuttingDown = true;
    for (const child of children.toReversed()) if (child.exitCode === null) child.kill('SIGTERM');
  }
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
  function start(label, executable, args, extra = {}) {
    const child = spawn(executable, args, { cwd: root, env: { ...process.env, BHARAT_ML_THREADS: '2', ...extra }, stdio: ['ignore', 'pipe', 'pipe'] });
    children.push(child);
    for (const stream of [child.stdout, child.stderr]) stream.on('data', data => process.stdout.write(`[${label}] ${data}`));
    child.on('error', error => { console.error(`${label}: ${error.message}`); process.exitCode = 1; shutdown(); });
    child.on('exit', (code, signal) => {
      if (!shuttingDown) {
        console.error(`${label} stopped (${signal ?? code}).`);
        process.exitCode = code || 1;
        shutdown();
      }
    });
    return child;
  }
  async function waitFor(check, label, child, attempts = 80) {
    for (let attempt = 0; attempt < attempts; attempt += 1) {
      if (shuttingDown || child?.exitCode !== null && child?.exitCode !== undefined) throw new Error(`${label} stopped during startup`);
      if (await check()) return;
      await new Promise(resolve => setTimeout(resolve, 300));
    }
    throw new Error(`${label} did not become ready; inspect .cache/service-logs/ and the startup output`);
  }
  async function oneOff(executable, args) {
    await new Promise((resolve, reject) => {
      const child = spawn(executable, args, { cwd: root, stdio: 'inherit', env: { ...process.env, BHARAT_ML_THREADS: '2' } });
      child.once('error', reject);
      child.once('exit', code => code === 0 ? resolve() : reject(new Error(`Preparation command failed with exit ${code}`)));
    });
  }
  try {
    if (!development && !existsSync(path.join(root, 'Website/frontend/dist/index.html'))) throw new Error('Run npm run build before npm start.');
    if (!existsSync(python)) throw new Error('The project Python environment is missing; install requirements-app.txt first.');
    if (!(await mongoReady())) {
      if (await occupied(27018)) throw new Error('Port 27018 is occupied by a service that did not answer the MongoDB readiness check.');
      // WiredTiger cannot open its data files on this project's NTFS mount.
      // Keep only Mongo's small website store on the user's Linux filesystem.
      const mongoPath = path.resolve(process.env.MONGO_DB_PATH ?? path.join(os.homedir(), '.local/share/bharat-legal-ai/mongodb'));
      await mkdir(mongoPath, { recursive: true, mode: 0o700 });
      const filesystem = await statfs(mongoPath);
      if (filesystem.bavail * filesystem.bsize < 1024 ** 3) throw new Error('MongoDB needs at least 1 GiB free in MONGO_DB_PATH before startup. Free Linux filesystem space or choose a suitable Linux data directory.');
      await mkdir(path.join(root, '.cache/service-logs'), { recursive: true });
      await writeFile(path.join(root, '.cache/service-logs/service-paths.json'), JSON.stringify({ mongoDbPath: mongoPath, mongoUri }, null, 2) + '\n');
      console.log(`MongoDB website data: ${mongoPath} (override with MONGO_DB_PATH)`);
      const mongo = start('MongoDB', process.env.MONGOD_BINARY ?? '/usr/bin/mongod', [
        '--bind_ip', '127.0.0.1', '--port', '27018', '--dbpath', mongoPath,
        '--wiredTigerCacheSizeGB', '0.25', '--quiet', '--logpath', path.join(root, '.cache/service-logs/mongodb.log'),
      ]);
      await waitFor(mongoReady, 'MongoDB', mongo);
    } else console.log('Reusing the local MongoDB service on 27018.');

    if (existsSync(path.join(root, 'models/generative/source_manifest.json'))) {
      const llmReady = () => ready('http://127.0.0.1:8081/v1/models', value => value.data?.some(model => model.id === 'qwen3.5-2b-local'));
      if (!(await llmReady())) {
        if (await occupied(8081)) throw new Error('Port 8081 is occupied by another model service.');
        const llm = start('Local Qwen', python, ['scripts/start_llm.py']);
        await waitFor(llmReady, 'Local Qwen answer model (the first HDD load can take a minute)', llm, 600);
      } else console.log('Reusing the local Qwen answer service on 8081.');
    } else console.log('Qwen is not prepared yet; evidence search remains available. Run .venv/bin/python scripts/setup_llm.py to enable explanations.');

    const pythonReady = () => ready('http://127.0.0.1:8000/api/health', value => value.status === 'ready' && value.local_only === true);
    if (!(await pythonReady())) {
      if (await occupied(8000)) throw new Error('Port 8000 is occupied by a different or unready evidence service.');
      if (!existsSync(path.join(root, 'data/processed/corpus/documents.jsonl'))) await oneOff(python, ['scripts/build_corpus.py']);
      if (!existsSync(path.join(root, 'data/app/research.db'))) await oneOff(python, ['scripts/build_index.py']);
      if (!existsSync(path.join(root, 'data/processed/semantic/index_manifest.json'))) await oneOff(python, ['scripts/prepare_semantic.py', '--skip-download']);
      const source = start('Python evidence', python, ['scripts/run_server.py', '--host', '127.0.0.1', '--port', '8000']);
      await waitFor(pythonReady, 'Python evidence service', source);
    } else console.log('Reusing the immutable Python evidence service on 8000.');

    const expressReady = () => ready('http://127.0.0.1:3000/api/health', value => value.application === 'Bharat Legal AI' && value.persistence === 'MongoDB' && value.status === 'ready');
    if (!(await expressReady())) {
      if (await occupied(3000)) throw new Error('Port 3000 is occupied by another application.');
      const gateway = start('Express', process.execPath, ['Website/backend/src/index.mjs'], { PORT: '3000', MONGO_URI: mongoUri, PYTHON_API_URL: 'http://127.0.0.1:8000' });
      await waitFor(expressReady, 'Express gateway', gateway);
    } else console.log('Reusing the local Express/Mongo website gateway on 3000.');

    if (development) {
      if (await occupied(5173)) throw new Error('Port 5173 is already occupied; stop the existing frontend server or use its existing page.');
      const vite = path.join(root, 'node_modules/vite/bin/vite.js');
      if (!existsSync(vite)) throw new Error('Vite is missing; run npm install from the project root.');
      start('React development', process.execPath, [vite, path.join(root, 'Website/frontend'), '--host', '127.0.0.1', '--port', '5173', '--strictPort']);
      console.log('React development website: http://127.0.0.1:5173 (API gateway on 3000)');
    } else console.log('Research website: http://127.0.0.1:3000');
    if (!children.length) console.log('All required services were already running; no existing process will be stopped by this command.');
  } catch (error) {
    await shutdown();
    throw error;
  }
}
