import { MongoClient } from 'mongodb';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createApp } from './app.mjs';
import { readAccessConfig } from './access.mjs';

const root = fileURLToPath(new URL('../../../', import.meta.url));
// Validate public access settings before connecting to the mutable data store.
const accessConfig = readAccessConfig();
const uri = process.env.MONGO_URI ?? 'mongodb://127.0.0.1:27018';
if (!['127.0.0.1', 'localhost', '[::1]'].includes(new URL(uri).hostname)) throw new Error('MongoDB must be a local loopback service');
const client = new MongoClient(uri, { serverSelectionTimeoutMS: 5000 });
await client.connect();
const app = await createApp({ db: client.db(process.env.MONGO_DB ?? 'bharat_legal_ai'),
  pythonBaseUrl: process.env.PYTHON_API_URL ?? 'http://127.0.0.1:8000', accessConfig,
  staticRoot: process.env.BLA_API_ONLY === '1' ? undefined : path.join(root, 'Website/frontend/dist') });
const server = app.listen(Number(process.env.PORT ?? 3000), '127.0.0.1', () => {
  console.log(`Express + Helmet ready at http://127.0.0.1:${process.env.PORT ?? 3000}; research persistence: MongoDB`);
});
let closing = false;
async function close() {
  if (closing) return;
  closing = true;
  server.close(async () => { await client.close(); process.exitCode = 0; });
}
process.on('SIGINT', close);
process.on('SIGTERM', close);
