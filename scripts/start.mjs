import { run } from '../Website/backend/src/launch.mjs';
run().catch(error => { console.error(error.message); process.exitCode = 1; });
