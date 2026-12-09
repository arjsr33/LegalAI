/** Vercel entrypoint. Local/VPS execution continues through src/index.mjs. */
import express from 'express';
import { createVercelGateway } from './src/vercel-proxy.mjs';

// The literal root Express import is required by Vercel's framework detector.
export default createVercelGateway({ app: express() });
