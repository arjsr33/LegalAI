# Deployment architecture

Bharat Legal AI uses a split-hosting architecture that keeps the static web frontend and user-authentication gateway on Vercel, user accounts on MongoDB Atlas, and the corpus, PDFs, retrieval indices, workspace database, and local CPU LLM on a dedicated Linux VPS.

## Request flow

```text
Browser (React 19 + Tailwind CSS 4 on Vercel)
        │  HTTPS + credentials (__Host-bla_jwt cookie)
        ▼
Express Auth & Proxy Gateway (Vercel Function, Website/backend)
        ├──► MongoDB Atlas (bharat_legal_ai.users — username, bcrypt hash)
        └──► Private HTTPS Engine on VPS (Caddy + X-Bla-Proxy-Key)
                    ▼
             VPS Express (127.0.0.1:3000)
               ├──► Local MongoDB (127.0.0.1:27018 — workspace notes, pins, reviews)
               └──► Python Evidence API (127.0.0.1:8000 — SQLite FTS5, MiniLM, role_v2)
                           └──► llama-server --lora (127.0.0.1:8081 — Qwen3.5-4B + v3 LoRA)
```

## Authentication & trust boundary

- **Registration (`POST /api/auth/register`)**: Requires `name`, `username` (3–32 characters, normalized to lowercase), `password` (8–72 bytes), and `invite_code` checked via timing-safe SHA-256 comparison against `INVITE_CODE`.
- **Password storage**: Hashed with `bcryptjs` (cost 12) in MongoDB Atlas (`bharat_legal_ai.users`, unique index `unique_user_username`). Login uses a precomputed dummy bcrypt hash on unknown usernames to equalize response timing and applies sliding-window rate limiting (`429` after 10 failures per 60 seconds).
- **Session tokens**: HS256 JWT (`7d` expiry, `iss: "bharat-legal-ai"`, `aud: "bharat-legal-ai-web"`) issued in a `__Host-bla_jwt` cookie (`Path=/; HttpOnly; Secure; SameSite=Lax`) with `Authorization: Bearer` support.
- **CORS & CSRF**: Exact-origin allowlist (`ALLOWED_FRONTEND_ORIGINS`); non-GET/HEAD requests require a matching `Origin` header. Deploying the frontend and API under sibling subdomains of the same registrable domain keeps `__Host-bla_jwt` first-party for `fetch`, PDF `<iframe>` embeds, and exports.
- **Gateway-to-VPS bridge**: The Vercel gateway strips all incoming client `x-bla-*` headers before proxying. When a JWT is verified, it forwards `x-bla-jwt-verified`, `x-bla-jwt-sub`, and `x-bla-jwt-preview` alongside the private `x-bla-proxy-key`. The VPS Express server accepts those bridge headers strictly after timing-safe verification of `BLA_PROXY_SECRET`.

## Environment variables

### Vercel Frontend (`Website/frontend`)

| Variable | Purpose |
| --- | --- |
| `VITE_API_BASE_URL` | Public HTTPS origin of the backend API gateway (no trailing slash or path) |

### Vercel Backend (`Website/backend`)

| Variable | Purpose |
| --- | --- |
| `VPS_API_URL` | Private HTTPS origin of the VPS Caddy reverse proxy |
| `VPS_PROXY_SECRET` | Shared secret matching `BLA_PROXY_SECRET` on the VPS |
| `ALLOWED_FRONTEND_ORIGINS` | Comma-separated exact HTTPS frontend origins |
| `MONGODB_URI` | MongoDB Atlas connection string (ensure Atlas IP Access List allows Vercel) |
| `INVITE_CODE` | Required invite code for `POST /api/auth/register` |
| `JWT_SECRET` | Dedicated random 32+ byte secret for signing HS256 JWTs |

See `Website/backend/.env.example`, `Website/frontend/.env.example`, and `deploy/vps/server.env.example` for template definitions.
