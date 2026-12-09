# Bharat Legal AI — Indian Consumer Dispute Research Desk

A source-linked legal research web application focused on Indian Supreme Court
consumer-dispute judgments across **housing & builders**, **goods & warranties**,
and **insurance claims**, together with dated statutory references (Consumer
Protection Act 2019, Consumer Protection Act 1986, and RERA 2016).

Search legal issues semantically or by keyword, inspect original PDF pages with
character-offset highlighting, review predicted rhetorical passage roles, compare
judgments side by side, compile cited research packets, and draft evidence-linked
answers with a fine-tuned local Qwen3.5-4B LoRA model.

## Architecture

- **Frontend (`Website/frontend/`)**: React 19, Tailwind CSS 4, Vite 6.
- **Public API Gateway & Auth (`Website/backend/`)**: Express 5 + Helmet 8 deployed
  on Vercel with invite-code-gated registration, `bcryptjs` (cost 12) password
  hashing, MongoDB Atlas user accounts (`username` + `name`), HS256 JWT
  authentication (`__Host-bla_jwt` `HttpOnly; Secure; SameSite=Lax` cookie + Bearer
  support), exact-origin CORS, and authenticated proxying to the backend engine.
- **Evidence, Retrieval & ML Service (`bharat_legal_ai/`)**:
  - **Rhetorical-role classifier (`models/role_v2/`)**: Balanced `LinearSVC` with
    contextual/structural features and sequence decoding across 13 legal passage
    roles (`0.5646` development macro-F1 on BUILD).
  - **Semantic scenario retrieval (`models/semantic/`)**: Quantized
    `all-MiniLM-L6-v2` ONNX encoder running locally on CPU with overlapping token
    windows; SQLite FTS5/BM25 keyword search remains available alongside it.
  - **Grounded Qwen3.5-4B LoRA (`consumer_evidence_selection_v3`)**: Fine-tuned
    LoRA adapter (`r=16, alpha=32`, exported to GGUF and served over loopback via
    `llama.cpp b12810 --lora`). The model outputs a schema-constrained
    `SelectionPlanJSON` over retrieved passage IDs (`draft`, `insufficient_evidence`,
    or `outside_collection`), and the Python server renders all quotations directly
    from exact UTF-8 source intervals with clickable page citations.
- **Corpus**: 52 Supreme Court judgments and 3 dated statutes (1,254 pages, 3,360
  source-linked passages, 2,601 classified judgment-body passages).

## Quick start (local)

Prerequisites: Node.js 22+, Python 3.12+, MongoDB, and Poppler (`pdfinfo`, `pdftotext`).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-semantic.txt
npm ci
.venv/bin/python scripts/restore_reference_corpus.py --download
npm run build
npm start
```

Open `http://127.0.0.1:3000`. For Vite hot reload during development, run `npm run dev`
and open `http://127.0.0.1:5173`.

## Testing

```bash
# Python unit tests (evidence pipeline, role classifier, semantic retrieval, v3 LoRA protocol)
.venv/bin/python -m unittest discover -s tests -v

# Backend gateway & JWT/bcrypt/invite-code auth tests
npm --prefix Website/backend test

# Frontend transport, citation rendering, and state tests
npm --prefix Website/frontend test
```

## Technical documentation

- [Run and test guide](docs/RUN_AND_TEST.md) — local setup, index rebuilds, and test suites.
- [Repository data & restoration](docs/REPOSITORY_DATA.md) — source manifests, SHA-256 verification, and excluded artifacts.
- [Scenario search & models](docs/SCENARIO_SEARCH.md) — role classifier, semantic MiniLM encoder, and keyword search.
- [Grounded Qwen3.5-4B LoRA](docs/GROUNDED_LLM.md) — `consumer_evidence_selection_v3` protocol, GGUF LoRA serving, and citation verification.
- [Deployment architecture](docs/DEPLOYMENT.md) — split Vercel + MongoDB Atlas + VPS architecture and environment variables.
- [VPS setup guide](docs/VPS_SETUP.md) — systemd user units, Caddy reverse proxy, and loopback service isolation.

## Scope & disclaimers

This application is a legal research aid built on a selected collection of 52
Supreme Court consumer judgments and 3 dated acts. It surfaces source passages and
source-linked drafts for human verification and does not constitute legal advice or
comprehensive coverage of Indian law.
