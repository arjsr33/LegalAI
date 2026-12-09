# Bharat Legal AI — Indian Consumer Dispute Research Desk

A source-linked legal research web application focused on Indian Supreme Court
consumer-dispute judgments across **housing & builders**, **goods & warranties**,
and **insurance claims**, together with dated statutory references (Consumer
Protection Act 2019, Consumer Protection Act 1986, and RERA 2016).

Ask a consumer-law question to receive a live-streamed, source-cited AI answer
backed directly by verified case and statute excerpts underneath — or switch to
semantic passage retrieval, keyword search, side-by-side case comparison, original
PDF page inspection, and cited research packet exports.

## Architecture

- **Frontend (`Website/frontend/`)**: React 19, Tailwind CSS 4, Vite 6. Defaults to
  **AI answer** mode for signed-in users with live streaming prose on top and
  visible **"Sources this answer is based on"** cards directly below (linking to
  highlighted original pages and PDFs), alongside **Similar passages** and
  **Keyword search** tabs.
- **Public API Gateway & Auth (`Website/backend/`)**: Express 5 + Helmet 8 deployed
  on Vercel with invite-code-gated registration, `bcryptjs` (cost 12) password
  hashing, MongoDB Atlas user accounts (`username` + `name`), HS256 JWT
  authentication (`__Host-bla_jwt` `HttpOnly; Secure; SameSite=Lax` cookie + Bearer
  support), exact-origin CORS, and authenticated proxying to the VPS engine.
- **Evidence, Retrieval & ML Service (`bharat_legal_ai/`)**:
  - **Rhetorical-role classifier (`models/role_v2/`)**: Project-trained balanced
    `LinearSVC` (selected from a 19-candidate grid search with contextual/structural
    features, judgment-grouped CV, and Viterbi sequence decoding) across 13 legal
    passage roles (`0.5646` development macro-F1 on BUILD).
  - **Semantic scenario retrieval (`models/semantic/`)**: Quantized
    `all-MiniLM-L6-v2` ONNX encoder running locally on CPU with overlapping token
    windows; SQLite FTS5/BM25 keyword search (`14/15` Top-5, `0.822 MRR@5`) remains
    available alongside it.
  - **Two-Stage Grounded Qwen3.5-4B LoRA (`consumer_evidence_selection_v3`)**:
    - *Stage 1 (`lora scale = 1.0`)*: Project-trained `Qwen/Qwen3.5-4B` LoRA
      adapter (`r=16, alpha=32`, 256 Attention + GatedDeltaNet tensors exported to
      `f16` GGUF; `17/18` Acceptable on virgin V6 blinded gate) routes scope
      (`draft` / `insufficient_evidence` / `outside_collection`) and selects exact
      UTF-8 verified supporting passages under a status-coupled JSON schema.
    - *Stage 2 (`lora scale = 0.0`)*: Instruction-tuned `Qwen3.5-4B` on the same
      `llama.cpp b12810` process streams a clear natural-language answer strictly
      grounded in the Stage 1 LoRA-selected excerpts with inline `[S1]`, `[S2]`
      citations and post-stream mechanical citation verification.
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
# Python unit tests (evidence pipeline, role classifier, semantic retrieval, SFT/LoRA training & two-stage synthesis)
.venv/bin/python -m unittest discover -s tests -v

# Backend gateway & JWT/bcrypt/invite-code auth tests
npm --prefix Website/backend test

# Frontend transport, citation rendering, and state tests
npm --prefix Website/frontend test
```

## Technical documentation

- [Training methodology & algorithms](docs/TRAINING_METHODOLOGY.md) — full training scripts, algorithms, hyperparameters, LoRA GGUF conversion, and evaluation gates for `role_v2`, semantic retrieval, and `Qwen3.5-4B` LoRA `v3`.
- [Grounded Qwen3.5-4B LoRA & synthesis](docs/GROUNDED_LLM.md) — two-stage LoRA evidence selection + streaming prose synthesis and citation verification.
- [Scenario search & models](docs/SCENARIO_SEARCH.md) — role classifier, semantic MiniLM encoder, and keyword search.
- [Run and test guide](docs/RUN_AND_TEST.md) — local setup, index rebuilds, and test suites.
- [Repository data & restoration](docs/REPOSITORY_DATA.md) — source manifests, SHA-256 verification, and excluded artifacts.
- [Deployment architecture](docs/DEPLOYMENT.md) — split Vercel + MongoDB Atlas + VPS architecture and environment variables.
- [VPS setup guide](docs/VPS_SETUP.md) — systemd user units, Caddy reverse proxy, and loopback service isolation.

## Scope & disclaimers

This application is a legal research aid built on a selected collection of 52
Supreme Court consumer judgments and 3 dated acts. It surfaces source passages and
source-linked AI answers for human verification and does not constitute legal advice
or comprehensive coverage of Indian law.
