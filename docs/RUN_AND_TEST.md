# Run and test guide

## Prerequisites

- **Node.js 22+** and **npm**
- **Python 3.12+** with `venv`
- **MongoDB** (local `mongod` for local workspace persistence, or MongoDB Atlas for hosted user auth)
- **Poppler** (`pdfinfo` and `pdftotext`)

## Fresh setup

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-semantic.txt
npm ci
.venv/bin/python scripts/restore_reference_corpus.py --download
npm run build
npm start
```

Open **http://127.0.0.1:3000**. The launcher starts or reuses local MongoDB (`127.0.0.1:27018`), the Python evidence API (`127.0.0.1:8000`), and Express (`127.0.0.1:3000`).

For React hot-reload during development:

```bash
npm run dev
```

Open **http://127.0.0.1:5173** (Vite proxies `/api` to Express on port 3000).

To store local MongoDB data at a specific Linux filesystem path:

```bash
MONGO_DB_PATH='/path/to/mongodb-data' npm start
```

## Rebuilding corpus, SQLite FTS5, and semantic indices

The indexed corpus contains **55 documents** (52 Supreme Court judgments and 3 dated statutes), **1,254 pages**, **3,360 passages**, and **2,601 classified judgment-body passages**.

```bash
.venv/bin/python scripts/build_corpus.py
.venv/bin/python scripts/build_index.py
.venv/bin/python scripts/prepare_semantic.py --skip-download
```

These commands use the saved `models/role_v2/role_classifier.joblib` and quantized `models/semantic/model_quint8_avx2.onnx` encoder without retraining.

## Running automated tests

```bash
# Python unit tests (ingestion, role classifier, semantic retrieval, grounded protocol, v3 LoRA service)
.venv/bin/python -m unittest discover -s tests -v

# Backend gateway, access controls, and invite-code bcrypt + JWT auth tests
npm --prefix Website/backend test

# Frontend API transport, citation parsing, and packet state tests
npm --prefix Website/frontend test
```

To include live local MongoDB + Python integration tests while local services are running:

```bash
MONGO_TEST_URI=mongodb://127.0.0.1:27018 PYTHON_TEST_URL=http://127.0.0.1:8000 npm --prefix Website/backend test
```

## Optional local Qwen3.5-4B LoRA runtime

```bash
.venv/bin/python scripts/setup_llm.py --model 4b
python3 scripts/start_llm.py --model 4b --port 8081 --context 4096 --threads 2 --ubatch 64 \
  --alias qwen3.5-4b-v3-lora \
  --lora models/generative/adapters/bharat_legal_v3_lora_f16.gguf \
  --lora-sha256 acfe024515480eb2dc51ee9ecfee7124a68f9d9b3a32b29dc40140d401252a60
```

See [GROUNDED_LLM.md](GROUNDED_LLM.md) and [VPS_SETUP.md](VPS_SETUP.md) for full details.
