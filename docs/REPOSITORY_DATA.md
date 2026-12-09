# Repository contents and data restoration

## What is committed in Git

- **Application source code**: React/Tailwind frontend (`Website/frontend/`), Express/Helmet auth & proxy gateway (`Website/backend/`), and Python FastAPI/ML service (`bharat_legal_ai/`).
- **Trained & lightweight retrieval artifacts**:
  - Selected rhetorical-role classifier (`models/role_v2/role_classifier.joblib`) and baseline comparison (`models/baseline/role_classifier.joblib`) with registry `models/current_model.json`.
  - Pretrained quantized MiniLM ONNX encoder, tokenizer, and Apache-2.0 notices (`models/semantic/`).
  - Saved model metric summaries read by `GET /api/model` (`reports/role_v2/summary.json`, `reports/baseline/test_results.json`).
- **Provenance manifests & configs**: Public PDF manifests (`data/raw/`), LLM & LoRA SHA-256 manifests (`models/generative/`), VPS deployment templates (`deploy/vps/`), dependency locks, and automated unit tests (`tests/`, `Website/backend/test/`, `Website/frontend/*.test.js`).

## What is excluded from Git and restored locally

Large binary assets, original PDFs, local databases, and secrets are `.gitignore`d and restored locally:

- **55 public reference PDFs** (52 Supreme Court judgments + 3 dated statutes): restored and SHA-256 verified from their recorded manifests:
  ```bash
  .venv/bin/python scripts/restore_reference_corpus.py --download
  ```
  Use `--verify-only` for a network-free SHA-256 check of existing local PDFs.
- **Derived search & vector indices** (`data/processed/`, `data/app/research.db`): rebuilt from the restored PDFs by `scripts/build_corpus.py`, `scripts/build_index.py`, and `scripts/prepare_semantic.py --skip-download` (or automatically on first `npm start`).
- **Local LLM weights & runtime** (`models/generative/**/*.gguf`, `models/generative/runtime/`, `models/generative/adapters/`): base Qwen3.5-4B GGUF and `llama.cpp b12810` are downloaded and checksum-verified via `scripts/setup_llm.py --model 4b`; the fine-tuned `bharat_legal_v3_lora_f16.gguf` adapter is verified against `models/generative/v3_lora_manifest.json`.
- **Gated BUILD training annotations**: not republished in Git. Only publisher metadata and aggregate preparation metadata are retained; reproducing classifier training requires obtaining authorized BUILD access and running `scripts/download_build.py`.
- **Runtime secrets & local workspaces**: `.env` files, VPS mode-`0600` configs, local MongoDB data directories, and `node_modules/` / `.venv/` stay outside Git.
