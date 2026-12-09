# Scenario search and models

Bharat Legal AI separates three distinct ML/retrieval tasks so each component's role and limitations remain transparent to the user:

| Component | Artifact | Role |
| --- | --- | --- |
| **Rhetorical-role classifier (`role_v2`)** | `models/role_v2/role_classifier.joblib` | Project-trained balanced `LinearSVC` with neighbouring-passage context, formatting/position features, and light sequence decoding across 13 legal roles (`FAC`, `ARG_PETITIONER`, `ARG_RESPONDENT`, `ANALYSIS`, `ISSUE`, `RATIO`, `RPC`, `RLC`, `PRE_RELIED`, `PRE_NOT_RELIED`, `STA`, `PREAMBLE`, `NONE`). |
| **Semantic scenario encoder** | `models/semantic/model_quint8_avx2.onnx` | Publisher-pretrained `all-MiniLM-L6-v2` (Apache-2.0, quantized INT8 ONNX, 384-d) with attention-mask mean pooling, L2 normalization, and overlapping token windows so long passages are not silently truncated. |
| **Keyword search** | SQLite FTS5 / BM25 (`data/app/research.db`) | Exact lexical retrieval for case titles, section numbers, citations, and specific legal phrases. |

## Endpoints

- `GET /api/scenario`: Semantic scenario search over judgment-body passages (or statutory snapshots when filtered to `category=statute`). Multiple overlapping windows of a single passage collapse to one ranked source passage.
- `GET /api/search`: Lexical SQLite FTS5 / BM25 search with matter, role, and date-range filters.
- `GET /api/model`: Returns the saved `role_v2` and baseline evaluation summaries (`reports/role_v2/summary.json`, `reports/baseline/test_results.json`) rendered on the **Model & evidence** page.

Human role corrections saved in MongoDB are overlaid on top of model predictions before role filtering and pagination, while preserving the original predicted role.

## Preparing semantic vectors locally

```bash
.venv/bin/python -m pip install -r requirements-semantic.txt
.venv/bin/python scripts/prepare_semantic.py --skip-download
```

Missing or stale vector indices return an explicit preparation error rather than silently substituting keyword search results.

## Scope & limitations

- `role_v2` achieved **0.5646** development macro-F1 on the BUILD Indian rhetorical-role dataset (`reports/role_v2/summary.json`). Role predictions help organize long judgments and are reviewable in the source reader.
- `all-MiniLM-L6-v2` ranks nearest text by cosine similarity without legal-outcome training; similarity scores are not probabilities of relevance or legal success, and unrelated queries still return nearest passages in pure retrieval mode (out-of-scope routing is handled by the `v3` Qwen LoRA pipeline in **Ask Qwen**).
