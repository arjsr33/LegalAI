# Local scenario encoder

This directory preserves the publisher's quantized ONNX encoder,
`sentence-transformers/all-MiniLM-L6-v2`, at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.

The encoder is pretrained by its publisher. This project has **not fine-tuned it
on Indian consumer cases**. It maps short English text into 384-dimensional
vectors for candidate evidence retrieval. The separate locally trained
`models/role_v2/` classifier organizes judgment passages into rhetorical roles.
Neither model decides whether a user has a legally valid claim.

The 23,046,789-byte `model_quint8_avx2.onnx` file has SHA-256
`b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21`.
`source_manifest.json` records all source URLs, exact publisher checksums and
local SHA-256 values. Small files were checked using their Git blob identifiers
at the pinned revision; the large ONNX file was checked against its publisher
LFS SHA-256. `publisher_README.md` is the preserved model card. It declares
Apache License 2.0; `LICENSE-2.0.txt` is the official Apache license text.

From the project root:

```bash
.venv/bin/python -m pip install --cache-dir .cache/pip -r requirements-semantic.txt
.venv/bin/python scripts/prepare_semantic.py
```

Preparation downloads the pinned source files, verifies them and creates the
rebuildable index under `data/processed/semantic/`. It performs inference and
indexing, not model training. Use `--skip-download` to rebuild entirely offline
from the verified local encoder. Ordinary scenario searches load local files;
they make no model-hub or inference-service calls.

The runtime uses two CPU threads, attention-mask mean pooling and L2
normalization. Original passage text is divided into overlapping windows of at
most 256 wordpieces including the two special tokens, with a body stride of
192. No passage tail is silently discarded. Results aggregate the maximum
query/source-window cosine for each original passage, preserving its source
text, identifier and offsets. Similarity scores are not probabilities or legal
confidence. Default searches consider judgment-body passages; choosing statutes
explicitly searches the dated statute reference copies.

The original BM25 implementation and its frozen evaluation remain separate.
Scenario examples are functional developer/user checks, not independent expert
legal evaluation or a new legal-answer accuracy score.

Sources: [publisher model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
[Sentence Transformers ONNX guidance](https://sbert.net/docs/sentence_transformer/usage/efficiency.html),
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
