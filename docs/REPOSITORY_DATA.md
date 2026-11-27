# Repository contents and data restoration

The configured public implementation repository is [arjsr33/LegalAI](https://github.com/arjsr33/LegalAI).
The current website is in `Website/frontend/` (React/Tailwind) and
`Website/backend/` (Express/Helmet/MongoDB gateway). The Python evidence/model
service and its training tools remain at the root. The earlier vanilla prototype
is preserved locally in `frontend/` and excluded from the public repository.

The prepared repository includes the selected `models/role_v2/role_classifier.joblib`, the
preserved baseline model, source code, dependency locks, provenance manifests and
measured experiment reports. The publisher-pretrained MiniLM ONNX encoder and
its Apache 2.0 source notices are under `models/semantic/`; it is a separate
retrieval model and was not fine-tuned on the legal collection. Intermediate
candidate weights are local artifacts;
results still record every executed candidate. No model training is needed to run
the website with its saved classifier.

The optional Qwen explanation layer is reproduced with `scripts/setup_llm.py`.
Its 1,270,808,032-byte GGUF, llama.cpp runtime/download archive and runtime caches
are excluded from Git. Their pinned source manifests, publisher metadata, licence
notices and setup/start scripts are included. A fresh clone downloads and verifies
these artifacts locally when the explanation feature is wanted. The saved role
classifier and MiniLM retrieval weights remain included as described above.

The larger Indian Supreme Court metadata exploration includes source manifests,
research scripts and candidate summaries. Its 77 Parquet files are excluded; the
download script restores them separately. They do not expand the verified website
corpus until separately reviewed cases are ingested.

The original 55 reference PDFs are restored from their attributed public source
URLs rather than copied into Git. From the repository root, after dependency setup:

```bash
.venv/bin/python scripts/restore_reference_corpus.py --download
npm run build
npm start
```

The downloader accepts only bytes matching each manifest's recorded SHA-256. It
preserves existing files, fails on changed sources and never edits a source
manifest. Use `--verify-only` for a network-free integrity check. A source that
moves or changes needs a separately reviewed provenance update; the downloader
does not substitute a different document. Startup extracts the restored PDFs and
builds the missing local evidence index and semantic passage vectors. Install
`requirements-semantic.txt` for the full scenario-search website; it includes the
core application requirements. This preparation uses inference, not training.

The 52 judgments and three statutes are research references with source-specific
terms and dates preserved in `data/raw/consumer_cases/` and `data/raw/statutes/`.
They are not a labeled legal-outcome dataset. Source availability does not imply
a blanket licence for every component. The provider attribution and limits are in
the manifests. The dated statute versions are not automatically current law.

The gated BUILD rhetorical-role training annotations are excluded from Git.
Only publisher metadata, checksums and the aggregate preparation report are
retained; these files contain no judgment annotation text.
The saved source manifests describe how they were obtained and checked. Anyone
repeating training must obtain their own authorized access through the publisher
and run `scripts/download_build.py`. The source licence discrepancy is preserved
in the project documentation; no more permissive blanket licence is asserted.

Local `.venv/`, `node_modules/`, package/model caches, generated search indices,
MongoDB files and personal research workspaces are excluded. The website creates
its own local workspace after cloning. Student enrollment, guide profile details,
unsigned personalized academic reports and their local report configuration are
also excluded; the report builder remains available. GitHub source access is not
a claim that a publicly hosted website is deployed.
