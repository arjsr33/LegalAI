# Run and test the local research website

Checked on 27 November 2026. The React website, Express gateway, MongoDB research
workspace and saved Python classifier are connected. The measured automated
checks are recorded in [automated_checks.json](../reports/application/automated_checks.json).

## Start the existing project

```bash
cd '/mnt/D4BCAF0CBCAEE866/Programming Self Study/AmityProjectLegal'
npm start
```

Open **http://127.0.0.1:3000**. The launcher starts only missing services and reuses
healthy local services. If everything is already running, it prints the URL and
exits successfully. Stop an owning launcher with `Ctrl+C`; a later launcher does
not stop processes that it merely reused.

The website routes are `/research`, `/library`, `/case/:id`, `/compare`, `/packet`
and `/methods`. Opening `/` starts the research workflow. Production React assets
are served by Express from `Website/frontend/dist`.

To work on React with Vite hot reload:

```bash
npm run dev
```

Open **http://127.0.0.1:5173** in development. Vite forwards `/api` to Express on
3000. Express uses the local Python evidence API on 8000 and MongoDB on 27018.
All services bind to loopback; no cloud database, generative API key, Qwen model,
GPU or further classifier training is needed to run the current website.

## Dependencies and production build

The existing machine has Node **22.9.0**, Python **3.14.4**, MongoDB server
**9.0.4**, and system Poppler `pdfinfo`/`pdftotext`. Pinned dependency manifests and
the root npm lock file preserve the application environment.

For a fresh environment on a suitable Linux machine, with Node, Python, MongoDB
and Poppler already installed:

```bash
python3 -m venv --copies .venv
.venv/bin/python -m pip install --only-binary=:all: --cache-dir .cache/pip -r requirements-semantic.txt
npm ci --cache .cache/npm
.venv/bin/python scripts/restore_reference_corpus.py --download
npm run build
npm start
```

The checked installed versions include React 19.3.1, Tailwind CSS 4.3.5, Vite
6.4.6, Express 5.3.0, Helmet 8.3.0 and MongoDB Node driver 6.22.0. The classifier
still uses scikit-learn 1.9.1, NumPy 2.5.5, SciPy 1.18.1 and joblib 1.6.0.
Package installation and restoring the manifested public PDFs need internet access.
The selected trained classifier is committed under `models/role_v2/`; the
pretrained, attributed MiniLM ONNX encoder is under `models/semantic/`. The gated
BUILD training annotations are not republished. The first `npm start` rebuilds
missing extracted corpus/index files from the restored references and prepares
the semantic passage vectors using the committed encoder. Existing PDF
bytes are SHA-256 checked and never silently replaced. See
[REPOSITORY_DATA.md](REPOSITORY_DATA.md) for the publication boundary.

## Where the data lives

| Data | Location and purpose |
| --- | --- |
| Original PDFs and provenance | `data/raw/`; preserve these source files/manifests |
| Extracted documents, pages and passages | `data/processed/corpus/`; rebuildable source-linked artifacts |
| Keyword search and cached predictions | `data/app/research.db`; rebuildable SQLite FTS5 evidence index |
| Website notes, pinned evidence and correction history | MongoDB database `bharat_legal_ai` |
| MongoDB files on this machine | `/home/arjun/.local/share/bharat-legal-ai/mongodb` |
| Selected model | The verified artifact identified by `models/current_model.json` |

**MongoDB is the website's mutable persistence layer.** Express stores notes,
pins and reviewed roles there. It overlays those corrections on the original
cached predictions. SQLite is used by the Python evidence service as a search
index; website edits do not write its legacy workspace tables. Existing legacy
SQLite notes were preserved and were not automatically imported into MongoDB.

MongoDB WiredTiger failed to open data files on the project's NTFS mount. Only
MongoDB's small website store therefore uses the dedicated Linux filesystem
directory above. The startup safety check requires at least **1 GiB free** there;
the WiredTiger memory cache is capped at **0.25 GiB**. At the recorded check, Mongo
used about **201 MiB** and the Linux partition had about **1.45 GiB free**. Keep
space available on that partition as the workspace grows.

After stopping the existing MongoDB process cleanly, `MONGO_DB_PATH` can select a
different suitable Linux data directory:

```bash
MONGO_DB_PATH='/path/on/a/linux/filesystem/bharat-mongodb' npm start
```

This changes the data directory; it does not migrate existing notes. Back up the
MongoDB store separately from the project. Copy its database files only after a
clean shutdown, or use MongoDB's database-backup tools.

Startup information is retained in `.cache/service-logs/`: `mongodb.log`,
`service-paths.json`, and `start.log` for the current recorded launch. The launcher
does not modify a system service or require a system-wide MongoDB configuration.

## Rebuild the evidence index when needed

The current index contains **55 documents**: 52 judgments and three dated statute
references, covering **1,254 pages** and **3,360 passages**. The frozen role model has
cached predictions for all **2,601 judgment-body passages**. Report summaries and
statutes retain their source-region labels and receive no court-role prediction.

```bash
.venv/bin/python scripts/build_corpus.py
.venv/bin/python scripts/build_index.py
```

These commands extract/index the manifested corpus and use the already-trained
model; they do not train another model. The same corpus can be indexed again
idempotently. The SQLite importer refuses an incompatible corpus replacement if
legacy research edits would be lost. Use a separately documented database/version
for an intentional corpus change. Changing extraction or ranking also requires a
new retrieval-evaluation version rather than silently editing the saved lock.

## Automated checks

Run the Python checks:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Run the focused frontend save-state checks:

```bash
npm test --workspace Website/frontend
```

Run all Express tests, including isolated real MongoDB and real Python-service
integration, while the services are running:

```bash
MONGO_TEST_URI=mongodb://127.0.0.1:27018 PYTHON_TEST_URL=http://127.0.0.1:8000 npm run test:server
```

Without those environment variables the two live-service tests are skipped;
six mocked gateway tests still run. Live tests create uniquely named temporary
MongoDB databases and drop only those test databases. They leave the website's
research workspace intact.

Verify the saved classifier without fitting or recomputing BUILD test predictions:

```bash
BHARAT_ML_THREADS=2 .venv/bin/python scripts/verify_training_run.py
```

The normal verifier refreshes `reports/role_v2/artifact_checks.json`. For the
recorded final integration audit its unchanged checks were run with only the
report-save function redirected into `automated_checks.json`, preserving the
existing ML reports and model files byte-for-byte.

Validate retrieval source anchors without running another API evaluation:

```bash
.venv/bin/python scripts/evaluate_retrieval.py --validate-only --verify-anchors
```

The current ranking/source hashes are locked in
[ranking_lock.json](../experiments/retrieval_v1/ranking_lock.json). Do not alter an
existing evaluation report to make a later result appear independent.

### Original integration check

- **45 Python tests passed**, including ingestion/source offsets, classifier
  context/sequence safeguards, API persistence/export and the source-resolving
  render bridge.
- **8 Express tests passed with zero skips**, including real MongoDB persistence
  across a new Express instance, correction overlays, source-resolved HTML/PDF
  export and an unchanged SQLite workspace before/after those website writes.
- **3 frontend save-state tests passed**, covering route remounts during an
  in-flight save, serialized writes/status, and failure/retry without losing text.
- Saved-model verification passed: frozen artifacts remained unchanged, selected
  development scores reproduced, the supplied-span API agreed with record
  inference, and the completed experiment still contains exactly 19 fits.
- No classifier was fitted and no BUILD test predictions were recomputed by that
  model verification. Unit tests use their own small fixtures.
- All three retrieval-lock hashes matched. SQLite returned `integrity_check=ok`,
  no foreign-key violations and zero non-judgment role predictions.
- A new `npm start` command successfully reused the healthy services. The gateway
  reported MongoDB persistence and returned Helmet CSP and `nosniff` headers.

### Latest scenario/layout revision check

The later full suite passed **57 Python + 9 Express + 3 frontend = 69 tests**,
with zero failures or skipped live-service checks. This adds semantic windowing,
pooling, provenance/index compatibility and gateway filtering safeguards. The
saved receipt is `reports/application/revision_2026_11_27.json`. Scenario/source
checks and actual desktop/mobile browser observations are saved separately in
`scenario_functional_v1.json` and `scenario_browser_qa.json` under that folder.

The model and vectors are local. The first index build took 266.061 seconds;
normal startup reuses it. See [SCENARIO_SEARCH.md](SCENARIO_SEARCH.md) for the
distinction between our trained role classifier and the publisher-pretrained
scenario encoder, and for the observed out-of-scope limitation. Original keyword
metrics do not measure this new mode.

## Check the complete research workflow

1. Search a topic such as `delayed possession refund` in the housing category.
2. Open a result and check the exact highlighted passage against its original
   page/PDF. Report material remains distinguished from the judgment body.
3. Compare two or three cases and inspect the source passages behind their roles.
4. Pin useful evidence, add notes and review a judgment-body label. The original
   predicted role remains stored alongside its MongoDB correction.
5. Export the packet as HTML or PDF and inspect the case/date/page citations and
   source links. Reload the website to confirm notes/pins persist.

The `/methods` view and saved reports explain the trained model and evaluation
scope. Role scores on supplied BUILD passages, known-target retrieval checks and
legal-answer correctness are different assessments. Fresh independently reviewed
consumer-domain labels and user-study results remain separate evidence to obtain.

## Final browser and restart evidence

[Browser QA](../reports/application/browser_qa.json) records 15 developer-observed
checks, including combined matter/date/role filters, real empty results,
source-page highlighting, both argument groups in comparison, rapid navigation
with pending notes, PDF export and the 390-pixel mobile library/packet layouts.
Seven authentic captures are recorded with hashes; this is not a participant study.

The [full restart rehearsal](../reports/application/restart_rehearsal.json)
stopped all three owned services and started them with `npm start`. The complete
workspace response was identical afterward, with all three demo pins and notes.
The earlier repeated Express retrieval regression matched all original top cases
and passage IDs; it reused the inspected pool and is not a fresh evaluation.

A backup still-capture walkthrough is saved at
`output/demo/consumer-research-walkthrough.mp4`. It is visibly labeled and decoded
without errors. It supplements the working local application and exported packet.

## Qwen and split-hosting revision

The optional local explanation runtime is prepared with
`.venv/bin/python scripts/setup_llm.py` and started/reused by `npm start`.
The default remains the preserved 2B installation. Explicit `--model 4b` selects
a separate candidate; the 4B weights currently exist on the VPS benchmark, not
on this laptop. No Qwen fine-tuning is required or claimed. Read
[GROUNDED_LLM.md](GROUNDED_LLM.md) before demonstrating generated answers: full
development requests have not passed useful-answer quality review.

The split-hosting revision passed 98 Python, 20 gateway and seven frontend tests,
including isolated real MongoDB/Python integration with no skipped gateway checks.
React's production build and the frozen-model verifier passed. The saved receipt
is [split_hosting_2026_11_27.json](../reports/application/split_hosting_2026_11_27.json).
These checks do not establish legal-answer correctness or a public deployment.

The frontend now checks `/api/session` before loading a workspace. Local mode
requires no sign-in. A separate Vercel build can use `VITE_API_BASE_URL` to select
the API origin; that variable contains only a public HTTPS origin, never a key or
password. JSON requests, original PDFs, exports and answer streams share the same
transport helper. Exact-origin credentialed CORS and a private session protect
the prepared public shared demonstration mode.

For persistent VPS operation, use the independent component services in
[VPS_SETUP.md](VPS_SETUP.md). Do not use the local `npm start` launcher with public
credentials: its unauthenticated Express health probe is intended for local mode.
`LOCAL_LLM_URL` is a loopback URL without `/v1`, and `LOCAL_LLM_MANIFEST` must point
to the actual running model's manifest under `models/generative`. An alias mismatch
fails rather than labelling 4B inference with the original 2B provenance.

The selected Vercel/Hostinger/Cloudflare setup still needs hostname selection,
administrator dependencies, private access configuration and real HTTPS/browser
checks. The prepared setup is not a live public website.
