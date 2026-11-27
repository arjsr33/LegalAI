# Implementation and acceptance plan

Plan created 26 November; status updated 27 November 2026. This tracker turns the
[presentation roadmap](PRESENTATION_ROADMAP.md) into checkable deliverables.
An implemented file is not sufficient evidence that its complete workflow has
passed. [PHASE_LOG.md](PHASE_LOG.md) records actions and subsequent results.

The product is an **Indian Consumer Dispute Research Desk** for housing,
goods/warranties and insurance disputes. Its result is a source-linked research
packet: search an issue, inspect evidence, compare selected cases, add notes and
export. The model organises passages into reviewable rhetorical roles. It does
not decide a user's entitlement or predict a court outcome.

The user subsequently requested preliminary, scenario-specific AI guidance and
a Vercel frontend with a Hostinger/Cloudflare backend. These are explicit extension
phases below; earlier completed classifier/retrieval checks do not validate an
LLM's guidance or a public deployment.

## Current phase tracker

| Phase | Current state, 27 November 2026 | Evidence | Remaining work |
| --- | --- | --- | --- |
| 0. Preserve model and sources | Complete | Frozen model/registry/source hashes; verification passed | Preserve files and evaluation qualifications. |
| 1. Extract and segment | Complete | 55 PDFs, 1,254 pages, 3,360 exact-offset passages; ingestion checks and representative visual source inspection | Broader OCR/transcription assessment is further validation. |
| 2. Index/model/API integration | Complete | 2,601 judgment-body predictions; Express/Helmet gateway; MongoDB notes/reviews; 45 Python and 8 gateway tests passed | Public multiuser deployment is outside this local version. |
| 3. Research website and export | Complete | React/Tailwind; browser search/read/review/compare/notes/export; three additional save-queue tests passed; actual React screenshots | Browser and responsive evidence saved in `reports/application/browser_qa.json`. |
| 4. Retrieval checks | Complete | Original frozen development/evaluation reports; 14/15 evaluation targets in top five; repeated Express regression matches all top cases/passages | Independent expert relevance/consumer-domain labels remain future work. |
| 5. Academic handoff | Report/deck final visual QA in progress | Genuine-template 15,000–20,000-word draft; actual screenshots; editable presentation; source-linked demo packet | Final render inspection plus authentic guide/student/signature/plagiarism/link requirements. |
| 6. Local rehearsal | Complete | `npm start`; complete workspace hash unchanged after full restart; two-page packet and decoded still-capture walkthrough | Rehearse personally and keep authentic submission material separate. |
| 7. Grounded language-model explanations | Implemented transport and structural checks; useful-answer quality unresolved | Local 2B failures preserved; separate private VPS 4B measurements; JSON/source-ID/quotation guards and proxy keepalives | Accepted case/law comparisons, broader source-grounded evaluation and final browser evidence; no legal-answer accuracy established. |
| 8. Split public hosting | Code/configuration prepared; deployment pending | Separate frontend API origin, session access, exact CORS, Vercel config, component-service templates and private 4B benchmark | Domain selection, administrator dependencies, private access setup, Vercel/Cloudflare configuration and integrated HTTPS/resource/persistence tests. |

Detailed machine evidence is in `reports/application/automated_checks.json`,
`frontend_checks.json` and `transport_comparison.json`. Original evaluation reports
are preserved. Phase completion does not imply expert legal validation or
university submission readiness.

## Phase 0: completed starting point

The current model registry points to the promoted role_v2 artifact, rather than
the preserved baseline. The bounded round completed 19 classifier fits and 25
training-related unit tests. Development macro-F1 is 0.564606; grouped training
CV mean macro-F1 is 0.549842. The reused original test result is exploratory.
See [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md) for the full protocol.

The reference collection contains 52 judgments and three statute snapshots.
The cases are source material, not independently labelled consumer-domain role
or outcome data. Preserve raw PDFs, source terms, dates, hashes and the distinction
between historical, original-enactment and dated consolidated statute files.

## Phase 1: exact source locations before search

The machine report currently accounts for all 55 PDFs, 1,254 physical pages and
3,360 extracted passages. Regions comprise 2,601 judgment passages, 352 passages
of report material and 407 statute passages. It reports no extraction failures.

Acceptance requirements:

- Every manifested PDF appears once, with its source SHA-256 and provenance.
- Page numbers are one-based physical PDF pages; source offsets are Unicode
  character offsets into the extracted text, with an exclusive end.
- Every stored passage reproduces its page/document slice exactly. Cleaning for
  search must not silently change the evidence displayed or exported.
- Headnotes, court report material and appended proceedings remain distinct from
  judgment-body text. Heuristic boundaries and OCR quality flags remain visible.
- Visual spot checks cover all three case categories and the statute references,
  including older scanned/OCR reports. Exact offsets alone cannot establish OCR
  transcription accuracy or legally correct rhetorical boundaries.

Reproduction command, when an intentional corpus rebuild is needed:

```bash
.venv/bin/python scripts/build_corpus.py
```

The classifier's supplied-gold-passage BUILD scores are not automatic PDF
segmentation scores.

## Phase 2: local evidence API and model integration

The website uses Express/Helmet and MongoDB for research records, with a local
Python/FastAPI evidence/model service and rebuildable SQLite FTS5 index. It preserves
the connection from a search passage to its document, physical page, exact text,
original PDF and source URL.

Acceptance requirements:

- The full corpus can be indexed reproducibly without fitting a classifier.
- The registry artifact and frozen inference code are checked before loading;
  predictions are cached with the correct model hash.
- Only judgment-body passages receive model role predictions. Statutes and report
  material must not acquire invented judgment-role labels.
- Query/category/date/role filters work, including no-match and invalid-input
  cases. A result resolves to the correct local source and page.
- Human corrections are stored separately from predictions. Clearing a correction
  restores the original model label; predictions are not rewritten as gold labels.
- Notes and pinned evidence persist across restarts. A changed corpus must not
  silently erase an existing research workspace.
- Source strings and user notes are escaped when inserted in HTML or exported.

Commands available in the implementation:

```bash
BHARAT_ML_THREADS=2 .venv/bin/python scripts/build_index.py
npm run build
npm start
```

The target is the existing i5-6200U/16 GB laptop. Measure actual index/startup/query
times; do not infer them from the earlier warm supplied-span model benchmark.

## Phase 3: a complete research task

Use the backend and actual corpus, rather than static example results. The core
demonstration is: issue query → source-linked result → judgment reader and original
page → pin evidence from two cases → compare → save notes → export.

Acceptance requirements:

- Search and filters have clear loading, empty and error states.
- Case identity, category, date, evidence region and physical page are visible.
- Role labels are clearly predictions or human corrections; no uncalibrated
  decision score is described as a probability.
- Comparison displays original quoted passages, without generated holdings or
  automatically inferred legal applicability.
- Exported HTML/PDF retains case identity, date, page, quote, source link, notes
  and prediction/correction status. Long quotations and source URLs remain readable.
- Refresh/restart preserves research notes, corrections and pins. Basic keyboard
  use and the laptop viewport are checked.
- Coverage and statute-version limits are understandable in the product.

## Phase 4: fixed checks and honest metrics

The frozen query set has 30 developer-curated issue queries: ten per category,
with five development and five evaluation queries in each category. Each query
has a distinct expected case, a local PDF/hash, an original source URL, a verified
physical page and an exact whitespace-normalised evidence anchor. These anchors
show that a case discusses the issue; some quotations reproduce arguments or
other quoted material rather than a holding.

Query-set SHA-256:

```text
d029b5de18ae618582bc06787b6b4a18d178694e06cc30195f11e8a06a758eaf
```

Questions, targets and splits were fixed before inspecting application search
rankings. They are developer-curated functional checks; independent human
relevance review is pending. They are not a user study or exhaustive legal gold
standard. Development and evaluation target cases are distinct within this set.

Run source validation without requesting search results:

```bash
.venv/bin/python scripts/evaluate_retrieval.py --validate-only --verify-anchors
```

With the local server running, measure development first:

```bash
.venv/bin/python scripts/evaluate_retrieval.py --split development --output reports/retrieval/development_v1.json
```

Use development results for any ranking adjustments. Record the final ranking
code/version before running the evaluation split:

```bash
.venv/bin/python scripts/evaluate_retrieval.py --split evaluation --output reports/retrieval/evaluation_v1.json
```

The evaluator preserves existing result files and writes split/category summaries.
It deduplicates passage results into case order, paginating until five distinct
cases or exhaustion. It reports known-target **case Hit@5 and MRR@5**, full search
HTTP latency, request counts, incomplete pagination and errors. Errors remain in
the query denominator. Relevance outside the listed expected case has not been
exhaustively assessed; these scores are not recall, legal-answer accuracy or a
proof of research usefulness.

Additional acceptance evidence must cover exact quote/page mapping, no-result and
invalid-input behaviour, correction persistence, comparison and exported packets.
Record failures as well as successful examples. Independent consumer-domain role
labels and participant feedback would strengthen later claims; do not fabricate
either when reporting the completed functional checks.

## Phases 5–6: presentation and handoff

The final report must connect problem/users, source selection, architecture,
database schema, extraction, classifier experiments, retrieval, website, actual
evaluation, limitations and references. Include diagrams and screenshots from
the working system. Preserve the difference between BUILD role classification,
developer-curated retrieval checks and end-to-end workflow inspection.

The submission package should contain a report, slides, installation/launch
instructions, a short demonstration script, an example packet and a backup
recording. Use the college's supplied format if available; the actual Amity requirements are audited in `COLLEGE_REQUIREMENTS.md`. A clean local demonstration must not
depend on a generative API or internet access.

The practical contribution is an inspectable, repeatable research workflow over
a curated local corpus: saved source evidence, reviewable role organisation,
comparison, corrections and export. General assistants can also search, summarise
and compare documents; product evaluation must demonstrate this workflow rather
than claiming those capabilities are unique.

General legal chat, arbitrary uploads, multilingual input, accounts and public
hosting remain extensions. After the user demonstrated a scenario-search gap on
27 November, a separate pretrained semantic retrieval mode was added alongside
the preserved keyword method. Its functional checks and limits are documented in
[SCENARIO_SEARCH.md](SCENARIO_SEARCH.md); the original keyword metrics are not
relabelled as semantic-search results.

## Later scope correction and accepted stack

The user explicitly selected React, Tailwind CSS, Node.js, Express, Helmet and a
MongoDB/PostgreSQL website store after inspecting the initial prototype. The
current implementation uses MongoDB. The preserved vanilla interface is not the
final UI. Branding retains Bharat Legal AI but explicitly identifies Indian
consumer disputes and the three supported areas.

Helmet provides HTTP security headers. React page titles and descriptive metadata
handle page identity; no SEO-ranking guarantee is claimed. A custom domain is
optional for either database and no domain purchase or public deployment occurred.
See `DEPLOYMENT.md` for why a Vercel web tier alone would not host the current
local Python model/data service.
