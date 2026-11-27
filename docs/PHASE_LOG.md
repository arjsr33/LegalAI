# Application phase log

This log records application implementation after the completed CPU training
round. [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) defines acceptance gates;
[WORK_LOG.md](WORK_LOG.md) preserves the earlier data/training history.

## 26 November 2026: authorised implementation started

The accepted scope remains a local Indian Consumer Dispute Research Desk for
housing, goods/warranties and insurance cases. The work proceeds from the existing
52 judgments, three statute snapshots and promoted role_v2 classifier. No further
model fitting is part of this application implementation round.

Created the phase tracker with concrete code/artifact paths and separate status
for implementation, machine checks, browser inspection and presentation assets.
It must not mark a phase complete merely because its files exist.

## Phase 1: extraction artifacts available

Observed evidence: `data/processed/corpus/manifest.json` and
`reports/ingestion/validation.json`.

- All 55 manifested documents extracted: 52 judgments and three statutes.
- 1,254 physical pages and 3,360 exact-offset passages.
- Regions: 2,601 judgment passages, 352 report-material passages and 407 statute
  passages; no extraction failures reported.
- Machine checks report source SHA verification, all source records represented,
  unique identifiers and valid page/passage offsets.

Implementation: `bharat_legal_ai/ingestion.py`, `scripts/build_corpus.py` and
`tests/test_ingestion.py`. Machine-accounting evidence is available; representative
original-page visual inspection and extraction-quality conclusions remain pending
at this log entry. Offset integrity does not establish OCR correctness.

## Phases 2–3: API and interface implementation in progress

Backend files are present: `bharat_legal_ai/database.py`, `search.py`, `app.py`,
`scripts/build_index.py` and `scripts/run_server.py`. They implement storage,
keyword retrieval, source routes, current-model integration, workspace/corrections
and packet export. Full indexing and API checks are still in progress at this
entry; their existence is not recorded as a passed integration test.

Frontend files are present: `frontend/index.html`, `styles.css` and `app.js`.
JavaScript syntax checking has been reported as passed during implementation;
real-browser source inspection, persistence, comparison and export checks remain
pending. Later entries must reference the actual saved inspection/test evidence.

## Phase 4: retrieval checks frozen before ranking inspection

Created `data/evaluation/retrieval_queries.json` from actual local PDF text.
The set contains 30 normal issue queries, ten per category. Within each category,
five belong to development and five to evaluation; all target cases are distinct.
Every target includes source URL, local PDF name/path, source SHA-256, physical
page, exact whitespace-normalised quote and quote offsets.

Freeze SHA-256:

```text
d029b5de18ae618582bc06787b6b4a18d178694e06cc30195f11e8a06a758eaf
```

Rechecked all 30 source hashes and anchors directly with local `pdftotext -layout`:
no hash, quote or normalised-offset mismatches were found. No API search results
had been requested or inspected during query construction or this verification.
Source checks establish discussion of an issue, not independent expert relevance,
legal advice, current applicability or the status of a quotation as a holding.

Prepared `scripts/evaluate_retrieval.py` for HTTP measurement against the local
API. It checks cases in passage-ranking order with duplicate cases collapsed,
reports split/category known-target Hit@5/MRR@5 and latency, preserves previous
reports and includes errors in the denominator. Runtime evaluation results are
not yet present at this entry. Its source-check mode was run successfully:

```bash
.venv/bin/python scripts/evaluate_retrieval.py --validate-only --verify-anchors
```

Result: 30 queries validated, source hashes checked, all page/quote/normalised
offset anchors rechecked and zero HTTP requests. The frozen query hash above was
unchanged.

Synthetic response checks also passed: pagination, repeated-case collapse,
reciprocal-rank calculation, no-hit results, request-cap and repeated-page errors,
HTTP errors, ID-to-filename fallback, error-inclusive metric denominators, split
separation and refusal to overwrite an existing report. A temporary synthetic
report was removed with its temporary directory. These checks did not request
the real application API and are not retrieval-performance measurements.

Default API page size is 50 passages, with at most 100 pages per query. The
evaluator stops when it finds five distinct cases or exhausts the match set;
incomplete pagination is explicit. It records the query-set hash, evaluator hash,
local implementation/artifact fingerprints and latency scope in the saved result.

Independent human relevance review is pending. These are developer-curated
functional checks, separate from BUILD training/test results and any user study.
Do not rewrite evaluation queries after observing their rankings.

## Next evidence to record

- Completed index counts, model hash/prediction scope, backend checks and timings.
- Browser-verified search → original page → comparison → notes → export workflow.
- Development and then frozen evaluation retrieval reports, with failures.
- Source/export inspection, startup rehearsal and saved example packet.
- Final project report, diagrams, screenshots, slides and demonstration recording.

This is an outstanding-evidence list, not a statement that those steps have run.

## 27 November 2026: completed integration and corrective review

The original source/index work completed: 55 documents, 1,254 pages and 3,360
passages, with 2,601 cached judgment-body role predictions. The full index built
in about 29.7 seconds on the recorded run. Corpus extraction repeated in about
12.6 seconds with byte-identical artifacts. Representative original PDF pages
and headnote boundaries were rendered and inspected across all categories and
statutory references; recorded flags preserve OCR/signature/report artifacts.

### Stack revised at the user's request

The initial vanilla interface is retained as prototype history. The current
application uses React/Tailwind (`web/`), Express/Helmet (`server/`) and MongoDB
for website writes. The Python evidence/model service supplies immutable sources
and a rebuildable FTS5 index. The render bridge accepts IDs/roles and resolves
quotes from the corpus, rather than trusting client-supplied evidence text.

MongoDB WiredTiger initialization failed on this NTFS project mount. Only its
runtime database moved to `/home/arjun/.local/share/bharat-legal-ai/mongodb` on
the Linux filesystem. It used about 201 MiB at the recorded initial check; its
cache is capped at 0.25 GiB and startup requires 1 GiB free. No system service or
cloud database was configured. Existing prototype notes remain preserved in the
legacy SQLite file and were not silently imported or destroyed.

### Actual automated and retrieval results

`reports/application/automated_checks.json` records 45 Python and 8 Node tests
passed, including actual isolated Mongo/Python integration with zero skips.
Model/source/ranking locks remained unchanged; no new classifier fitting or BUILD
test prediction recomputation was performed by the artifact verifier.

Original retrieval development: 15/15 target hits at five, MRR@5 0.900.
Original evaluation: 14/15, MRR@5 0.822222, including one housing miss.
Ranking was frozen before evaluation; the questions are developer-curated
known-target checks, not exhaustive expert relevance labels. The later Express
transport run reused all 30 inspected questions. Its top cases and source passage
IDs match all original reports; see `reports/application/transport_comparison.json`.
No ranking was tuned after evaluation and no repeated pool is described as new.

### Browser workflow, repairs and visual evidence

A separate review identified pending-note loss across route remounts, older
responses falsely reporting a new draft saved, loading-state recovery, stale
errors and comparison truncation hiding the respondent/ratio role group.
The app-scoped `packetStore.js` now persists/serializes drafts across navigation;
three focused tests passed. Comparison previews retain both role groups with
visible prediction/review labels. Filter changes merge the current URL, and form
submission collects completed matter/role/date entries.

Fifteen browser observations are saved in `reports/application/browser_qa.json`.
They include source page 7 and exact highlight, role correction/reset, the PDF
link, two-case comparison, notes/pins after refresh, rapid navigation during save,
real empty results, combined date/category/role filtering and title filtering.
The generated two-page packet was downloaded from the React website and both
pages were rendered/visually inspected. Original quotes/page links remained.

Screenshot capture initially failed and later recovered on 27 November. The five
current desktop views and two 390-pixel mobile captures were then saved and
visually inspected. No horizontal overflow was found in the mobile library or
packet, and the menu closes after navigation. Temporary viewport overrides were
reset. Earlier prototype images were not represented as current React evidence.

### Rehearsal and handoff

The owning launcher and all three services were stopped, then `npm start` started
Mongo, Python and Express again. The complete workspace response was identical
before/after canonical JSON hashing, retaining three pins, notes and title.
`reports/application/restart_rehearsal.json` preserves the result.

An actual export and a labeled still-capture backup walkthrough are under
`output/demo/`. The MP4 decoded without errors; it is not a live interaction
recording. The live demonstration procedure remains `docs/DEMO_SCRIPT.md`.

The editable 12-slide v2 presentation includes all five authentic React images,
actual results, and explicit reused-test/repeated-retrieval qualifications.
All slides were imported/rendered and individually inspected; native charts,
embedded workbooks, geometry and font checks passed. V1 remains a historical
capture-failure fallback; use `output/presentation/deliverables/Bharat_Legal_AI_v2.pptx`.

The Amity-format report uses the genuine supplied DOCX template and actual
screenshots/output. Its final pagination and visual-review result is recorded in
`output/report/college_report_build.json` and the report QA receipt. Real student
identity, guide/resume/signatures, plagiarism clearance, an evaluator-accessible
implementation URL and all written viva answers remain authentic submission
requirements. No university submission or public publication has been performed.

### 27 November revision: scenario retrieval and requested repository layout

Moved the current website to `Website/frontend` and `Website/backend`. Built the
production assets and passed the full 69-test revision suite. An isolated clean
runtime bootstrap restored and SHA-verified public reference PDFs, regenerated
55 documents/1,254 pages/3,360 passages and 2,601 predictions without using
private/gated BUILD annotations or an existing workspace. The website workspace
remained unchanged after full restarts.

Added separately pretrained MiniLM ONNX semantic scenario retrieval, keeping the
original rhetorical classifier, BM25 ranking and original evaluation reports
unchanged. The real index uses 3,126 windows for 3,008 judgment/statute passages;
116 passages require multiple windows. Its first build took 266.061 seconds and
did not fit a new model. Model weights occupy 23.05 MB and vectors 4.80 MB.

The exact user kettle question retrieves Indochem Electronic and Maruti Udyog
Gabgotra first by distinct case with Goods & warranties selected. Actual CUA
checks exercised the form, case comparison, a 615-character mode switch without
input loss and a 390-pixel mobile viewport without horizontal overflow. Saved
source/offset checks passed. Out-of-scope cooking/custody controls still retrieved
nearest legal text; there is no reliable automatic scope detector or generated
legal opinion. `SCENARIO_SEARCH.md` and `KETTLE_SCENARIO.md` distinguish the
pretrained retrieval model, trained role model and manually authored comparison.

Student identity and the publicly verified Dr. Tanupreet Sabharwal / Associate
Professor designation were populated locally. `PROJECT FORMAT.docx` is identical
to the prior official template. Personal report exports/configuration stay out of
the public code repository. Authentic resume/signature/plagiarism/submission
items remain pending. Native Git publication uses the user's existing VS Code
sign-in after the connector's 403 response; see the publication receipt for the
actual completed push state.
