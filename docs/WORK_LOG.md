# Work log and continuation record

Updated 26 November 2026. The bounded role_v2 CPU training round is complete. The local research website is implemented; later entries record the actual application checks and academic handoff status. Saved JSON reports and manifests are the authority for measured results; this log explains the sequence of work and how to resume the project without repeating completed training.

## 1. Scope and computer

The accepted product is Bharat Legal AI / Indian Consumer Dispute Research Desk, covering housing, defective goods/warranties and insurance claims. The agreed project schedule is three weeks. The intended outcome is source-linked case search, comparison, notes and export.

The inspected target is an i5-6200U with two cores/four threads, AVX2, approximately 16 GB RAM, HD Graphics 520 and Radeon R5 M330 2 GB. Sparse CPU models were selected. No large-language-model training, generative API or GPU is required for the completed classifier.

## 2. Data acquired and verified

The BUILD source manifest was checked at 01:22:39 IST on 25 November 2026 (`2026-11-24T19:52:39.358376+00:00`). It preserves revision `fc6664bae469e6c47acf253704622d593dc7465e`, publisher checksums and the original/publisher licence discrepancy.

The reference inventory was checked at 01:33:05 IST (`2026-11-24T20:03:05.701201+00:00`). It contains 18 housing, 14 goods/warranty and 20 insurance judgments plus three statute reference snapshots. Provenance, dates, hashes and limits of amendment coverage are retained. No legal-outcome labels are claimed.

Evidence: [BUILD source manifest](../data/raw/build/source_manifest.json), [reference inventory](../data/dataset_inventory.json) and the category manifests linked from [PROJECT_STATE.md](PROJECT_STATE.md).

## 3. Data prepared and source issues retained

Raw splits remain 247/30/50 judgments. Duplicate handling excludes five train records and 976 spans, leaving 242 retained records and 28,010 labelled rows. Two retained records, indices 69 and 225, have no labelled rows; 240 judgments actually contribute training/CV groups. Dev remains 30 judgments/2,890 rows and test 50/4,158.

The later audit records 31 annotation sequences in the 30 dev judgments. Dev document 4 has alternate annotation versions, unsorted rows, conflicting labels for an identical interval and one text/offset mismatch. V2 groups by document/annotation version, sorts offsets and collapses repeated intervals for context/decoding, while broadcasting predictions back to unchanged official scoring rows.

Evidence: [preparation report](../data/processed/build/preparation_report.json), [data audit](../reports/role_v2/data_audit.json). No gold labels were invented to resolve the conflict.

## 4. Baseline v1 selected, tested and preserved

The original validation report was saved at 11:07:43 IST on 25 November 2026. Ordinary word-TF-IDF LinearSVC won dev macro-F1 0.438545, compared with 0.434848 for balanced SVC and 0.039136 for the majority baseline.

The initial test report was saved at 11:07:56 IST: macro-F1 0.498194, weighted-F1 0.614862 and accuracy 0.625541. The official test has therefore been seen. It cannot be treated as a fresh test for later iterations.

Six artifacts were copied into `experiments/baseline_v1` with hashes. The original baseline CLI retains its stop guard after a test report exists. Preparation timestamp-only changes are allowed by the hardened v2 checks; source/split identity, saved snapshots, original model/results and installed versions remain checked.

Evidence: [v1 validation](../reports/baseline/validation_results.json), [v1 test](../reports/baseline/test_results.json), [snapshot manifest](../experiments/baseline_v1/snapshot_manifest.json).

## 5. V2 plan, implementation and safety checks

The [predeclared plan](../experiments/role_v2_plan.json) bounded the round to 19 new classifier fits: six feature ablations, seven refinement fits and six grouped-CV fits. Decoder evaluation adds nine nonzero settings and a zero-weight reference. The plan hash is `f24e4b7f482dcc39b6d6b0daf4d128174a1b9db13705c216cec5a116b5d9db0d`.

Implementation is in [features.py](../bharat_legal_ai/features.py), [sequence.py](../bharat_legal_ai/sequence.py), [model.py](../bharat_legal_ai/model.py) and [train_iterations.py](../scripts/train_iterations.py). Twenty-five tests passed, including six added experiment-safety tests.

Operational fixes included source-order/version-aware context, repeated-interval handling, semantic preparation checks, verified per-fold CV resume and frozen plan/code/source/model checks before reused-test loading. These fixes are implemented; there is no remaining timestamp-only or completed-fold restart limitation.

## 6. All experiment stages completed

Times below are IST on 25 November 2026, converted from the durable UTC event log.

| Stage | Started | Completed | Result |
| --- | --- | --- | --- |
| `screen` | 11:21:52 | 11:24:07 | Six feature profiles compared |
| `refine` | 11:25:23 | 11:27:39 | Seven further full-training candidates compared |
| `decode` | 11:28:02 | 11:28:05 | Weight 0.15 / temperature 0.5 selected on dev |
| `cv` | 11:28:19 | 11:29:12 | Three whole-judgment folds, six fits completed |
| `freeze` | 11:29:38 | 11:29:40 | Promotion gate passed; model hash frozen |
| `exploratory-test` | 11:29:46 | 11:29:48 | One explicitly reused-test comparison saved |

The final candidate is balanced LinearSVC C=1 with word/context/structure features and decoding. Dev macro-F1 is 0.564606; mean grouped-CV macro-F1 is 0.549842 versus 0.414367 for baseline. All three folds improve; no checked important role crosses the declared 0.10 OOF F1 regression threshold.

The model was frozen before the exploratory test. Reused-test macro-F1 is 0.650180, accuracy 0.802549 and weighted-F1 0.798049. These numbers were not used for selection and are not fresh independent consumer-domain validation.

Evidence: [events](../experiments/role_v2/events.jsonl), [selection](../reports/role_v2/selection.json), [CV](../reports/role_v2/grouped_cv.json), [exploratory test](../reports/role_v2/exploratory_test_results.json). [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md) contains every candidate/decoder comparison and role-level limits.

## 7. Saved-model checks completed

The [current-model registry](../models/current_model.json) points to `models/role_v2/role_classifier.joblib`, 11,186,273 bytes, SHA-256 `ff6e99faa4b07b32afe1ebab0d702b8856a6067fd70e76349a2256a593564012`.

The verifier passed frozen-artifact checks, reproduced selected dev scores, confirmed unlabelled-span API agreement and checked the exact 19-fit count. It trained no new model and recomputed no test predictions. One recorded run measured a warm median of 0.032807 seconds for 96 supplied passages; its exclusions are recorded in the verification report.

Evidence: [artifact_checks.json](../reports/role_v2/artifact_checks.json), [verify_training_run.py](../scripts/verify_training_run.py).

## 8. Commands and continuation

Start here in a new terminal:

```bash
cd '/mnt/D4BCAF0CBCAEE866/Programming Self Study/AmityProjectLegal'
.venv/bin/python --version
```

Read `models/current_model.json`, `reports/role_v2/selection.json` and [AGENTS.md](../AGENTS.md) before integration. Use the current registry, not the old baseline path. The supplied-span inference example is in [TRAINING_GUIDE.md](TRAINING_GUIDE.md).

Checks available without another training round:

```bash
.venv/bin/python -m unittest discover -s tests -v
BHARAT_ML_THREADS=2 .venv/bin/python scripts/verify_training_run.py
```

The verifier refreshes timing/check output; it does not fit models or recompute test predictions. The completed stage commands are recorded for reproduction, not as work still required:

```bash
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py screen
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py refine
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py decode
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py cv
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py freeze
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py exploratory-test
```

Completed candidates and CV folds reuse verified artifacts. The completed exploratory stage refuses overwrite. Do not delete earlier reports to force another test or edit frozen inputs/code and present it as this same experiment. Any intentional new round needs its own documented version.

## 9. Next project stage

Training is complete; no further fitting, Qwen download, new hardware or user action is needed to finish this round. Continue with extraction/segmentation preserving PDF/page locations, retrieval, case comparison, export and usability checks.

A fresh independently reviewed consumer-domain role/relevance evaluation set would strengthen later product claims. It is future evaluation work, not a reason to mark the completed training round unfinished. The full legal-research website is not complete merely because the classifier is trained.

## 10. Presentation roadmap recorded on 26 November 2026

The implementation inventory still contains training/data tooling rather than an
application or retrieval pipeline. [PRESENTATION_ROADMAP.md](PRESENTATION_ROADMAP.md)
now records the remaining stages, completion checks and an estimated 10–14 focused
working days: extraction/segmentation, indexing/model integration, the research
website, end-to-end evaluation, the report/slides and demo rehearsal.

The first proposed milestone is a vertical slice using one case from each of the
three categories, through search, original-page evidence, predicted roles and
export. No backend, website, model or dataset was changed during this planning
update. Documentation links were checked.

## 11. Application implementation, 26–27 November 2026

Completed corpus extraction and exact-offset validation for all 55 documents:
1,254 pages and 3,360 passages. All source PDF hashes were checked. Representative
original pages/headnote boundaries were visually inspected; a repeat corpus build
reproduced the same artifacts. Ten ingestion tests passed. Extraction quality
flags and original text are preserved; integrity is not a claim of perfect OCR.

Built the evidence API/index, caching role_v2 labels for 2,601 judgment-body
passages. Statutes and 352 report-material passages receive no invented court-role
label. Registry/model/frozen code checks precede model loading. The first vanilla
interface remains preserved as prototype history.

After the user's explicit stack preference, implemented React/Tailwind in `web/`,
Express/Helmet in `server/`, and MongoDB workspace persistence. The immutable
Python evidence service and FTS5 search index remain behind Express. Website
corrections overlay original predictions without rewriting them. The stateless
PDF/HTML renderer accepts IDs/roles and resolves quotation text from the corpus;
clients cannot supply invented evidence text.

MongoDB rejected WiredTiger files on the project's NTFS mount. The launcher now
uses the dedicated Linux path `/home/arjun/.local/share/bharat-legal-ai/mongodb`;
its measured initial store was about 201 MiB with cache capped at 0.25 GiB.
No system service was changed. Model/data/cache files stay on the project drive.
See `docs/RUN_AND_TEST.md` for data-path and backup details.

The final integration audit passed 45 Python tests and 8 Node tests, including
real MongoDB/Python export/persistence checks with no skips. Existing ML artifacts
and retrieval locks remained unchanged. No new classifier fitting or BUILD test
prediction recomputation occurred during artifact verification.

### Retrieval protocol and transport regression

Created 30 source-checked known-target questions (10 per category), assigning 15
to development and 15 to evaluation before requesting API rankings. Ranking was
frozen after development. Original development Hit@5/MRR@5 was 1.000/0.900;
evaluation was 0.933333/0.822222 (14/15 hits), including one housing miss. Saved
reports and `experiments/retrieval_v1/ranking_lock.json` preserve the protocol.

The later Express migration regression reused those same queries; all top cases
and passage IDs matched exactly. It is recorded separately at
`reports/retrieval/express_transport_regression_v1.json` and
`reports/application/transport_comparison.json`. It does not create a fresh
independent evaluation or justify tuning on the observed evaluation questions.

### Website checks and corrective iteration

Used the actual browser to search, open original source page 7, review and clear
a predicted role, open the original PDF tab, compare Pioneer Urban and Ireo Grace,
save three source passages, write demonstration notes, reload and export a PDF.
The two-page export was downloaded from the React website and both pages were
rendered/visually inspected. It is retained at
`output/demo/consumer-research-packet.pdf` with HTML and extracted text companions.

A separate frontend review found and fixed an autosave navigation race, false
saved status from older responses, an in-flight search clearing spinner, stale
library/comparison errors and comparison truncation hiding respondent arguments
or ratio passages. `web/src/packetStore.js` now preserves the draft/serialized save
queue across route changes. Three focused queue tests passed. Comparison previews
retain both underlying role groups and label each passage explicitly.

The browser screenshot service failed during initial checks; no old prototype
image was represented as the replacement UI. It recovered after the user's later
continuation. Current captures and final visual review are recorded in the phase
log rather than silently treating the earlier failure as a completed screenshot.

### College requirements and handoff

Read the user's AmityOnlineClasses archive and audited the genuine guidelines
and supplied DOCX template. The required report is 15,000–20,000 words with a
500–1,000-word abstract and a PDF below 2 MB, substantially longer than a generic
project draft. `docs/COLLEGE_REQUIREMENTS.md` records exact source locations.
The report builder reuses the official template and keeps unknown identities,
guide details and signatures unfilled. No plagiarism clearance, external guide
approval or submission is fabricated. Final report/deck QA is tracked separately.

## 12. Scenario-search clarification and repository structure (27 November 2026)

The user supplied student details and permission to use the professor's LinkedIn
profile for guide credentials. `PROJECT FORMAT.docx` was checked against the
previously audited report template and is byte-identical. The verified guide is
Dr. Tanupreet Sabharwal, Associate Professor. Public-source evidence is in
`GUIDE_PROFILE_SOURCES.md`; private enrollment details and personalized exports
remain outside the public repository. Signatures and an actual accepted CV still
require authentic material.

Moved the current React/Tailwind code to `Website/frontend/` and Express/Helmet
code to `Website/backend/`, as explicitly requested. Updated npm workspaces and
launch/build/test paths. Frozen model and keyword ranking code are preserved.
Prepared the new `arjsr33/LegalAI` Git remote; the publication receipt records the
actual remote write result. Local preparation is not proof of a successful push.

The user correctly observed that the earlier search was lexical. The trained
role_v2 classifies passage roles; it was never trained to answer personal legal
scenarios. Added a separate CPU semantic search using the publisher-pretrained
all-MiniLM-L6-v2 encoder and a local vector index. This is inference/indexing over
the reference corpus, not a new supervised legal-answer training run. Original
keyword evaluation reports and BUILD reports retain their original scope.

The user supplied a kettle failure/warranty timing scenario. It is retained as a
functional example, not an expert-labelled benchmark. `KETTLE_SCENARIO.md` is a
manually authored research comparison of original Indochem/Maruti passages and
statutory issues; it is not represented as a generated model answer or an outcome
prediction. See `SCENARIO_SEARCH.md` and new application receipts for measured
checks and the remaining semantic coverage limitations.

## 13. Original LLM requirement restored (27 November 2026)

The user clarified that actual explanatory LLM responses were part of the original
Qwen intention. Added local Qwen3.5-2B/llama.cpp setup, a source-grounded streaming
answer path and React explanation view; preserved existing role model, semantic
retrieval, BM25 and frozen evaluations. The first full development draft failed
manual legal/source fidelity checks despite valid citation identifiers. Its errors,
latency and the corrective revision are documented honestly in GROUNDED_LLM.md;
no new answer-accuracy score or Qwen training claim is made.

Downloaded 77 public Supreme Court metadata objects (48.6 MB), verified all hashes,
and produced a 600-row unreviewed discovery queue from 43,594 records. No large
judgment archives were downloaded or silently added to the frozen corpus.

The personalized pre-Qwen report has passed visual/package QA: 86 pages,
18,193 words, 731-word abstract, PDF 1,813,338 bytes. It is preserved privately
under .local/report_snapshots/pre_qwen and is not represented as documenting the
later LLM-equipped system until a measured addendum is prepared. Git source
publication is prepared/authenticated but awaiting final application checks.

The user subsequently requested preliminary legal guidance alongside research.
Updated the accepted scope accordingly; do not reimpose the old classifier-only
or explanation-free product boundary. Guidance remains evidence-linked,
conditional and clearly AI-generated. Public hosting was discussed separately:
Qwen remains outside ordinary free Vercel functions, with hosted inference,
persistent self-hosting or a temporary secured laptop connection as options.
No provider, payment, external model transmission or public deployment occurred.

### Existing VPS clarified; remote access deferred

The user has Ubuntu 26.04 LTS on an existing Hostinger KVM 2 VPS with 100 GB
storage, then explicitly deferred SSH/server access. Checked Hostinger's official
specification (2 vCPU, 8 GB RAM, 100 GB NVMe). Recorded a CPU-inference-first plan
that needs no LLM API or GPU credits, subject to actual memory/latency and answer
quality checks. No remote connection, credentials request, server mutation or
purchase was made. A read-only independent review confirmed the measured local
2B evidence: approximately 1.9 GiB RSS and 219.50–264.25 seconds for full drafts.
Both drafts failed quality review; the second was withheld for missing citations.
The 4B candidate and structured protocol remain proposed rather than validated.

## 14. Vercel / Hostinger / Cloudflare continuation (27 November 2026)

The user supplied an SSH login and selected Vercel for frontend delivery to keep
static website traffic off the VPS, with Cloudflare at the public endpoints.
Read-only inspection found Ubuntu 26.04.1 LTS, two exposed AMD EPYC 9355P cores
with AVX2/AVX-512, 7.7 GiB RAM (7.2 initially available), about 94 GB free disk,
and no existing application listeners. Docker exists but the account cannot
access its daemon; passwordless sudo is unavailable. No SSH/firewall/DNS settings
were changed.

Downloaded and checksum-verified the separate 4B Q4_K_M candidate and official
llama.cpp CPU runtime into a private benchmark directory on the VPS. The missing
Ubuntu libgomp package was downloaded using apt's repository metadata and extracted
privately, with its own provenance; no system package was installed. Startup took
3.78 seconds. A 103/26-token synthetic probe took 4.13 seconds and does not measure
legal reasoning. RSS was about 4.3 GiB including mapped model weights; the memory
receipt explains why this must not be confused with anonymous reserved RAM.

Preserved three real, exact-question development requests, original excerpts,
exact payload bytes, hashes, model identity, complete stream chunks and timings.
V3/v4 (67.90/70.77 seconds) over-abstained instead of comparing analogous cases.
The observations-first v5 candidate (119.02 seconds) produced comparisons but
altered a quotation and still confused supplier conduct, warranty and filing
conditions. It was withheld. No answer-accuracy score or successful legal-guidance
claim is made. Stopped only the verified private benchmark PID and retained the
installed weights; production/default model and protocol were not promoted.

Implemented strict JSON structure/source-ID/whitespace-normalized literal-quote
checks before rendering prose. Titles, pages and statutory anchors come from
stored metadata. Outside/insufficient results use fixed fallback messages. Raw
JSON and incomplete output are not shown as completed answers. Independent code
review caught an EOF-without-completion bug and a stale question-only frontend
cache; both were corrected with regression checks. Model alias/manifest, prompt,
schema, protocol and evidence now govern the bounded backend cache. Keepalives
every 15 seconds and unbuffered gateway headers address silent prefill behind
Cloudflare; public end-to-end streaming is still unverified.

Prepared separate frontend API URLs for JSON, PDFs, streams and exports, Vercel
SPA configuration, a private session setup helper, exact-origin credentialed CORS,
8-hour HttpOnly/Secure/SameSite=Lax sessions, login throttling and protected source
and workspace routes. The public mode is a shared demonstration, not isolated
client accounts. Sibling custom-domain frontend/API names are required for the
chosen same-site cookie behavior; the default Vercel hostname is not asserted to
work with an unrelated API domain. The domain/DNS choice is pending the user.

Prepared independent systemd user units, a verified MongoDB 9.0.4 Ubuntu 26.04
download helper, private environment instructions and a Caddy fragment. Reviewed
and uploaded only `deploy/vps/admin-dependencies.sh` to the new application
directory. Its remote SHA-256 matches
`4161f99d09bc3e8af63974ae943b2ff5cf6ade23f277bd8ad8f9c21ed05eec7e`.
The user was asked to execute it in their existing SSH terminal; it installs
Node/npm, Python venv support, libgomp and PDF tools, without starting the app.
It does not change SSH, firewall or DNS. No password is requested in chat.

The revision passed 98 Python, 20 Express/gateway and seven frontend checks.
The gateway run includes both isolated real MongoDB/Python checks with zero
skips; an earlier attempt while dependencies were stopped was not counted as
passing. Production build and frozen-model verification also passed. Browser
inspection reloaded the current frontend, confirmed the 55-source library and
existing three saved passages. Public HTTPS login and integrated VPS stack tests
remain pending. The pre-Qwen academic artifacts remain preserved historical
snapshots; they are not silently relabelled as covering this unfinished extension.
