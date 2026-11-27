# Bharat Legal AI: project state

Snapshot date: 27 November 2026. The role_v2 CPU training round and local
application implementation are complete. React/Tailwind, Express/Helmet, MongoDB
and the Python evidence service are connected. Report/presentation finalization
and authentic university submission items are tracked in
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). Start at
[RUN_AND_TEST.md](RUN_AND_TEST.md); measured results come from saved JSON reports.

## 1. Accepted product

**Indian Consumer Dispute Research Desk** is a local research website for comparing evidence in selected Indian Supreme Court judgments. It covers:

- Housing, including builder delays, possession, refunds and related jurisdiction questions.
- Defective goods and warranties.
- Insurance claim disputes.

The intended workflow is to search an issue, inspect original passages, pin relevant cases, compare their facts/arguments/reasoning/orders, write research notes and export a source-linked research packet. Predicted sentence roles help organise the passages. The source judgment remains the evidence.

This is a three-week student project with a bounded collection. It does not provide comprehensive pan-India coverage, automatically current law, legal entitlement decisions or predictions of court outcomes. Fine-tuning an 8B language model is outside the committed scope.

## 2. What exists

| Item | State at this snapshot |
| --- | --- |
| Reference judgments and statutes | Downloaded, with manifests and integrity checks |
| Supervised rhetorical-role data | Downloaded; publisher checksums verified |
| Prepared training/dev/test rows | Created with recorded cleaning decisions |
| First CPU classifier | Trained and saved as baseline v1 |
| Initial validation and test reports | Saved and inspected |
| V1 preservation snapshot | Six artifacts copied and hashed |
| V2 feature/context/sequence implementation | Implemented and hardened; 25 unit tests passed |
| Additional model experiments | Completed: 19 classifier fits and 10 decoder settings |
| Final model selection | Promoted role_v2; registry at `models/current_model.json` |
| Consumer-domain role evaluation | Pending |
| Search, comparison website and export | Implemented; real browser workflow and API/export checks passed |
| User workflow evaluation and final project report | Developer workflow checks passed; independent user study pending; Amity-format technical draft being finalized |

The authoritative machine-readable inventory is [data/dataset_inventory.json](../data/dataset_inventory.json). It reports 52 judgments and three statute reference PDFs. These files are separate from the supervised BUILD training dataset.

## 3. Target computer

The computer inspected earlier in this project has an Intel Core i5-6200U, two cores/four threads, AVX2, approximately 16 GB system RAM, Intel HD Graphics 520 and an AMD Radeon R5 M330 with 2 GB VRAM. About 6.4 GiB RAM was available at that particular check; that is a changing observation, not a permanent memory budget.

The classifier uses the CPU and sparse text features. Neither GPU is required. Training records include measured durations for their particular runs, but those values do not guarantee website latency or the speed of later experiments.

## 4. Reference collection and provenance

| Collection | PDFs | Pages | Bytes | Manifest |
| --- | ---: | ---: | ---: | --- |
| Housing | 18 | 589 | 6,022,035 | [Housing manifest](../data/raw/consumer_cases/housing/manifest.json) |
| Goods/warranty | 14 | 194 | 5,661,592 | [Goods/warranty manifest](../data/raw/consumer_cases/goods_warranty/source_manifest.json) |
| Insurance | 20 | 368 | 6,520,937 | [Insurance manifest](../data/raw/consumer_cases/insurance/source_manifest.json) |
| Statutes | 3 | 103 | 1,304,311 | [Statutes manifest](../data/raw/statutes/manifest.json) |

The judgment manifests record official Supreme Court/API or Supreme Court Reports provenance, download locations, dates, file hashes and source-specific terms information. Preserve those records when extracting text or generating excerpts. Do not flatten all source terms into a blanket licence assertion. These reference cases do not come with expert sentence-role, query-relevance or outcome labels.

The three statutes have different version status:

| Reference | What the saved file establishes | Coverage limit |
| --- | --- | --- |
| Consumer Protection Act 2019 | India Code PDF printed as on 1 September 2026 | No guarantee about later changes or complete commencement/state-rule coverage |
| RERA 2016 | Original Gazette enactment hosted by Maharashtra Housing Department | Not a verified consolidated current version |
| Consumer Protection Act 1986 | Historical reference PDF hosted by Haryana's Food, Civil Supplies and Consumer Affairs Department | No verified consolidation date; not presented as current law |

A website upload date is not an amendment-coverage date. A provision cited in an older judgment must not automatically be described as the law applicable today.

## 5. BUILD training source and preparation

Source: `opennyaiorg/InRhetoricalRoles`, revision `fc6664bae469e6c47acf253704622d593dc7465e`.

- [Source manifest](../data/raw/build/source_manifest.json)
- [Preserved publisher README](../data/raw/build/publisher_README.md)
- [Preparation report](../data/processed/build/preparation_report.json)
- [Original authors' dataset page](https://legal-nlp-ekstep.github.io/Competitions/Rhetorical-Role/)
- [Publisher repository](https://huggingface.co/datasets/opennyaiorg/InRhetoricalRoles)

The original authors' page states CC BY-SA 4.0; the preserved Hugging Face metadata says Apache 2.0. Both statements and the discrepancy are retained. Access and checksum verification do not settle redistribution terms. Do not silently treat the more permissive metadata tag as overriding the original terms.

### Raw and prepared splits

| Split | Raw judgments | Raw labelled spans | Prepared judgments | Prepared labelled spans |
| --- | ---: | ---: | ---: | ---: |
| Train | 247 | 28,986 | 242 | 28,010 |
| Dev | 30 | 2,890 | 30 | 2,890 |
| Test | 50 | 4,158 | 50 | 4,158 |
| Total | 327 | 36,034 | 322 | 35,058 |

The raw files remain unchanged. The preparation script checks raw SHA-256 values against the source manifest before producing JSONL rows. Of the 242 retained training records, 240 contribute labelled rows. Retained indices 69 and 225 have no labelled spans. Thus the CV folds cover 240 judgment groups while the preparation metadata still correctly records 242 retained records. See [data_audit.json](../reports/role_v2/data_audit.json).

### Recorded quality decisions

Three exact-text duplicate groups occur within training. Source indices are zero-based:

| Source indices | Action |
| --- | --- |
| 93, 224 | Identical annotation values; retain 93 and exclude 224 |
| 124, 207 | Conflicting annotation versions; exclude both |
| 186, 232 | Conflicting annotation versions; exclude both |

Five training documents and 976 labelled spans are excluded. No replacement labels were invented.

One development annotation, `dev:4:1:10`, has a text/offset mismatch: offsets 8338:8936 select 598 characters, while its annotation text has 573 characters and is a prefix of that source slice. Classification consistently uses annotation `value.text`. Offsets and the mismatch flag are preserved. This record needs attention before an exact source-highlighting feature uses those offsets.

A later audit also found that development document 4 has two supplied annotation versions. Annotation 0 contains 86 labelled rows. Annotation 1 contains 11 rows but only 10 unique source intervals, and its rows are not ordered by source position. In annotation 1, rows `dev:4:1:4` and `dev:4:1:7` share offsets 7443:7603 and the same text, but have conflicting `ANALYSIS` and `STA` labels. These additional findings are not enumerated in the original preparation report.

V2 preserves both annotation versions and all official scoring rows. Context and decoding are grouped by split, document and annotation version, sorted by offsets, and built over unique intervals. A prediction for a repeated interval is broadcast back to its original scoring rows. It cannot satisfy both conflicting labels at once; the project does not invent a consensus label to improve its score. Neighbour context must not cross between annotation versions or between judgments.

Exact and whitespace-normalised judgment-text comparisons found no cross-split matches. That check does not rule out near-duplicate judgments, related litigation or other forms of overlap.

### Role labels

| Label | Meaning used in the project |
| --- | --- |
| `PREAMBLE` | Case/court introductory material |
| `FAC` | Facts |
| `ISSUE` | Issue for determination |
| `ARG_PETITIONER` | Petitioner's arguments |
| `ARG_RESPONDENT` | Respondent's arguments |
| `ANALYSIS` | Court's analysis |
| `STA` | Statutory discussion/text |
| `PRE_RELIED` | Precedent relied upon |
| `PRE_NOT_RELIED` | Precedent not relied upon |
| `RATIO` | Ratio/main reason for the decision |
| `RLC` | Ruling by the lower court |
| `RPC` | Ruling by the present court |
| `NONE` | Other/unassigned role |

These are sentence/span roles, not case outcomes or legal-risk categories. Their distinction matters: an argument, lower-court decision and present-court ruling can say different things in the same judgment.

## 6. Baseline v1: actual completed experiment

The implementation is [scripts/train_baseline.py](../scripts/train_baseline.py). V1 classifies each annotation's text independently. It does not yet use neighbouring sentences, sequence decoding, embeddings, a language model or consumer-specific training labels.

Its TF-IDF vectoriser uses word unigrams/bigrams, a maximum of 40,000 features, `min_df=2`, sublinear term frequency and float32 values. Vocabulary and IDF are fitted on training rows only. The saved vocabulary contains 40,000 features.

Two LinearSVC candidates were actually compared. Logistic regression exists as an optional CLI comparison, but it is not an executed v1 result.

| Candidate | Dev macro-F1 | Dev weighted-F1 | Dev accuracy |
| --- | ---: | ---: | ---: |
| Majority-class baseline | 0.039136 | 0.173581 | 0.341176 |
| Ordinary LinearSVC | **0.438545** | 0.560703 | 0.576817 |
| Balanced LinearSVC | 0.434848 | 0.544715 | 0.539792 |

The selected model is `linear_svc_ordinary`, selected by **dev macro-F1**. The small difference between the two SVC candidates is an observed result, not a demonstrated statistically significant improvement.

The initial test evaluation used the selected model on 50 judgments/4,158 labelled spans:

| Metric | Initial v1 test result |
| --- | ---: |
| Macro-F1 across all 13 roles | 0.498194 |
| Weighted-F1 | 0.614862 |
| Accuracy | 0.625541 |

Representative per-role test results show the practical limits:

| Role | Test F1 | Test support |
| --- | ---: | ---: |
| Present-court ruling (`RPC`) | 0.776860 | 197 |
| Facts (`FAC`) | 0.617989 | 933 |
| Petitioner's argument | 0.421622 | 253 |
| Respondent's argument | 0.358209 | 82 |
| Ratio (`RATIO`) | 0.140127 | 131 |
| Precedent not relied upon | 0.000000 | 1 |

The last class has only one test example; its score cannot support a broad claim about that role. Large classes dominate accuracy and weighted-F1, which is why macro-F1 and the full per-class report are retained. These BUILD results do not establish performance on the separate consumer collection or prove that role-assisted search improves research.

### Saved artifacts and integrity snapshot

| File | Role |
| --- | --- |
| [role_classifier.joblib](../models/baseline/role_classifier.joblib) | Vectoriser plus selected classifier; 5,600,048 bytes |
| [validation_results.json](../reports/baseline/validation_results.json) | Candidate results, selection rule, parameters, dependency versions and preparation snapshot |
| [test_results.json](../reports/baseline/test_results.json) | Initial test evaluation and per-role confusion matrix |
| [requirements-ml.txt](../requirements-ml.txt) | Pinned CPU training dependencies |

SHA-256 values checked for this baseline snapshot:

```text
models/baseline/role_classifier.joblib
41911159c9a58fa8343519503d5ab1d56ac12c137dcf73a5903e3c2a80f1e2e4

reports/baseline/validation_results.json
75b8fc896a8165250f056e2d306834e61f1ceee30307ec4a87fef5f629ee35fb

reports/baseline/test_results.json
bc9954325086bf420393e1ceb85a93ca8d2352333fb22a8a3f81a2bb4a4937c4
```

The recorded package versions are scikit-learn 1.9.1, NumPy 2.5.5, SciPy 1.18.1 and joblib 1.6.0. The validation report's `test_evaluated: false` describes its creation before testing; the separate test report confirms that testing subsequently occurred.

Before v2 screening, six v1 artifacts were copied under [experiments/baseline_v1](../experiments/baseline_v1/snapshot_manifest.json): the model, both result reports, the preparation report, the baseline script and the pinned requirements. The manifest records original/snapshot paths, bytes and hashes. The hardened runner verifies every saved snapshot and the original v1 model/result files. It compares current preparation source hashes and split definitions against the frozen preparation while allowing a timestamp-only change. Raw/prepared bytes are checked as splits are loaded, and installed training versions must match the frozen requirements.

## 7. Evaluation status after inspecting test results

The official test results have now been inspected. Keep v1 and its original reports intact. Later comparisons on this same test split must be labelled **exploratory**, rather than a fresh untouched final evaluation.

Further model selection should use training/development data and a recorded experiment plan. Do not fit vocabulary, IDF, model parameters or thresholds on test rows. A new consumer-domain assessment needs independently reviewed role/relevance labels, a documented split and a frozen candidate before evaluation. The downloaded consumer cases do not already supply that gold standard.

## 8. Completed v2 round and current artifact

The current-model entry point is [models/current_model.json](../models/current_model.json). Load its registered artifact rather than defaulting to the historical baseline. The selected configuration is balanced LinearSVC, C=1, with word, neighbouring-text and structural features, followed by transition weight 0.15/temperature 0.5 decoding.

| Assessment | Baseline macro-F1 | V2 macro-F1 | Meaning |
| --- | ---: | ---: | --- |
| Official dev | 0.438545 | 0.564606 | Development selection |
| Mean training grouped-CV folds | 0.414367 | 0.549842 | Internal robustness check |
| Previously inspected official test | 0.498194 | 0.650180 | Exploratory reused-test comparison |

V2 dev accuracy is 0.774394. Exploratory reused-test accuracy is 0.802549 and weighted-F1 is 0.798049. These do not establish accuracy on the consumer collection or legal-answer correctness.

The predeclared [plan](../experiments/role_v2_plan.json) produced 13 full-training classifier fits and six judgment-grouped CV fits, plus nine nonzero decoder comparisons and a zero-weight reference. All three CV folds improved. The promotion gate passed, with no flagged important-role OOF F1 regression over 0.10. Model selection was frozen before the reused-test comparison, and that test was not used for selection.

The full 13-candidate table, all 10 decoder settings, fold scores, role-level results and resource observations are in [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md).

### Current files

- [role_classifier.joblib](../models/role_v2/role_classifier.joblib): **11,186,273 bytes**.
- SHA-256: `ff6e99faa4b07b32afe1ebab0d702b8856a6067fd70e76349a2256a593564012`.
- [selection.json](../reports/role_v2/selection.json): frozen configuration, gate decision, model/code/plan/source hashes.
- [exploratory_test_results.json](../reports/role_v2/exploratory_test_results.json): explicitly reused-test results.
- [artifact_checks.json](../reports/role_v2/artifact_checks.json): saved-model/dev reproduction, input API and integrity checks passed; no new model fits or test predictions recomputed by verification.
- [data_audit.json](../reports/role_v2/data_audit.json): contributing judgments, annotation sequences and retained source issues.

Twenty-five unit tests passed. The saved-model verifier reproduced the selected dev metrics and confirmed that unlabelled `predict_spans` input agrees with the record API. One recorded check measured a warm median of 0.032807 seconds for a 96-passage document over five calls, excluding PDF parsing, segmentation, retrieval, web serving and network time. This is a measurement on supplied spans, not a website latency guarantee.

The implementation lives in [features.py](../bharat_legal_ai/features.py), [sequence.py](../bharat_legal_ai/sequence.py) and [model.py](../bharat_legal_ai/model.py). Completed candidate and CV fold reports/predictions are verified before reuse. Before reused-test input is loaded, frozen plan, code, source-provenance and model checks must pass. The completed exploratory report cannot be overwritten through the runner.

## 9. Current application and evaluation

Start the complete local application with `npm start`, then open
`http://127.0.0.1:3000/research`. No additional fitting, Qwen model or new hardware
is required. The launcher starts/reuses loopback services; see
[RUN_AND_TEST.md](RUN_AND_TEST.md).

| Component | Current implementation |
| --- | --- |
| Browser interface | React 19 / Tailwind CSS in `Website/frontend/`; scenario/keyword search, library, reader, comparison, packet and methods routes |
| Website API | Node.js / Express / Helmet in `Website/backend/`, port 3000 |
| Mutable research records | MongoDB, port 27018; notes, pinned quotations, reviewed labels and correction events |
| Evidence/model service | Python/FastAPI, port 8000; exact source pages and verified CPU classifier |
| Rebuildable evidence index | SQLite FTS5 at `data/app/research.db`; not the website write store |
| Corpus | 55 documents, 1,254 pages, 3,360 passages; 2,601 judgment-body role predictions |

The current website is the React implementation. The vanilla `frontend/` files
and Python-served prototype remain historical and local, excluded from the public
repository; their workspace data is preserved
but was not automatically imported into MongoDB. Current website writes leave
SQLite unchanged.

MongoDB WiredTiger failed on this run's NTFS project mount. Its dedicated runtime
store therefore lives on Linux storage at
`/home/arjun/.local/share/bharat-legal-ai/mongodb`, with a 0.25 GiB cache. Original
sources, models and package caches remain on the project drive. Preserve this
Mongo store in backups; it is outside the project directory.

Automated audit: [automated_checks.json](../reports/application/automated_checks.json)
records **45 Python tests and 8 Node gateway tests passed**, including isolated real
MongoDB/Python integration with no skipped live checks. A subsequent frontend
review fixed draft persistence during route changes, old-request save status,
search loading recovery, transient-error recovery and hidden respondent/ratio
passages in comparisons. Three focused queue tests passed; see
[frontend_checks.json](../reports/application/frontend_checks.json).

Retrieval ranking and 30 source-anchored queries were frozen before evaluation.
The original Python-API development check found targets in the top five for all
15 queries (MRR@5 0.900). Evaluation found 14 of 15 (MRR@5 0.822222); one housing
query missed. These are developer-curated known-target checks, not independent
expert relevance labels or legal-answer accuracy.

The later [Express regression](../reports/retrieval/express_transport_regression_v1.json)
reused all 30 already inspected queries without ranking changes. Every top case
and passage matched the original reports, as recorded in
[transport_comparison.json](../reports/application/transport_comparison.json).
Its median complete HTTP retrieval sequence took about 0.068 seconds for the
development pool and 0.059 seconds for evaluation on that run. Those descriptive
timings exclude browser rendering and user actions; the repeated run is not a new
independent assessment.

## 10. Presentation and remaining authentic evidence

The college audit in [COLLEGE_REQUIREMENTS.md](COLLEGE_REQUIREMENTS.md) specifies
15,000–20,000 report words, a 500–1,000-word abstract, the supplied Word template,
Times New Roman 12, double spacing, one-inch margins, running heads, APA 7 and a
PDF no larger than 2 MB. Report artifacts are under `output/report/`; an editable
12-slide presentation is under `output/presentation/`. See the phase tracker for
final render/visual-inspection status rather than assuming file presence means QA.

Independent consumer-domain role labels, expert relevance review and human
usability research have not been obtained. Student details and the verified guide
name/designation were supplied on 27 November. The actual guide resume,
signatures, a real plagiarism report, completed repository publication and all
written viva answers remain university submission work. No public website,
domain purchase or university upload has occurred.

## 11. User-directed revision, 27 November 2026

The website source now lives under `Website/frontend/` and `Website/backend/`.
Root `npm start` / `npm run build` continue to work. Python model/evidence code
and model artifacts remain at the repository root. The requested GitHub origin
is `https://github.com/arjsr33/LegalAI.git`; consult
`reports/application/github_publication.json` for whether publication actually
succeeded. A prepared local repository is not a published implementation.

The previous search was keyword BM25. The real trained role_v2 predicts passage
roles, not scenario answers. A separate pretrained MiniLM semantic mode now
addresses natural-language scenario retrieval without changing the frozen
keyword search or role classifier. [SCENARIO_SEARCH.md](SCENARIO_SEARCH.md)
records architecture, reproduction and limitations. The existing 14/15 known
case-target result describes keyword retrieval only. Semantic retrieval is not
an entitlement model or a reliable generator of legal opinions.

The user's concrete kettle example and the distinction between defect onset,
notice and service-visit timing are documented in
[KETTLE_SCENARIO.md](KETTLE_SCENARIO.md). The related cases are analogies; this
collection does not establish an exact Pigeon-kettle late-notice precedent.

Student details and verified guide identity have been supplied for local report
copies. `PROJECT FORMAT.docx` matches the earlier template byte-for-byte. Guide
name/designation sources are in [GUIDE_PROFILE_SOURCES.md](GUIDE_PROFILE_SOURCES.md).
The full accepted guide CV, real signatures, plagiarism clearance and actual
portal submission remain separate authentic requirements.

## 12. LLM and guidance scope revision (27 November 2026)

The user explicitly restored the original Qwen intention: explanations of a
scenario based on cases and law, rather than search results alone. They also
requested both legal research and preliminary, scenario-specific legal guidance.
The new local RAG extension is documented in GROUNDED_LLM.md. It can discuss
possible arguments/remedies and missing facts conditionally, but must identify
AI-generated guidance, uncertainty and material need for advocate review; it
must not claim professional representation, guaranteed outcomes or verified
current-law coverage.

The first Qwen development draft failed manual checks. Revised prompting,
source boundaries and mechanical citation/section checks are being evaluated.
The original BUILD/keyword metrics are not a measure of guidance accuracy.
LARGER_DATASETS.md records the completed metadata-first expansion work; candidates
are not new gold answer labels or already-ingested evidence. DEPLOYMENT.md records
why the Vercel web tier needs a separate reachable model/research backend.

The user subsequently supplied working SSH access and selected a split deployment:
React on Vercel, Express/Python/MongoDB/Qwen on the existing Hostinger VPS, with
Cloudflare in front of the public endpoints. Inspected Ubuntu 26.04.1 LTS:
two exposed AMD EPYC 9355P cores, 7.7 GiB RAM (7.2 available initially), 94 GB free
disk, no existing application ports. No passwordless sudo is available. No SSH
or firewall settings were changed.

Qwen 4B now exists in a separate private benchmark directory on that VPS, with
verified weights/runtime and a privately extracted Ubuntu libgomp dependency.
It started in 3.78 seconds and used about 4.3 GiB RSS including mapped weights.
Full development requests completed in roughly 68–71 seconds but returned
unhelpful insufficient-evidence fallbacks. A 119-second v5 candidate generated
comparisons but failed quotation and interpretation review and was withheld.
This is runtime feasibility, not accepted legal-answer quality. The private
benchmark process has been stopped and weights retained.
See [VPS_QWEN_BENCHMARK.md](VPS_QWEN_BENCHMARK.md).
The local default remains 2B; no candidate has been promoted as a verified adviser.

Implemented separate-origin frontend API URLs, session sign-in, exact-origin
credentialed CORS, protected reads/writes/PDFs/exports and source-frame permissions.
Structured answers validate source IDs and exact quotations before displaying
prose. A 15-second NDJSON keepalive covers idle model preparation, and model,
prompt, schema and source identity govern the backend cache. Neither structure
nor quotation matching establishes semantic or legal correctness.

Public deployment remains pending actual hostname/account configuration,
administrator-installed dependencies, private access setup and integrated HTTPS
checks. [VPS_SETUP.md](VPS_SETUP.md) and `deploy/vps/` contain reviewed component
services and setup instructions. Only the minimal dependency script has been
uploaded to the application directory so far; the user was asked to run it in
their SSH terminal, entering any sudo password there. No API/GPU credits were
purchased and no public listener or DNS record was created.

The split-hosting check receipt records 98 Python, 20 Express/gateway and seven
frontend tests passed, including isolated real MongoDB/Python integration;
production React build and frozen model verification passed. These software checks
do not turn the failed generated answers into a legal-quality result.
