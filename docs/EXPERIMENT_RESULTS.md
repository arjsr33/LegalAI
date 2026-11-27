# Completed role-classifier experiments: v1 to v2

Completed on 25 November 2026. The bounded CPU training round is complete. The promoted artifact is a rhetorical-role classifier, and the website remains a separate project stage. The original official test was already inspected after v1; all v2 numbers on that test are exploratory.

## Result and selected configuration

The selected model is **balanced LinearSVC, C=1, with words + neighbouring text + structural features**, followed by train-derived sequence decoding with transition weight **0.15** and score temperature **0.5**.

| Assessment | V1 macro-F1 | V2 macro-F1 | Interpretation |
| --- | ---: | ---: | --- |
| Official dev | 0.438545 | 0.564606 | Used to choose candidate/settings |
| Mean training grouped-CV folds | 0.414367 | 0.549842 | Internal robustness check |
| Reused official test | 0.498194 | 0.650180 | Exploratory; not a new independent final test |

V2 dev accuracy is 0.774394. Reused-test accuracy is 0.802549, and reused-test weighted-F1 is 0.798049. These are different metrics and must not be relabelled as one universal accuracy claim.

![Comparison of reported metrics](../reports/role_v2/figures/metrics_comparison.png)

## 1. Data and protocol

- Raw BUILD: 247/30/50 train/dev/test judgment records; revision `fc6664bae469e6c47acf253704622d593dc7465e`.
- Prepared train: 242 retained records and 28,010 labelled spans. Two retained records, source indices 69 and 225, have no labelled spans; **240 judgments actually contribute training rows and CV groups**.
- Dev: 30 judgments/2,890 labelled spans. Test: 50 judgments/4,158 labelled spans.
- The three duplicate training groups, one dev text/offset mismatch and conflicting duplicate dev interval remain documented in [PROJECT_STATE.md](PROJECT_STATE.md). Raw files are unchanged.
- Features and parameters use training data. Candidate/decoder selection uses dev. Whole training judgments stay together in grouped CV; vocabulary and transitions are refitted inside each fold.
- Classification is evaluated on the supplied gold spans. It does not measure automatic PDF extraction, sentence splitting, source highlighting or end-to-end legal research.
- The separate 52 consumer judgments and three statutes are retrieval/reference material, not an already labelled consumer evaluation set.

The [predeclared plan](../experiments/role_v2_plan.json) limited the round to six screening fits, seven refinement fits and six CV fits: **19 new classifier fits**. Decoder selection evaluated nine nonzero settings plus one zero-weight reference. The event log contains 13 `candidate_fit` and six `cv_fit` events, with every stage completed. No larger search was silently added.

## 2. All 13 full-training classifier comparisons

Scores below are on the same official development rows, before sequence decoding. All 13 reports record convergence and an empty warning list. Classifier fit time excludes feature extraction and other pipeline work.

| Candidate | Dev macro-F1 | Dev accuracy | Fit seconds | Saved bytes |
| --- | ---: | ---: | ---: | ---: |
| `svc__words__c1__ordinary` | 0.438545 | 0.576817 | 3.163 | 5,602,395 |
| `svc__words_structure__c1__ordinary` | 0.533768 | 0.725606 | 3.451 | 5,606,747 |
| `svc__words_context__c1__ordinary` | 0.470583 | 0.639792 | 5.494 | 11,181,817 |
| `svc__words_context_structure__c1__ordinary` | 0.541591 | 0.752941 | 5.610 | 11,186,163 |
| `svc__words_char_structure__c1__ordinary` | 0.537116 | 0.726298 | 11.193 | 10,977,504 |
| `svc__words_char_context_structure__c1__ordinary` | 0.536919 | 0.748443 | 13.424 | 16,556,936 |
| `svc__words_context_structure__c1__balanced` | 0.556881 | 0.736678 | 7.072 | 11,186,263 |
| `svc__words_context_structure__c0.25__ordinary` | 0.513919 | 0.753979 | 3.202 | 11,186,243 |
| `svc__words_context_structure__c4__ordinary` | 0.522163 | 0.735294 | 14.058 | 11,186,243 |
| `svc__words_char_structure__c1__balanced` | 0.527673 | 0.705882 | 14.888 | 10,977,604 |
| `svc__words_char_structure__c0.25__ordinary` | 0.511457 | 0.737716 | 6.006 | 10,977,584 |
| `svc__words_char_structure__c4__ordinary` | 0.526121 | 0.701038 | 30.984 | 10,977,584 |
| `logistic__words_context_structure__c1__ordinary` | 0.495724 | 0.746713 | 34.348 | 7,024,744 |

The strongest initial families were words/context/structure and words/characters/structure. Refinement selected balanced words/context/structure at C=1. Character features and logistic regression were tested, but neither produced the highest dev macro-F1. Class balancing helped this feature family even though the balanced word-only v1 candidate had not won. These are interactions observed in this round, not universal rules about classifiers.

Source: candidate JSON files under `reports/role_v2/candidates/` and [refinement_plan.json](../reports/role_v2/refinement_plan.json).

## 3. All 10 decoder comparisons

These settings use the best development-selected classifier. Transition estimates come from training labels; prediction never receives neighbouring gold roles. A zero transition weight is the independent-classifier reference.

| Transition weight | Temperature | Dev macro-F1 | Dev accuracy | Dev weighted-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 1.0 | 0.556881 | 0.736678 | 0.727810 |
| 0.15 | 0.5 | 0.564606 | 0.774394 | 0.757947 |
| 0.15 | 1.0 | 0.549678 | 0.774394 | 0.753473 |
| 0.15 | 2.0 | 0.506285 | 0.778201 | 0.748071 |
| 0.35 | 0.5 | 0.546653 | 0.776817 | 0.754818 |
| 0.35 | 1.0 | 0.484430 | 0.777163 | 0.742256 |
| 0.35 | 2.0 | 0.472926 | 0.778893 | 0.737738 |
| 0.60 | 0.5 | 0.506285 | 0.778201 | 0.748071 |
| 0.60 | 1.0 | 0.476481 | 0.779931 | 0.739008 |
| 0.60 | 2.0 | 0.422189 | 0.767820 | 0.711816 |

The selected setting is weight 0.15/temperature 0.5. Stronger transition preference did not improve macro-F1 automatically; some settings increased accuracy while reducing macro-F1. Source: [decoder_selection.json](../reports/role_v2/decoder_selection.json).

## 4. Judgment-grouped robustness check

Three fixed StratifiedGroupKFold splits use seed 42. This is internal robustness evidence on the training collection after dev-based settings selection. It is not nested cross-validation or an independent final test. Every labelled training row receives one out-of-fold prediction.

| Fold | Train judgments with rows | Validation judgments with rows | V1 macro-F1 | V2 macro-F1 | Gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 163 | 77 | 0.415832 | 0.556454 | +0.140623 |
| 2 | 158 | 82 | 0.419592 | 0.549828 | +0.130236 |
| 3 | 159 | 81 | 0.407676 | 0.543243 | +0.135567 |

Mean fold macro-F1: 0.414367 to 0.549842. Pooled out-of-fold macro-F1: 0.414685 to 0.550146. A mean of fold scores and a score computed from pooled predictions are different summaries.

All six CV fits have empty warning lists. Completed fold reports and prediction arrays are saved with configuration/data-feature fingerprints and prediction hashes so a verified resume reuses completed work. Source: [grouped_cv.json](../reports/role_v2/grouped_cv.json) and `reports/role_v2/cv_folds/`.

## 5. Why the candidate was promoted

| Predeclared check | Observed result |
| --- | --- |
| Dev macro-F1 gain at least 0.01 | +0.126061: passed |
| At least two positive CV fold gains | Three of three: passed |
| Positive mean CV gain | Passed |
| No important-role OOF F1 drop over 0.10 where support is at least 100 | No flagged roles: passed |
| Test used for selection | False |

The important roles checked by this gate are FAC, ANALYSIS, ARG_PETITIONER, ARG_RESPONDENT, RATIO and RPC. The gate does not establish that every role improved or that rare roles are reliable. The model was frozen before the reused-test comparison. Source: [selection.json](../reports/role_v2/selection.json).

## 6. Exploratory reused-test comparison

The official test had already been seen after v1. V2 was frozen before this diagnostic comparison, but the original test does not become fresh again. Do not describe these results as a new unbiased final benchmark or as validated accuracy on consumer disputes.

| Role | V1 F1 | V2 F1 | Support |
| --- | ---: | ---: | ---: |
| `ANALYSIS` | 0.632142 | 0.813266 | 1256 |
| `ARG_PETITIONER` | 0.421622 | 0.543735 | 253 |
| `ARG_RESPONDENT` | 0.358209 | 0.419580 | 82 |
| `FAC` | 0.617989 | 0.854178 | 933 |
| `ISSUE` | 0.649351 | 0.789474 | 43 |
| `NONE` | 0.776573 | 0.836820 | 250 |
| `PREAMBLE` | 0.733189 | 0.934081 | 723 |
| `PRE_NOT_RELIED` | 0.000000 | 0.000000 | 1 |
| `PRE_RELIED` | 0.401544 | 0.456522 | 141 |
| `RATIO` | 0.140127 | 0.581197 | 131 |
| `RLC` | 0.412214 | 0.654321 | 87 |
| `RPC` | 0.776860 | 0.854881 | 197 |
| `STA` | 0.556701 | 0.714286 | 61 |

![Per-role F1 on the reused official test](../reports/role_v2/figures/per_role_test_f1.png)

Argument recognition remains weaker than facts, preambles or present-court rulings. PRE_NOT_RELIED has only one test example and F1 0.0; its dev F1 is also 0.0 on 12 examples after decoding. The system must not silently hide source passages based on these predictions. Source: [exploratory_test_results.json](../reports/role_v2/exploratory_test_results.json), which includes the full classification report and confusion matrix.

## 7. Saved artifact and measured resource observations

- Registry: [models/current_model.json](../models/current_model.json) is the deployment entry point.
- Model: [role_classifier.joblib](../models/role_v2/role_classifier.joblib), **11,186,273 bytes**.
- Model SHA-256: `ff6e99faa4b07b32afe1ebab0d702b8856a6067fd70e76349a2256a593564012`.
- Selection report SHA-256: `18fbef9aee943ced4d625adf55cb66089faf91df2f458de8c698e69c87215a91`.
- Exploratory report SHA-256: `0a2eec48171ffdbd9dbc5d682539e9cb890f0a0bf56b0dff80036edcfeb065a4`.
- The selection report records package versions, plan hash, source hashes and code hashes. V1 remains separately preserved.
- Sum of the 13 full-training estimator fit times: **152.895 seconds**. This excludes feature creation, evaluation, CV and between-stage work.
- Largest candidate-report process high-water RSS: **714.94 MiB** on this Linux measurement. It is cumulative process peak, not isolated model size or a website memory guarantee.
- Recorded prediction time for 4,158 already prepared test records: **1.171 seconds**. It excludes PDF extraction, sentence segmentation, record construction, model loading and website work.

The [saved-model verification](../reports/role_v2/artifact_checks.json) passed, reproduced the selected dev metrics and confirmed unlabelled `predict_spans` agreement. It fitted no models and recomputed no test predictions. A recorded check measured model loading at 0.529 seconds and a warm median of 0.032807 seconds across five predictions of a 96-passage document; those timings exclude PDF parsing, segmentation, retrieval, web serving and network time. Repeated checks can vary.

The current classifier runs without Qwen, a generative API, a GPU or new hardware. Its learned artifact is about 11 MB. These observations support continuing the local research-desk implementation on the existing laptop; they do not benchmark a future full website or an 8B language model.

## 8. Correctness checks and operational fixes

The training session completed **25 passing unit tests**, with this suite command:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

| Suite | Tests | Coverage |
| --- | ---: | --- |
| `test_role_features.py` | 8 | Sorted source order, annotation/document boundaries, repeated intervals, exclusion of gold-label features, empty channels, finite sparse features/round trips, neighbour limits, invalid overlap/text rejection |
| `test_role_sequence.py` | 10 | Smoothed counts, duplicate handling, provenance, decoder correctness against exhaustive search, zero-weight equivalence, sequence boundaries, singleton/empty input, no gold-label inference, invalid inputs |
| `test_role_model.py` | 1 | Saved model accepts unlabelled spans and preserves supplied output order |
| `test_experiment_safety.py` | 6 | Changed plan/code/source/model rejected before test loading, safe fixture boundary and prevention of exploratory-report overwrite |

The operational issues found and addressed were:

- Unsorted alternate dev annotations and a conflicting repeated interval: context is grouped by split/document/annotation, sorted and collapsed by interval; predictions are broadcast to unchanged official rows.
- Preparation timestamps changing without data changes: verify semantic source/split hashes while preserving frozen snapshots and original v1 model/results.
- Interrupted CV potentially repeating fits: save and verify completed fold reports/predictions for reuse.
- A frozen model being tested with changed code/plan/data: validate frozen provenance before loading test inputs.

These checks establish properties of this implementation; they do not certify legal analysis or real-world generalisation.

## 9. Reproduce, inspect and continue

Use [models/current_model.json](../models/current_model.json) for the current artifact and the full instructions in [TRAINING_GUIDE.md](TRAINING_GUIDE.md). To recheck the saved run without fitting or retesting, use `.venv/bin/python scripts/verify_training_run.py`. It refreshes the verification/timing report. The executed training protocol was:

```bash
cd '/mnt/D4BCAF0CBCAEE866/Programming Self Study/AmityProjectLegal'
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py screen
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py refine
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py decode
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py cv
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py freeze
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py exploratory-test
```

Do not rerun the completed-test command or delete reports to force another comparison. Candidate/fold stages reuse verified artifacts; the completed exploratory stage deliberately refuses overwrite. An intentional new research round needs a new documented experiment version, not edits to this frozen round.

No further training or additional hardware is required to finish this bounded round. The next data needed for stronger product claims is a genuinely fresh, independently reviewed consumer-domain role/relevance evaluation set, reserved before model selection. That is a future evaluation task, not a missing step in the completed v2 round. Website extraction, sentence segmentation, retrieval, citation resolution, comparison/export and usability still require implementation and evaluation.
