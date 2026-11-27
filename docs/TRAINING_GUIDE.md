# Training guide: from BUILD annotations to a local role classifier

This guide explains the completed CPU baseline, the completed v2 experiment and use of the current saved model. The research website remains a separate implementation stage. Read [PROJECT_STATE.md](PROJECT_STATE.md) for current status, [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md) for every measured comparison and [WORK_LOG.md](WORK_LOG.md) for the execution history.

## Start in the actual project directory

The current workspace uses Bash and a project-local environment at `.venv/bin/python`. Its `pyvenv.cfg` records Python 3.14.4. From a new terminal:

```bash
cd '/mnt/D4BCAF0CBCAEE866/Programming Self Study/AmityProjectLegal'
.venv/bin/python --version
.venv/bin/python scripts/train_iterations.py --help
```

Use that interpreter explicitly; activating the environment is optional. The existing environment and pinned `requirements-ml.txt` are already present. For a separate fresh checkout with a matching Python interpreter, create the environment only if it does not already exist, then install the pinned requirements:

```bash
python3 -m venv --copies .venv
.venv/bin/python -m pip install -r requirements-ml.txt
```

These are reproduction instructions, not commands executed while writing this guide. Do not recreate the current environment or launch a second training process while a stage is already running.

## 1. What are we teaching the model?

A judgment contains several kinds of writing. One sentence states a fact, another presents a party's argument, and another gives the court's order. The supervised task is to predict one of 13 rhetorical-role labels for a labelled sentence/span.

For example, the distinction between an appellant's request and the present court's ruling helps a reader avoid treating a requested remedy as an awarded remedy. This project uses role predictions to organise research passages. It does not train a model to decide whether a litigant should win.

There are two different data resources:

| Resource | What it supplies | What it does not supply |
| --- | --- | --- |
| BUILD rhetorical-role data | Text spans paired with role labels | Consumer-specific reliability or a legal-advice gold standard |
| 52 selected consumer judgments and three statutes | Source material for retrieval, comparison and quotations | Verified role labels, query relevance labels or outcome-prediction labels |

Downloading a judgment does not create a labelled training example. Predicting labels on it also does not make those predictions verified annotations.

## 2. Files involved

```text
data/raw/build/
  train.json
  dev.json
  test.json
  source_manifest.json
  publisher_README.md
  publisher_file_metadata.json

data/processed/build/
  train.jsonl
  dev.jsonl
  test.jsonl
  preparation_report.json

scripts/train_baseline.py
requirements-ml.txt

models/baseline/role_classifier.joblib
reports/baseline/validation_results.json
reports/baseline/test_results.json

experiments/baseline_v1/snapshot_manifest.json
experiments/role_v2_plan.json
experiments/role_v2/events.jsonl
scripts/train_iterations.py
bharat_legal_ai/features.py
bharat_legal_ai/sequence.py
bharat_legal_ai/model.py
```

The raw files are the preserved publisher data. Prepared JSONL files contain one labelled span per line. The model artifact contains both text preprocessing and the selected classifier, so inference uses the same vocabulary and IDF values as training.

The source manifest preserves the dataset revision and checksum evidence. It also records a licence discrepancy: the original authors specify CC BY-SA 4.0 while the publisher README metadata says Apache 2.0. Keep both records; do not silently resolve the conflict by choosing one label.

## 3. Preparation: preserve evidence before learning

`prepare()` in the baseline script performs these steps:

1. Read the three raw JSON files and verify their SHA-256 values against the source manifest.
2. Verify the expected official judgment counts: 247 train, 30 dev and 50 test.
3. Compare complete judgment text across splits, including a whitespace-normalised comparison. Stop if these checks detect overlap.
4. Inspect duplicate text within training. Keep the first identical annotated copy, but quarantine all copies when the annotation versions disagree.
5. Validate span offsets, non-empty text and exactly one recognised label.
6. Write prepared rows with source IDs, annotation indices, offsets, labels and a text/offset consistency flag.
7. Save the cleaning decisions and prepared-file checksums in `preparation_report.json`.

The resulting counts are:

| Split | Judgments | Labelled spans |
| --- | ---: | ---: |
| Train | 242 | 28,010 |
| Dev | 30 | 2,890 |
| Test | 50 | 4,158 |

Five training documents are excluded under the duplicate policy. Of the 242 retained training records, 240 supply labelled rows; retained indices 69 and 225 contribute none. The [persisted data audit](../reports/role_v2/data_audit.json) records this distinction and the 31 annotation sequences across 30 dev judgments. The one recorded development text/offset mismatch is retained and flagged. Classification uses the annotation's text consistently; raw text and offsets are not silently rewritten to conceal the issue.

These are document-level splits. Randomly redistributing individual sentences could place parts of the same judgment into both training and evaluation and inflate the apparent performance.

### The later annotation-version audit

Development document 4 has annotation 0 with 86 labelled rows and annotation 1 with 11 rows/10 unique intervals. The second annotation is unsorted. Two of its rows, `dev:4:1:4` and `dev:4:1:7`, describe the same interval 7443:7603 with identical text but different roles, `ANALYSIS` and `STA`.

Context cannot be built by blindly taking the previous JSONL row. V2 instead groups rows by split, document and annotation version, sorts them by source offsets, and collapses repeated intervals into one physical context position. It then maps predictions back to all original scoring rows, including the conflict. No dev rows are removed to improve the metric. The known `dev:4:1:10` text/offset mismatch remains flagged.

## 4. Turn text into numbers with TF-IDF

A linear classifier cannot directly consume a sentence as a string. The vectoriser converts it to a sparse vector of word features.

TF-IDF combines how often a term occurs in a span with how distinctive it is across training spans. V1 also includes two-word phrases: a phrase such as `appeal allowed` can carry information that individual words do not capture alone.

The actual v1 settings are:

```python
TfidfVectorizer(
    max_features=40000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True,
    dtype=np.float32,
)
```

- `max_features` limits the vocabulary size.
- `ngram_range=(1, 2)` includes single words and adjacent word pairs.
- `min_df=2` excludes features found in fewer than two training spans.
- `sublinear_tf=True` reduces the effect of repeated terms.
- `float32` controls the numeric representation.

The vectoriser learns its vocabulary and IDF from **training text only** with `fit_transform`. Dev and test text use `transform`, which applies the learned representation without refitting it. An unseen word can be absent from the feature vector; the model has not learned every possible word or legal concept.

V1 passes only the current annotation's text to the vectoriser. Neighbouring sentences, position features and sequence models are possible later experiments, not features already present in the saved baseline.

## 5. Fit classifiers and select on development data

The baseline first fits a `DummyClassifier(strategy="most_frequent")`. This predicts the training set's most common role for every span. It provides a comparison that a useful model should improve upon.

The executed candidates are ordinary and class-balanced `LinearSVC`. A linear SVM learns weights that separate the role classes in the TF-IDF feature space. Balanced class weights change the cost of errors for less frequent roles; they do not automatically improve results.

For each candidate, the script:

1. Fits on prepared training features and labels.
2. Predicts the development labels.
3. Records accuracy, macro-F1, weighted-F1, per-role precision/recall/F1 and a confusion matrix.
4. Selects the highest **dev macro-F1**.

Macro-F1 gives every role equal weight. Weighted-F1 gives frequent roles more influence. Accuracy is the proportion of correctly labelled spans. Since the class distribution is uneven, a single accuracy number can hide poor performance on arguments, ratio or rare precedent labels.

In v1, ordinary LinearSVC had dev macro-F1 0.438545, balanced LinearSVC 0.434848, and the majority baseline 0.039136. The ordinary model was saved. The optional logistic-regression flag exists, but no logistic-regression result is present in the v1 report.

A LinearSVC decision score is not a calibrated probability. Do not display it as a percentage chance that a role is correct unless a separate calibration method has been implemented and evaluated.

## 6. What gets saved?

The joblib artifact is a scikit-learn `Pipeline` containing `tfidf` and `classifier`. It contains learned parameters, not the original language-model weights of an 8B LLM. V1 has no LLM or GPU dependency.

The validation report records the selected model, vectoriser settings, vocabulary size, candidate metrics, parameters, fit durations, package versions, source/preparation information and model SHA-256. The separate test report records the exact model/source hashes and test metrics. Those links make it possible to check that the reported result belongs to the saved model and prepared data.

Only load joblib/pickle artifacts from trusted sources: loading them can execute Python code. Preserve the known project artifact and its hash, and use the recorded dependency versions when reproducing it.

## 7. Understand the baseline CLI and its current guard

Run commands from the repository root using the existing project environment. These examples describe the CLI; they were not rerun merely to write this guide.

```bash
.venv/bin/python scripts/train_baseline.py --help
```

Preparation without fitting a model:

```bash
.venv/bin/python scripts/train_baseline.py --prepare-only
```

This regenerates the processed JSONL files and preparation report. A timestamp-only change is allowed by the hardened runner, while frozen source hashes and split definitions must match. Raw/prepared bytes are also checked when loaded. Preparation is already complete; there is no need to regenerate it to use the model.

The original fresh-run sequence, before a test report existed, was training followed by explicit test evaluation:

```bash
.venv/bin/python scripts/train_baseline.py
.venv/bin/python scripts/train_baseline.py --evaluate-test
```

An optional fresh-run training comparison is:

```bash
.venv/bin/python scripts/train_baseline.py --compare-logistic
```

**The current working tree already contains `reports/baseline/test_results.json`.** The script therefore refuses new training or another test evaluation through this CLI. This is deliberate preservation of the completed baseline. Do not delete the report or bypass the guard simply to repeat experiments. `--prepare-only` remains available, with the regeneration behaviour described above.

V2 now uses a separate implemented runner and output locations, described below. It does not require removing the old guard.

## 8. Why the test protocol changes now

The selected v1 model was evaluated on the official test split and the results have been inspected. Its initial macro-F1 is 0.498194, weighted-F1 0.614862 and accuracy 0.625541. The full report shows substantial differences between roles; it does not establish uniform reliability.

Training/dev data remain the place to choose features, parameters and thresholds. The same official test data can provide later diagnostic comparisons, but these must be labelled **exploratory comparisons on an already-seen test set**. They are not independent fresh final tests after repeated changes informed by those results.

For a stronger final product assessment, define a separate consumer-domain annotation/evaluation plan. Reserve complete judgments, document who labels them and how disagreements are handled, and freeze the chosen model before examining the new evaluation results. Until that exists, do not claim a new untouched consumer benchmark or expert validation.

## 9. Run the bounded v2 experiment stages

The experiment plan was saved before screening in [experiments/role_v2_plan.json](../experiments/role_v2_plan.json). Six v1 artifacts are preserved in [snapshot_manifest.json](../experiments/baseline_v1/snapshot_manifest.json). Every stage checks all snapshots, original v1 model/results, preparation source/split identity and the installed frozen-package versions.

Run stages in order, one process at a time, from the absolute project directory shown above:

```bash
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py screen
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py refine
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py decode
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py cv
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py freeze
```

All six stages, including the optional exploratory comparison, have completed. The commands record the executed protocol; they are not a request to retrain or retest the completed model. Read the existing reports before using the resume path.

| Stage | Purpose | Principal evidence/output |
| --- | --- | --- |
| `screen` | Six feature ablations using ordinary LinearSVC, `C=1` | `reports/role_v2/candidates/`, candidate models and event log |
| `refine` | Seven additional fits across the strongest two families, including one logistic regression | Candidate reports plus `refinement_plan.json` |
| `decode` | Compare train-derived sequence settings on dev | `reports/role_v2/decoder_selection.json` |
| `cv` | Three judgment-grouped training folds, baseline versus selected candidate | `reports/role_v2/grouped_cv.json` and progress report |
| `freeze` | Apply the declared promotion gate and save the final artifact | `reports/role_v2/selection.json`, `models/role_v2/role_classifier.joblib` |

The screening profiles add interpretable pieces to the word baseline:

- **Structure:** relative source position, sequence progress, position bucket, passage length and simple typography/numbering properties.
- **Context:** separate previous/next text channels, limited to 600 characters per neighbour and confined to the same document and annotation version.
- **Characters:** character n-grams of length 3-5 within word boundaries.

Each text channel fits its vocabulary on training records only. Structural information comes from source text/offsets, not role labels. Compare the ablations before claiming which part helped.

Refinement evaluates balanced weights at `C=1` and ordinary weights at `C=0.25` and `C=4` for two leading feature families, plus one logistic-regression comparison for the best family. `C` controls the strength of the classifier's regularisation. The declared budget is 6 + 7 + 6 = **19 new classifier fits**, including the six grouped-CV fits, for the completed bounded round.

Sequence decoding estimates likely role transitions from training labels. It combines those transition preferences with current classifier decision scores using a Viterbi-style search. Its nine nonzero settings compare three transition weights and three score temperatures, with a zero-weight reference. This is not access to neighbouring correct labels during prediction. It can help or hurt; development metrics decide whether to use it.

The robustness check uses `StratifiedGroupKFold`, three folds and seed 42. Whole judgments stay together. Within every fold, vocabulary/IDF and transition statistics are fitted again using that fold's training data. The selected settings are not retuned on these folds. The result is an internal check, not a new untouched consumer-domain test.

The promotion gate requires at least 0.01 absolute dev macro-F1 gain, positive mean grouped-fold gain with at least two improving folds, and no F1 decrease over 0.10 among the supported important roles checked by the runner. Review warnings and role-level errors as well as the pass/fail decision.

Only after the selection has been frozen is an optional reused-test comparison available:

```bash
BHARAT_ML_THREADS=2 .venv/bin/python scripts/train_iterations.py exploratory-test
```

That stage validates frozen plan, code, source-provenance fields and model before loading test inputs, whose raw/prepared hashes are then checked. It has already written `reports/role_v2/exploratory_test_results.json` and refuses overwrite. Its result is exploratory and was not used to choose or retune the frozen model.

### Resume and cache rules

The append-only `experiments/role_v2/events.jsonl` records stage starts, candidate completions and completed stages. Candidate JSON/model hashes and cached-feature fingerprints are checked before reuse. A completed candidate can be reused when the stage is resumed. A stale cache triggers an error; use an explicitly versioned experiment rather than quietly mixing code/data versions.

The hardened CV stage saves each fold/model report under `reports/role_v2/cv_folds/` and predictions under `data/processed/role_v2/cv_folds/`. Verified configuration/data-feature fingerprints and prediction hashes allow completed folds to be reused. `grouped_cv_progress.json` summarises progress. Preserve these records; intentional protocol changes belong in a newly documented experiment version.

The local correctness suite is:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Twenty-five tests passed: eight feature tests, ten sequence tests, one saved-model test and six experiment-safety tests. Passing them does not establish legal correctness or consumer-domain performance. The checks and measured outcomes are listed in [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md).

## 10. Record the experiment, not just its highest score

The completed reports now answer the following questions. Preserve that evidence for any future round:

- Which source revision, prepared-data hashes and code version were used?
- Which features and hyperparameters changed?
- Which split selected the candidate, and by which metric?
- How did important and rare roles behave, beyond the aggregate score?
- What model file, dependency versions and hash correspond to the result?
- Which observed timings/memory values belong to this machine and run?
- Was a test comparison exploratory, and what had already been inspected?

The measured round selected balanced LinearSVC, C=1, with word/context/structure features. Decoder weight 0.15 and temperature 0.5 produced dev macro-F1 0.564606, compared with 0.438545 for v1. All three CV folds improved and the promotion gate passed. Logistic regression and additional character features were tested but did not win. Context comes from neighbouring **text**, never neighbouring gold role labels at inference time.

Keep the experiment budget bounded and use a reproducible seed. Preserve v1 for comparison. A more complicated model is worth keeping only when its measured benefit and integration cost justify it.

## 11. Connect the classifier to the future research desk

Before integration, text extraction needs to preserve judgment identity and page/source locations. Predictions should be stored separately from the original text and clearly identified as model suggestions.

Use predicted roles as review/navigation or ranking aids. A hard filter that hides every passage not predicted as `RPC` could conceal a real ruling when the classifier makes a mistake. A role label also does not prove that a retrieved case is legally relevant to the user's dispute.

Evaluate the full workflow separately: passage retrieval, quotation-to-source resolution, comparison/export fidelity and time required for a user to complete a research task. The current classification reports do not measure those outcomes.

## 12. Load the current model and predict supplied passages

The stable entry point is [models/current_model.json](../models/current_model.json). It points to the frozen v2 artifact, its hash and reports. `models/baseline/` remains the historical comparison, not the default deployment choice.

From the project directory, this example checks the registered hash and runs on two illustrative sentences:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import hashlib
import json
import joblib

registry = json.loads(Path('models/current_model.json').read_text())
artifact = Path(registry['model_path'])
assert hashlib.sha256(artifact.read_bytes()).hexdigest() == registry['sha256']
model = joblib.load(artifact)

parts = ['The buyer paid the agreed amount.', 'The appeal is dismissed.']
document = '\n'.join(parts)
spans = []
start = 0
for index, text in enumerate(parts):
    spans.append({'id': str(index), 'start': start,
                  'end': start + len(text), 'text': text})
    start += len(text) + 1

for result in model.predict_spans(document, spans):
    print(result)
PY
```

This illustrates the input contract; it does not prescribe the example's predicted labels. `predict_spans` returns each supplied ID, start/end offsets, text and `predicted_role`, in supplied order. Scores are not calibrated probabilities.

For real use, pass the complete extracted text of **one judgment** and that judgment's passage offsets. Do not concatenate different judgments or supply only a search-result fragment if you expect whole-document position/context features to match the intended input. The API does not parse PDFs or discover sentence boundaries. Store page/source metadata alongside the extracted text; classification offsets alone do not create a PDF citation.

The verifier already demonstrated that this unlabelled-span API matches record-based predictions on a supplied dev judgment. It also reproduced frozen dev metrics without fitting another model or recomputing test predictions.

## 13. Check the saved run without training again

```bash
BHARAT_ML_THREADS=2 .venv/bin/python scripts/verify_training_run.py
```

This checks frozen model/code/plan/raw-data provenance, v1 preservation, saved-model development predictions, the unlabelled-span API, fit counts and CV warnings. It writes an updated `reports/role_v2/artifact_checks.json`, including fresh timing observations. It **does not fit models or recompute test predictions**. Repeated timings can vary.

[artifact_checks.json](../reports/role_v2/artifact_checks.json) records a passed check. One run measured a 0.032807-second warm median across five predictions of a 96-passage document; that excludes PDF parsing, segmentation, retrieval, web serving and network time. Full benchmark scope and resource observations are in [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md).

## 14. What happens next?

The 19-fit round is complete. There is no training action, Qwen download or hardware purchase required to finish it. Integrate the saved classifier into the source-linked research workflow and evaluate extraction, segmentation, retrieval and export separately.

Fresh, independently reviewed consumer-domain role/relevance labels would support a stronger evaluation of the finished product. They are a future evidence need, not a missing step in the completed training round. Existing BUILD metrics do not establish legal-answer correctness, end-to-end PDF performance or accuracy on every consumer dispute.
