# Understand and defend the implementation

These are practice prompts, not the actual university viva questions. Use your
own explanation after reviewing the implementation and complete report.

## What problem does the project solve?

It supports source-linked research in selected Indian consumer-dispute cases.
The user searches an issue, inspects original pages, compares cases, reviews role
labels, saves evidence/notes and exports a cited packet. The three areas are
housing/builders, goods/warranties and insurance claims. It does not decide a
person's entitlement or predict a court outcome.

## What was actually trained?

The current model is balanced LinearSVC with sparse word features, neighboring
passage text and structural features. A light learned transition model organizes
the sequence of predictions. It predicts 13 rhetorical roles such as facts,
arguments, reasoning and present-court ruling. No Qwen/Llama model was downloaded
or fine-tuned, and the GPUs are not required. The saved artifact is about 11 MB.

## How was data leakage controlled?

Judgments stay together. Raw BUILD splits contain 247/30/50 judgments. Recorded
training exclusions retain 242 records; 240 contribute 28,010 labeled spans.
Vocabulary, model parameters and transitions fit training data. Settings are
selected on development data. Neighbor features use text, never neighboring gold
labels. Duplicate/conflicting annotation findings remain documented. Original
test results had already been inspected, so the later v2 test comparison is
explicitly exploratory.

## What do the model scores mean?

Development macro-F1 is 0.564606; mean judgment-grouped training-CV macro-F1 is
0.549842. The reused-test macro-F1 is 0.650180, with the qualification above.
Macro-F1 gives every role equal weight rather than letting frequent classes
dominate. These scores classify supplied BUILD spans. They are not legal-answer
accuracy, consumer-domain accuracy or a PDF-segmentation evaluation.

## Why both MongoDB and SQLite?

MongoDB is the current website's mutable research store: notes, saved passages,
reviewed labels and correction history. SQLite FTS5 is an internal, rebuildable
evidence-search and prediction index used by Python. The gateway overlays Mongo
reviews without rewriting original predictions or the evidence index. Real
integration tests verified that website writes left SQLite unchanged.

## Why keep Python behind Express?

The trained model and extraction/evidence tooling already use Python and
scikit-learn. Express supplies the requested application gateway and Helmet
headers; React/Tailwind supplies the interface. The local Python service supplies
verified sources and cached predictions. This separation connects the chosen web
stack without replacing a working classifier or loading a large language model.

## How is a citation verified?

Each passage has a document ID/hash, physical PDF page and exact Unicode offsets.
The reader highlights its extracted page slice and links the original PDF.
Headnotes/report material remain distinct from judgment-body text. Exports resolve
original quotations by ID, rather than trusting browser-supplied quote text.
Offset integrity does not prove OCR correctness or legal applicability.

## What did the retrieval evaluation establish?

Thirty developer-curated source-anchored known-target queries were fixed before
ranking inspection: 15 development and 15 evaluation queries. The original
evaluation found its expected case in the first five distinct cases for 14/15
queries, MRR@5 0.822222. The expected case is not an exhaustive relevance pool.
The later Express transport regression reused the same questions and matched
all top cases/passages; it is not a fresh independent benchmark. Lexical retrieval
can miss paraphrases and unseen terminology.

## What distinguishes this from asking a general assistant?

The implemented contribution is a repeatable local workflow with a curated
corpus, saved original evidence, visible page locations, persistent human reviews,
comparison and traceable export. General assistants can also read and compare
documents. Do not claim those general capabilities are unique; demonstrate the
specific inspectable workflow and its measured limits.

## What remains unproven or unfinished?

There is no independent expert consumer-role/relevance benchmark or participant
usability study. The corpus is selected Supreme Court material, not comprehensive
Indian-law coverage. The three acts have distinct dated/historical version limits.
Predictions can be wrong; quoted arguments and prior decisions are not necessarily
the present court's holding. The current application is one local workspace;
public multiuser deployment needs access controls, data isolation and reachable
hosting for the model/corpus service.

## What would the next experiment be?

Freeze a reviewed consumer-domain evaluation set before further model selection,
then evaluate realistic research tasks with users. Study errors in rare roles,
OCR and paraphrase retrieval. Only then compare a documented enhancement such as
embeddings or additional reviewed training labels. Preserve the current model,
baseline and already-inspected evaluation reports as history.
