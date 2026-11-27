# Historical roadmap to the main project

This file preserves the **26 November planning snapshot**. The application has
since been implemented and tested with the user-requested React/Express/MongoDB
stack. Read [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for current phase
status and [PHASE_LOG.md](PHASE_LOG.md) for completion evidence. Statements below
about work not yet implemented describe that earlier planning moment.

Planning date: 26 November 2026. The model-training round is complete. The next
deliverable is a local research workflow that connects the saved documents,
trained role classifier, evidence search and website. This is an implementation
plan; the steps below have not been completed by writing this file.

## What was already complete at planning

- Labelled BUILD data and 52 selected consumer-dispute judgments are saved with
  source manifests. Three statute reference snapshots are also saved.
- The cleaned training variant, model experiments, selected v2 artifact,
  cross-validation, checks and reports are available.
- The original v1 baseline is preserved. The current model is identified by
  [models/current_model.json](../models/current_model.json).
- [TRAINING_GUIDE.md](TRAINING_GUIDE.md), [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md)
  and [WORK_LOG.md](WORK_LOG.md) document the completed training work.

These artifacts do not yet provide PDF ingestion, a searchable application or a
tested end-to-end research workflow. The model was evaluated on supplied annotated
passages; automatic passage segmentation still needs implementation and checking.

## Target demonstration

A user enters a consumer-dispute issue, finds relevant cases, opens the supporting
passage and its original PDF page, compares two cases, adds research notes and
exports a packet with traceable citations. The demonstration should work locally
on the existing laptop.

Example research task: find cases concerning delayed possession and refund
requests, compare the facts and orders in two judgments, then export the selected
evidence. The displayed evidence comes from the saved corpus; the result is a
research packet rather than a determination of the user's legal entitlement.

## Ordered implementation stages

### 1. Prepare reference documents and passage boundaries

Estimated focused effort: 1–2 working days.

1. Extract text from the 52 judgment PDFs and saved statute references.
2. Preserve document identity, source URL, title, date, PDF page and text offsets.
3. Separate report/headnote material from the judgment body where possible.
   A report summary must not be presented as the court's own reasoning.
4. Segment judgment text conservatively into passages, retaining the original
   source text alongside any cleaned text used for indexing/classification.
5. Flag failed or poor extraction and OCR artefacts for review.
6. Check the scope and dated versions of the legal references. Add further
   verified legislation/regulations only where the chosen product features need
   them; the existing three snapshots do not establish comprehensive current-law
   or filing-procedure coverage.

Completion evidence: an extraction manifest covers every included document,
sample passages match their stored source text, page navigation is valid and
failures are visible. No document silently disappears from the collection.

### 2. Index the corpus and connect the model

Estimated focused effort: 1–2 working days.

- Create a local database for documents, passages, model predictions, corrections,
  saved case selections and notes.
- Build keyword search and category/date filters. Compare a simple text-ranking
  baseline before deciding whether small semantic embeddings add useful results.
- Load the current model once, classify complete document passage sequences and
  cache predictions with model/version references.
- Keep predicted labels and human corrections as separate records.
- Retain original evidence even when a predicted role is wrong.

Proposed local backend: [FastAPI](https://fastapi.tiangolo.com/) with SQLite.
[SQLite FTS5](https://www.sqlite.org/fts5.html) provides a practical full-text-search
starting point. These components have not yet been added to this repository.

Completion evidence: a query returns ranked, source-linked passages across the
three categories, and each result resolves to the correct case and PDF page.
Model loading/prediction works through the registry without retraining.

### 3. Build the research website

Estimated focused effort: about 3 working days.

The minimum user workflow needs:

- A corpus/search view with category and date filters.
- Search results showing case identity, a useful excerpt and a source link.
- A case reader with page navigation and reviewable role highlights.
- Pinning and comparison of two or three cases using source-linked passages.
- Saved research notes and corrections.
- Export of the selected cases, quotations, notes and citations.

The interface should make source inspection easy. Model decision scores are not
calibrated probabilities; do not display an invented percentage confidence.
Keep implementation hashes and experiment internals in reports, rather than
requiring users to understand them to complete a research task.

Completion evidence: one complete search-to-export task works with the actual
backend, documents and model. Screenshots alone are not a functioning workflow.

### 4. Evaluate the complete workflow and fix failures

Estimated focused effort: about 2 working days, partly parallel with interface work.

1. Create approximately 30 reviewed research queries across the three categories,
   with expected cases/passages. Keep ranking-development examples separate from
   the final reported query set.
2. Measure a defined retrieval metric such as whether an expected case appears in
   the top five, plus latency and citation correctness. Do not claim exhaustive
   recall from an incomplete relevance-labelled set.
3. Check extraction, page/quote mapping, saved corrections, comparison and export.
4. Ask a few peers or legal readers to complete fixed tasks and record concrete
   failures and usability feedback.
5. Where feasible, obtain independently reviewed consumer-domain passage labels
   for a fresh role-classification check. Screen cases for overlap with BUILD and
   keep whole judgments together. Report the sample size and role support.

Completion evidence: a saved end-to-end evaluation report contains measured
results, examples of failures and known limits. BUILD classification, source
retrieval and legal-answer correctness are different assessments.

The v2 reused-test comparison remains exploratory. The training grouped-CV check
is internal robustness evidence. Neither becomes a fresh consumer-domain test by
being displayed in the website or project report.

### 5. Produce the report and presentation package

Estimated focused effort: 2–3 working days; draft background/methodology alongside
implementation, then add actual results and screenshots.

Prepare the following in the college's required format:

- Project report: problem, users, objectives, related work, data/provenance,
  architecture, database/data-flow diagrams, ML methods, experiments, application
  implementation, evaluation, limitations, future work and references.
- Actual website screenshots and a complete demonstrated research task.
- Results tables and figures, including the existing v1/v2 comparisons with their
  evaluation qualifications preserved.
- Presentation slides, an installation/startup guide and a short demo script.
- A reproducible handoff containing source code, pinned dependencies, the model
  registry and permitted data/artifact distribution instructions.

The exact report template, required declarations, submission date and presentation
duration still need to come from the college. No specific page count is assumed.

### 6. Rehearse and keep a recovery plan

Estimated focused effort: 1–2 working days of rehearsal and buffer.

- Start from a clean terminal and launch the local application with a documented
  command or script.
- Rehearse the complete search, source inspection, comparison and export flow.
- Prepare a short backup recording and a saved example research packet.
- Verify the demonstration without relying on an internet connection or a
  generative API.
- Be able to explain why the classifier uses context/structure, how data was
  separated, which results are exploratory and where the model still struggles.

## Presentation readiness checklist

- [ ] Reference documents are extracted and page/quotation mappings checked.
- [ ] Search works across housing, goods/warranty and insurance cases.
- [ ] Actual trained-model predictions are integrated and reviewable.
- [ ] Case comparison, notes and traceable export work end to end.
- [ ] Retrieval and workflow evaluation results are saved and described honestly.
- [ ] Report, diagrams, screenshots, slides and references are complete.
- [ ] A clean local launch, scripted demonstration and backup recording work.

## Priorities and effort estimate

Allow roughly **10–14 focused working days**, including evaluation, documentation
and buffer. This is a planning estimate, not a measured completion guarantee.
The work can overlap: the report's completed-training sections can be drafted
while the application is implemented.

The first milestone is a small vertical slice: ingest one case from each category,
search it, open exact source evidence, classify its passages and export a selection.
Then expand that working path to the full collection.

Semantic embeddings, a generative explanation model, arbitrary PDF uploads,
multilingual support, accounts and public hosting are extensions after the
minimum workflow passes its checks. Further classifier training is not on the
critical path for this presentation-ready MVP.
