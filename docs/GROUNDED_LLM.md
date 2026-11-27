# Grounded Qwen explanations — implementation and validation log

Updated 27 November 2026. This extension implements the user's original request
for an explanatory language model. It supersedes the earlier classifier-only
application boundary; it does not turn the rhetorical-role scores into answer
accuracy.

## Components and training claims

The project-trained role_v2 classifies supplied judgment spans. MiniLM was
pretrained by its publisher and retrieves semantically similar text. Qwen3.5-2B
was pretrained/instruction-tuned by its publisher and drafts explanations using
retrieved context. This project has not fine-tuned Qwen on Indian law. Adding
source documents to RAG is indexing, not language-model training.

The CPU model is the pinned LM Studio Q4_K_M conversion of official Qwen3.5-2B,
1,270,808,032 bytes, Apache-2.0. Its source manifest and licenses are under
`models/generative/`. The official llama.cpp CPU runtime is pinned to b12810.
All weights/runtime files stay on the project drive and are Git-ignored; the
repository contains reproducible download/hash checks. The selected project
classifier and small MiniLM model remain distributable repository artifacts
under their recorded source/terms constraints.

```bash
.venv/bin/python scripts/setup_llm.py
npm run build
npm start
```

When prepared, `npm start` starts or reuses the local answer model on 8081 as
well as MongoDB, Python and Express. `npm run start:llm` starts just Qwen.
CPU settings: two threads, one model request at a time, 6,144-token context,
thinking disabled. No external inference API receives the user's question.

## Product path

The React form separates **AI explanation**, **Similar passages**, and
**Keyword search**. AI explanation calls `POST /api/answer` through Express,
which streams NDJSON from Python. Python retrieves diverse case passages,
predicted order extracts and dated statutory references, then supplies them to
Qwen. Source strings and citation identifiers come from the evidence store,
not from a user-supplied list of invented quotations. The user can inspect the
exact source excerpts and open original pages. Output is an unverified research
draft with explicit review requirements; citation links alone do not prove
that an interpretation is supported.

A small 30-minute, four-answer in-memory backend cache avoids generating the
same question/source/model combination repeatedly. Cached drafts are labelled
as reused. No new MongoDB or SQLite notes are written by answer generation.
The original research packet and user corrections remain separate.

## Actual measurements and failed first draft

A short synthetic source-grounding probe used 103 input and 26 output tokens:
first text at 4.25 seconds, total 7.52 seconds, about 25.24 prompt tokens/second
and 7.47 generated tokens/second. RSS after loading was about 1.9 GiB. Cold HDD
startup took about 54 seconds; the launcher now allows longer model startup.
These small-fixture measurements do not describe full legal-answer latency.

The first full kettle test is preserved in
`reports/generative/kettle_v1.json`. It used 3,321 input and 900 output tokens,
first text at 128.3 seconds and total 264.25 seconds. It hit its output limit.
Manual inspection found wrong section attribution (70 rather than 69), confusion
between a historical consumer definition and the 2019 Act, a reversal of a court's
negated jurisdiction statement, and an unsupported manufacturer-liability barrier.
All cited identifiers existed, demonstrating why identifier validation is not
legal correctness. This run is a failed development example, not a successful
legal answer or an independent evaluation.

Source inspection found that the limitation excerpt also contained the next
section heading, and one highly ranked judgment passage started mid-sentence.
The next development revision trims statutory context at section boundaries,
recovers section numbers from their literal PDF-page anchors, prefers substantial
case passages, compacts repeated metadata/whitespace and requests a shorter
explanation. Exact original texts/pages remain linked. Additional mechanical
checks must remain explicitly separate from semantic or expert legal review.

The second full development run is preserved in
`reports/generative/kettle_v2.json`. It used the user's exact question, revised
source boundaries and shorter prompting: 2,893 input tokens and 416 output
tokens, first text at 129.23 seconds and total 219.50 seconds. It ended normally
but supplied no source citations, so the response guard withheld it. Manual
inspection also found conflated case reasoning and unsupported claims. This is
another failed development run. Structural and citation checks do not establish
semantic correctness.

## Current validation status

The local runtime and streaming route work. Both original 2B development drafts
failed quality review. A schema-constrained response protocol is now implemented:
the model selects actual source IDs and copies quotations; the application checks
their literal match, renders source titles/section numbers from trusted metadata,
and withholds malformed/truncated or incompletely transported output. Raw model
JSON is never displayed as a completed legal explanation. HTTP EOF alone is not
a completion marker. These mechanical checks do not verify paraphrase or legal
correctness.

The backend's small cache includes sources, model alias/manifest, prompt, schema
and protocol. The former question-only browser cache was removed because it could
restore an answer from an older model. Long idle prefill receives 15-second NDJSON
heartbeats; upstream cancellation remains best-effort until a blocked read returns.

Qwen 4B has been tested privately on the user's VPS. Versions v3/v4 completed in
67.90/70.77 seconds but both over-abstained: they treated the absence of identical
kettle facts as preventing useful analogy and returned no comparisons. Their fixed
fallback messages are not accepted useful answers. A bounded observations-first
v5 candidate produced comparisons in 119.02 seconds, but invented words inside a
quotation and still confused case conditions. The quotation guard withheld it.
It was not promoted; the application retains the v4 protocol. The private benchmark
process was stopped after its receipt was saved; installed weights were retained.
See [VPS_QWEN_BENCHMARK.md](VPS_QWEN_BENCHMARK.md) and preserved reports.
Browser/end-to-end checks of an accepted substantive answer remain pending.
Do not describe the explanation feature as a verified legal adviser.
The personalized academic report's preserved 86-page snapshot predates Qwen and
needs an evidence-based addendum after these checks.

The user later supplied working SSH access and selected Vercel/Cloudflare plus
the existing VPS. CPU inference has now been measured there without API or GPU
credits. Integrated application memory, public streaming and useful-answer quality
still need checks. See [DEPLOYMENT.md](DEPLOYMENT.md) and [VPS_SETUP.md](VPS_SETUP.md).
No new hosting purchase or public deployment was made.

Larger data research and the completed metadata-only download are in
[LARGER_DATASETS.md](LARGER_DATASETS.md). The current website corpus is still 52
judgments and three dated acts. The 600 additional candidates are unreviewed,
not ingested legal evidence or trained scenario-answer labels.
