# Five-minute application demonstration

Audience: a college project panel. Demonstrate a research workflow using the
saved corpus and trained model. The application helps a researcher inspect
original evidence; it does not determine the remedy in a new legal dispute.

## Preparation before entering the room

Use the final, tested React/Express startup path from the project README. The
package-level commands are:

```bash
cd '/mnt/D4BCAF0CBCAEE866/Programming Self Study/AmityProjectLegal'
npm run build
npm start
```

Build before the session, rather than downloading dependencies or rebuilding
during the presentation. `npm start` uses the repository's local service launcher.
The verified local website is `http://127.0.0.1:3000`. The launcher starts or reuses
the local MongoDB, Python evidence service and Express gateway.

Confirm that the gateway can reach the Python research service and that the
workspace health/status shows `persistence: MongoDB`. The implemented gateway has
no silent file fallback. The current run verified a real local MongoDB connection
and persistent records. Atlas would require network access; the demonstrated
configuration uses local MongoDB.

The launcher uses local MongoDB on port 27018. Its default data directory is
`~/.local/share/bharat-legal-ai/mongodb`, with a `MONGO_DB_PATH` override. The
project's NTFS volume failed WiredTiger initialization, so this directory stays
on a Linux filesystem. Keep the source corpus and saved model in the project.
Check `.cache/service-logs/service-paths.json` for the selected absolute database
path. The launcher checks for at least 1 GiB free before starting MongoDB.

Have the following ready:

- The local website and original PDF viewer.
- Two selected housing cases and one source passage from each, found during
  rehearsal. Prefer ordinary issue searches over a memorised query that merely
  copies a case title.
- A saved example research packet and the presentation deck.
- The recorded classifier/retrieval reports for questions from the panel.
- The backup still-capture walkthrough at `output/demo/consumer-research-walkthrough.mp4` (explicitly not a live interaction recording).

Do not erase existing notes or corrections just to make the initial screen look
empty. Use a separate rehearsal workspace/database if a clean demonstration is
needed and the launcher supports that configuration.

## Timed click sequence

| Time | On screen | Explanation |
| --- | --- | --- |
| 0:00–0:30 | Evidence search home | “This is a local research desk for selected Indian consumer disputes. It contains 52 judgments and three dated statute references.” |
| 0:30–1:10 | Search `delayed possession refund`, select Housing, submit | “Search returns original passages. The collection also covers goods/warranties and insurance. These filters help narrow the evidence.” |
| 1:10–2:00 | Open a result, show its physical page, switch to the original PDF | “This quotation retains its case identity and page. Here is the original source. A predicted role helps organise reading, and I can inspect or review it.” |
| 2:00–2:50 | Select two cases and open comparison | “The desk groups passages into facts, arguments, reasoning and final order. These are model-assisted groups, so the complete source remains available.” |
| 2:50–3:35 | Save one useful passage from each case, open Research packet, add a short research note | “The packet stores selected quotations and my notes. A note can state a question that still needs checking rather than inventing a legal conclusion.” |
| 3:35–4:10 | Export PDF or HTML, open the result | “The export retains quotation, case/date, physical page and source URL. It gives me an inspectable research record.” |
| 4:10–4:40 | Model & evidence view or results slide | “I trained a CPU classifier on BUILD roles. Development macro-F1 is 0.565. The later reused-test comparison is exploratory, and it does not establish consumer-domain legal accuracy.” |
| 4:40–5:00 | Retrieval results and limits | “The fixed functional checks found the expected case in the first five for 14 of 15 evaluation queries. One housing query missed. This set has developer-curated targets, with independent expert relevance review still pending.” |

Allow the pages to finish loading before speaking about their contents. If the
comparison lacks a predicted role, open the full case rather than treating the
missing label as proof that the legal material is absent.

## Optional review demonstration

Show that a passage label can be reviewed and that the original prediction is
preserved separately. Make a substantive correction only after reading the text.
An operator edit is not an independent expert gold label and does not retrain the
classifier. The saved model artifact remains unchanged.

## Useful answers to likely questions

**Why use this instead of a general assistant?** General assistants can also
analyse documents. This project combines a bounded local collection, exact source
locations, reviewable role predictions, persistent evidence selection, comparison
and export in one repeatable workflow. Its current checks do not prove that it
outperforms a general assistant or saves a measured amount of research time.

**Where is the machine learning?** The saved model uses word TF-IDF, neighbouring
passage text and structural features with balanced LinearSVC. A light sequence
decoder uses training-derived role transitions. The bounded experiment completed
19 new classifier fits. Search ranking itself uses SQLite FTS5/BM25.

**What does 0.565 measure?** Macro-F1 across 13 roles on BUILD's supplied
development spans. Grouped training CV provides internal robustness evidence.
The original test was already inspected after v1, so the subsequent test result
is exploratory. Automatic PDF chunks and fresh consumer-domain labels are a
separate evaluation question.

**Does MongoDB replace SQLite?** The JavaScript application persistence adapter
and the Python evidence/search index serve different responsibilities. Show the
actual configured database mode. Do not call a file fallback MongoDB.

**What did you test?** The current saved reports contain 56 distinct automated
checks: 45 Python checks, eight real Express/MongoDB gateway checks and three
frontend autosave checks. The frontend checks cover drafts surviving remounts,
serialized writes and retry after a failed save. A browser rapid-navigation check
also confirmed that an in-flight notes draft persisted. The Express gateway
repeated the same 30 retrieval queries with unchanged top cases/passages. That is
a transport regression over a previously inspected pool, not a fresh independent
relevance evaluation.

**Does it run online?** The completed demonstration is local unless a public
deployment has separately passed its checks. React and Express can form a Vercel
web tier, but the Python/model/corpus service still needs a reachable hosting
arrangement. A custom domain is optional. See [DEPLOYMENT.md](DEPLOYMENT.md).

## Recovery plan

If the browser loses the gateway, check the launcher terminal and restart the
documented service. If the database is unavailable, describe the failure honestly
and use the saved packet or recording. Do not silently substitute a memory/file
fallback and claim that MongoDB persistence passed.

If the original PDF iframe does not render, use its original/local PDF link in a
separate tab and navigate to the displayed physical page. If a result or predicted
role is unhelpful, inspect the source or use the document library. Preserve the
failed example in the evaluation discussion.

If startup fails during the allotted time, show the saved final application
recording and exported packet, then explain the failure. Screenshots and a backup
recording support the presentation but do not replace the working implementation.

## Final rehearsal record

The migrated application run verified `npm start`, the port-3000 website and real
local MongoDB persistence. CUA DOM interaction exercised the housing issue search
(613 matching passages in that run), selected Pioneer Urban and Ireo cases,
displayed an exact page-7 highlight and original PDF link, applied/cleared a role
correction, loaded both comparison cases, saved three passages and confirmed
packet title/notes after reload. Matching counts depend on query/filter state.

On 27 November 2026, browser capture recovered. Five authentic React captures
were saved and inspected: `output/screenshots/home.jpg`, `search.jpg`,
`reader.jpg`, `comparison.jpg` and `packet.jpg`. The v2 deck embeds these actual
views. Earlier capture-failure material remains historical and does not describe
the current presentation. The comparison displays both parties' argument roles.

Saved examples are `output/demo/consumer-research-packet.pdf` and
`output/demo/consumer-research-packet.html`. Keep the v2 deck and these exports
available during rehearsal. The backup `output/demo/consumer-research-walkthrough.mp4`
shows genuine still captures sequentially and visibly states that it is not a live
recording. It was decoded without errors. Continue the live demonstration through
the real interface; the walkthrough is a recovery aid.

Evidence: `reports/application/automated_checks.json`,
`reports/application/frontend_checks.json`,
`reports/application/transport_comparison.json` and
`reports/retrieval/express_transport_regression_v1.json`.

A full-process restart was also rehearsed: the owning launcher and all three
services stopped, `npm start` started them again, and the complete Mongo workspace
response remained byte-equivalent after canonical JSON serialization. Three pins,
the notes and title survived. Evidence: `reports/application/restart_rehearsal.json`.
