# Bharat Legal AI — Indian Consumer Dispute Research Desk

A local, source-linked research website for selected Indian Supreme Court cases
about **housing/builders, defective goods/warranties and insurance claims**.

Search an issue, read the original page, review predicted passage roles, compare
cases, save notes and export a cited research packet.
An experimental Qwen extension drafts preliminary scenario guidance from selected
excerpts; its full-answer development trials have not passed quality review.

## Run

From this project folder:

```bash
npm start
```

Open [the local research desk](http://127.0.0.1:3000/research).
For a fresh clone, restore the public reference PDFs before startup as described
in [the repository data guide](docs/REPOSITORY_DATA.md).
For dependency setup, builds, tests and storage locations, see
[the run guide](docs/RUN_AND_TEST.md).

## Implementation

- React and Tailwind CSS frontend in `Website/frontend/`.
- Node.js/Express gateway with Helmet in `Website/backend/`.
- MongoDB for notes, saved evidence and correction history.
- Local Python/scikit-learn passage classifier with verified source/page evidence.
- Pretrained MiniLM/ONNX semantic scenario retrieval; keyword mode remains available.
- Optional pretrained CPU Qwen with structured drafts and source/quotation checks.
- SQLite FTS5 as a rebuildable internal search and prediction index.
- 52 judgments, three dated acts, 1,254 pages and 3,360 source-linked passages.

MongoDB files use the Linux filesystem at
`/home/arjun/.local/share/bharat-legal-ai/mongodb` on this machine because its
storage engine rejected the project's NTFS drive. Back up this store separately
from the project. Original PDFs, model and package caches stay on the project drive.

## Project evidence

[Documentation index](docs/README.md) · [Phase tracker](docs/IMPLEMENTATION_PLAN.md) ·
[College requirements](docs/COLLEGE_REQUIREMENTS.md) · [Demonstration script](docs/DEMO_SCRIPT.md)

The saved role model achieved development macro-F1 **0.5646**; its later original
BUILD test comparison is explicitly exploratory. A small developer-curated
retrieval check found the expected case within the top five for **14/15** reserved
queries using keyword search. Repeated gateway checks preserve those results;
they do not create a new independent benchmark. The later semantic extension has
separate functional checks and no independently established legal-answer score.
See [what each model does](docs/SCENARIO_SEARCH.md).

The split-hosting revision passed **125 automated tests** (98 Python, 20 gateway
and seven frontend), including isolated live MongoDB/Python checks. These verify
software behavior, not legal-answer accuracy. Earlier actual browser checks cover
desktop/mobile research workflows; public HTTPS login/streaming remains pending.

The desk supports research and review. It does not determine legal entitlement,
predict case outcomes or supply comprehensive/current-law coverage. Independent
consumer-domain labeling and human research-task testing remain further validation.

The local version has one workspace. The prepared public mode adds a password-
protected shared demonstration workspace, exact-origin CORS and separate frontend
API URLs; it does not provide isolated client accounts. The selected hosting plan
is React on Vercel, with API/Python/MongoDB/Qwen on an existing Hostinger VPS and
Cloudflare at the public endpoints. That deployment is not yet live.
See [VPS setup](docs/VPS_SETUP.md), [measured VPS trials](docs/VPS_QWEN_BENCHMARK.md)
and [LLM validation status](docs/GROUNDED_LLM.md).
