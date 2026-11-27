# Project continuation

This repository is Bharat Legal AI, a three-week local Indian consumer-dispute
research project. The user has authorised iterative CPU training, checks and
project documentation. Read `docs/PROJECT_STATE.md` and `docs/WORK_LOG.md` before
continuing; use the saved reports as the authority for measured results.
The application is implemented with React/Tailwind, Express/Helmet, MongoDB and a
local Python evidence/model service. Read `docs/IMPLEMENTATION_PLAN.md` for actual
phase status and `docs/RUN_AND_TEST.md` for startup. The earlier prototype in
`frontend/` is historical and retained locally outside the public repository; use
the current website on port 3000.

## Scope and environment

- Cover housing/builder disputes, goods/warranties and insurance claims.
- Build document intelligence with original evidence and reviewable predictions.
- Use the project `.venv`; run commands from this repository root.
- Start the complete local application with `npm start`; build React with `npm run build`.
- Website notes, pins and corrections persist in MongoDB. On this NTFS project
  drive, its runtime data uses `/home/arjun/.local/share/bharat-legal-ai/mongodb`
  on Linux storage; preserve that directory separately. SQLite is an internal
  rebuildable evidence-search/prediction index, not the current website write store.
- Training dependencies are pinned in `requirements-ml.txt`. Use two CPU threads
  by default; the target laptop is an i5-6200U with about 16 GB RAM.
- Keep models, package caches and processed data on the project drive. A large
  language model or a GPU is not required for the present classifier experiments.

## Data and evaluation

- Preserve `data/raw/` and its provenance/terms manifests.
- The original BUILD splits are 247/30/50 judgments. The recorded cleaned training
  variant retains 242 judgments and 28,010 spans; 240 judgments supply labelled
  rows (retained indices 69 and 225 have no labelled spans). Keep judgments together.
- Fit vocabularies, model parameters and sequence transitions on training data.
  Select settings on development data. Never use neighbouring gold labels as
  inference features.
- Development judgment 4 has alternative annotation versions, a conflicting
  duplicate interval and one text/offset mismatch. Context and decoding must group
  by document and annotation version, collapse identical intervals, and broadcast
  predictions back to the unchanged official scoring rows.
- Baseline v1 and its original test have already been inspected. Preserve
  `models/baseline/`, `reports/baseline/` and `experiments/baseline_v1/`.
- Later evaluation on that original test is exploratory. A genuinely fresh final
  evaluation requires newly obtained, independently labelled judgments.
- `experiments/role_v2_plan.json` specifies the bounded v2 experiment. Check saved
  stage reports before rerunning. Completed candidates and CV folds are resumable.

## Commands and durable outputs

- Checks: `.venv/bin/python -m unittest discover -s tests -v`
- V2 stages: `.venv/bin/python scripts/train_iterations.py STAGE`, with stages
  `screen`, `refine`, `decode`, `cv`, `freeze`, `exploratory-test` in that order.
- Read `reports/role_v2/selection.json` before any deployment or further experiment.
  Its code, model, plan and source hashes describe the frozen selected model.
- `models/current_model.json` points to the promoted model. Verify without fitting:
  `.venv/bin/python scripts/verify_training_run.py`.
- Keep experiment comparisons and limitations in `docs/TRAINING_GUIDE.md`,
  `docs/PROJECT_STATE.md` and `docs/WORK_LOG.md`. Update them after substantive work.
- Do not erase previous reports to bypass a completed-test or provenance guard;
  create a separately documented experiment version when the protocol changes.

## Application evaluation and artifacts

- Retrieval v1 queries/ranking are frozen under `data/evaluation/` and
  `experiments/retrieval_v1/`. Preserve development/evaluation results. The later
  Express transport run reuses those questions; it is a regression, not a fresh
  independent evaluation. Do not tune ranking using their observed results.
- Keep the selected ML artifact and frozen feature/sequence/model source files
  unchanged; integration does not require another training run.
- Current frontend draft saves are app-scoped in `Website/frontend/src/packetStore.js`; keep
  pending notes across route navigation and never report a newer draft saved
  merely because an older request finished.
- Read `docs/COLLEGE_REQUIREMENTS.md` before editing final academic artifacts.
  Guide/student identities, signatures, plagiarism clearance and submission links
  require authentic information; do not invent them.

## LLM extension and split hosting

- The user now requests preliminary AI guidance as well as research. Read
  `docs/GROUNDED_LLM.md`; never describe classifier/retrieval scores as answer accuracy.
- Local default Qwen remains 2B; 4B is a separate candidate installed privately on
  the user's VPS. Read `docs/VPS_QWEN_BENCHMARK.md` and actual generative reports.
  Structural success or a fixed insufficient-evidence response is not useful-answer success.
- JSON guards check source IDs, literal quotations and confirmed stream completion;
  paraphrases still require review. Keep failed development reports and exact requests.
- `LOCAL_LLM_URL` permits loopback only; `LOCAL_LLM_MANIFEST` must identify the actual
  runtime model inside `models/generative`. Do not label a 4B run with the 2B manifest.
- Selected hosting: React on Vercel, authenticated API/Python/MongoDB/Qwen on the
  existing Hostinger VPS, Cloudflare public endpoints. Read `docs/VPS_SETUP.md`.
- Public mode is a password-protected shared demonstration workspace, not per-user
  client isolation. Keep exact HTTPS frontend origins and private HTTP-only cookie
  credentials out of frontend builds. Frontend/API require same-site custom domains.
- SSH works; no passwordless sudo. The reviewed dependency script was uploaded for
  the user to run in their own terminal. Never request a sudo password in chat.
  DNS, HTTPS, persistent services and public deployment are not yet complete.
