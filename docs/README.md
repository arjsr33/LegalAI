# Bharat Legal AI documentation

The **Indian Consumer Dispute Research Desk** now connects the trained CPU model,
52 judgments and three dated acts to a React/Tailwind website, Express/Helmet API
and persistent MongoDB research workspace.

Start here:

1. [RUN_AND_TEST.md](RUN_AND_TEST.md): one-command startup, dependency installation,
   data paths, index rebuilds and tests.
2. [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md): phase gates and current status.
3. [PHASE_LOG.md](PHASE_LOG.md): implementation decisions, checks and remaining work.
4. [PROJECT_STATE.md](PROJECT_STATE.md): scope, source provenance, training history
   and current architecture.
5. [COLLEGE_REQUIREMENTS.md](COLLEGE_REQUIREMENTS.md): audited Amity template,
   word/format requirements and authentic submission items still needed.
6. [DEMO_SCRIPT.md](DEMO_SCRIPT.md): a short research demonstration and rehearsal.
7. [DEPLOYMENT.md](DEPLOYMENT.md): local operation and realistic hosting choices.
8. [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) and [VIVA_PREPARATION.md](VIVA_PREPARATION.md): authentic submission tasks and technical practice prompts.

For the new scenario mode and its distinction from trained role classification,
use [SCENARIO_SEARCH.md](SCENARIO_SEARCH.md).
[GROUNDED_LLM.md](GROUNDED_LLM.md) separates actual Qwen experiments from the
trained classifier and records failed answer checks. For the selected Vercel /
Hostinger / Cloudflare layout, read [VPS_SETUP.md](VPS_SETUP.md) and the measured
[VPS_QWEN_BENCHMARK.md](VPS_QWEN_BENCHMARK.md).
[KETTLE_SCENARIO.md](KETTLE_SCENARIO.md) is the manually authored worked example;
[REPOSITORY_DATA.md](REPOSITORY_DATA.md) describes public-clone restoration.

For ML details, use [TRAINING_GUIDE.md](TRAINING_GUIDE.md),
[EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md) and [WORK_LOG.md](WORK_LOG.md).
The current registry is [models/current_model.json](../models/current_model.json).
Preserve the baseline and frozen v2 artifacts; no new fitting is required.

Measured application evidence is in [reports/application](../reports/application).
The [split-hosting receipt](../reports/application/split_hosting_2026_11_27.json)
records 125 software checks and explicitly separates them from public-deployment
and legal-answer validation.
Retrieval results and the repeated Express transport regression are under
[reports/retrieval](../reports/retrieval). The repeated queries are not a new
independent evaluation, and BUILD span scores are not legal-answer accuracy.

The current local website is served on port **3000**.
The earlier `frontend/` and its Python port-8000 page are retained locally as
prototype history and excluded from GitHub.
Use `Website/frontend/` for changes to the current React interface.

Academic artifacts are saved under [output/report](../output/report) and
[output/presentation](../output/presentation). The report remains a technical
submission draft until real identity/guide/signature/plagiarism and accessible
implementation-link requirements have been completed. No university upload,
cloud publication or domain purchase has been performed.
