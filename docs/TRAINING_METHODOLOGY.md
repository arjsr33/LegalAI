# Machine Learning Training Methodology & Algorithms

Bharat Legal AI combines three distinct machine-learning components, each trained or engineered with strict leakage isolation, reproducible manifests, and quantitative evaluation gates.

---

## 1. Rhetorical-Role Classification (`role_v2` — LinearSVC + Viterbi Sequence Decoding)

**Goal:** Automatically label each passage of an Indian Supreme Court judgment into 13 legal rhetorical roles (`FAC`, `ARG_PETITIONER`, `ARG_RESPONDENT`, `ANALYSIS`, `ISSUE`, `RATIO`, `RPC`, `RLC`, `PRE_RELIED`, `PRE_NOT_RELIED`, `STA`, `PREAMBLE`, `NONE`) to support structured case comparison and filtering.

- **Training scripts:** `scripts/train_baseline.py`, `scripts/train_iterations.py`, `scripts/audit_structural_features.py`
- **Feature & model modules:** `bharat_legal_ai/features.py`, `bharat_legal_ai/model.py`, `bharat_legal_ai/sequence.py`
- **Experiment plan:** `experiments/role_v2_plan.json`

### Feature engineering & model selection
1. **Baseline (`models/baseline/role_classifier.joblib`)**: Word-level TF-IDF over supplied judgment spans.
2. **19-candidate structured grid search (`scripts/train_iterations.py`)**: Evaluated combinations of:
   - Word n-grams (`1..2`) and character n-grams (`3..5`)
   - **Neighbouring-passage contextual features** (preceding and following passage lexical context within the same judgment)
   - **Structural & positional features** (relative document position, sentence/paragraph length, citation/section cues, heading patterns)
   - Classifiers (`LogisticRegression` vs. `LinearSVC`), class weighting (`ordinary` vs. `balanced`), and regularization strength (`C ∈ {0.25, 1.0, 4.0}`).
3. **Validation protocol**: Model selection used strictly the BUILD development split and 3-fold **judgment-grouped cross-validation** (no passages from the same judgment shared across train/validation folds). The selected `role_v2` balanced `LinearSVC` with context + structure features achieved **0.5646** development macro-F1 (recorded in `reports/role_v2/summary.json`).
4. **Sequence decoding (`bharat_legal_ai/sequence.py`)**: A lightweight transition-weighted Viterbi decoder smooths per-passage linear margins into coherent document-level role sequences without overwriting stored human reviews.

---

## 2. Semantic Scenario Retrieval & Hybrid Lexical Search

**Goal:** Retrieve relevant judgment passages and dated statutory provisions both for free-form consumer scenarios and for exact case/section lookups.

- **Scripts & modules:** `scripts/prepare_semantic.py`, `scripts/evaluate_retrieval.py`, `bharat_legal_ai/semantic.py`, `bharat_legal_ai/search.py`
- **Ranking lock:** `experiments/retrieval_v1/ranking_lock.json`

### Implementation details
- **Dense encoder:** Quantized INT8 ONNX `all-MiniLM-L6-v2` (384-d, Apache-2.0, `models/semantic/model_quint8_avx2.onnx`) running locally on CPU.
- **Overlapping token windowing:** Long legal passages exceeding the 256-wordpiece limit are segmented into overlapping token windows, pooled via attention-mask mean pooling, L2-normalized, and collapsed back to passage-level cosine similarity so passage endings are never silently truncated.
- **Named-case scoping (`bharat_legal_ai/qwen_preview.py`)**: Automatically detects full or shortened Indian Supreme Court case names (handling party noise words such as *Pvt. Ltd.*, *Anr.*, *Ors.*) so case-specific queries stay anchored in the named judgment.
- **Lexical retrieval (`bharat_legal_ai/search.py`)**: SQLite FTS5/BM25 keyword index achieved **14/15** Top-5 case hit rate and **0.822 MRR@5** on the reserved evaluation query set (`data/evaluation/retrieval_queries.json`).

---

## 3. Qwen3.5-4B LoRA Fine-Tuning (`consumer_evidence_selection_v3`)

**Goal:** Adapt `Qwen/Qwen3.5-4B` (4.2B parameters, Apache-2.0) to accurately identify supporting legal passages in Indian consumer disputes, abstain when personal case records are missing (`insufficient_evidence`), and refuse non-consumer legal topics (`outside_collection`) — while running entirely on CPU over VPS loopback via `llama.cpp`.

### Iterative engineering progression

| Iteration | Architecture / Wire Format | Key Scripts | Measured Outcome & Lesson Learned |
| --- | --- | --- | --- |
| **v1 (2B free-text / literal-offset SFT)** | `Qwen3.5-2B` LoRA emitting prose or literal source quotes | `scripts/train_consumer_qwen.py`, `scripts/train_consumer_offset_wire_v1.py`, `bharat_legal_ai/consumer_offset_wire.py` | 2B free-text and literal-wire adapters suffered paraphrase drift and failed fresh legal acceptance gates (`2/18`–`7/18` Acceptable). Demonstrated that generation and evidence selection should be decoupled. |
| **v2 Stage 1 (Zero-shot 4B baseline)** | `Qwen3.5-4B` under status-coupled `SelectionPlanJSON` DFA | `scripts/run_consumer_selection_v2_stage1_4b_dev.py`, `bharat_legal_ai/consumer_evidence_selection_v2.py` | `17/17` mechanical/EOS pass, but severe over-abstention (`3/17` DEV Acceptable, `0/14` substantive drafts, `0/3` out-of-scope rejections). |
| **v2 Stage 3A / 3B (4B LoRA on T4)** | `Qwen3.5-4B` LoRA (`37` → `41` training rows incl. 4 `outside_collection` contrast rows) | `scripts/train_consumer_selection_v2_4b.py`, `scripts/build_v5_fresh_acceptance_set.py`, `scripts/v5_blind_gate.py` | Jumped to `14/17` DEV Acceptable and `12/18` on fresh virgin V5 holdout (`9/15` substantive, `3/3` abstentions, `3/3` auxiliary `outside_collection`, `0` unsupported claims). Error audit identified 3 root causes: abbreviation splitting (`Wg.`), cross-page sentence breaks, and skipped operative holdings. |
| **v3 Stage 3C (Production 4B LoRA on A100-80GB)** | `Qwen3.5-4B` (`bfloat16`) LoRA `r=16, alpha=32` with `v3` passage segmentation (abbreviation protection, dangling back-reference closure, cross-page continuation) + expanded 90-row training corpus | `scripts/build_stage3c_v3_training_data.py`, `scripts/train_consumer_selection_v3_4b.py`, `scripts/build_v6_fresh_acceptance_set.py`, `scripts/v6_blind_gate.py` | Selected `adapter-epoch-4` (`step 92`) strictly on DEV17 (`17/17` route match, `2/2` unseen `outside_collection`). Passed fresh virgin V6 paired blinded gate (**`7/7` checks**): **`17/18` Acceptable** (`14/15` substantive, `3/3` abstentions, **`0` Unacceptable**, **`0` unsupported claims**, **`3/3` auxiliary `outside_collection`**) vs. `3/18` for Publisher 4B base. |

### Training algorithm & hyperparameters (Stage 3C `v3`)
- **Base model:** `Qwen/Qwen3.5-4B` loaded in native `bfloat16` on A100-80GB (`peak VRAM = 8.56 GB`).
- **Adapter configuration (`PEFT` LoRA):**
  - Rank `r = 16`, scaling `alpha = 32`, dropout `0.05`
  - Target modules across Qwen3.5's **hybrid architecture** (both standard self-attention blocks and linear GatedDeltaNet blocks: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj` — `128` LoRA A/B pairs = `256` tensors).
- **Dataset construction (`scripts/build_stage3c_v3_training_data.py`)**:
  - **90 training rows**: 37 base rows + 45 newly curated multi-passage rows from 15 virgin Supreme Court judgments (100% disjoint from DEV17 and V2–V6 holdouts) + 8 invented `outside_collection` contrast rows.
  - Every single training and DEV row passed token-by-token verification inside the `SelectionPlanJSON` status-coupled JSON schema / DFA (`bharat_legal_ai/consumer_evidence_selection_v3.py`).
- **Optimization:** AdamW (`lr = 2e-4`, cosine decay schedule with warmup, gradient accumulation, 7 epochs), with **target-only cross-entropy loss masking** (prompt tokens masked to `-100` so gradients optimize only structured evidence-selection decisions and EOS termination).
- **Checkpoint selection:** Evaluated every epoch strictly on DEV17 + 4 unseen sanity fixtures (`scripts/verify_consumer_selection_v2_dev.py`) before touching the frozen V6 holdout. Selected `adapter-epoch-4` (`step 92`, `safetensors SHA-256: 02d7b2b5...`).

### Blinded holdout evaluation protocol (V5 & V6)
- **Strict leakage prevention:** Six completely unused Supreme Court consumer judgments were frozen *before* training began (`scripts/build_v6_fresh_acceptance_set.py`), producing 18 source-only questions (15 substantive + 3 warranted abstentions) plus 3 separate auxiliary `outside_collection` controls.
- **Paired blinded grading (`scripts/v6_blind_gate.py`)**: Base `Qwen3.5-4B` and candidate `adapter-epoch-4` outputs were randomly assigned to Arms A/B per item; all 36 grades were cryptographically sealed (SHA-256) prior to unmasking the arm key.

---

## 4. Custom PyTorch-to-GGUF LoRA Conversion & Quantized Serving Parity

Because `Qwen3.5-4B` uses a hybrid **GatedDeltaNet (SSM) + Attention** layer layout, standard attention-only LoRA converters drop the linear-attention layers.

- **Converter (`scripts/convert_qwen35_lora_to_gguf.py`)**: Maps all **256 PEFT LoRA tensors** (`128` A/B pairs across both attention and GatedDeltaNet `ssm_*` projections) into `llama.cpp` GGUF `f16` tensor naming conventions (`bharat_legal_v3_lora_f16.gguf`, `42,484,960` bytes, `SHA-256: acfe0245...`).
- **Live quantized parity (`scripts/verify_llamacpp_lora_parity.py`)**: Verified `llama-server b12810 --lora` running the `f16` LoRA on top of quantized `Qwen3.5-4B-Q4_K_M.gguf` (`+34.5 MiB` RSS overhead):
  - `256/256` adapter tensors loaded cleanly
  - `17/17` (`100%`) DEV route agreement with PyTorch `bfloat16` (`0.8571` mean passage Jaccard)
  - `4/4` unseen sanity fixtures byte-identical to PyTorch `bfloat16` (`2/2` `outside_collection` vs. `0/4` base-only control without `--lora`)

---

## 5. Two-Stage Grounded Inference (Production Serving)

In production (`bharat_legal_ai/qwen_selection_v3_service.py`, `bharat_legal_ai/app.py`, `bharat_legal_ai/answers.py`), both stages run on the **single already-loaded `llama-server b12810` process** using per-request LoRA scaling (zero extra RAM):

1. **Stage 1 (`lora scale = 1.0`, `temperature = 0.0`, `SelectionPlanJSON` grammar)**: Your trained `v3` LoRA routes scope (`draft`, `insufficient_evidence`, or `outside_collection`) and selects exact UTF-8 verified source passages.
2. **Stage 2 (`lora scale = 0.0`, `temperature = 0.15`, live token streaming)**: Base instruction-tuned `Qwen3.5-4B` synthesizes a clear, natural-language answer grounded **strictly** in the Stage 1 LoRA-selected excerpts with inline clickable `[S1]`, `[S2]` citations, followed by deterministic post-stream citation & section-number anchoring checks (`bharat_legal_ai/answer_checks.py`) with automatic verified fallback if any citation check fails.
