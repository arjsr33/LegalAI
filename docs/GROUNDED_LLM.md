# Grounded Qwen3.5-4B LoRA & Two-Stage Synthesis

The **AI answer** workflow delivers natural, source-cited legal research answers backed by a locally hosted `Qwen/Qwen3.5-4B` (`Q4_K_M`) model paired with a fine-tuned LoRA adapter (`bharat_legal_v3_lora_f16.gguf`) running over VPS loopback via `llama.cpp b12810 --lora`.

## Two-stage grounded architecture

Separating **evidence selection** from **prose synthesis** combines the strict factual reliability of the fine-tuned LoRA with readable, direct answers — using **one** `llama-server` process via per-request LoRA scaling:

1. **Retrieval (`bharat_legal_ai/qwen_preview.py`, `bharat_legal_ai/answers.py`)**:
   - Named-case questions scope retrieval to matching Supreme Court judgments; open consumer scenarios retrieve diverse judgment passages and dated statutory references via quantized `all-MiniLM-L6-v2` semantic search.
2. **Stage 1 — Fine-tuned `v3` LoRA Evidence Selection (`lora scale = 1.0`)**:
   - `bharat_legal_v3_lora_f16.gguf` runs under a strict `SelectionPlanJSON` JSON schema (`bharat_legal_ai/consumer_evidence_selection_v3.py`, `qwen_selection_v3_service.py`) to choose:
     - `draft`: selects exact UTF-8 verified passages (`P1..Pn`) that answer the question.
     - `insufficient_evidence`: flags personal claims lacking factual records, optionally selecting relevant historical context passages and specific points to verify.
     - `outside_collection`: refuses non-consumer legal topics outside the 52-judgment corpus immediately.
   - Selected passages are copied verbatim from verified source UTF-8 offsets and streamed to the UI as the **"Sources this answer is based on"** evidence cards.
3. **Stage 2 — Live-Streamed LLM Answer Synthesis (`lora scale = 0.0`)**:
   - Using per-request `lora: [{"id": 0, "scale": 0.0}]` on the same `llama-server` instance (zero additional RAM), instruction-tuned `Qwen3.5-4B` receives **only** the Stage 1 LoRA-selected excerpts and streams a clear, direct, plain-English answer with inline clickable `[S1]`, `[S2]` citations.
   - After completion, `bharat_legal_ai/answer_checks.py` verifies that every `[S#]` marker belongs to the LoRA-selected sources and every section number is anchored; any mechanical violation triggers a clean automatic fallback to the deterministic server-rendered excerpts.
   - Setting `LOCAL_LLM_SYNTHESIS=0` switches back to deterministic quote-only rendering if desired.

## Model & adapter provenance

Pinned checksums and runtime parameters are recorded in `models/generative/v3_lora_manifest.json`:

- **Base model**: `Qwen/Qwen3.5-4B` (`Q4_K_M` GGUF, `2,707,513,696` bytes, Apache-2.0)
- **LoRA adapter**: `r=16`, `alpha=32`, `f16` GGUF (`42,484,960` bytes, `256` tensors across Attention + GatedDeltaNet layers)
- **Runtime**: `llama.cpp b12810` (`llama-server --lora`, CPU threads = `2`, context = `4096`, `reasoning=off`, loopback `127.0.0.1:8081` only)

For full training algorithms, hyperparameters, dataset construction, GGUF conversion, and V6 blinded evaluation metrics, see [TRAINING_METHODOLOGY.md](TRAINING_METHODOLOGY.md).
