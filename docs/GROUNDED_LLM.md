# Grounded Qwen3.5-4B LoRA (`consumer_evidence_selection_v3`)

The **Ask Qwen** workflow drafts source-linked legal research answers from retrieved judgments and dated statutory references using a locally hosted `Qwen/Qwen3.5-4B` (`Q4_K_M`) model paired with a fine-tuned LoRA adapter (`bharat_legal_v3_lora_f16.gguf`) running over loopback via `llama.cpp b12810 --lora`.

## Why evidence-selection + server-side rendering

Earlier end-to-end free-text generation experiments showed that small local models frequently paraphrase inaccurately, misattribute statutory section numbers, or fabricate words inside quotations. To eliminate quotation hallucination mechanically, `consumer_evidence_selection_v3` separates **evidence selection** from **text rendering**:

1. **Retrieval (`bharat_legal_ai/qwen_preview.py`, `bharat_legal_ai/answers.py`)**:
   - Named-case queries scope retrieval to matching Supreme Court judgments in the 52-case corpus; general consumer scenarios retrieve diverse judgment passages and dated statutory provisions via quantized `all-MiniLM-L6-v2` semantic search.
2. **Schema-constrained LoRA selection (`bharat_legal_ai/qwen_selection_v3_service.py`)**:
   - The `Qwen3.5-4B` + `v3` LoRA model receives only the user question and numbered source excerpts (`S1..S8`) and is constrained via JSON schema (`SelectionPlanJSON`) to output a status and selected excerpt IDs:
     - `draft`: answers using selected supporting passage IDs.
     - `insufficient_evidence`: abstains when the question asks for a personal case prediction/outcome lacking factual records, while optionally surfacing scoped context excerpts.
     - `outside_collection`: refuses non-consumer legal topics outside the 52-judgment consumer corpus with empty citations.
3. **Exact UTF-8 server rendering (`bharat_legal_ai/consumer_evidence_selection_v3.py`)**:
   - The Python server copies every displayed quotation directly from exact UTF-8 source intervals of the retrieved passages, attaches verified document titles, dates, section numbers, and PDF page numbers, and streams NDJSON events (`sources`, `token`, `done`) with 15-second keepalive heartbeats.
   - Any malformed output, invalid citation ID, unanchored section number, or incomplete stream causes the draft to be withheld rather than displayed.

## Model & adapter provenance

Pinned checksums and runtime parameters are recorded in `models/generative/v3_lora_manifest.json`:

- **Base model**: `Qwen/Qwen3.5-4B` (`Q4_K_M` GGUF, `2,707,513,696` bytes, Apache-2.0)
- **LoRA adapter**: `r=16`, `alpha=32`, `f16` GGUF (`42,484,960` bytes, `256` tensors)
- **Runtime**: `llama.cpp b12810` (`llama-server --lora`, CPU threads = `2`, context = `4096`, `reasoning=off`, loopback `127.0.0.1:8081` only)

Both `scripts/setup_llm.py` and `bharat_legal_ai/app.py` verify the SHA-256 checksums of the base GGUF and LoRA adapter against the manifest before serving requests.

## Caching & boundaries

- An in-memory backend cache keys on question, filters, retrieved evidence, model alias, manifest hash, prompt, schema, and protocol version so changing the model or adapter automatically invalidates stale drafts.
- Generated drafts are explicitly labeled as AI-assisted research drafts requiring inspection of the linked original PDF pages.
