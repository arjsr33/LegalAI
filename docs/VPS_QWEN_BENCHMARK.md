# Private Qwen 4B VPS feasibility check

Measured 27 November 2026 on the user's existing Hostinger KVM 2 VPS. This is a
CPU inference feasibility check, not a public deployment or a legal-answer
quality evaluation. The website remains separate from the benchmark process.

**Current lifecycle:** the owned benchmark server was stopped after the bounded
V3/V4/V5 checks, with exact process-command verification before signalling. Port
8082 is closed; model weights remain installed. No systemd service or public
model endpoint was created.
[Cleanup receipt](../reports/generative/vps_qwen4b_benchmark_cleanup_v1.json).

## What was installed

Created `~/bharat-legal-ai-benchmark` under the existing SSH user's home directory.
No sudo command, system package installation, DNS change, firewall change or
public model listener was used.

- Qwen3.5-4B Q4_K_M, 2,707,513,696 bytes; publisher revision
  `f9f88ac3e234be915e23811a6d28ea287bdb927e` and SHA-256
  `25082a7dd3776cc3c741c6347d3bd04523f05796607b3fbc32fa3a25dfa1418c`.
- Official llama.cpp CPU runtime release b12810; archive SHA-256
  `63b94be37dcc34cb4933554d4f998e9649841b23da7ffc71d1f66d63762464d7`.
- The VPS lacked `libgomp.so.1`. Downloaded Ubuntu's `libgomp1` package with the
  existing apt repository metadata, then extracted it privately with `dpkg-deb`.
  Version: `16-20260322-1ubuntu1`; archive: 162,278 bytes; SHA-256
  `add19738c63794d2aa9ac529d3b8aebe2e88980faecb6c1c59f07aefd6c3c314`.
  Only the benchmark subprocess uses its private `LD_LIBRARY_PATH`. A later
  administrator-reviewed installation can install `libgomp1` normally.

Primary provenance:
[Qwen publisher](https://huggingface.co/Qwen/Qwen3.5-4B),
[pinned quantization](https://huggingface.co/lmstudio-community/Qwen3.5-4B-GGUF/tree/f9f88ac3e234be915e23811a6d28ea287bdb927e),
[runtime release](https://github.com/ggml-org/llama.cpp/releases/tag/b12810).

The original 2B installation, its source manifest, default launcher selection and
failed development answers were preserved. The 4B weights are present on the VPS,
not the laptop. Local candidate files contain publisher metadata/licence only.

## Observed resources and settings

The VM exposes two CPU cores from an AMD EPYC 9355P processor, with AVX2 and
AVX-512 capabilities. The processor's advertised 32-core name does not mean the
VM has 32 cores. The VM has about 7.7 GiB RAM and no swap. Before installation,
about 7.2 GiB RAM and 94 GB disk space were available.

Started one llama.cpp slot on `127.0.0.1:8082`, alias
`qwen3.5-4b-candidate`: 4,096-token context, two CPU threads, batch 256, microbatch
64, zero GPU layers and reasoning mode disabled. The model endpoint is reachable
only locally on the VPS or through an explicitly configured SSH forward. It has
not been exposed as a public unauthenticated API.

## Measured first probe

| Measurement | Result |
| --- | ---: |
| Start process to healthy response | 3.7834 seconds |
| Process RSS when ready | 4,416,872 KiB, about 4.21 GiB |
| Process RSS after probe | 4,526,172 KiB, about 4.32 GiB |
| Synthetic probe input/output | 103 / 26 tokens |
| First content | 2.4278 seconds |
| Complete response | 4.1282 seconds |
| Server prompt throughput | 42.49 tokens/second |
| Server generation throughput | 14.71 tokens/second |

The fixture asks the model to restate a fictional refund order. It returned that
order with `[S1]`. This establishes runtime operation on the VPS for that small
request. It does not establish interpretation of real judgments, correctness of
legal guidance, full-context response speed or concurrent-user capacity.

RSS includes file-backed model weights; it is not the same as permanently
reserved anonymous memory. The kernel reported about 5.38 GiB `MemAvailable`
after the probe because it includes reclaimable cache. Neither figure guarantees
that adding other services will retain the measured throughput. A full request
and the integrated application still need their own measurements.

### First full source-grounded candidate trial

Submitted the exact `grounded_json_v3` kettle request to the same private 4B
server. Its request bytes are preserved alongside the result, with a matching
SHA-256 of `7f0ca5a121b2803c4ac680de86b3a387d36ea96cc8f66f2c1ad3fb5a6fa32336`.

- 2,950 input tokens and 113 completion tokens; normal `stop` finish.
- First raw JSON content at 57.54 seconds; complete response at 67.90 seconds.
- Server throughput: 51.34 prompt tokens/second, 10.81 generated tokens/second.
- Post-request process RSS: 4,773,924 KiB, about 4.55 GiB; no process swap.

The response satisfied the structured schema but chose `insufficient_evidence`
with no source observations. It incorrectly treated the absence of exactly the
same kettle/warranty dates in other cases as preventing any useful analogy.
The application therefore rendered its fixed absence-of-evidence message. This
is a safe abstention rather than a successful scenario explanation; it does not
meet the user's requested comparison workflow. Citation validation reports no
cited identifiers because the fallback contains no substantive source claims.
The same user example has already been inspected during development, so this is
not a fresh independent evaluation.

The raw response, every stream chunk, context and mechanical validation are in
[the full trial receipt](../reports/generative/kettle_v3_4b_vps.json); the
[exact request](../reports/generative/kettle_v3_4b_vps_request.json) is retained
separately. No semantic-support or legal-correctness claim is made.

The next `grounded_json_v4` request clarified generally that comparisons may
involve different products, brands and warranty periods, and that a relevant
principle can support a draft while the user's entitlement remains unresolved.
Retrieval and source selection were unchanged. The 4B model still selected
`insufficient_evidence` without observations, explicitly treating different
vehicle/product facts as preventing comparison. This remains a failed usefulness
check. The run completed with HTTP 200, `finish_reason=stop` and an observed
upstream `[DONE]`; first raw JSON content arrived at 59.36 seconds and completion
at 70.77 seconds, using 3,029 input and 136 output tokens.
[V4 receipt](../reports/generative/kettle_v4_4b_vps.json),
[exact V4 request](../reports/generative/kettle_v4_4b_vps_request.json).

One bounded `grounded_json_v5` candidate reordered the JSON fields so source
observations preceded the coverage status. It did not force a minimum number of
observations or supply a case-specific model answer. The model then generated
three observations, but the quotation validator correctly rejected the draft:
one proposed quotation changed the source's wording and added unsupported text.
Manual inspection also found a supplier/consumer-conduct reversal and confused
conditions around limitation. This is a failed candidate, not a promoted answer
protocol or evidence of legal accuracy. No more trials were run in this bounded
comparison.

V5 used 3,062 input and 696 output tokens, first raw JSON content at 59.38 seconds,
and completion at 119.02 seconds. HTTP 200, normal `stop` and upstream `[DONE]`
were all observed. A complete transport response can still fail quotation and
interpretation checks.
[V5 receipt](../reports/generative/kettle_v5_4b_vps.json),
[exact V5 request](../reports/generative/kettle_v5_4b_vps_request.json).

Saved machine receipts:

- [VPS source manifest](../reports/generative/vps_qwen4b_source_manifest.json)
- [Startup and memory](../reports/generative/vps_qwen4b_startup_v1.json)
- [Tiny synthetic probe](../reports/generative/vps_qwen4b_startup_v1_tiny_probe.json)

## Reproduction and lifecycle

The scripts remain stdlib-only; installing a GPU framework or a paid inference
client is unnecessary. From the intended repository root:

```bash
python3 scripts/setup_llm.py --model 4b
python3 scripts/measure_llm_startup.py --model 4b --port 8082 \
  --context 4096 --report reports/generative/qwen4b_startup_new.json
```

Use a new report path for each measurement. The scripts refuse to overwrite
existing benchmark reports, preserve matching source manifests, and always bind
the model server to loopback. The measurement script leaves its recorded PID
running for subsequent source-grounding checks; stop that specific PID after
those checks. This is an ephemeral development server, not a systemd-managed
production service.

`scripts/setup_llm.py --model 2b` and the default `scripts/start_llm.py` continue
to select 2B. Explicit `--model 4b` selects the separate candidate. Candidate
selection is not promotion, legal fine-tuning or acceptance of generated advice.
