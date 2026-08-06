# DeepSeek-V4-Flash-0731 — up to 653 tok/s, 3.23x1M-token context, on 2x NVIDIA DGX Spark (GB10)

Serving recipe for **DeepSeek-V4-Flash-0731 (NVFP4)** across **two DGX Spark units
(GB10, SM121) with TP=2** at a full **1,048,576-token context**, with DSpark
speculative decoding and 4-bit MLA KV cache.

Headline, measured on the live pair:

| Metric | Value |
|---|---|
| Max model len | **1,048,576** tokens |
| GPU KV cache pool | **3,386,611 tokens** (3.23x concurrency at full 1M) |
| Peak decode, per content kind | **list 653.2 tok/s** (c=16, accept 0.96) · **json 398.2** (c=16, 0.80) · code 291.1 (c=32, 0.57) · prose 200.1 (c=32, 0.35) |
| Mixed-kind aggregate | **~310 tok/s** at c=12 (322 re-measured after the KV pin; up from 147 before the explicit cudagraph capture ladder) |
| Spec-decode acceptance (k=5, pooled) | **0.63** / **4.16 tokens per step** |
| Long-context retrieval | **694,321-token** prompt with mid- AND deep-needle retrieval verified (measured on the sibling 786K-config pair; same engine + patches) |
| KV cache dtype | `nvfp4_ds_mla` (4-bit MLA latent; ~half the bytes/token of fp8_ds_mla) |

The per-kind peaks are warm measurements on the production config (spread 2.9%
on the list cell, 9.0% on json). **Acceptance is content-driven and spreads ~2.7x
across kinds, so throughput follows the content** — quote the kind with the
number, never a bare figure. json and list *plateau* between c=16 and c=32:
that is a scheduler batch-width constraint (acceptance stays flat, and 24
concurrent short sessions touch ~1% of the KV pool), so `--max-num-seqs` 32/48
is the obvious untested lever beyond this recipe.

Base recipe lineage: [tonyd2wild/DeepSeek-v4-Flash-0731-DSpark-1M-NVFP4-KV-2x-DGX-Spark](https://github.com/tonyd2wild/DeepSeek-v4-Flash-0731-DSpark-1M-NVFP4-KV-2x-DGX-Spark)
— this repo is that recipe carried to the **0731 release checkpoint**, plus four
runtime patches (one of them tonyd2wild's shared-expert loader fix), a KV-pin
sizing method that removes a non-deterministic profiler from the equation, a
bench kit whose numbers survive re-measurement, and the traps we hit so you
don't have to.

## Why the 0731 checkpoint (not the preview)

0731 is ~7% *slower* than the patched preview at c=12 (133 vs 143 tok/s on our
guard-loaded sibling pair). We adopted it anyway, on measured quality: blind
judge (claude-opus-4-7), 133 paired prompts, both arms patched:

- correctness **1.526 → 1.707** (t=2.79) — the decisive axis
- refusal-correctness 1.624 → 1.767 (t=2.36); overall mean +0.111 (t=2.35)
- sign test 39 wins / 21 losses / 73 ties (z=2.32)

**0731 REQUIRES the Patch-4 loader fix.** Unpatched, this checkpoint collapses to
~0.14 acceptance / ~1.68 tok/step — it is hit far harder by the shared-expert
loader bug than the preview was. Never serve 0731 without Patch 4.

## Stack

- vLLM **0.21.1rc1** fork lineage (the tonyd2wild DSpark build), Python 3.12
- torch 2.11.0+cu130, FlashInfer 0.6.12, nvidia-cutlass-dsl **4.5.1** (see
  [Upstream status](#upstream-vllm-status-as-of-0260) before "just upgrading" anything)
- Compiled for **SM121** (`TORCH_CUDA_ARCH_LIST=12.1a`) — published arm64
  "Blackwell" images target SM10x/SM110 and are NOT GB10-ready; build for 12.1a
- Weights: DeepSeek-V4-Flash-0731 NVFP4 (~79 GiB loaded per rank at TP=2)

## The four patches (`patches/`)

Bind-mounted over the installed vLLM (site-packages paths), not baked — so
rollback is "remove the mount":

| File | Mounts over | What it fixes |
|---|---|---|
| `llm_base_proposer_patched.py` | `vllm/v1/spec_decode/llm_base_proposer.py` | ragged-batch spec decode (`num_rejected`/`query_start_loc` accounting) |
| `dspark_proposer_patched.py` | `vllm/v1/spec_decode/dspark_proposer.py` | DSpark proposer side of the same ragged path |
| `scheduler_patch3.py` | `vllm/v1/core/sched/scheduler.py` | `is_prefill_chunk` chunked-prefill scheduling |
| `dspark_patch4.py` | `vllm/v1/spec_decode/dspark.py` | **the shared-expert loader fix** (tonyd2wild): the draft loader silently dropped the shared expert's w1/w3 (12 tensors, `logger.debug`, invisible at INFO), so all three MTP stages ran with their always-on expert uninitialised — output stays correct, acceptance collapses. Measured effect of this one patch: pooled acceptance 0.514 → 0.633, tok/step 3.57 → 4.16 |

All four are upstream in vLLM ≥ 0.26.0 (verified in the shipped wheel), so this
patch set is a bridge, not a fork commitment — but see
[Upstream status](#upstream-vllm-status-as-of-0260) for why you cannot move yet.

## Launch (`launch/`)

Worker first, then leader (~4–5 min to serving). See `launch/serve.sh`
(`ROLE=worker` then `ROLE=leader`) and `launch/common.env`. The serve flags
that carry the numbers:

```
--tensor-parallel-size 2
--max-model-len 1048576
--max-num-seqs 24
--max-num-batched-tokens 8192
--kv-cache-dtype nvfp4_ds_mla
--block-size 256
--kv-cache-memory-bytes 24000000000
--gpu-memory-utilization 0.90
--speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}'
--compilation-config '{"cudagraph_capture_sizes":[2,4,6,12,24,48,72,96,144],"max_cudagraph_capture_size":144}'
--tokenizer-mode deepseek_v4 --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4
--enable-prefix-caching --async-scheduling --enable-chunked-prefill --enable-flashinfer-autotune
```

Three of these deserve explanation:

**The KV pin (`--kv-cache-memory-bytes`) is the load-bearing trick.** The memory
profiler on this hardware is non-deterministic — the same GMU reported 6.42 /
7.15 / 7.70 / 8.56 GiB available across four boots on our sibling pair. The pin
makes the pool a *chosen* number instead of a dice roll (vLLM's own log says the
pin "does not respect gpu_memory_utilization" — it overrides GMU for KV sizing,
so GMU becomes belt-and-braces). Adopting the pin was worth +22.7% pool on this
pair. Size it from **vLLM's own ValueError** ("N GiB KV cache is needed … estimated
maximum model length is M"), never from arithmetic — see traps below.

**The explicit cudagraph capture ladder took c=12 from 147 → 310 tok/s.** With
spec k=5, each accepted step advances up to k+1=6 tokens, so the default
power-of-two ladder has no useful multiple where the batch actually lands.
Capture sizes that are multiples of 6 (12, 24, 48, 72, 96, 144) put decode on
graphs instead of eager. You can probe ladder questions offline in ~30 s with
`EngineArgs(...).create_engine_config()` instead of a 12-minute relaunch.

**Spec k=5 requires `--max-num-seqs` divisible by 6** (ragged batch alignment;
you get garbled output otherwise, not an error). 24 satisfies it.

`common.env` notes: `VLLM_USE_B12X_MOE=1` is a speed flag on this stack (=0
silently falls back to a ~2x-slower MoE path). `VLLM_USE_BREAKABLE_CUDAGRAPH`
must be **0** (one published image auto-enables it; measured −28.6% single-stream
decode). Never set `VLLM_USE_V2_MODEL_RUNNER=1` (hard-rejects DSpark spec decode)
and never enable `VLLM_USE_B12X_FP8_GEMM` on this build (DeepGEMM layout assert
in drafter warmup).

## Bench kit (`bench/`)

The harness discipline matters as much as the config — each rule below has
manufactured a wrong verdict for us at least once when violated:

- **`matrix_bench.py`** — 20-cell matrix (4 prompt kinds × 5 concurrencies),
  server counters only, with a **global engine warm-up before the first recorded
  cell**. The first cell of a fresh engine reads 30–40% low, per-cell warm-up
  does NOT fix it (it warms the batch width, not the engine), and acceptance
  will not reveal it — cold slows the kernels, not the drafter's hit rate.
- **`matrix_compare.py`** — calls a cell a win/loss only if the delta clears
  that cell's own measured spread; prints a TALLY.
- **`accept_probe.py`** — pooled + per-position acceptance (the position curve
  is what proves the loader patch landed).
- **`c12_repeat.py`** — repeated c=12 aggregate for a stable headline number.
- **Never count SSE chunks for throughput** — under spec decode that measures
  steps/s and under-reads ~2.5–3x. Read `vllm:generation_tokens_total`.
- **Report by content kind, never one number.** Acceptance is content-driven
  and spreads ~2.3x across kinds on this model (k=5, our measurements):
  list ≈ 0.9, json ≈ 0.85, code ≈ 0.6, prose ≈ 0.4 — throughput follows it.

## Traps (the expensive lessons)

1. **The reasoning field is `message.reasoning`** (streaming: `delta.reasoning`).
   `reasoning_content` is deprecated in this protocol and **always reads empty** —
   we produced two false "thinking is broken" verdicts probing the wrong field.
   Tell: `completion_tokens` far exceeds `len(content)` while your reasoning read
   is empty. Thinking itself toggles via `--default-chat-template-kwargs
   '{"thinking":true|false}'` at serve time, and per-request
   `chat_template_kwargs` **does** override the default.
2. **MLA KV bytes/token do not scale with nominal element width**, and the KV
   *pool* and the max-seq-len *floor* are different quantities (the floor also
   carries the drafter's KV). Read both from the boot log; never derive one from
   the other or from bit-width.
3. **Cold-engine benches lie by 30–40%** on the first cell and acceptance won't
   catch it. Warm globally first; re-measure your baseline in the same session
   you measure a candidate.
4. **A leader can be alive-but-headless**: if the worker rank dies during warmup
   (e.g. an NVRM `NV_ERR_NO_MEMORY` in the MLA warmup, exit 0), the leader still
   answers `/healthz` and `/v1/models` while stalling on shm_broadcast. Liveness
   is not evidence.
5. **Prefill-activation memory scales with `--max-num-batched-tokens`, not with
   the KV pin and not with max-model-len.** If a rank dies in sparse-MLA warmup,
   shrinking KV will not move the failure; lower the chunk size instead (costs
   long-prompt prefill speed).
6. If two units co-host other GPU services: TP sizes the pool from the
   **minimum across ranks** — the leader's "available KV" log line is not the
   binding value, and growing engine memory can silently starve a co-resident
   model that keeps answering health checks while its inference is dead.

## Upstream vLLM status (as of 0.26.0)

We evaluated moving to upstream vLLM 0.26.0 (A/B against this build) and rolled
back. What we found, so you don't rediscover it:

- **All four patches are upstream** (≥0.26.0, verified in the shipped wheel —
  upstream's shared-expert fix is cleaner than the original: it scopes stacked
  rules to `model.layers.*` instead of narrowing the mapping).
- **But `nvfp4_ds_mla` does not exist upstream, and generic `nvfp4` KV is
  explicitly refused for MLA models** ("nvfp4 KV cache is not supported with MLA
  backends"). Best upstream offer is `fp8_ds_mla`: measured on identical
  hardware and memory budget, that is a **27.3% smaller KV pool** (and a 2.6%
  lower context ceiling). The 4-bit MLA KV in this fork is the whole reason the
  1M context fits.
- **Upstream 0.26.0 crashes in its own warmup on SM120-family GPUs with DSpark
  spec decode**: `_deepseek_v4_sparse_mla_decode_autotune` calls
  `sparse_mla_sm120_paged_attention` with `num_tokens=5`, which FlashInfer
  rejects (`Decode (num_tokens <= 64) must go through sparse_mla_sm120_decode_dsv4`).
  The engine dies before binding a port.
- **Dependency skew hazard**: vLLM 0.26.0 pins `nvidia-cutlass-dsl==4.6.0`
  exactly but declares only `quack-kernels>=0.4.0`. A pre-existing quack 0.4.1
  satisfies that floor, survives the upgrade, and then crashes in
  `determine_available_memory` (`cutlass.cute.core` has no `ThrMma`, removed in
  4.6.0). If you experiment with 0.26: `pip install vllm==0.26.0 --upgrade
  quack-kernels`, and never pipe the install through `tail` in a Dockerfile RUN
  (the layer takes the pipe's exit code and a failed install ships a
  "successful" image).

Net: stay on this recipe until upstream supports nvfp4 MLA KV **and** fixes the
SM120 sparse-MLA decode warmup. When both land, the patch mounts here retire
cleanly.

## License

Apache-2.0. The four patch files are modified copies of vLLM source files and
retain their upstream SPDX headers and copyright. Recipe lineage credit:
[tonyd2wild](https://github.com/tonyd2wild) (base DSpark recipe and the
shared-expert loader fix); [vLLM project](https://github.com/vllm-project/vllm);
DeepSeek for the model.
