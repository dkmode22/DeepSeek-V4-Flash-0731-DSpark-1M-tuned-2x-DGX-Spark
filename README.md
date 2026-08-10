# DeepSeek-V4-Flash-0731 - up to 653 tok/s, 3.23x1M-token context, on 2x NVIDIA DGX Spark (GB10)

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
| Long-context retrieval | **994,397-token** prompt with mid- AND deep-needle retrieval verified **on this config**; monotonic ladder 297,404 / 695,018 / 991,668 / 994,397 tokens, 4/4 PASS, two 1M runs agreeing on TTFT to 0.19 s (0.02%) |
| KV cache dtype | `nvfp4_ds_mla` (4-bit MLA latent; ~half the bytes/token of fp8_ds_mla) |

The per-kind peaks are warm measurements on the production config (spread 2.9%
on the list cell, 9.0% on json). **Acceptance is content-driven and spreads ~2.7x
across kinds, so throughput follows the content** - quote the kind with the
number, never a bare figure. json and list *plateau* between c=16 and c=32:
that is a scheduler batch-width constraint (acceptance stays flat, and 24
concurrent short sessions touch ~1% of the KV pool), so `--max-num-seqs` 32/48
is the obvious untested lever beyond this recipe.

## Pick your profile (one recipe, two schedulers)

Everything in this repo — weights, image, patches, launch script, bench kit —
is identical between profiles. Exactly two serve flags differ, and they trade
prefill speed against admission fairness and KV pool:

| | **Peak / single-tenant** (default below) | **Multi-tenant / agent fleet** |
|---|---|---|
| Flags | `--max-num-batched-tokens 8192` | `--max-num-batched-tokens 2560 --long-prefill-token-threshold 2048` |
| Prefill @ 300K/700K/1M | 1,523 / 1,138 / 951 tok/s | −8.1% / −6.4% / −5.0% |
| Decode, acceptance, needle retrieval | tables below | identical within spread |
| KV pool @ the same 24 GB pin | 3,386,611 tok (**3.23x** @ 1M) | 4,749,187 tok (**4.53x** @ 1M) |
| Short requests during a deep prefill | queue behind it (a 1M prefill holds the engine ~17 min) | admitted alongside it |
| Choose it when | this lane is the only consumer and prefill latency is king | anything interactive shares the lane |

Full measurements for the multi-tenant profile: the "what fairness costs"
section below.

Base recipe lineage: [tonyd2wild/DeepSeek-v4-Flash-0731-DSpark-1M-NVFP4-KV-2x-DGX-Spark](https://github.com/tonyd2wild/DeepSeek-v4-Flash-0731-DSpark-1M-NVFP4-KV-2x-DGX-Spark)
- this repo is that recipe carried to the **0731 release checkpoint**, plus four
runtime patches (one of them tonyd2wild's shared-expert loader fix), a KV-pin
sizing method that removes a non-deterministic profiler from the equation, a
bench kit whose numbers survive re-measurement, and the traps we hit so you
don't have to.

## Why the 0731 checkpoint (not the preview)

0731 is ~7% *slower* than the patched preview at c=12 (133 vs 143 tok/s on our
guard-loaded sibling pair). We adopted it anyway, on measured quality: blind
judge (claude-opus-4-7), 133 paired prompts, both arms patched:

- correctness **1.526 → 1.707** (t=2.79) - the decisive axis
- refusal-correctness 1.624 → 1.767 (t=2.36); overall mean +0.111 (t=2.35)
- sign test 39 wins / 21 losses / 73 ties (z=2.32)

**0731 REQUIRES the Patch-4 loader fix.** Unpatched, this checkpoint collapses to
~0.14 acceptance / ~1.68 tok/step - it is hit far harder by the shared-expert
loader bug than the preview was. Never serve 0731 without Patch 4.

## Stack

- vLLM **0.21.1rc1** fork lineage (the tonyd2wild DSpark build), Python 3.12
- torch 2.11.0+cu130, FlashInfer 0.6.12, nvidia-cutlass-dsl **4.5.1** (see
  [Upstream status](#upstream-vllm-status-as-of-0260) before "just upgrading" anything)
- Compiled for **SM121** (`TORCH_CUDA_ARCH_LIST=12.1a`) - published arm64
  "Blackwell" images target SM10x/SM110 and are NOT GB10-ready; build for 12.1a
- Weights: DeepSeek-V4-Flash-0731 NVFP4 (~79 GiB loaded per rank at TP=2)

## The four patches (`patches/`)

Bind-mounted over the installed vLLM (site-packages paths), not baked - so
rollback is "remove the mount":

| File | Mounts over | What it fixes |
|---|---|---|
| `llm_base_proposer_patched.py` | `vllm/v1/spec_decode/llm_base_proposer.py` | ragged-batch spec decode (`num_rejected`/`query_start_loc` accounting) |
| `dspark_proposer_patched.py` | `vllm/v1/spec_decode/dspark_proposer.py` | DSpark proposer side of the same ragged path |
| `scheduler_patch3.py` | `vllm/v1/core/sched/scheduler.py` | `is_prefill_chunk` chunked-prefill scheduling |
| `dspark_patch4.py` | `vllm/v1/spec_decode/dspark.py` | **the shared-expert loader fix** (tonyd2wild): the draft loader silently dropped the shared expert's w1/w3 (12 tensors, `logger.debug`, invisible at INFO), so all three MTP stages ran with their always-on expert uninitialised - output stays correct, acceptance collapses. Measured effect of this one patch: pooled acceptance 0.514 → 0.633, tok/step 3.57 → 4.16 |

All four are upstream in vLLM ≥ 0.26.0 (verified in the shipped wheel), so this
patch set is a bridge, not a fork commitment - but see
[Upstream status](#upstream-vllm-status-as-of-0260) for why you cannot move yet.

## Launch (`launch/`)

Worker first, then leader (~4-5 min to serving). See `launch/serve.sh`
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
profiler on this hardware is non-deterministic - the same GMU reported 6.42 /
7.15 / 7.70 / 8.56 GiB available across four boots on our sibling pair. The pin
makes the pool a *chosen* number instead of a dice roll (vLLM's own log says the
pin "does not respect gpu_memory_utilization" - it overrides GMU for KV sizing,
so GMU becomes belt-and-braces). Adopting the pin was worth +22.7% pool on this
pair. Size it from **vLLM's own ValueError** ("N GiB KV cache is needed … estimated
maximum model length is M"), never from arithmetic - see traps below.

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

## Multi-tenant admission variant (added 2026-08-10): what fairness costs

The recipe above is tuned for peak numbers. If this lane is the only consumer,
keep it. But if you serve **mixed traffic** — interactive agents alongside deep
documents — MNBT 8192 has a failure mode the headline tables don't show: a 1M
prefill occupies the engine for ~17 minutes, and short requests queue behind it
for the duration. We watched a fleet's worth of 2-4K-token requests time out to
the millisecond of their client budget behind exactly this.

The fix is two flags:

```
--max-num-batched-tokens 2560
--long-prefill-token-threshold 2048
```

Prompts past the threshold prefill in bounded chunks, so short requests are
admitted *alongside* a deep prefill instead of behind it. vLLM prints a warning
at boot that 2560 "may lead to suboptimal performance" with spec-decode slot
accounting — we re-ran the entire bench suite in this README under the variant
(same pair, same weights, same patches, engine otherwise idle) to price that
warning:

| Measurement | MNBT 8192 (tables above) | MNBT 2560 + LPTT 2048 | delta |
|---|---|---|---|
| KV pool (engine boot line, same 24 GB pin) | 3,386,611 tok / **3.23x** @ 1M | 4,749,187 tok / **4.53x** @ 1M | **+40%** |
| Prefill @ 300K | 1,523 tok/s (TTFT 195 s) | 1,399 tok/s (TTFT 213 s) | **−8.1%** |
| Prefill @ 700K | 1,138 (611 s) | 1,064 (652 s) | **−6.4%** |
| Prefill @ 1M | 951–954 (1,042 s) | 905 (1,094–1,097 s) | **−5.0%** |
| Peak decode, list c=16 | 653.2 | 634.3 (spread 11.3%) | within spread |
| json c=16 / code c=32 / prose c=32 | 398 / 291 / 200 | 391 / 289 / 201 | within spread |
| c=1 decode @ 1M, list | 75.58 | 76.25 | within spread |
| Spec acceptance, pooled | ~0.63–0.66 | 0.659 | unchanged |
| Needle ladder 300K/700K/1M/1M-r2 | 4/4 PASS | 4/4 PASS | unchanged |

Two 1M rungs under the variant agree on TTFT to 0.27% — the same determinism
the 8192 ladder showed. Decode is untouched because these flags govern prefill
*scheduling*, not decode; the whole cost is **5–8% prefill throughput at
depth**, largest at the shallow end where chunking overhead is proportionally
biggest.

The pool row deserves its own sentence: **the same 24 GB pin yields 40% more
KV tokens under the variant** — the boot line moved from 3,386,611 tokens
(3.23x @ 1M) to 4,749,187 (4.53x), on both ranks. On this sparse-MLA build an
MNBT-proportional prefill workspace shares the pinned KV region (the boot log
sizes its sparse-MLA warmup and compile ranges to MNBT), so shrinking MNBT
hands the difference back as KV blocks. We are stating the measured boot
lines, not the allocator's internals — size YOUR pool from your own boot line,
never from bytes-per-token arithmetic (see traps). The bigger pool is real in
use: we have sustained ~98% usage of it (~4.65M resident tokens) under
production load without OOM, and the needle ladder above passed on it. Four
full 1M-token contexts now fit concurrently.

Our verdict for shared lanes: pay it. A deep document costs itself ~5% extra
wall-clock; it stops costing everyone else their timeout budget — and you get
a 40% larger KV pool back for the trouble. Single-tenant batch lanes should
keep 8192.

A recipe can advertise `max_model_len 1048576`, be entirely honest about the
config, and still never have *proven* retrieval anywhere near it. Ours was in
exactly that position: the deepest needle-verified number behind an earlier
version of this README was measured on a **sibling 786K-config pair** and carried
across to the 1M config by inference. This is that gap closed by measurement, on
the config this repo actually publishes, with nothing changed and no relaunch:

| Prompt tokens | needle @ ~50% | needle @ ~99% | TTFT | Prefill |
|---|---|---|---|---|
| 297,404 | returned | returned | 195.2 s | 1,523.2 tok/s |
| 695,018 | returned | returned | 610.9 s | 1,137.7 tok/s |
| 991,668 | returned | returned | 1042.57 s | 951.2 tok/s |
| 994,397 (repeat) | returned | returned | 1042.38 s | 954.0 tok/s |

The repeat is the point. Two 1M runs ~19 minutes apart, fresh nonces, under
different background load, agree on TTFT to **0.19 s (0.02%)**. One pass is an
anecdote; two that agree to two decimal places are a property of the config.

**Prefill degrades smoothly, ~-19% per depth doubling, with no cliff.** That shape
is the actual finding. The failure mode worth fearing in 4-bit KV at depth is not
gradual softening - it is a hard threshold past which retrieval collapses. We have
watched a *different* model/stack in this environment go **0/3 at >=431K including
shallow needles that passed inside a 388K document**: total context length was the
killer, not needle depth, and no amount of shallower evidence predicted it. Only a
ladder distinguishes graceful degradation from a cliff. Run the ladder.

Two caveats we would rather state than have you infer:

- **Needle retrieval is a coarse probe.** It demonstrates the KV holds
  *retrievable* information at depth. It does not demonstrate that generation
  *quality* is unchanged at depth - 4-bit KV could blunt nuance without ever
  failing a needle.
- **These are discrete runs, not a soak.** Our production traffic on this lane has
  never exceeded 200K tokens, so we claim nothing about sustained deep load.

Reproduce with `bench/longctx_probe.py --target-tokens N --pool-tokens <pool>`.

## Single-user (c=1) decode vs prompt depth

The question "what is c=1 decode?" has no answer without the prompt length it was
measured at, and a headline number taken at a short prompt says nothing about a
1M-context lane. Measured on an **idle** engine - the lane was isolated from all
other traffic for the window, and every cell verifies the engine was idle before
AND after, because contended cells are worthless (on a busy engine the same 1K
cell reads 20.4 tok/s, a ~3.5x depression):

**60 cells: 4 content kinds x 5 depths x 3 repeats, all clean.** Median decode
tok/s, with median spec-decode acceptance beside it:

| Prompt tokens | list | json | code | prose |
|---|---|---|---|---|
| ~1,000 | **83.55** (a=0.97) | 68.16 (a=0.75) | 59.10 (a=0.62) | 45.25 (a=0.43) |
| ~32,000 | **82.62** (a=0.96) | 71.42 (a=0.83) | 59.32 (a=0.64) | 43.37 (a=0.42) |
| ~131,072 | **81.19** (a=0.96) | 55.82 (a=0.60) | 56.90 (a=0.64) | 42.14 (a=0.40) |
| ~524,288 | **76.55** (a=0.93) | 67.65 (a=0.89) | 53.16 (a=0.58) | 40.30 (a=0.40) |
| ~1,000,000 | **75.58** (a=0.96) | 65.71 (a=0.86) | 52.60 (a=0.62) | 36.51 (a=0.41) |

Two findings, and the second is the important one.

**1. Decode declines modestly with depth - and it is a real trend, not noise.**
`list` runs 83.55 -> 75.58 tok/s, **-9.5% across three orders of magnitude of
context**, strictly monotonic, with a repeat spread of only 1.0-4.7%. `prose` is
also monotonic at -19.3%. Prefill grows with depth of course, but it is excluded
by construction: decode is timed from the first token onward.

**2. Speculative-decode acceptance does NOT degrade with depth - which is why the
decline is small.** `list` acceptance goes 0.973 -> 0.959 (-1.4%) at ~1M; `code`
is flat (+0.6%); `prose` -5.7%. The DSpark drafter keeps hitting at a million
tokens of context. So the modest decode falloff is attributable to attention cost
over the resident KV, **not** to the drafter weakening - and that is the thing
worth knowing before sizing this lane for deep interactive work.

**Measure the FAST kind, not the slow one.** We initially ran this curve on prose
alone and concluded "flat, no measurable trend." That was wrong, for a structural
reason worth passing on: prose sits at ~0.4 acceptance and has almost no headroom
to fall, so it cannot reveal drafter degradation, and its repeat spread
(5.5-22.8%) swamps a ~10% signal. `list` at 0.97 has maximum headroom and a
1.0-4.7% spread - it is the only column precise enough to resolve the trend at
all. If you test one kind, test your fastest.

**`json` is not usable at n=3** - up to **34.6%** repeat spread, non-monotonic.
Do not read its column as a trend; it needs far more samples. We are publishing
it rather than quietly dropping it, because a column that noisy is itself a
finding about the harness.

**Kind spread is ~1.9-2.1x** (list vs prose) and widens slightly with depth.
Quote the kind and the depth, or quote neither: a bare c=1 number is unfalsifiable.

Conditions: idle engine, lane isolated from all other traffic for the window,
every cell verifying idle before AND after (on a busy engine the same 1K cell
reads 20.4 tok/s, a ~3.5x depression). 256-token samples forced with `min_tokens`
+ `ignore_eos`. Acceptance read directly from
`vllm:spec_decode_num_{accepted,draft}_tokens_total` deltas, which is only
attributable because nothing else was being served.

Reproduce with `bench/decode_at_depth.py --kinds list,json,code,prose --repeats 3`.

## Bench kit (`bench/`)

The harness discipline matters as much as the config - each rule below has
manufactured a wrong verdict for us at least once when violated:

- **`matrix_bench.py`** - 20-cell matrix (4 prompt kinds × 5 concurrencies),
  server counters only, with a **global engine warm-up before the first recorded
  cell**. The first cell of a fresh engine reads 30-40% low, per-cell warm-up
  does NOT fix it (it warms the batch width, not the engine), and acceptance
  will not reveal it - cold slows the kernels, not the drafter's hit rate.
- **`matrix_compare.py`** - calls a cell a win/loss only if the delta clears
  that cell's own measured spread; prints a TALLY.
- **`accept_probe.py`** - pooled + per-position acceptance (the position curve
  is what proves the loader patch landed).
- **`c12_repeat.py`** - repeated c=12 aggregate for a stable *prose* number.
  Honesty note (2026-08-10): this script is prose-only by construction (12x the
  same WAL prompt), so it does NOT reproduce the ~310 tok/s *mixed-kind* c=12
  headline — expect ~160 tok/s from it, which sits exactly on the prose
  concurrency curve (acceptance ~0.34 vs ~0.66 pooled mixed). The mixed
  headline comes from the 20-cell matrix; interpolate the four kinds at c=12
  and you land on ~306.
- **`longctx_probe.py`** - the depth ladder above. Nonce at byte 0 (a nonce at the
  END over shared filler is fully cache-hit and inflates prefill ~2x), two needles
  at ~50% and ~99%, prompt size converged against the server's own
  `usage.prompt_tokens` rather than a words-to-tokens guess. **Gate on the pool
  FRACTION a single request demands, not on `kv_cache_usage_perc`** - that metric
  counts *evictable* prefix-cache blocks as used, so on a long-lived engine it
  pins near 1.0 and refuses every deep request the engine would happily serve.
  `--max-pool-fraction` defaults to 0.50: we have one lane wedged at 66.5% of pool
  and one serving cleanly at 29.3%. Use `--gate-only` to test gate changes - a
  passing case otherwise falls straight through and sends the real prompt.
- **`decode_at_depth.py`** - c=1 decode rate as a function of prompt depth, which
  is a different question from prefill and needs its own harness. Forces a
  256-token sample (`min_tokens` + `ignore_eos`) because timing a rate off the
  ~20 tokens a retrieval probe emits measures scheduler jitter, and marks a cell
  **DIRTY** unless the engine was idle before AND after. Contended cells are not
  publishable: on a busy engine we measured 20.4 tok/s at ~1K against a 70.7
  idle baseline, a ~3.5x depression.
- **Never count SSE chunks for throughput** - under spec decode that measures
  steps/s and under-reads ~2.5-3x. Read `vllm:generation_tokens_total`.
- **Never quote a c=1 number without the prompt length it was measured at.**
  Ours is ~70 tok/s against a ~40-token prompt - effectively a zero-context
  decode rate, and meaningless next to a 1M-context claim.
- **Report by content kind, never one number.** Acceptance is content-driven
  and spreads ~2.3x across kinds on this model (k=5, our measurements):
  list ≈ 0.9, json ≈ 0.85, code ≈ 0.6, prose ≈ 0.4 - throughput follows it.

## Traps (the expensive lessons)

1. **The reasoning field is `message.reasoning`** (streaming: `delta.reasoning`).
   `reasoning_content` is deprecated in this protocol and **always reads empty** -
   we produced two false "thinking is broken" verdicts probing the wrong field.
   Tell: `completion_tokens` far exceeds `len(content)` while your reasoning read
   is empty. Thinking itself toggles via `--default-chat-template-kwargs
   '{"thinking":true|false}'` at serve time, and per-request
   `chat_template_kwargs` **does** override the default.
2. **MLA KV bytes/token do not scale with nominal element width**, and the KV
   *pool* and the max-seq-len *floor* are different quantities (the floor also
   carries the drafter's KV). Read both from the boot log; never derive one from
   the other or from bit-width.
3. **Cold-engine benches lie by 30-40%** on the first cell and acceptance won't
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
   **minimum across ranks** - the leader's "available KV" log line is not the
   binding value, and growing engine memory can silently starve a co-resident
   model that keeps answering health checks while its inference is dead.

## Upstream vLLM status (as of 0.26.0)

We evaluated moving to upstream vLLM 0.26.0 (A/B against this build) and rolled
back. What we found, so you don't rediscover it:

- **All four patches are upstream** (≥0.26.0, verified in the shipped wheel -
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
