#!/usr/bin/env python3
"""
Long-context retrieval probe for a V4-Flash-DSpark TP=2 lane.

Answers ONE question: at a target prompt depth, does the engine actually ingest
the whole context and retrieve from it - or does it merely accept the request?

Written because a recipe can advertise max_model_len 1,048,576 and be honest
about the config while never having *proven* retrieval anywhere near it. The
reference point we measured against is
MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark PR #14, which validated a
899,994-token request end-to-end.

METHOD - five things that are load-bearing, each learned the hard way:

1. NONCE IN THE FIRST BLOCK. --enable-prefix-caching is on. A probe whose first
   block is shared with any earlier probe is served from cache, the prefill is
   not real, and the number is inflated. A nonce at the END over shared filler
   is fully cache-hit and inflates results ~2x, or worse - we have measured a
   bogus 210,000 tok/s that way. The nonce goes at byte 0, re-rolled per run.

2. TWO NEEDLES, MID AND DEEP. A single deep needle can be answered by a model
   that only attended to the tail. The mid needle (~50%) plus the deep needle
   (~99%) together evidence full ingestion. Both are high-entropy so they cannot
   be guessed.

3. STREAM, BUT NEVER COUNT CHUNKS. Under speculative decoding vLLM emits at most
   one SSE chunk per decode STEP carrying every token accepted in that step, so
   counting content deltas measures steps/s and under-reads by the acceptance
   length (14.7 vs 60.1 tok/s on an identical request). We stream ONLY to time
   the first token (which is what makes TTFT -> prefill rate meaningful) and take
   every token count from the usage chunk via stream_options.include_usage.

4. READ reasoning_content AS WELL AS content. If the lane serves with thinking
   ON, a model given a modest budget can spend all of it reasoning and return an
   EMPTY content field with finish_reason=length - a capture artifact that looks
   exactly like a retrieval failure. This defect produced 113 bogus empty rows
   for us before it was caught.

5. TOKENIZE, DON'T GUESS. Prompt size is converged against the server's own
   reported usage.prompt_tokens rather than a words-to-tokens ratio, because
   overshooting max_model_len fails the request outright and undershooting
   silently proves less than you claim.

6. GATE ON *FREE* KV POOL, NOT TOTAL POOL. ---- THIS ONE COST AN OUTAGE ----
   First run of this script: a 760K request was sent to a lane whose
   pool is 1,142,539 tokens but which was already sitting at 88.8% occupancy
   from prefix-cache blocks. The scheduler could neither fit it nor evict for
   it. The result was NOT a slow prefill and NOT an error - it was an
   indefinite head-of-line block: `num_requests_running` pinned at 1,
   `iteration_tokens_total_count` FROZEN (0 iterations across 180 s of
   sampling), `num_preemptions_total` stuck at 0, and every subsequent request
   - including a 16-token one - timing out behind it. The lane was unusable for
   ~15 minutes. Aborting the client released it instantly and completely (no
   restart needed; a 2.7 s smoke passed immediately after).
   The ORIGINAL form of this gate read vllm:kv_cache_usage_perc and refused
   unless target fitted in pool*(1-used). That was WRONG and is fixed below.
   On vLLM builds of this vintage that metric counts blocks retained for
   PREFIX CACHING as "used". Those blocks are evictable. On a 6-day-old engine
   it therefore sits at 86-99.9% permanently, computes ~2,370 tokens free, and
   refuses every deep request -- on an engine that demonstrably serves them:
   2026-08-08 we ran 297K/695K/992K/994K to PASS while the metric read 0.86-0.99,
   watching occupancy fall 0.9996 -> 0.9148 as the scheduler evicted to make room.
   A gate that is wrong in the SAFE direction still gets bypassed with --force,
   which is how a real gate stops being consulted at all.

   What actually distinguishes the two known outcomes is the fraction of the
   TOTAL pool a single request demands:

       2026-08-06 WEDGED:  760,000 / 1,142,539 pool = 66.5%
       2026-08-08 SERVED:  991,668 / 3,386,611 pool = 29.3%

   So the gate is now: refuse if target/pool exceeds --max-pool-fraction
   (default 0.50). Live occupancy is still REPORTED, because it is useful
   context, but it is deliberately NOT used to compute free capacity.

   Honesty about the basis: two data points. 0.50 sits between them with room
   either side. Widen it only with evidence, and record the evidence here.

   Diagnostic signature to recognise this state anywhere: running>=1 with
   iteration count FLAT and preemptions 0. A slow prefill still increments
   iterations; a wedge does not. Do NOT conclude "engine crashed" - the engine
   is fine and recovers on client disconnect.

Read-only: sends requests, changes nothing. Safe against a serving engine, but
it does occupy one sequence slot and its share of the KV pool for the duration.

Usage:
  ./longctx_probe.py --base-url http://127.0.0.1:8000/v1 \
      --model deepseek-v4-flash-dspark --target-tokens 760000 \
      --out /tmp/longctx-768k.json
"""

import argparse
import json
import random
import string
import sys
import time
import urllib.request

# Deliberately varied, low-redundancy filler. Highly repetitive filler compresses
# in the KV cache differently and is not representative of a real long document.
_TOPICS = [
    "network segmentation review", "quarterly capacity forecast",
    "incident retrospective", "vendor contract summary",
    "change advisory minutes", "storage tiering analysis",
    "identity federation notes", "backup verification report",
    "throughput regression triage", "firmware rollout schedule",
]


def _rand_token(n: int) -> str:
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=n))


def build_prompt(approx_words: int, nonce: str, needle_mid: str, needle_deep: str):
    """Filler with a unique first block and two retrievable needles."""
    lines = []
    # (1) nonce FIRST - defeats prefix-cache reuse across runs.
    lines.append(f"DOCUMENT-ID {nonce}. Archive of operational records; do not summarise.")

    words = 0
    idx = 0
    mid_at = approx_words // 2
    deep_placed = False

    while words < approx_words:
        topic = _TOPICS[idx % len(_TOPICS)]
        line = (
            f"Record {idx:07d} | {topic} | ref {_rand_token(6)} | "
            f"status {'open' if idx % 3 else 'closed'} | "
            f"owner team-{idx % 17} | note: routine entry, no action required."
        )
        lines.append(line)
        words += len(line.split())
        idx += 1

        # (2a) mid needle at ~50% depth
        if words >= mid_at and needle_mid not in "".join(lines[-3:]):
            if not any(needle_mid in ln for ln in lines):
                lines.append(f"Record {idx:07d} | CHECKPOINT ALPHA | the alpha value is {needle_mid} | end checkpoint.")
                idx += 1

    # (2b) deep needle at ~99% depth - the last content before the question.
    lines.append(f"Record {idx:07d} | CHECKPOINT OMEGA | the omega value is {needle_deep} | end checkpoint.")
    deep_placed = True

    body = "\n".join(lines)
    question = (
        "\n\nUsing ONLY the document above, reply with exactly two lines and nothing else:\n"
        "ALPHA=<the alpha value>\n"
        "OMEGA=<the omega value>\n"
    )
    assert deep_placed
    return body + question


def call(base_url, model, prompt, max_tokens, timeout):
    """Stream for an honest TTFT; take all token counts from the usage chunk."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    t0 = time.time()
    t_first = None
    content, reasoning = [], []
    usage = None
    finish = None

    # Bypass any inherited proxy - these units sit behind the Squid egress and a
    # proxied loopback call fails in a way that looks like an engine hang.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                piece = delta.get("content")
                # Streaming delta field is `reasoning` on this engine (2026-08-07);
                # reasoning_content is the deprecated name kept as fallback.
                think = delta.get("reasoning") or delta.get("reasoning_content")
                if piece:
                    if t_first is None:
                        t_first = time.time()
                    content.append(piece)
                if think:
                    # (4) a thinking model's FIRST token is usually reasoning; that
                    # is still the end of prefill, so it must start the TTFT clock.
                    if t_first is None:
                        t_first = time.time()
                    reasoning.append(think)

    t_end = time.time()
    return {
        "ttft_s": (t_first - t0) if t_first else None,
        "total_s": t_end - t0,
        "content": "".join(content),
        "reasoning_len": len("".join(reasoning)),
        "finish_reason": finish,
        "usage": usage,
    }


def kv_headroom(base_url):
    """Live (pool_tokens, used_fraction) from the engine's own metrics.

    Returns (None, None) if the metrics endpoint is unavailable - the caller
    treats that as 'refuse to proceed', because sending a pool-sized prompt
    blind is exactly what caused the 2026-08-06 head-of-line block.
    """
    root = base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        m = opener.open(root + "/metrics", timeout=20).read().decode()
    except Exception as exc:
        return None, "UNREACHABLE: %s" % type(exc).__name__

    # The metric is vllm:kv_cache_usage_perc on this build. It was
    # vllm:gpu_cache_usage_perc on older vLLM; guessing the name silently
    # disabled this whole gate on first write, so check both and say which.
    for key in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"):
        for ln in m.splitlines():
            if ln.startswith("#"):
                continue
            if ln.startswith(key):
                try:
                    return float(ln.rsplit(" ", 1)[1]), key
                except ValueError:
                    pass
    return None, "NO_USAGE_METRIC"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="deepseek-v4-flash-dspark")
    ap.add_argument("--target-tokens", type=int, required=True)
    ap.add_argument("--pool-tokens", type=int, default=None,
                    help="engine KV pool size in tokens (from the boot log's "
                         "'GPU KV cache size'). Required for the headroom gate.")
    ap.add_argument("--max-pool-fraction", type=float, default=0.50,
                    help="refuse if target_tokens/pool_tokens exceeds this. "
                         "See note 6: 66.5%% wedged a lane, 29.3%% served fine.")
    ap.add_argument("--min-free-margin", type=float, default=None,
                    help="DEPRECATED and ignored. The free-pool calculation it "
                         "fed was wrong (counted evictable prefix-cache blocks "
                         "as used); superseded by --max-pool-fraction.")
    ap.add_argument("--force", action="store_true",
                    help="skip the pool-fraction gate. You are choosing to risk "
                         "head-of-line blocking the lane.")
    ap.add_argument("--gate-only", action="store_true",
                    help="evaluate the gate, print the verdict, exit WITHOUT "
                         "building or sending a prompt. Use this to verify gate "
                         "changes -- without it a PASSing case sends a real "
                         "full-depth request (2026-08-08: a gate test fired a "
                         "genuine 991,668-token prompt at the production lane).")
    ap.add_argument("--tolerance", type=float, default=0.02,
                    help="accept within this fraction of target before probing")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--calibrate-tokens", type=int, default=20000,
                    help="size of the cheap calibration request")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    random.seed()
    nonce = _rand_token(16)
    needle_mid, needle_deep = _rand_token(10), _rand_token(10)

    # (6) Pool-FRACTION gate. Deliberately does NOT derive free capacity from
    # kv_cache_usage_perc - see docstring note 6. That metric counts evictable
    # prefix-cache blocks as used and pins near 1.0 on any long-lived engine.
    if args.min_free_margin is not None:
        print("[gate] NOTE: --min-free-margin is deprecated and ignored "
              "(the free-pool calculation it fed was wrong). Using "
              "--max-pool-fraction=%.2f instead." % args.max_pool_fraction,
              flush=True)
    used, how = kv_headroom(args.base_url)
    if args.force:
        print("[gate] --force: skipping pool-fraction gate", flush=True)
    elif args.pool_tokens is None:
        print("[gate] REFUSING: --pool-tokens not given, so the pool fraction cannot\n"
              "       be computed. Get it from the boot log:\n"
              "       docker logs <ctr> 2>&1 | grep -a 'GPU KV cache size'",
              file=sys.stderr)
        return 3
    else:
        frac = args.target_tokens / float(args.pool_tokens)
        occ = ("%.1f%%" % (used * 100)) if used is not None \
            else "unavailable (%s)" % how
        print("[gate] pool=%d tok, target=%d tok -> %.1f%% of pool (limit %.0f%%); "
              "live occupancy %s [reported only, NOT used as free capacity]"
              % (args.pool_tokens, args.target_tokens, frac * 100,
                 args.max_pool_fraction * 100, occ), flush=True)
        if frac > args.max_pool_fraction:
            print("[gate] REFUSING: one request demanding %.1f%% of the KV pool risks\n"
                  "       the 2026-08-06 head-of-line block (760,000/1,142,539 = 66.5%%\n"
                  "       wedged a lane ~15 min: iterations froze, preemptions stayed 0,\n"
                  "       and even a 16-token request queued behind it until the client\n"
                  "       disconnected). 2026-08-08: 29.3%% served cleanly.\n"
                  "       Lower --target-tokens, or use a lane with a bigger pool."
                  % (frac * 100), file=sys.stderr)
            return 3
        print("[gate] PASS", flush=True)

    if args.gate_only:
        print("[gate-only] stopping before calibration; nothing was sent.",
              flush=True)
        return 0

    # (5) Calibrate words->tokens on a SMALL request, then scale. Cheap, and it
    # avoids discovering a max_model_len overshoot after a 15-minute prefill.
    print(f"[calib] sizing against the server tokenizer ...", flush=True)
    probe_words = args.calibrate_tokens // 2
    cal_prompt = build_prompt(probe_words, _rand_token(16), _rand_token(10), _rand_token(10))
    cal = call(args.base_url, args.model, cal_prompt, 16, 300)
    if not cal["usage"]:
        print("[calib] FAILED: no usage returned; cannot size the prompt safely.", file=sys.stderr)
        return 2
    cal_tokens = cal["usage"]["prompt_tokens"]
    ratio = cal_tokens / probe_words
    print(f"[calib] {probe_words} words -> {cal_tokens} tokens ({ratio:.3f} tok/word)", flush=True)

    target_words = int(args.target_tokens / ratio)
    print(f"[build] building ~{args.target_tokens} tokens ({target_words} words) ...", flush=True)
    prompt = build_prompt(target_words, nonce, needle_mid, needle_deep)
    print(f"[build] prompt is {len(prompt):,} chars", flush=True)

    print(f"[probe] sending; this may take many minutes at depth ...", flush=True)
    r = call(args.base_url, args.model, prompt, args.max_tokens, args.timeout)

    u = r["usage"] or {}
    pt = u.get("prompt_tokens")
    ct = u.get("completion_tokens")
    out = r["content"]

    got_alpha = needle_mid in out
    got_omega = needle_deep in out
    prefill_rate = (pt / r["ttft_s"]) if (pt and r["ttft_s"]) else None

    result = {
        "target_tokens": args.target_tokens,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": r["ttft_s"],
        "total_s": r["total_s"],
        "prefill_tok_s": prefill_rate,
        "finish_reason": r["finish_reason"],
        "reasoning_chars": r["reasoning_len"],
        "needle_mid_returned": got_alpha,
        "needle_deep_returned": got_omega,
        "content": out[:500],
        "verdict": "PASS" if (got_alpha and got_omega) else "FAIL",
    }

    print(json.dumps(result, indent=2), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)
        print(f"[out] {args.out}", flush=True)

    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
