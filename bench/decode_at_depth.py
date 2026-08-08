#!/usr/bin/env python3
"""Single-user (c=1) DECODE rate and spec-decode ACCEPTANCE vs prompt depth,
per content kind.

Answers three questions our earlier prose-only curve could not:

  1. Is decode flat with depth for the kinds that actually go fast? The first
     curve used prose filler, and prose is this model's WORST acceptance kind
     (~0.35 vs ~0.96 for list). Acceptance at 0.35 has almost no headroom to
     fall, so if the DSpark drafter degrades with context depth, prose is the
     one kind that would HIDE it. list has maximum headroom and exposes it.
  2. Does acceptance itself hold at depth? Measured DIRECTLY from
     vllm:spec_decode_num_{accepted,draft}_tokens_total deltas, not inferred
     from throughput. This is the mechanism question.
  3. What is the noise floor? The n=1 predecessor produced a 131K cell that was
     the FASTEST of five (+28% above mean) -- not sensible as a trend, so noise
     exceeded the -15.4% end-to-end signal and no curve could be claimed.
     Repeats fix that.

WHY THIS IS CHEAP. At a given depth the filler is IDENTICAL across kinds and
repeats; only the trailing instruction differs. So the first request at each
depth pays the prefill and every sibling is a prefix-cache hit. 4 kinds x 3
repeats x 5 depths = 60 cells but only 5 real prefills.

  A cache-hit prefill is CORRECT here and must not be copied into a prefill
  benchmark, where it inflates results ~2x or worse. We are timing DECODE; we
  WANT the KV resident and then to generate against it. The cell that paid the
  prefill is recorded (`paid_prefill`) because its TTFT is not comparable to
  its siblings'.

ENGINE-WIDE METRICS REQUIRE ISOLATION. Acceptance deltas are read from
engine-global counters, so they are only attributable to this harness if nothing
else is served during the run. Take the lane out of service first -- if it sits
behind a proxy or router, stop that, not the engine. Every cell still self-marks
DIRTY unless the engine was idle before AND after, but that check cannot detect
another client's traffic that starts and finishes between two samples; only real
isolation makes the acceptance figures trustworthy.

Method rules inherited from longctx_probe.py (each cost us something):
  - STREAM ONLY TO TIME THE FIRST TOKEN. Under speculative decoding vLLM emits
    at most one SSE chunk per decode STEP carrying every token accepted in that
    step, so counting content deltas measures steps/s and under-reads by the
    acceptance length. Token counts come from the usage chunk.
  - MIN_COMPLETION tokens per cell via min_tokens + ignore_eos: timing a rate
    off the ~20 tokens a retrieval probe emits measures scheduler jitter.
  - READ reasoning_content AS WELL AS content.
  - TOKENIZE, DON'T GUESS: prompt size converged against the server's own
    usage.prompt_tokens.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo "
         "lima mike november oscar papa quebec romeo sierra tango uniform "
         "victor whiskey xray yankee zulu").split()

# The four canonical kinds, matching matrix_bench.py so numbers are comparable.
KINDS = {
    "prose": ("Write a detailed technical explanation of how write-ahead logging "
              "keeps a database consistent across a crash. Be specific and thorough."),
    "json": ("Return a JSON array of 12 objects. Each object must have the keys "
             "id, name, department, salary, active. Output only JSON."),
    "code": ("Write a Python class implementing an LRU cache with get and put in "
             "O(1), using a dict and a doubly linked list. Include docstrings."),
    "list": ("List the first 120 prime numbers as a comma-separated sequence, "
             "ten per line."),
}


def _open(url, payload=None, timeout=60):
    if payload is None:
        return urllib.request.urlopen(url, timeout=timeout)
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def counters(root):
    """(running, waiting, accepted, draft) from engine-global metrics."""
    try:
        m = _open(root + "/metrics", timeout=20).read().decode()
    except Exception:
        return None, None, None, None
    run = wait = acc = drf = None
    for ln in m.splitlines():
        if ln.startswith("#"):
            continue
        if ln.startswith("vllm:num_requests_running"):
            run = float(ln.rsplit(" ", 1)[1])
        elif ln.startswith("vllm:num_requests_waiting{"):
            wait = float(ln.rsplit(" ", 1)[1])
        elif ln.startswith("vllm:spec_decode_num_accepted_tokens_total"):
            acc = (acc or 0.0) + float(ln.rsplit(" ", 1)[1])
        elif ln.startswith("vllm:spec_decode_num_draft_tokens_total"):
            drf = (drf or 0.0) + float(ln.rsplit(" ", 1)[1])
    return run, wait, acc, drf


def filler(nwords, seed):
    out, x = [], seed
    for _ in range(nwords):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(WORDS[x % len(WORDS)])
    return " ".join(out)


def one_cell(base, model, prompt, max_tokens, timeout):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "min_tokens": max_tokens,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.time()
    ttft = None
    pt = ct = None
    for raw in _open(base + "/chat/completions", payload, timeout):
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            break
        try:
            obj = json.loads(body)
        except Exception:
            continue
        if obj.get("usage"):
            pt = obj["usage"].get("prompt_tokens")
            ct = obj["usage"].get("completion_tokens")
        for ch in obj.get("choices") or []:
            d = ch.get("delta") or {}
            if ttft is None and (d.get("content") or d.get("reasoning_content")):
                ttft = time.time() - t0
    return pt, ct, ttft, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="deepseek-v4-flash-dspark")
    ap.add_argument("--depths", default="1000,32000,131072,524288,1000000")
    ap.add_argument("--kinds", default="list,json,code,prose")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--spec-k", type=int, default=5,
                    help="num_speculative_tokens, for tokens-per-step derivation")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = args.base_url.rsplit("/v1", 1)[0]
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    unknown = [k for k in kinds if k not in KINDS]
    if unknown:
        print("unknown kinds %s; known: %s" % (unknown, list(KINDS)), file=sys.stderr)
        return 2

    probe_words = 10000
    r = _open(args.base_url + "/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": filler(probe_words, 11)}],
        "max_tokens": 1, "temperature": 0.0}, 300)
    tpw = json.loads(r.read())["usage"]["prompt_tokens"] / probe_words
    print("[calib] %.4f tok/word" % tpw, flush=True)

    rows = []
    for depth in [int(x) for x in args.depths.split(",")]:
        # ONE filler per depth -> siblings are prefix-cache hits.
        base_text = filler(max(1, int(depth / tpw)), seed=depth)
        first_at_depth = True
        for kind in kinds:
            for rep in range(args.repeats):
                r0, w0, a0, d0 = counters(root)
                pt, ct, ttft, total = one_cell(
                    args.base_url, args.model,
                    base_text + "\n\n" + KINDS[kind],
                    args.max_tokens, args.timeout)
                r1, w1, a1, d1 = counters(root)

                dec_s = total - (ttft or 0.0)
                rate = (ct / dec_s) if (ct and dec_s > 0) else None
                acc = drafted = accept = tps = None
                if None not in (a0, a1, d0, d1):
                    acc, drafted = a1 - a0, d1 - d0
                    if drafted > 0:
                        accept = acc / drafted
                        tps = args.spec_k * accept + 1.0
                dirty = not (r0 in (0.0, 1.0) and r1 in (0.0, 1.0)
                             and (w0 or 0) == 0 and (w1 or 0) == 0)
                rows.append({
                    "depth": depth, "kind": kind, "repeat": rep,
                    "paid_prefill": first_at_depth,
                    "prompt_tokens": pt, "completion_tokens": ct,
                    "ttft_s": ttft, "total_s": total, "decode_s": dec_s,
                    "decode_tok_s": rate,
                    "accepted": acc, "drafted": drafted,
                    "acceptance": accept, "tokens_per_step": tps,
                    "contended": dirty,
                })
                print("[cell] %9s %-5s r%d | decode %6.2f t/s | accept %s | ttft %7.1fs%s%s"
                      % (f"{pt:,}" if pt else "?", kind, rep, rate or -1,
                         ("%.3f" % accept) if accept is not None else "  n/a",
                         ttft or -1,
                         " | PREFILL" if first_at_depth else "",
                         " | DIRTY" if dirty else ""), flush=True)
                first_at_depth = False

    # Summary: median across repeats, per (depth, kind), clean cells only.
    print("\n=== median decode tok/s (clean cells) ===", flush=True)
    hdr = "%10s | " % "depth" + " | ".join("%-14s" % k for k in kinds)
    print(hdr, flush=True)
    for depth in sorted({r["depth"] for r in rows}):
        cells = []
        for kind in kinds:
            vals = [r["decode_tok_s"] for r in rows
                    if r["depth"] == depth and r["kind"] == kind
                    and not r["contended"] and r["decode_tok_s"]]
            accs = [r["acceptance"] for r in rows
                    if r["depth"] == depth and r["kind"] == kind
                    and not r["contended"] and r["acceptance"] is not None]
            if vals:
                cells.append("%6.2f a=%.2f" % (statistics.median(vals),
                                               statistics.median(accs) if accs else -1))
            else:
                cells.append("%-14s" % "-")
        print("%10s | " % f"{depth:,}" + " | ".join("%-14s" % c for c in cells), flush=True)

    ndirty = sum(1 for r in rows if r["contended"])
    print("\n%d/%d cells clean." % (len(rows) - ndirty, len(rows)), flush=True)
    if ndirty:
        print("DIRTY cells are NOT publishable -- re-run those.", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)
        print("[out] " + args.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
