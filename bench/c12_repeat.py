#!/usr/bin/env python3
"""Repeated c=12 aggregate decode, to decide acceptance criterion 5.

criterion 5 is "decode c=12 aggregate >= the current build's on the SAME pair".
A single sample cannot settle a sub-10% gap: prior fleet measurement on this
class of run showed a ~11% spread across repeats (88.1-98.1 on the u5/u6 fast
lane). So we take N samples and compare medians, and we print the whole
distribution so the reader can see the overlap rather than trusting one number.

Method is copied verbatim from warm_throughput.decode_phase: server counters
(vllm:generation_tokens_total) over the wall-clock window, fresh UUID per
prompt so nothing is prefix-cached, temperature 0, and content OR reasoning
counted as output (a thinking turn can return empty content and still be
healthy).

Usage: c12_repeat.py <base_url> <label> [n_samples] [concurrency]
"""
import concurrent.futures as cf
import json
import statistics
import sys
import time
import urllib.request
import uuid

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "run"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 5
CONC = int(sys.argv[4]) if len(sys.argv) > 4 else 12
MODEL = "deepseek-v4-flash-dspark"


def counters():
    out = {}
    raw = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    for line in raw.splitlines():
        if line.startswith("#"):
            continue
        for key in ("vllm:generation_tokens_total",
                    "vllm:spec_decode_num_accepted_tokens_total",
                    "vllm:spec_decode_num_draft_tokens_total"):
            if line.startswith(key + "{"):
                out[key] = out.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


def chat(prompt, max_tokens=512, timeout=1800):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    b = json.load(urllib.request.urlopen(req, timeout=timeout))
    msg = b["choices"][0]["message"]
    text = (msg.get("content") or "") + (
        msg.get("reasoning_content") or msg.get("reasoning") or "")
    return text


def sample():
    prompts = [
        "Request %s. Write a detailed technical explanation of how "
        "write-ahead logging keeps a database consistent across a crash. "
        "Be specific and thorough." % uuid.uuid4()
        for _ in range(CONC)
    ]
    before = counters()
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=CONC) as ex:
        results = list(ex.map(chat, prompts))
    dt = time.time() - t0
    after = counters()
    gen = after.get("vllm:generation_tokens_total", 0) - \
        before.get("vllm:generation_tokens_total", 0)
    acc = after.get("vllm:spec_decode_num_accepted_tokens_total", 0) - \
        before.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    dr = after.get("vllm:spec_decode_num_draft_tokens_total", 0) - \
        before.get("vllm:spec_decode_num_draft_tokens_total", 0)
    ok = sum(1 for c in results if c.strip())
    return gen / dt, (acc / dr if dr else float("nan")), ok, dt


def main():
    print("=" * 74)
    print("c=%d REPEAT  label=%s  n=%d" % (CONC, LABEL, N))
    print("=" * 74)
    vals, accs = [], []
    # one discard run: the first heavy burst pays batch-N graph/autotune
    v, a, ok, dt = sample()
    print("  warm-discard  agg=%7.1f tok/s  accept=%.3f  ok=%d/%d  wall=%.1fs"
          % (v, a, ok, CONC, dt))
    for i in range(N):
        v, a, ok, dt = sample()
        vals.append(v)
        accs.append(a)
        print("  sample %d      agg=%7.1f tok/s  accept=%.3f  ok=%d/%d  wall=%.1fs"
              % (i + 1, v, a, ok, CONC, dt))
    print("-" * 74)
    print("  median  = %7.1f tok/s" % statistics.median(vals))
    print("  mean    = %7.1f tok/s" % statistics.fmean(vals))
    print("  min/max = %7.1f / %7.1f  (spread %.1f%%)"
          % (min(vals), max(vals), 100.0 * (max(vals) - min(vals)) / statistics.fmean(vals)))
    print("  accept median = %.3f" % statistics.median(accs))
    print("RESULT %s c%d median=%.1f" % (LABEL, CONC, statistics.median(vals)))


if __name__ == "__main__":
    main()
