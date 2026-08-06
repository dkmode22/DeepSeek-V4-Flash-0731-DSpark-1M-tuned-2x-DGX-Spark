#!/usr/bin/env python3
"""Concurrency x prompt-type throughput matrix for a V4 lane.

Produces the cells for a characterisation table: for each of 4 canonical prompt types
and each concurrency, the aggregate decode throughput in tok/s.

METHOD (the parts that matter, all learned the hard way on this fleet):
  * SERVER COUNTERS ONLY (vllm:generation_tokens_total over the wall-clock window).
    Never SSE deltas -- under spec-decode one delta carries a whole accepted step, so
    streaming under-reports by the acceptance length.
  * FRESH uuid4 in every prompt. The engines run enable_prefix_caching, so a repeated
    prompt is a cache hit and reports a fake number.
  * ONE DISCARDED WARM RUN per cell, because the first heavy burst at a given batch
    width pays cudagraph/autotune costs that are not representative.
  * PLUS A GLOBAL ENGINE WARM-UP before the first cell (added 2026-08-02). The
    per-cell discard warms the BATCH WIDTH, not the ENGINE -- so on a freshly booted
    engine the very FIRST cell of the whole run is still cold and reads low. This is
    not hypothetical: the banked k=5 control (matrix-u7u8-mns12.out) has
    prose c=1 = 27.5 tok/s, while the same config re-measured warm gives 38.2-41.3.
    That single cold cell manufactured an apparent "+48% win for k=3" that a paired
    warm re-measure showed to be ~0%. Acceptance is NOT affected by cold (0.376 cold
    vs 0.372 warm) -- only throughput is -- so an acceptance check will NOT catch it.
    Cells after roughly the fifth reproduce fine, so the damage is concentrated in
    whichever kind/conc the loop happens to visit first.
  * MEDIAN of n, and the SPREAD is printed with it. This fleet's own repeat spread runs
    10-30% depending on ambient load, so a bare median without its spread invites a
    false comparison.
  * Acceptance is reported per cell too: on this stack throughput is acceptance-driven,
    and prose vs structured content differ by ~2x in acceptance, which is exactly what
    the prompt-type axis is for.

Usage: matrix_bench.py <base_url> <label> [n] [conc-csv] [max_tokens] [kinds-csv]
Emits one RESULT line per cell so a partial run is still readable.

kinds-csv restricts which prompt families run (default: all four). Use it to re-measure
ONE column without paying for a full 20-cell matrix -- e.g. re-running a column that was
measured on a cold engine. The GLOBAL WARM-UP still exercises ALL four kinds regardless
of the filter, because the point of it is to settle the engine, not to warm the cells
being recorded; narrowing that would reintroduce the very artifact it exists to prevent.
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
N = int(sys.argv[3]) if len(sys.argv) > 3 else 3
CONCS = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1,4,8,16,32").split(",")]
MAXTOK = int(sys.argv[5]) if len(sys.argv) > 5 else 512
KINDS = [k.strip() for k in sys.argv[6].split(",")] if len(sys.argv) > 6 else None
MODEL = "deepseek-v4-flash-dspark"

# The same four families accept_probe uses, so acceptance numbers are comparable to it.
# They deliberately span the acceptance range: structured/repetitive content drafts far
# better than free prose.
PROMPTS = {
    "prose": ("Request %s. Write a detailed technical explanation of how write-ahead "
              "logging keeps a database consistent across a crash. Be specific and "
              "thorough."),
    "json": ("Request %s. Return a JSON array of 12 objects. Each object must have the "
             "keys id, name, department, salary, active. Output only JSON."),
    "code": ("Request %s. Write a Python class implementing an LRU cache with get and "
             "put in O(1), using a dict and a doubly linked list. Include docstrings."),
    "list": ("Request %s. List the first 120 prime numbers as a comma-separated "
             "sequence, ten per line."),
}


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


def chat(prompt, timeout=2400):
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": MAXTOK, "temperature": 0}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    b = json.load(urllib.request.urlopen(req, timeout=timeout))
    m = b["choices"][0]["message"]
    # A thinking-ON lane can return EMPTY content with finish_reason=length and still be
    # healthy -- count reasoning too, or u7/u8 reads as broken.
    return (m.get("content") or "") + (m.get("reasoning_content") or m.get("reasoning") or "")


def sample(kind, conc):
    prompts = [PROMPTS[kind] % uuid.uuid4() for _ in range(conc)]
    before = counters()
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=conc) as ex:
        res = list(ex.map(chat, prompts))
    dt = time.time() - t0
    after = counters()
    gen = after.get("vllm:generation_tokens_total", 0) - before.get("vllm:generation_tokens_total", 0)
    acc = after.get("vllm:spec_decode_num_accepted_tokens_total", 0) - \
        before.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    dr = after.get("vllm:spec_decode_num_draft_tokens_total", 0) - \
        before.get("vllm:spec_decode_num_draft_tokens_total", 0)
    return gen / dt, (acc / dr if dr else float("nan")), sum(1 for c in res if c.strip()), dt


print("MATRIX %s  base=%s  n=%d  concs=%s  max_tokens=%d  started %s"
      % (LABEL, BASE, N, CONCS, MAXTOK, time.strftime("%FT%TZ", time.gmtime())))

# Validate the kind filter BEFORE the warm-up, not after: the warm-up costs ~7 min on a
# real engine, and discovering a typo'd kind only after paying for it is a waste that
# testing caught. Cheap checks go first.
RECORD = [k for k in PROMPTS if KINDS is None or k in KINDS]
if KINDS:
    unknown = [k for k in KINDS if k not in PROMPTS]
    if unknown:
        print("ABORT %s unknown kind(s) %s -- valid: %s"
              % (LABEL, unknown, list(PROMPTS)))
        sys.exit(2)
    print("KINDS %s recording %s only (warm-up still covers all %d)"
          % (LABEL, RECORD, len(PROMPTS)))
sys.stdout.flush()

# Global engine warm-up -- see the WHY in the module docstring. Deliberately runs the
# WIDEST configured concurrency across every prompt kind: that is the batch width whose
# kernels/autotune take longest to settle, and touching all four kinds exercises the
# different decode paths (structured vs free prose) before any cell is recorded.
# Cost is a couple of minutes against a ~55 min matrix; the alternative is a silently
# understated first cell, which is far more expensive than the time it saves.
WARM_CONC = max(CONCS)
print("WARMUP %s conc=%d over %d kinds (discarded, not a cell)"
      % (LABEL, WARM_CONC, len(PROMPTS)))
_t0 = time.time()
for _kind in PROMPTS:
    try:
        sample(_kind, WARM_CONC)
    except Exception as e:                       # a warm-up failure must not abort the run
        print("WARMUP %s kind=%s ERROR %s" % (LABEL, _kind, str(e)[:90]))
print("WARMUP %s done in %.0fs" % (LABEL, time.time() - _t0))
sys.stdout.flush()

for kind in RECORD:
    for conc in CONCS:
        try:
            sample(kind, conc)                      # discard: warms this batch width
            vals, accs = [], []
            for _ in range(N):
                v, a, ok, dt = sample(kind, conc)
                vals.append(v)
                accs.append(a)
            med = statistics.median(vals)
            spread = 100.0 * (max(vals) - min(vals)) / statistics.fmean(vals)
            print("RESULT %s kind=%-6s c=%-3d median=%7.1f spread=%5.1f%% accept=%.3f"
                  % (LABEL, kind, conc, med, spread, statistics.median(accs)))
        except Exception as e:
            print("RESULT %s kind=%-6s c=%-3d ERROR %s" % (LABEL, kind, conc, str(e)[:90]))
        sys.stdout.flush()
print("MATRIX %s DONE %s" % (LABEL, time.strftime("%FT%TZ", time.gmtime())))
