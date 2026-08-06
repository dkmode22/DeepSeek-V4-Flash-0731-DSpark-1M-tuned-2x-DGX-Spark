#!/usr/bin/env python3
"""DSpark acceptance probe — pooled + PER-POSITION, from SERVER COUNTERS only.

Why per-position: tonyd2wild's shared-expert loader fix (Patch 4) has a published
signature. Unpatched -> patched, per draft position:
    0.631 / 0.282 / 0.181 / 0.114 / 0.067   ->   0.826 / 0.725 / 0.572 / 0.471 / 0.399
Pooled acceptance alone cannot tell you whether the patch LANDED; the position
curve can. If position-5 stays under ~0.35 the patch did not take effect.

Never counts SSE deltas: under DSpark one delta carries a whole accepted step, so
streaming under-reports by the acceptance length. We diff
`vllm:spec_decode_num_{accepted,draft}_tokens_total` and the per-position family.

Usage: accept_probe.py <base_url> <label> [max_tokens]
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "run"
MAXTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 400
MODEL = "deepseek-v4-flash-dspark"

# Mixed set, deliberately spanning the acceptance range. Acceptance is
# CONTENT-driven (structured high, prose low), so a single prompt is not a
# meaningful number -- we report per-prompt and pooled.
PROMPTS = [
    ("technical-prose",
     "Explain how speculative decoding works in a large language model server, "
     "covering the draft model, the target model's verification step, and why "
     "rejected tokens cost nothing in output quality. Be specific and thorough."),
    ("json-structured",
     "Return a JSON array of 12 objects. Each object must have the keys "
     "\"id\" (integer), \"name\" (string), \"region\" (string), \"active\" (boolean) "
     "and \"score\" (float). Output only JSON, no prose."),
    ("code-generation",
     "Write a Python class implementing a fixed-size LRU cache with get and put "
     "methods in O(1), using a dict plus a doubly linked list. Include docstrings "
     "and a short usage example."),
    ("prime-list",
     "List the first 120 prime numbers, comma separated, on one line."),
]


def counters():
    out = {}
    pos = {}
    raw = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    for line in raw.splitlines():
        if line.startswith("#"):
            continue
        for key in ("vllm:spec_decode_num_accepted_tokens_total",
                    "vllm:spec_decode_num_draft_tokens_total",
                    "vllm:spec_decode_num_drafts_total",
                    "vllm:generation_tokens_total"):
            if line.startswith(key + "{"):
                out[key] = out.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
        if line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total{"):
            p = line.split('position="', 1)[1].split('"', 1)[0]
            pos[int(p)] = pos.get(int(p), 0.0) + float(line.rsplit(" ", 1)[1])
    return out, pos


def ask(prompt, thinking_note):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": MAXTOK,
        "stream": False,
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1200))
    dt = time.time() - t0
    usage = r.get("usage", {})
    msg = r["choices"][0].get("message", {})
    # A thinking-ON turn can return EMPTY content with finish_reason=length.
    # That is a healthy response, not a failure -- count content OR reasoning.
    # FIELD NAME (2026-08-07): this engine emits `message.reasoning`; the protocol
    # explicitly renames the DEPRECATED `reasoning_content` to `reasoning` (fork AND
    # upstream 0.26). Reading only reasoning_content printed reasoning=0 on every
    # thinking response and manufactured a false "thinking broken" verdict on 08-06.
    # Current name first, deprecated as fallback for older engines.
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    return dt, usage.get("completion_tokens", 0), len(content), len(reasoning), \
        r["choices"][0].get("finish_reason")


def main():
    print("=" * 78)
    print("ACCEPTANCE PROBE  label=%s  base=%s  max_tokens=%d" % (LABEL, BASE, MAXTOK))
    print("=" * 78)
    tot_a = tot_d = 0.0
    tot_pos_before = None
    grand0, gpos0 = counters()
    rows = []
    for name, prompt in PROMPTS:
        c0, p0 = counters()
        dt, ctoks, clen, rlen, fin = ask(prompt, name)
        c1, p1 = counters()
        a = c1.get("vllm:spec_decode_num_accepted_tokens_total", 0) - \
            c0.get("vllm:spec_decode_num_accepted_tokens_total", 0)
        d = c1.get("vllm:spec_decode_num_draft_tokens_total", 0) - \
            c0.get("vllm:spec_decode_num_draft_tokens_total", 0)
        nd = c1.get("vllm:spec_decode_num_drafts_total", 0) - \
            c0.get("vllm:spec_decode_num_drafts_total", 0)
        gen = c1.get("vllm:generation_tokens_total", 0) - \
            c0.get("vllm:generation_tokens_total", 0)
        acc = (a / d) if d else float("nan")
        tps = (a + nd) / nd if nd else float("nan")   # accepted + 1 bonus per step
        rows.append((name, acc, tps, gen / dt if dt else 0, ctoks, clen, rlen, fin))
        print("  %-16s accept=%.3f  tok/step=%.3f  tok/s=%6.1f  "
              "completion=%4d  content=%5d  reasoning=%5d  finish=%s"
              % (name, acc, tps, gen / dt if dt else 0, ctoks, clen, rlen, fin))
        tot_a += a
        tot_d += d
    grand1, gpos1 = counters()
    nd_all = grand1.get("vllm:spec_decode_num_drafts_total", 0) - \
        grand0.get("vllm:spec_decode_num_drafts_total", 0)
    pooled = (tot_a / tot_d) if tot_d else float("nan")
    print("-" * 78)
    print("POOLED acceptance = %.4f   (accepted %d / drafted %d)"
          % (pooled, int(tot_a), int(tot_d)))
    print("POOLED tok/step   = %.3f   (over %d drafts)"
          % (((tot_a + nd_all) / nd_all) if nd_all else float("nan"), int(nd_all)))
    print("PER-POSITION acceptance (denominator = number of drafts):")
    ref_before = [0.631, 0.282, 0.181, 0.114, 0.067]
    ref_after = [0.826, 0.725, 0.572, 0.471, 0.399]
    for i in sorted(gpos1):
        delta = gpos1[i] - gpos0.get(i, 0.0)
        rate = (delta / nd_all) if nd_all else float("nan")
        rb = ref_before[i] if i < len(ref_before) else float("nan")
        ra = ref_after[i] if i < len(ref_after) else float("nan")
        print("   pos%d  %.3f      (tonyd2wild unpatched %.3f / patched %.3f)"
              % (i, rate, rb, ra))
    print("=" * 78)
    print("VERDICT-INPUT pooled=%.4f  gate=0.40  %s"
          % (pooled, "PASS" if pooled >= 0.40 else "FAIL"))


if __name__ == "__main__":
    main()
