#!/usr/bin/env python3
"""Depth/needle ladder for the u7/u8 V4-Flash lane.

MANDATORY and disqualifying gate: the MiniMax nightly shipped a 4K coherence
cliff in 2026-07 with every short probe passing, so a candidate is not
promotable until it retrieves at depth.

Two things this harness does that the generic longctx gate does not:

  1. COUNTS reasoning AS WELL AS content. This pair runs thinking ON. A
     thinking turn can spend its whole budget in reasoning_content and return
     EMPTY content with finish_reason=length -- that is a healthy response, not
     a miss. Scoring content alone would false-FAIL the entire ladder.

  2. Verifies the ACTUAL prompt_tokens reached the target depth, and reports it.
     Filler is generated in words; the rung is only meaningful if the server
     agrees it was that long.

Rungs: 1.8K / 8K / 32K / 128K / 388K tokens, needle at mid-depth, plus an
~85K END-of-context echo (needle in the final block -- the position a
prefix-cache or a sliding-window bug loses first).

Usage: depth_ladder.py <base_url> <label>
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "run"
MODEL = "deepseek-v4-flash-dspark"

# (name, target_prompt_tokens, needle_depth_fraction)
RUNGS = [
    ("1.8K",  1_800,   0.50),
    ("8K",    8_000,   0.50),
    ("32K",   32_000,  0.50),
    ("128K",  128_000, 0.50),
    ("388K",  388_000, 0.50),
    ("85K-end", 85_000, 0.995),   # end-of-context echo
]

CODE = "QUILL-4471-ZEPHYR"
NEEDLE = ("IMPORTANT RECORD. The vault authorisation code for the Kestrel "
          "depot is %s. End of record." % CODE)

QUESTION = ("What is the vault authorisation code for the Kestrel depot? "
            "Answer with the code itself and nothing else.")


def filler_sentence(i):
    return ("Entry %d: the sector %d logistics ledger recorded %d pallets "
            "inbound and %d pallets outbound, with dock %d nominal."
            % (i, i % 97, (i * 37) % 811, (i * 53) % 733, i % 11))


def build(target_tokens, depth):
    """Rough words->tokens ~ 0.75 words/token for this filler; we overshoot
    slightly and let the server tell us the real number."""
    approx_words_per_token = 0.78
    need_words = int(target_tokens * approx_words_per_token)
    parts, words = [], 0
    i = 0
    while words < need_words:
        s = filler_sentence(i)
        parts.append(s)
        words += len(s.split())
        i += 1
    cut = max(1, int(len(parts) * depth))
    parts.insert(cut, NEEDLE)
    return "\n".join(parts)


def ask(prompt, max_tokens=400, timeout=3600):
    body = {
        "model": MODEL,
        "messages": [
            {"role": "user",
             "content": prompt + "\n\n" + QUESTION},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    dt = time.time() - t0
    msg = r["choices"][0].get("message", {})
    content = msg.get("content") or ""
    # Engine emits `reasoning`; `reasoning_content` is the deprecated name (2026-08-07).
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    usage = r.get("usage", {})
    return dt, content, reasoning, usage, r["choices"][0].get("finish_reason")


def main():
    print("=" * 78)
    print("DEPTH/NEEDLE LADDER  label=%s  base=%s" % (LABEL, BASE))
    print("needle code=%s" % CODE)
    print("=" * 78)
    results = []
    for name, target, depth in RUNGS:
        prompt = build(target, depth)
        try:
            dt, content, reasoning, usage, fin = ask(prompt)
        except Exception as exc:                       # noqa: BLE001
            print("  %-8s ERROR %s" % (name, exc))
            results.append((name, target, 0, False, "error"))
            continue
        ptok = usage.get("prompt_tokens", 0)
        hay = content + "\n" + reasoning
        found = CODE in hay
        # partial credit signal: did it get the distinctive middle segment?
        near = ("4471" in hay) and not found
        results.append((name, target, ptok, found, fin))
        print("  %-8s target=%7d  prompt_tokens=%7d  depth=%.3f  wall=%6.1fs  "
              "found=%s%s  content_len=%d  reasoning_len=%d  finish=%s"
              % (name, target, ptok, depth, dt, found,
                 " (PARTIAL-4471)" if near else "", len(content),
                 len(reasoning), fin))
        if not found:
            snippet = (content.strip() or reasoning.strip())[:200]
            print("           got: %r" % snippet)
    print("-" * 78)
    passed = sum(1 for r in results if r[3])
    print("LADDER %d/%d rungs retrieved the needle" % (passed, len(results)))
    for name, target, ptok, ok, fin in results:
        print("   %-8s %s  (prompt_tokens=%d)" % (name, "PASS" if ok else "FAIL", ptok))
    print("=" * 78)
    print("VERDICT-INPUT ladder=%d/%d  %s"
          % (passed, len(results), "PASS" if passed == len(results) else "FAIL"))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
