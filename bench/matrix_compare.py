#!/usr/bin/env python3
"""Cell-by-cell comparison of two matrix_bench.py runs.

A k-sweep (or any single-variable sweep) on this lane produces two 20-cell tables and
the whole question is "did anything actually move?". Eyeballing 20 pairs of medians is
how a 5% noise band gets reported as a win, so this does it arithmetically and applies
the one guard that matters on this fleet:

  A DELTA SMALLER THAN THE COMBINED SPREAD IS NOT A RESULT.

matrix_bench records, per cell, the median of n runs AND the spread (max-min over mean).
This fleet's own repeat spread runs 3-30% depending on cell, so a cell whose delta sits
inside max(spread_a, spread_b) is reported INCONCLUSIVE, not as a win or a loss. That is
deliberately conservative: with n=3 the spread is a crude dispersion estimate, and the
cost of over-claiming here is shipping a config change that does nothing.

Acceptance is carried through untouched because on a spec-decode lane it is the
mechanism -- a throughput change with no acceptance change means something other than
the drafter moved, and that is worth seeing rather than inferring.

Usage: matrix_compare.py <baseline.out> <candidate.out> [--json]
"""
import re
import sys

LINE = re.compile(
    r"RESULT\s+(?P<label>\S+)\s+kind=(?P<kind>\S+)\s+c=(?P<c>\d+)\s+"
    r"median=\s*(?P<median>[\d.]+)\s+spread=\s*(?P<spread>[\d.]+)%\s+accept=(?P<accept>[\d.]+)"
)


def load(path):
    cells, label = {}, path
    with open(path) as fh:
        for line in fh:
            m = LINE.search(line)
            if not m:
                continue
            label = m.group("label")
            cells[(m.group("kind"), int(m.group("c")))] = {
                "median": float(m.group("median")),
                "spread": float(m.group("spread")),
                "accept": float(m.group("accept")),
            }
    return label, cells


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    base_label, base = load(args[0])
    cand_label, cand = load(args[1])

    shared = sorted(set(base) & set(cand), key=lambda kc: (kc[0], kc[1]))
    missing = sorted(set(base) ^ set(cand))
    if missing:
        print("WARNING: %d cell(s) present in only one run: %s" % (len(missing), missing))

    print("COMPARE  baseline=%s  candidate=%s  shared_cells=%d"
          % (base_label, cand_label, len(shared)))
    print("%-6s %-4s %9s %9s %8s %9s %8s %8s  %s"
          % ("kind", "c", base_label[:9], cand_label[:9], "delta%",
             "noise%", "acc_b", "acc_c", "verdict"))

    wins = losses = inconc = 0
    by_kind = {}
    for kind, c in shared:
        b, k = base[(kind, c)], cand[(kind, c)]
        delta = 100.0 * (k["median"] - b["median"]) / b["median"]
        noise = max(b["spread"], k["spread"])
        if abs(delta) <= noise:
            verdict, inconc = "inconclusive", inconc + 1
        elif delta > 0:
            verdict, wins = "CANDIDATE", wins + 1
        else:
            verdict, losses = "baseline", losses + 1
        by_kind.setdefault(kind, []).append(delta)
        print("%-6s %-4d %9.1f %9.1f %+8.1f %9.1f %8.3f %8.3f  %s"
              % (kind, c, b["median"], k["median"], delta, noise,
                 b["accept"], k["accept"], verdict))

    print("\nPER-KIND MEAN DELTA (all cells, noise not applied -- direction only)")
    for kind, ds in by_kind.items():
        print("  %-6s %+6.1f%%  (cells: %s)"
              % (kind, sum(ds) / len(ds), ", ".join("%+.0f" % d for d in ds)))

    print("\nTALLY  candidate-wins=%d  baseline-wins=%d  inconclusive=%d  of %d"
          % (wins, losses, inconc, len(shared)))
    # An honest headline: if nothing clears noise, say so rather than ranking noise.
    if wins == 0 and losses == 0:
        print("HEADLINE: no cell cleared its own noise band. No difference demonstrated.")
    elif wins and not losses:
        print("HEADLINE: candidate wins %d cells, loses none." % wins)
    elif losses and not wins:
        print("HEADLINE: candidate loses %d cells, wins none." % losses)
    else:
        print("HEADLINE: MIXED -- candidate wins %d, loses %d. Decide on the traffic mix."
              % (wins, losses))


if __name__ == "__main__":
    main()
