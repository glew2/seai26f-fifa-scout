"""Step 5: why are the low-rated players low-rated?

Reuses step2's spread labelling, which buys 50 OVR labels spread over the
quality proxy, so both weak and strong players are covered. It also reuses
step1's loader and step3's Spearman correlation.

The bottom third of the labelled players by OVR form the "low-rated" group.
For every free stat we measure how far that group falls below the other
labelled players, in standard deviations across all 1,000 players.
A stat only counts as "to blame" if it also rises with OVR across the
labelled sample, which means its Spearman rho must be positive.
The 3 largest gaps are the answer.
"""
import json

from oracle import spent
from step1 import load
from step2 import spread_labels
from step3 import spearman

GOALS = ("OVR+", "Age-")


def main():
    rows = load()
    labelled = spread_labels(rows)
    ids = sorted(labelled, key=labelled.get)
    low = ids[:len(ids) // 3]
    rest = ids[len(ids) // 3:]
    ovr = [labelled[i] for i in ids]

    stats = [c for c in rows[0] if c not in GOALS]
    table = []
    for c in stats:
        allv = [r[c] for r in rows]
        m = sum(allv) / len(allv)
        sd = (sum((v - m) ** 2 for v in allv) / len(allv)) ** 0.5 or 1.0
        lo = sum(rows[i][c] for i in low) / len(low)
        hi = sum(rows[i][c] for i in rest) / len(rest)
        rho = spearman([rows[i][c] for i in ids], ovr)
        table.append((c, lo, hi, (hi - lo) / sd, rho))

    blamed = sorted((t for t in table if t[4] > 0), key=lambda t: -t[3])
    cut = max(labelled[i] for i in low)
    print(f"Labelled {spent()} players; low-rated = bottom third (OVR <= {cut:.0f}, n={len(low)})")
    print(f"{'stat':>20} {'low mean':>9} {'rest mean':>10} {'gap (sd)':>9} {'rho':>6}")
    for c, lo, hi, g, rho in blamed[:10]:
        print(f"{c:>20} {lo:>9.1f} {hi:>10.1f} {g:>9.2f} {rho:>6.2f}")
    top = [t[0] for t in blamed[:3]]
    print("Low-rated players are held back most by: " + ", ".join(top))
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
