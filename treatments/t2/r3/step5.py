"""Step 5: why are the low-rated players low-rated?

Strategy:
  1. Reuse step2's label_spread to label a representative sample across the
     quality range.
  2. Split the labelled players into "low-rated" (bottom third by OVR+) and
     the rest.
  3. For every free stat, measure how far the low-rated players fall below
     the rest, in standard deviations. The std is taken over all 1,000
     players, because free columns cost nothing to read.
     Also show step3's Pearson correlation of each stat with OVR.
  4. The stats with the largest standardised shortfall are the most to blame.
"""
import json

from step1 import load, num
from step2 import label_spread
from step3 import pearson

GOALS = {"OVR+", "Age-"}
LOW_SHARE = 1 / 3


def col_mean(rows, c):
    vals = [v for v in (num(r.get(c)) for r in rows) if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def col_std(rows, c):
    vals = [v for v in (num(r.get(c)) for r in rows) if v is not None]
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5


def main():
    rows = load()
    labels = label_spread(rows)
    idx = sorted(labels, key=lambda i: labels[i]["OVR+"])
    cut = max(1, round(len(idx) * LOW_SHARE))
    low = [rows[i] for i in idx[:cut]]
    rest = [rows[i] for i in idx[cut:]]
    ovr = [labels[i]["OVR+"] for i in idx]

    stats = [c for c in rows[0] if c not in GOALS]
    result = []
    for c in stats:
        sd = col_std(rows, c)
        gap = (col_mean(rest, c) - col_mean(low, c)) / sd if sd else 0.0
        pairs = [(num(rows[i].get(c)), o) for i, o in zip(idx, ovr)]
        pairs = [(x, o) for x, o in pairs if x is not None]
        r = pearson([x for x, _ in pairs], [o for _, o in pairs]) if pairs else 0.0
        result.append((gap, r, c))
    result.sort(reverse=True)

    lo_max = labels[idx[cut - 1]]["OVR+"]
    print(f"Labelled {len(idx)} players; low-rated = bottom {cut} (OVR <= {lo_max:.0f})")
    print("Stat                  LowMean  RestMean  Gap(sd)  r(OVR)")
    for gap, r, c in result[:15]:
        print(f"{c:<20}  {col_mean(low, c):>7.1f}  {col_mean(rest, c):>8.1f}  "
              f"{gap:>7.2f}  {r:>6.2f}")
    print(json.dumps({"stats": [c for _, _, c in result[:3]]}))


if __name__ == "__main__":
    main()
