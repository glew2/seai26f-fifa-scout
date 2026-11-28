"""Step 5: why are the low-rated players low-rated?

Idea: call the bottom quarter of players by OVR+ "low-rated". For every other
stat, measure how far the low-rated group falls behind everyone else, in
standard deviations (a standardized mean gap, like Cohen's d). The stats with
the biggest shortfall are the ones most to blame. Age- is left out because
being young is not a weakness in a stat.
"""
import json

import numpy as np

from step1 import load


def blame_stats(header, X, q=25):
    """Return (stats sorted by shortfall, worst first; OVR cut-off; low mask)."""
    ovr = X[:, header.index("OVR+")]
    cut = np.percentile(ovr, q)
    low = ovr <= cut
    gaps = []
    for j, c in enumerate(header):
        if c in ("OVR+", "Age-"):
            continue
        a, b = X[low, j], X[~low, j]
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) or 1.0
        gaps.append((c, (a.mean() - b.mean()) / pooled, a.mean(), b.mean()))
    gaps.sort(key=lambda g: g[1])
    return gaps, cut, low


def main():
    header, X = load()
    gaps, cut, low = blame_stats(header, X)
    print(f"Players: {len(X)}; 'low-rated' means OVR <= {cut:.0f} "
          f"({low.sum()} players)")
    print("Gap = how many std devs the low-rated group trails everyone else\n")
    print(f"{'stat':>20} {'low mean':>9} {'others':>8} {'gap':>6}")
    for c, d, a, b in gaps[:10]:
        print(f"{c:>20} {a:>9.1f} {b:>8.1f} {d:>6.2f}")
    print("\n(These are associations: low-rated players are weakest here.)")
    print(json.dumps({"stats": [g[0] for g in gaps[:3]]}))


if __name__ == "__main__":
    main()
