"""Step 5: why are the low-rated players low-rated? Blame the free stats where they fall furthest short.

Using at most 50 oracle labels on a representative sample, a stat is blamed when:
  1) it goes with OVR+ (Spearman rho > 0 among labelled players), and
  2) the low-rated players (bottom quarter of labelled OVR+) are far below the rest on it.
Blame = shortfall (in pool standard deviations) x rho.
"""
import json

import numpy as np

from oracle import spent
from step1 import BUDGET, load
from step2 import diverse_labels
from step3 import spearman

LOW_SHARE = 0.25


def main():
    _, names, X = load()
    labels = diverse_labels(X, X[:0])
    idx = np.array(sorted(labels))
    ovr = np.array([labels[i]["OVR+"] for i in idx])

    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)  # pool-standardized free stats
    Zl = Z[idx]
    low = ovr <= np.quantile(ovr, LOW_SHARE)

    gap = Zl[~low].mean(0) - Zl[low].mean(0)
    rho = np.array([spearman(Zl[:, j], ovr) if np.ptp(Zl[:, j]) > 0 else 0.0
                    for j in range(len(names))])
    blame = np.where((rho > 0) & (gap > 0), gap * rho, 0.0)
    order = np.argsort(-blame)

    print(f"Labelled {spent()} players (budget {BUDGET}). "
          f"Low-rated = OVR+ <= {np.quantile(ovr, LOW_SHARE):.0f} ({low.sum()} players) "
          f"vs rest ({(~low).sum()} players, mean OVR {ovr[~low].mean():.1f} vs {ovr[low].mean():.1f}).")
    print(f"{'stat':>20} {'low mean':>9} {'rest mean':>10} {'gap(sd)':>8} {'rho':>6} {'blame':>7}")
    for j in order[:10]:
        print(f"{names[j]:>20} {X[idx][low, j].mean():>9.1f} {X[idx][~low, j].mean():>10.1f} "
              f"{gap[j]:>8.2f} {rho[j]:>6.2f} {blame[j]:>7.2f}")
    top = [names[j] for j in order[:3]]
    print("Answer: low-rated players fall shortest on " + ", ".join(top) + ".")
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
