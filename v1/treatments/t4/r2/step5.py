"""Step 5: why are the low-rated players low-rated?

Approach: call the bottom 25% of OVR+ in fifa1000.csv "low-rated". Fit a
ridge regression that predicts OVR+ from all other columns, using
standardized features so the coefficients can be compared. For each
column, its share of the low group's rating shortfall is
coef * (low-group mean - overall mean). This gives OVR points lost
because of that column. The most negative shares are the most to blame.
Ridge keeps the shares stable when stats are correlated.
"""
import json

import numpy as np
from sklearn.linear_model import RidgeCV

from step1 import load

TARGET = "OVR+"
LOW_FRACTION = 0.25


def blame_low_rated(header, X, low_fraction=LOW_FRACTION):
    t = header.index(TARGET)
    feats = [c for c in header if c != TARGET]
    F = X[:, [header.index(c) for c in feats]]
    ovr = X[:, t]

    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    model = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Z, ovr)

    low = ovr <= np.quantile(ovr, low_fraction)
    gap = Z[low].mean(axis=0)            # low-group mean minus overall mean, in SDs
    contrib = model.coef_ * gap          # OVR points this column costs the low group
    order = np.argsort(contrib)          # most negative first
    shortfall = ovr[low].mean() - ovr.mean()
    return feats, contrib, gap, model.coef_, order, low, shortfall, model.score(Z, ovr)


def main():
    header, X = load()
    feats, contrib, gap, coef, order, low, shortfall, r2 = blame_low_rated(header, X)
    print(f"Low-rated = bottom {LOW_FRACTION:.0%} by OVR+ ({low.sum()} players); "
          f"their mean OVR is {shortfall:+.1f} vs. everyone (model R^2 = {r2:.2f}).")
    print("Columns that cost low-rated players the most OVR points:")
    print(f"{'rank':>4} {'column':<22} {'gap (SD)':>8} {'weight':>7} {'OVR lost':>8}")
    for r, j in enumerate(order[:10], 1):
        print(f"{r:>4} {feats[j]:<22} {gap[j]:>8.2f} {coef[j]:>7.2f} {contrib[j]:>8.2f}")
    top = [feats[j] for j in order[:3]]
    print(f"\nLow-rated players are low mainly because of weak {', '.join(top)}.")
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
