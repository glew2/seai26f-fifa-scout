"""Step 5: why are the low-rated players low-rated?

Approach: reuse step1's loader and step2's ridge model.
1. "Low-rated" = bottom quarter of players by OVR+.
2. Fit step2's ridge pipeline (standardized stats -> OVR+) on all players.
3. For each low-rated player, a stat's contribution = coef * standardized value.
   This is how many OVR points that stat moves him away from the average player.
4. Average over the low-rated group. The most negative stats are the most to blame.
"""
import json

import numpy as np

from step1 import load_data
from step2 import candidate_models, TARGET

LOW_QUANTILE = 25
TOP_K = 3


def main():
    header, data = load_data()
    t = header.index(TARGET)
    X, y = np.delete(data, t, axis=1), data[:, t]
    feats = [c for c in header if c != TARGET]

    model = candidate_models()["ridge"].fit(X, y)
    scaler, ridge = model.steps[0][1], model.steps[-1][1]
    contrib = scaler.transform(X) * ridge.coef_

    cut = np.percentile(y, LOW_QUANTILE)
    low = y <= cut
    mean_c = contrib[low].mean(axis=0)
    order = np.argsort(mean_c)

    print(f"Loaded {len(y)} players. Low-rated = OVR+ <= {cut:.0f} "
          f"(bottom {LOW_QUANTILE}%, {low.sum()} players).")
    print(f"Mean OVR: low-rated {y[low].mean():.1f}, all players {y.mean():.1f}.")
    print(f"Ridge model fit R^2 on all players: {model.score(X, y):.3f}\n")
    print("Stats pulling low-rated players' OVR down the most (vs. average player):")
    print(f"{'Stat':>20} {'OVR pts':>8} {'Low mean':>9} {'All mean':>9}")
    for j in order[:10]:
        print(f"{feats[j]:>20} {mean_c[j]:>8.2f} {X[low, j].mean():>9.1f} {X[:, j].mean():>9.1f}")

    worst = [feats[j] for j in order[:TOP_K]]
    print(f"\nMost to blame: {', '.join(worst)}.")
    print(json.dumps({"stats": worst}))


if __name__ == "__main__":
    main()
