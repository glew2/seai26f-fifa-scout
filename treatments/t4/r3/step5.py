"""Step 5: why are the low-rated players low-rated?

Reuses step2: it labels a diverse set of up to 50 players and fits a ridge
regression from the standardised free columns to OVR+. The low-rated players
are the bottom quarter of the labelled players by true OVR+. Each column's
blame is its ridge weight times how far the low-rated players sit from the
pool average on that column. This is how many OVR+ points the column costs
them. The most negative columns are the most to blame.
"""
import json

import numpy as np
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import load
from step2 import guess_ovr, GUESS_PATH


def blame_low_rated(seed=0, low_frac=0.25):
    """Return (column names, blame per column, low-rated rows, labels)."""
    _, labels, model = guess_ovr(seed=seed)
    head, X, goals = load()
    _, Xg, _ = load(GUESS_PATH)
    Xs = StandardScaler().fit(np.vstack([X, Xg])).transform(X)  # same scaling as step2
    names = [h for h in head if h not in goals]

    idx = sorted(labels)
    o = np.array([labels[i] for i in idx])
    low = [i for i, v in zip(idx, o) if v <= np.quantile(o, low_frac)]
    gap = Xs[low].mean(axis=0) - Xs.mean(axis=0)
    blame = model.coef_ * gap  # OVR+ points lost (negative) per column
    return names, blame, low, labels


if __name__ == "__main__":
    names, blame, low, labels = blame_low_rated()
    print(f"Labelled {spent()} players; {len(low)} low-rated ones "
          f"(OVR+ <= {max(labels[i] for i in low):.1f}).")
    order = np.argsort(blame)
    print(f"{'column':>20} {'OVR+ effect':>12}")
    for j in order[:10]:
        print(f"{names[j]:>20} {blame[j]:>12.2f}")
    top = [names[j] for j in order[:3]]
    print("Low-rated players are held back mostly by: " + ", ".join(top))
    print(json.dumps({"stats": top}))
