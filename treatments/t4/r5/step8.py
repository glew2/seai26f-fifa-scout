"""Step 8: for each youngster, which single stat raises his predicted OVR+ the most? (at most 50 oracle labels)"""
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import BUDGET, SEED, Labeller, load
from step2 import Blend

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 1.0  # practise each stat by this many pool standard deviations (capped at the pool maximum)


def advise(youngsters=YOUNGSTERS, budget=BUDGET, step=STEP):
    X, feats = load()
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    lab = Labeller(budget)

    # Label the youngsters themselves, then fill the budget with a diverse sample (as in steps 2 and 5).
    for r in youngsters:
        lab.get(r)
    km = KMeans(n_clusters=budget - len(lab.y), n_init=10, random_state=SEED).fit(Xs)
    for c in km.cluster_centers_:
        order = np.argsort(((Xs - c) ** 2).sum(1))
        lab.get(next(i for i in order if int(i) not in lab.y))

    ids = np.array(sorted(lab.y))
    model = Blend().fit(Xs[ids], np.array([lab.y[i][0] for i in ids]))

    # What-if: raise one stat at a time and see how much the predicted OVR+ rises.
    sd, hi = X.std(0), X.max(0)
    results = {}
    for r in youngsters:
        cands = np.repeat(X[r:r + 1], len(feats), axis=0)
        idx = np.arange(len(feats))
        cands[idx, idx] = np.minimum(cands[idx, idx] + step * sd, np.maximum(hi, X[r]))
        base = model.predict(scaler.transform(X[r:r + 1]))[0]
        gains = model.predict(scaler.transform(cands)) - base
        order = np.argsort(-gains)
        results[r] = (base, [(feats[j], float(gains[j]), float(X[r, j]), float(cands[j, j])) for j in order[:3]])
    return results, lab


if __name__ == "__main__":
    results, lab = advise()
    print(f"Labelled {spent()} players (the {len(YOUNGSTERS)} youngsters plus a diverse sample).")
    print(f"Each stat is raised by {STEP:g} pool standard deviation(s), capped at the pool maximum.")
    for r, (base, top) in results.items():
        o, a = lab.y[r]
        print(f"row {r:4d}  OVR {o:5.1f}  Age {a:4.1f}  (model OVR {base:5.1f})")
        for name, g, old, new in top:
            print(f"    {name:20s} {old:5.1f} -> {new:5.1f}   predicted OVR {g:+.2f}")
    print(json.dumps({"advice": {str(r): top[0][0] for r, (_, top) in results.items()}}))
