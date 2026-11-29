"""Step 8: which one stat should each youngster work on to raise his rating most?

Approach:
1. Read the free columns for all 1,000 players. The six main ratings
   (PAC..PHY) are summaries of the detailed stats, and Weak foot and
   Skill moves use a different 1-5 scale. So the candidate stats to
   train are the detailed attributes plus the goalkeeper stats.
2. Spend the 50-label budget where the answer is decided.
   - Label the 10 youngsters themselves.
   - Label the 4 nearest unlabelled neighbours of each youngster, dealt
     round-robin, in standardized stat space. Neighbours tend to play
     the same role, and OVR weights stats by role.
3. For each youngster, fit a local ridge model of OVR+ on the candidate
   stats over the labelled players. Each player is weighted by a
   Gaussian kernel of his distance to the youngster.
   - The alpha comes from weighted RidgeCV.
   - Coefficients are kept non-negative, so more of a stat never lowers
     the rating.
4. Gain of a stat = local coefficient x a realistic +5 training step,
   capped at 99. The advice is the stat with the largest predicted gain.
"""
import csv
import json
import os

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
YOUNG = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 5.0
SEED = 0
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
SKIP = set(MAIN) | {"Weak foot", "Skill moves"}


def num(s):
    try:
        return float(str(s).strip())
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    feats = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    pos = {h: i for i, h in enumerate(header)}
    X = np.array([[num(r[pos[c]]) if pos[c] < len(r) else np.nan for c in feats]
                  for r in rows[1:]], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    bad = np.isnan(X)
    X[bad] = np.take(med, np.where(bad)[1])
    return feats, X


def main():
    feats, X = load(PATH)
    n = len(X)
    young = [i for i in YOUNG if 0 <= i < n]
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    cand = [c for c, f in enumerate(feats) if f not in SKIP]
    print(f"Loaded {n} players; {len(cand)} trainable candidate stats.")

    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        try:
            r = label(i)
        except BudgetSpent:
            return False
        labels[i] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    # The youngsters themselves first.
    for i in young:
        buy(i)

    # Then their nearest neighbours, dealt round-robin.
    nbr = {i: [int(j) for j in np.argsort(np.linalg.norm(Z - Z[i], axis=1))]
           for i in young}
    ptr = {i: 0 for i in young}
    while len(labels) < BUDGET and spent() < BUDGET:
        progressed = False
        for i in young:
            if len(labels) >= BUDGET:
                break
            lst = nbr[i]
            while ptr[i] < n and lst[ptr[i]] in labels:
                ptr[i] += 1
            if ptr[i] < n:
                if not buy(lst[ptr[i]]):
                    break
                progressed = True
        if not progressed:
            break
    print(f"Labelled {len(labels)} players (oracle spent {spent()}).")

    idx = np.array(sorted(labels))
    y = np.array([labels[i][0] for i in idx])
    Xc = X[:, cand]
    cmu, csd = Xc.mean(0), Xc.std(0)
    csd[csd == 0] = 1.0
    Zc = (Xc - cmu) / csd
    alphas = np.logspace(-1, 3, 25)

    advice = {}
    print("\nPredicted OVR gain from +5 in each stat (top 3 per youngster):")
    for i in young:
        d = np.linalg.norm(Z[idx] - Z[i], axis=1)
        others = d[d > 0]
        h = float(np.median(others)) if len(others) else 1.0
        w = np.exp(-(d / h) ** 2) + 0.05
        try:
            a = float(RidgeCV(alphas=alphas).fit(Zc[idx], y, sample_weight=w).alpha_)
        except Exception:
            a = 10.0
        m = Ridge(alpha=a, positive=True).fit(Zc[idx], y, sample_weight=w)
        coef_raw = m.coef_ / csd
        room = np.clip(99.0 - Xc[i], 0.0, STEP)
        gain = coef_raw * room
        if not np.any(gain > 0):
            # Fall back to the global positive linear fit.
            g = Ridge(alpha=a, positive=True).fit(Zc[idx], y)
            gain = (g.coef_ / csd) * room
        order = np.argsort(-gain)
        best = feats[cand[int(order[0])]]
        advice[str(i)] = best
        ovr, age = labels.get(i, (float("nan"), float("nan")))
        tops = ", ".join(f"{feats[cand[int(j)]]} (now {Xc[i, j]:.0f}) +{gain[j]:.2f}"
                         for j in order[:3])
        print(f"  row {i:>4} (OVR {ovr:.0f}, age {age:.0f}): {tops}")
        print(f"           -> work on {best}")

    print(f"\nLabels used: {spent()} / {BUDGET}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
