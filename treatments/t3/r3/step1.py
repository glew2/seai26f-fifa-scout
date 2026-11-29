"""Step 1: find unusually good young players.

Approach:
1. Read the free columns for all 1,000 players.
2. Spend part of the 50-label budget on a spread-out sample of players
   (farthest-point sampling), so the models see the whole range.
3. Repeat in small batches: fit tree ensembles that predict OVR+ and Age-
   from the free columns, then label the players with the best
   optimistic score (high OVR and young age, with an uncertainty bonus).
4. Rank only players whose labels we bought, using their true OVR and Age.
   The score is z(OVR) - z(Age), so a player has to be both strong and young.
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_INIT = 15
BATCH = 5
SEED = 0


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feat_idx = [i for i in range(len(header)) if i not in goal_idx]

    def num(s):
        s = s.strip()
        try:
            return float(s)
        except ValueError:
            return np.nan

    X = np.array([[num(r[i]) for i in feat_idx] for r in data], dtype=float)
    # Fill any missing free values with the column median.
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    bad = np.isnan(X)
    X[bad] = np.take(med, np.where(bad)[1])
    return header, [header[i] for i in feat_idx], X


def farthest_points(Z, k, start):
    chosen = [start]
    d = np.linalg.norm(Z - Z[start], axis=1)
    while len(chosen) < k:
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, np.linalg.norm(Z - Z[j], axis=1))
    return chosen


def main():
    header, feats, X = load(PATH)
    n = X.shape[0]
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    print(f"Loaded {n} players, {len(feats)} free features.")

    labels = {}

    def buy(i):
        if i in labels:
            return True
        try:
            r = label(int(i))
        except BudgetSpent:
            return False
        labels[i] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    # Heuristic start point: the player with the highest average of the six main ratings.
    main_cols = [feats.index(c) for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if c in feats]
    start = int(np.argmax(X[:, main_cols].mean(1))) if main_cols else 0
    for i in farthest_points(Z, N_INIT, start):
        if not buy(i):
            break
    print(f"Initial diverse sample labelled: {len(labels)}")

    def fit_predict():
        idx = np.array(sorted(labels))
        yo = np.array([labels[i][0] for i in idx])
        ya = np.array([labels[i][1] for i in idx])
        out = []
        for y in (yo, ya):
            m = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2,
                                    random_state=SEED, n_jobs=-1).fit(Z[idx], y)
            per_tree = np.stack([t.predict(Z) for t in m.estimators_])
            out.append((per_tree.mean(0), per_tree.std(0)))
        return out

    rnd = 0
    while len(labels) < BUDGET and spent() < BUDGET:
        rnd += 1
        (mo, so), (ma, sa) = fit_predict()
        zo_s = mo.std() or 1.0
        za_s = ma.std() or 1.0
        # Optimistic score: high OVR (upper bound), low age (lower bound).
        kappa = 1.0 if len(labels) < 35 else 0.3
        acq = ((mo + kappa * so) - mo.mean()) / zo_s - ((ma - kappa * sa) - ma.mean()) / za_s
        acq[list(labels)] = -np.inf
        order = np.argsort(-acq)
        take = min(BATCH, BUDGET - len(labels))
        got = 0
        for i in order[:take]:
            if buy(int(i)):
                got += 1
        print(f"Round {rnd}: labelled {got} more (total {len(labels)}, oracle spent {spent()})")
        if got == 0:
            break

    # Rank labelled players by real values.
    idx = np.array(sorted(labels))
    ovr = np.array([labels[i][0] for i in idx])
    age = np.array([labels[i][1] for i in idx])
    zo = (ovr - ovr.mean()) / (ovr.std() or 1.0)
    za = (age - age.mean()) / (age.std() or 1.0)
    score = zo - za
    order = np.argsort(-score)
    picks = [int(idx[j]) for j in order[:10]]

    print("\nUnusually good young players (true labelled values):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}")
    for r, j in enumerate(order[:10], 1):
        print(f"{r:>4} {idx[j]:>5} {ovr[j]:>6.1f} {age[j]:>5.1f} {score[j]:>7.2f}")
    print(f"\nLabels used: {spent()} / {BUDGET}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
