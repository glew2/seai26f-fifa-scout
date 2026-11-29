"""step1.py - Find unusually good young players.

OVR+ and Age- are hidden and must be bought from a label oracle (max 50 rows).
Strategy:
  1. Read the free columns (everything except OVR+ and Age-).
  2. Spend 20 labels on a starting sample: half diverse (k-means), half promising
     (highest average of the main face stats).
  3. Spend the other 30 labels in batches. Random forests predict OVR and Age,
     and the next rows labelled are the ones with the best optimistic score
     (predicted score plus a bonus for uncertainty).
  4. Rank only the labelled players, using their true values. The score is the
     distance to the ideal point (highest OVR, youngest age).
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_INIT = 20
BATCH = 5
SEED = 0


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i in range(len(header)) if i not in goals]
    X = np.array([[float(r[i]) for i in feats] for r in data], dtype=float)
    return header, feats, X


def main():
    rng = np.random.RandomState(SEED)
    header, feats, X = load(PATH)
    n = len(X)
    names = [header[i] for i in feats]
    print(f"Loaded {n} players with {len(names)} free columns.")

    Xs = StandardScaler().fit_transform(X)
    labels = {}  # row -> (ovr, age)

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            r = label(i)
        except BudgetSpent:
            return False
        labels[i] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    # --- Step 2: starting sample (half diverse, half promising) ---
    main_cols = [names.index(c) for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if c in names]
    heur = X[:, main_cols].mean(axis=1) if main_cols else Xs.mean(axis=1)

    km = KMeans(n_clusters=N_INIT // 2, n_init=10, random_state=SEED).fit(Xs)
    for c in km.cluster_centers_:
        d = ((Xs - c) ** 2).sum(axis=1)
        for i in np.argsort(d):
            if int(i) not in labels:
                buy(i)
                break
    for i in np.argsort(-heur):
        if len(labels) >= N_INIT:
            break
        buy(i)
    print(f"Starting sample labelled: {len(labels)}")

    # --- Score: distance to the ideal point (lower is better) ---
    def score(ovr, age, lo_o, hi_o, lo_a, hi_a):
        on = (ovr - lo_o) / max(hi_o - lo_o, 1e-9)
        an = (age - lo_a) / max(hi_a - lo_a, 1e-9)
        return np.sqrt(((1 - on) ** 2 + an ** 2) / 2)

    # --- Step 3: active learning in batches ---
    while spent() < BUDGET:
        idx = np.array(sorted(labels))
        yo = np.array([labels[i][0] for i in idx])
        ya = np.array([labels[i][1] for i in idx])
        rf_o = RandomForestRegressor(n_estimators=200, random_state=SEED, min_samples_leaf=1).fit(Xs[idx], yo)
        rf_a = RandomForestRegressor(n_estimators=200, random_state=SEED, min_samples_leaf=1).fit(Xs[idx], ya)
        to = np.stack([t.predict(Xs) for t in rf_o.estimators_])
        ta = np.stack([t.predict(Xs) for t in rf_a.estimators_])
        mo, so = to.mean(0), to.std(0)
        ma, sa = ta.mean(0), ta.std(0)
        lo_o, hi_o = min(yo.min(), mo.min()), max(yo.max(), mo.max())
        lo_a, hi_a = min(ya.min(), ma.min()), max(ya.max(), ma.max())
        # Optimistic estimate: OVR a bit higher and age a bit lower than predicted.
        k = 1.0 * (1 - spent() / BUDGET) + 0.3
        acq = score(mo + k * so, ma - k * sa, lo_o, hi_o, lo_a, hi_a)
        acq[idx] = np.inf
        bought = 0
        for i in np.argsort(acq):
            if bought >= BATCH or spent() >= BUDGET:
                break
            if buy(i):
                bought += 1
        if bought == 0:
            break
        print(f"Labelled so far: {spent()}")

    # --- Step 4: rank the labelled players by their true values ---
    idx = np.array(sorted(labels))
    yo = np.array([labels[i][0] for i in idx])
    ya = np.array([labels[i][1] for i in idx])
    s = score(yo, ya, yo.min(), yo.max(), ya.min(), ya.max())
    order = idx[np.argsort(s)]
    picks = [int(i) for i in order[:10]]

    print(f"\nLabels used: {spent()} / {BUDGET}")
    print("Top unusually good young players (true labels):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}")
    for r, i in enumerate(picks, 1):
        o, a = labels[i]
        sc = score(o, a, yo.min(), yo.max(), ya.min(), ya.max())
        print(f"{r:>4} {i:>5} {o:>6.1f} {a:>5.1f} {sc:>7.3f}")

    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
