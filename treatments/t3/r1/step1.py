"""step1.py - Find unusually good young players.

Strategy (label budget: 50 players):
  1. Read the free columns and standardise them.
  2. Seed: label 15 diverse players (the player nearest each KMeans centre).
  3. Active learning: fit random forests for OVR+ and Age-, score every
     unlabelled player with an optimistic (UCB) utility of high OVR plus youth,
     and label the most promising in batches of 5 until the budget is used.
  4. Rank the labelled players by their TRUE utility and report the top 10.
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
N_SEED = 15
BATCH = 5
SEED = 0


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free_idx = [j for j, h in enumerate(header) if h not in goals]
    X = np.array(
        [[float(r[j]) if r[j].strip() not in ("", "?") else np.nan for j in free_idx]
         for r in data],
        dtype=float,
    )
    # fill any missing free values with the column median
    med = np.nanmedian(X, axis=0)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    return header, [header[j] for j in free_idx], X


def utility(ovr, age, o_lo, o_hi, a_lo, a_hi):
    """High OVR and low age, each scaled to roughly [0, 1], equal weight."""
    o = (ovr - o_lo) / max(o_hi - o_lo, 1e-9)
    y = (a_hi - age) / max(a_hi - a_lo, 1e-9)
    return o + y


def main():
    header, free_cols, X_raw = load(PATH)
    n = X_raw.shape[0]
    X = StandardScaler().fit_transform(X_raw)
    print(f"Loaded {n} players, {len(free_cols)} free columns.")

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

    # ---- 1. diverse seed set -------------------------------------------
    km = KMeans(n_clusters=N_SEED, n_init=10, random_state=SEED).fit(X)
    for c in km.cluster_centers_:
        d = np.linalg.norm(X - c, axis=1)
        for i in np.argsort(d):
            if int(i) not in labels:
                buy(i)
                break
    print(f"Seed labelled: {len(labels)} players")

    # ---- 2. active learning loop ---------------------------------------
    rnd = 0
    while spent() < BUDGET:
        rnd += 1
        L = np.array(sorted(labels))
        y_o = np.array([labels[i][0] for i in L])
        y_a = np.array([labels[i][1] for i in L])
        rf_o = RandomForestRegressor(n_estimators=200, min_samples_leaf=1,
                                     random_state=SEED + rnd, n_jobs=-1).fit(X[L], y_o)
        rf_a = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                     random_state=SEED + rnd, n_jobs=-1).fit(X[L], y_a)
        to = np.stack([t.predict(X) for t in rf_o.estimators_])  # trees x n
        ta = np.stack([t.predict(X) for t in rf_a.estimators_])
        o_lo, o_hi = y_o.min(), y_o.max()
        a_lo, a_hi = y_a.min(), y_a.max()
        tu = utility(to, ta, o_lo, o_hi, a_lo, a_hi)
        mu, sd = tu.mean(0), tu.std(0)
        frac = spent() / BUDGET
        kappa = 1.5 * (1 - frac) + 0.3  # explore early, exploit late
        ucb = mu + kappa * sd
        ucb[L] = -np.inf
        k = min(BATCH, BUDGET - spent())
        picks = np.argsort(-ucb)[:k]
        for i in picks:
            buy(i)
        print(f"Round {rnd}: kappa={kappa:.2f}, labelled rows {list(map(int, picks))}, "
              f"spent={spent()}")

    # ---- 3. final ranking on true labels -------------------------------
    L = np.array(sorted(labels))
    y_o = np.array([labels[i][0] for i in L])
    y_a = np.array([labels[i][1] for i in L])
    u = utility(y_o, y_a, y_o.min(), y_o.max(), y_a.min(), y_a.max())
    order = np.argsort(-u)
    top = [int(L[j]) for j in order[:10]]

    print("\nTop 10 unusually good young players (true labels):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'score':>6}")
    for r, j in enumerate(order[:10], 1):
        print(f"{r:>4} {int(L[j]):>5} {y_o[j]:>6.1f} {y_a[j]:>5.1f} {u[j]:>6.3f}")
    print(f"\nLabels used: {spent()} / {BUDGET}")
    print(json.dumps({"picks": top}))


if __name__ == "__main__":
    main()
