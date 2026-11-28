"""step1.py - Find unusually good young players.

Labels at most 50 players. It labels a diverse starting set, then fits forest
models and keeps labelling the players with the highest upper bound of the
score below. The final 10 picks are verified (labelled) players, best first.

score = z(OVR) - z(Age): higher rating is better, younger age is better.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_INIT_DIVERSE = 12
N_INIT_HEURISTIC = 8
BATCH = 5
KAPPA = 1.0
SEED = 0


def load():
    with open(DATA, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]
    idx = {h: k for k, h in enumerate(header)}
    X = np.array([[float(r[idx[h]]) for h in free] for r in rows[1:]], dtype=float)
    col_means = np.nanmean(X, axis=0)
    bad = np.where(np.isnan(X))
    X[bad] = np.take(col_means, bad[1])
    return header, free, X


def main():
    rng = np.random.RandomState(SEED)
    header, free, X = load()
    n = len(X)
    fi = {h: k for k, h in enumerate(free)}
    Xs = StandardScaler().fit_transform(X)

    labels = {}  # row -> (ovr, age)
    cap = max(0, BUDGET - spent())

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if len(labels) >= cap:
            return False
        try:
            r = label(i)
        except BudgetSpent:
            return False
        labels[i] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    # Phase 1a: diverse coverage, one player nearest each k-means centroid.
    km = KMeans(n_clusters=N_INIT_DIVERSE, n_init=3, random_state=SEED).fit(Xs)
    for c in range(N_INIT_DIVERSE):
        members = np.where(km.labels_ == c)[0]
        d = np.linalg.norm(Xs[members] - km.cluster_centers_[c], axis=1)
        buy(members[np.argmin(d)])

    # Phase 1b: heuristic, players with strong headline stats plus reactions.
    heur_cols = [c for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY", "Reactions"] if c in fi]
    heur = X[:, [fi[c] for c in heur_cols]].mean(axis=1)
    for i in np.argsort(-heur):
        if sum(1 for _ in labels) >= N_INIT_DIVERSE + N_INIT_HEURISTIC:
            break
        if len(labels) >= cap:
            break
        buy(i)

    def fit_predict():
        L = np.array(sorted(labels))
        yo = np.array([labels[i][0] for i in L])
        ya = np.array([labels[i][1] for i in L])
        mo = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                   random_state=SEED, n_jobs=-1).fit(X[L], yo)
        ma = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                   random_state=SEED + 1, n_jobs=-1).fit(X[L], ya)
        po = np.stack([t.predict(X) for t in mo.estimators_])  # (T, n)
        pa = np.stack([t.predict(X) for t in ma.estimators_])
        return po, pa

    def z_stats(o, a):
        return o.mean(), o.std() + 1e-9, a.mean(), a.std() + 1e-9

    # Phase 2: UCB-guided active labelling.
    while len(labels) < cap:
        po, pa = fit_predict()
        o_hat, a_hat = po.mean(0), pa.mean(0)
        for i, (o, a) in labels.items():
            o_hat[i], a_hat[i] = o, a
        mo_, so_, ma_, sa_ = z_stats(o_hat, a_hat)
        per_tree = (po - mo_) / so_ - (pa - ma_) / sa_
        ucb = per_tree.mean(0) + KAPPA * per_tree.std(0)
        ucb[list(labels)] = -np.inf
        order = np.argsort(-ucb)
        added = 0
        for i in order:
            if added >= BATCH or len(labels) >= cap:
                break
            if buy(i):
                added += 1
            else:
                break
        if added == 0:
            break

    # Final scoring: true values for labelled players, model means elsewhere.
    po, pa = fit_predict()
    o_hat, a_hat = po.mean(0), pa.mean(0)
    for i, (o, a) in labels.items():
        o_hat[i], a_hat[i] = o, a
    mo_, so_, ma_, sa_ = z_stats(o_hat, a_hat)
    score = (o_hat - mo_) / so_ - (a_hat - ma_) / sa_

    lab = np.array(sorted(labels))
    ranked = lab[np.argsort(-score[lab])]
    picks = [int(i) for i in ranked[:10]]

    print(f"Players: {n}, free columns: {len(free)}, labelled: {len(labels)} (oracle spent={spent()})")
    print("Score = z(OVR) - z(Age): high rating AND young age.")
    print(f"Population (model-estimated) OVR mean {mo_:.1f} sd {so_:.1f}, Age mean {ma_:.1f} sd {sa_:.1f}")
    print("\nTop 10 verified picks:")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}")
    for r, i in enumerate(picks, 1):
        print(f"{r:>4} {i:>5} {labels[i][0]:>6.1f} {labels[i][1]:>5.1f} {score[i]:>7.2f}")

    unl = np.setdiff1d(np.arange(n), lab)
    best_unl = unl[np.argsort(-score[unl])][:5]
    print("\nPromising unlabelled players (predicted only, not verified):")
    for i in best_unl:
        print(f"  row {i:>4}: pred OVR {o_hat[i]:.1f}, pred Age {a_hat[i]:.1f}, score {score[i]:.2f}")

    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
