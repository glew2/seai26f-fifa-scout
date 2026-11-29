"""step1.py - Find unusually good young players.

Approach (label budget: 50 players):
  1. Read the free columns and standardise them.
  2. Label a diverse seed set (k-means centres) so the models see the whole population.
  3. Active learning: fit random-forest models for OVR+ and Age-, then label players
     with the best optimistic "good and young" score (predicted value plus uncertainty).
  4. Rank the labelled players by the true score: high OVR and low age, each min-max
     normalised. Report the top 10.
"""
import csv
import json
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED_N = 20
BATCH = 5
RNG = 0


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feat_idx = [i for i in range(len(header)) if i not in goal_idx]
    X = np.array([[float(r[i]) if r[i] not in ("", "?") else np.nan for i in feat_idx]
                  for r in rows[1:]], dtype=float)
    col_mean = np.nanmean(X, axis=0)
    nan_r, nan_c = np.where(np.isnan(X))
    X[nan_r, nan_c] = col_mean[nan_c]
    return header, [header[i] for i in feat_idx], X


labels = {}


def buy(i):
    i = int(i)
    if i in labels:
        return True
    if spent() >= BUDGET:
        return False
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


def score_of(ovr, age, lo_o, hi_o, lo_a, hi_a):
    o = (ovr - lo_o) / max(hi_o - lo_o, 1e-9)
    a = (age - lo_a) / max(hi_a - lo_a, 1e-9)
    return o - a  # good (high OVR) and young (low age)


def main():
    header, feats, X = load(PATH)
    n = len(X)
    Xs = StandardScaler().fit_transform(X)
    print(f"Loaded {n} players, {len(feats)} free features.")

    # 1. Diverse seed set: the player nearest each k-means centre.
    km = KMeans(n_clusters=SEED_N, n_init=5, random_state=RNG).fit(Xs)
    seeds = []
    for c in km.cluster_centers_:
        d = np.linalg.norm(Xs - c, axis=1)
        for j in np.argsort(d):
            if j not in seeds:
                seeds.append(int(j))
                break
    for j in seeds:
        buy(j)
    print(f"Seed labels bought: {spent()}")

    # 2. Active learning loop.
    def fit_predict():
        idx = np.array(sorted(labels))
        yo = np.array([labels[i]["OVR+"] for i in idx])
        ya = np.array([labels[i]["Age-"] for i in idx])
        mo = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                   random_state=RNG).fit(Xs[idx], yo)
        ma = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                   random_state=RNG).fit(Xs[idx], ya)
        po = np.stack([t.predict(Xs) for t in mo.estimators_])
        pa = np.stack([t.predict(Xs) for t in ma.estimators_])
        return po.mean(0), po.std(0), pa.mean(0), pa.std(0), yo, ya

    while spent() < BUDGET:
        mo_, so_, ma_, sa_, yo, ya = fit_predict()
        lo_o, hi_o = min(yo.min(), mo_.min()), max(yo.max(), mo_.max())
        lo_a, hi_a = min(ya.min(), ma_.min()), max(ya.max(), ma_.max())
        remaining = BUDGET - spent()
        # Explore more early, exploit near the end.
        kappa = 1.0 if remaining > 15 else 0.3
        ucb = score_of(mo_ + kappa * so_, ma_ - kappa * sa_, lo_o, hi_o, lo_a, hi_a)
        order = [int(j) for j in np.argsort(-ucb) if int(j) not in labels]
        bought = 0
        for j in order[:min(BATCH, remaining)]:
            if buy(j):
                bought += 1
        if bought == 0:
            break
        print(f"Labels bought: {spent()}")

    # 3. Rank the labelled players by their true score.
    idx = np.array(sorted(labels))
    yo = np.array([labels[i]["OVR+"] for i in idx])
    ya = np.array([labels[i]["Age-"] for i in idx])
    s = score_of(yo, ya, yo.min(), yo.max(), ya.min(), ya.max())
    order = np.argsort(-s)
    picks = [int(idx[k]) for k in order[:10]]

    # If fewer than 10 players were labelled, fill the list from model predictions.
    if len(picks) < 10:
        mo_, _, ma_, _, _, _ = fit_predict()
        pred = score_of(mo_, ma_, mo_.min(), mo_.max(), ma_.min(), ma_.max())
        for j in np.argsort(-pred):
            if int(j) not in picks:
                picks.append(int(j))
            if len(picks) == 10:
                break

    print(f"\nTotal labels used: {spent()} / {BUDGET}")
    print("Top 10 unusually good young players (best first):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}")
    for r, i in enumerate(picks, 1):
        if i in labels:
            o, a = labels[i]["OVR+"], labels[i]["Age-"]
            sc = score_of(o, a, yo.min(), yo.max(), ya.min(), ya.max())
            print(f"{r:>4} {i:>5} {o:>6.1f} {a:>5.1f} {sc:>7.3f}")
        else:
            print(f"{r:>4} {i:>5}   (predicted)")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
