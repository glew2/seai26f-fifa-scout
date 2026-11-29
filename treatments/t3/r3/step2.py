"""Step 2: guess a player's overall rating (OVR+) from his free stats.

Approach:
1. Read the free columns for the 1,000 labellable players (the pool) and the
   200 new players in guess_reports.csv. The oracle cannot label the new
   players.
2. Choose which pool players to label so that they look like the new
   players. Run k-means with 50 clusters on the new players' standardized
   stats, then label the closest unused pool player to each cluster centre.
   Any budget left over goes to farthest-point picks.
3. Build a few extra features. OVR depends on a player's best role, so add
   the max and top-3 mean of the six main ratings, the mean of the
   goalkeeper stats, and the gap between GK and outfield ratings.
4. Use leave-one-out error to compare ridge regression, extra trees and a
   ridge/trees blend. Refit the best one on all labels and guess OVR+ for
   the 200 new players.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

POOL_PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
GUESS_PATH = os.path.join("..", "..", "..", "data", "guess_reports.csv")
BUDGET = 50
SEED = 0
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def num(s):
    try:
        return float(str(s).strip())
    except ValueError:
        return np.nan


def read(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    return header, rows[1:]


def features(header, rows, feats):
    pos = {h: i for i, h in enumerate(header)}
    X = np.full((len(rows), len(feats)), np.nan)
    for r, row in enumerate(rows):
        for c, name in enumerate(feats):
            i = pos.get(name)
            if i is not None and i < len(row):
                X[r, c] = num(row[i])
    return X


def engineer(X, feats):
    idx = {f: i for i, f in enumerate(feats)}
    extra = []
    m = [idx[c] for c in MAIN if c in idx]
    g = [idx[c] for c in GK if c in idx]
    if m:
        M = X[:, m]
        srt = np.sort(M, axis=1)[:, ::-1]
        extra += [M.max(1), srt[:, :3].mean(1), M.mean(1)]
    if g:
        G = X[:, g]
        extra += [G.mean(1)]
        if m:
            extra += [G.mean(1) - X[:, m].mean(1)]
    # Overall strength over all detailed attributes (top 10 mean).
    srt_all = np.sort(X, axis=1)[:, ::-1]
    extra += [srt_all[:, :10].mean(1)]
    return np.column_stack([X] + extra) if extra else X


def main():
    ph, prow = read(POOL_PATH)
    gh, grow = read(GUESS_PATH)
    feats = [h for h in ph if not (h.endswith("+") or h.endswith("-"))]
    Xp = features(ph, prow, feats)
    Xg = features(gh, grow, feats)

    # Fill missing values with the column median of all players.
    allX = np.vstack([Xp, Xg])
    med = np.nanmedian(allX, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    for X in (Xp, Xg):
        bad = np.isnan(X)
        X[bad] = np.take(med, np.where(bad)[1])

    n, ng = len(Xp), len(Xg)
    print(f"Pool: {n} players; new players to guess: {ng}; free features: {len(feats)}")

    mu = np.vstack([Xp, Xg]).mean(0)
    sd = np.vstack([Xp, Xg]).std(0)
    sd[sd == 0] = 1.0
    Zp, Zg = (Xp - mu) / sd, (Xg - mu) / sd

    # Pick pool players that look like the new players.
    k = min(BUDGET, ng) if ng > 0 else 0
    chosen = []
    if k > 0:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Zg)
        used = set()
        for c in km.cluster_centers_:
            d = np.linalg.norm(Zp - c, axis=1)
            for j in np.argsort(d):
                if int(j) not in used:
                    used.add(int(j))
                    chosen.append(int(j))
                    break
    # Spend any remaining budget on farthest points in the pool.
    if len(chosen) < BUDGET:
        start = chosen[0] if chosen else 0
        if not chosen:
            chosen = [start]
        d = np.min([np.linalg.norm(Zp - Zp[c], axis=1) for c in chosen], axis=0)
        while len(chosen) < BUDGET:
            j = int(np.argmax(d))
            if j in chosen:
                break
            chosen.append(j)
            d = np.minimum(d, np.linalg.norm(Zp - Zp[j], axis=1))

    labels = {}
    for i in chosen:
        if i in labels:
            continue
        try:
            r = label(int(i))
        except BudgetSpent:
            break
        labels[i] = float(r["OVR+"])
    print(f"Labelled {len(labels)} pool players (oracle spent {spent()}).")

    idx = np.array(sorted(labels))
    y = np.array([labels[i] for i in idx])
    Fp = engineer(Xp, feats)
    Fg = engineer(Xg, feats)
    Xtr = Fp[idx]

    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    trees = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=1,
                                random_state=SEED, n_jobs=-1)
    loo = LeaveOneOut()
    p_r = cross_val_predict(ridge, Xtr, y, cv=loo)
    p_t = cross_val_predict(trees, Xtr, y, cv=loo)
    cands = {"ridge": p_r, "trees": p_t, "blend": 0.5 * (p_r + p_t)}
    maes = {k_: float(np.mean(np.abs(p - y))) for k_, p in cands.items()}
    for k_, v in maes.items():
        print(f"  leave-one-out MAE {k_:>5}: {v:.2f}")
    best = min(maes, key=maes.get)
    print(f"Chosen model: {best}")

    ridge.fit(Xtr, y)
    trees.fit(Xtr, y)
    gr, gt = ridge.predict(Fg), trees.predict(Fg)
    guess = {"ridge": gr, "trees": gt, "blend": 0.5 * (gr + gt)}[best]
    lo, hi = y.min() - 10, y.max() + 10
    guess = np.clip(guess, max(0.0, lo), min(99.0, hi) if hi > 0 else 99.0)
    guesses = [round(float(v), 2) for v in guess]

    print("\nFirst 10 guesses (row in guess_reports.csv -> OVR+):")
    for i, v in enumerate(guesses[:10]):
        print(f"  {i:>3}: {v:.1f}")
    print(f"Guess range: {min(guesses):.1f} to {max(guesses):.1f}, mean {np.mean(guesses):.1f}")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
