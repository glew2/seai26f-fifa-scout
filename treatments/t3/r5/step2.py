"""step2.py - Guess a player's overall rating (OVR+) from his stats.

OVR+ is hidden and must be bought from the label oracle (max 50 rows per run).
Players in guess_reports.csv cannot be labelled, so we:
  1. Read the free columns of the 1,000 scout players and the 200 new players.
  2. Choose 50 scout players to label. K-means runs on the new players, and for
     each cluster centre we label the nearest unlabelled scout player. This makes
     the training sample look like the players we must guess.
  3. Build extra features that follow how overall ratings work. A player's
     rating comes from his best role, so we add the best face stat, the mean of
     his top-3 face stats, the goalkeeper mean, and similar features.
  4. Compare a few models with leave-one-out cross-validation (ridge, random
     forest, gradient boosting, and blends). Keep the model with the lowest
     error, then fit it on all labels and guess OVR+ for the 200 new players.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
GUESS_PATH = os.path.join("..", "..", "..", "data", "guess_reports.csv")
BUDGET = 50
SEED = 0
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load(path, names=None):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    if names is None:
        names = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    pos = {h: i for i, h in enumerate(header)}
    X = np.array([[to_float(r[pos[c]]) if c in pos and pos[c] < len(r) else np.nan
                   for c in names] for r in rows[1:]], dtype=float)
    return names, X


def engineer(X, names):
    def cols(lst):
        return [names.index(c) for c in lst if c in names]

    extra = []
    fc = cols(FACE)
    if fc:
        F = np.sort(X[:, fc], axis=1)[:, ::-1]
        extra += [F[:, 0], F[:, :2].mean(1), F[:, :3].mean(1), F[:, :4].mean(1), F.mean(1)]
    gc = cols(GK)
    if gc:
        g = X[:, gc].mean(1)
        extra += [g, np.maximum(g, F[:, :3].mean(1) if fc else g)]
    # Mean of the top 10 detailed attributes (all non-face columns).
    oc = [i for i, c in enumerate(names) if c not in FACE and c not in GK
          and c not in ("Weak foot", "Skill moves")]
    if oc:
        O = np.sort(X[:, oc], axis=1)[:, ::-1]
        extra += [O[:, :10].mean(1), O[:, :15].mean(1)]
    rc = cols(["Reactions", "Composure"])
    if rc:
        extra.append(X[:, rc].mean(1))
    return np.column_stack([X] + extra) if extra else X


def main():
    names, X = load(PATH)
    _, G = load(GUESS_PATH, names)
    print(f"Loaded {len(X)} scout players and {len(G)} new players, {len(names)} free columns.")

    # Fill any missing values with column means from the scout data.
    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    for A in (X, G):
        r, c = np.where(np.isnan(A))
        A[r, c] = mu[c]

    sc = StandardScaler().fit(np.vstack([X, G]))
    Xs, Gs = sc.transform(X), sc.transform(G)

    labels = {}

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
        v = to_float(r.get("OVR+"))
        if np.isnan(v):
            return False
        labels[i] = v
        return True

    # --- Choose players to label: match the guess-set distribution ---
    k = min(BUDGET, len(G))
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Gs)
    for c in km.cluster_centers_:
        d = ((Xs - c) ** 2).sum(1)
        for i in np.argsort(d):
            if int(i) not in labels:
                buy(i)
                break
    # Spend any budget left on diverse scout players.
    if spent() < BUDGET:
        km2 = KMeans(n_clusters=BUDGET, n_init=5, random_state=SEED).fit(Xs)
        for c in km2.cluster_centers_:
            if spent() >= BUDGET:
                break
            d = ((Xs - c) ** 2).sum(1)
            for i in np.argsort(d):
                if int(i) not in labels:
                    buy(i)
                    break
    print(f"Labels used: {spent()} / {BUDGET}")

    idx = np.array(sorted(labels))
    y = np.array([labels[i] for i in idx])
    XF = engineer(X, names)
    GF = engineer(G, names)
    Xt = XF[idx]

    def models():
        return {
            "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
            "rf": RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
            "gbm": GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05,
                                             subsample=0.8, random_state=SEED),
        }

    # --- Leave-one-out CV to choose a model or blend ---
    preds = {m: np.zeros(len(y)) for m in models()}
    for tr, te in LeaveOneOut().split(Xt):
        for m, mdl in models().items():
            mdl.fit(Xt[tr], y[tr])
            preds[m][te] = mdl.predict(Xt[te])
    cands = dict(preds)
    cands["ridge+gbm"] = (preds["ridge"] + preds["gbm"]) / 2
    cands["ridge+rf"] = (preds["ridge"] + preds["rf"]) / 2
    cands["all"] = (preds["ridge"] + preds["rf"] + preds["gbm"]) / 3
    print("\nLeave-one-out mean absolute error on labelled players:")
    maes = {m: float(np.mean(np.abs(p - y))) for m, p in cands.items()}
    for m, e in sorted(maes.items(), key=lambda t: t[1]):
        print(f"  {m:>10}: {e:6.2f}")
    best = min(maes, key=maes.get)
    print(f"Chosen: {best}")

    # --- Fit on all labels and guess ---
    fitted = {}
    for m, mdl in models().items():
        fitted[m] = mdl.fit(Xt, y).predict(GF)
    parts = {"ridge+gbm": ["ridge", "gbm"], "ridge+rf": ["ridge", "rf"],
             "all": ["ridge", "rf", "gbm"]}.get(best, [best])
    guess = np.mean([fitted[m] for m in parts], axis=0)
    lo, hi = y.min() - 10, y.max() + 10
    guess = np.clip(guess, lo, hi)
    guesses = [round(float(v), 2) for v in guess]

    print("\nFirst 10 guesses (row: OVR+):")
    for i, v in enumerate(guesses[:10]):
        print(f"  {i:>3}: {v:6.2f}")
    print(f"Guessed {len(guesses)} players; mean {np.mean(guesses):.2f}, "
          f"range {min(guesses):.2f}-{max(guesses):.2f}")

    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
