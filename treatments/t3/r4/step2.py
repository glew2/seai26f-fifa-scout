"""step2.py - Guess a player's overall rating (OVR+) from his free stats.

Approach (label budget: 50 players):
  1. Read the free columns of the labelled pool and of the new reports.
  2. Add position-agnostic features (sorted face stats, best GK stat), then standardise.
  3. Choose 50 pool players to label that cover the new reports: run k-means on the
     new reports and the pool together, then label the pool player nearest each centre.
  4. Fit candidate models (ridge, random forest, their average) and compare them by
     10-fold cross-validated MAE on the labels.
  5. Predict OVR+ for the 200 new reports with the best model.
"""
import csv
import json
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
GUESS_PATH = os.path.join("..", "..", "..", "data", "guess_reports.csv")
BUDGET = 50
RNG = 0
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = rows[0]
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feat_idx = [i for i in range(len(header)) if i not in goal_idx]

    def num(v):
        try:
            return float(v)
        except ValueError:
            return np.nan

    X = np.array([[num(r[i]) if i < len(r) else np.nan for i in feat_idx]
                  for r in rows[1:]], dtype=float)
    return [header[i] for i in feat_idx], X


def fill_nan(X, col_mean):
    X = X.copy()
    r, c = np.where(np.isnan(X))
    X[r, c] = col_mean[c]
    return X


def engineer(X, feats):
    pos = {f: k for k, f in enumerate(feats)}
    extra = []
    face = [pos[f] for f in FACE if f in pos]
    if face:
        s = -np.sort(-X[:, face], axis=1)  # face stats, best first
        extra.append(s)
        extra.append(s[:, :3].mean(1, keepdims=True))
    gk = [pos[f] for f in GK if f in pos]
    if gk:
        extra.append(X[:, gk].max(1, keepdims=True))
        extra.append(X[:, gk].mean(1, keepdims=True))
    return np.hstack([X] + extra) if extra else X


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


def make_models():
    return {
        "ridge": lambda: RidgeCV(alphas=np.logspace(-3, 3, 25)),
        "forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=1,
                                                random_state=RNG),
    }


def fit_predict(name, Xtr, ytr, Xte):
    models = make_models()
    if name == "average":
        a = models["ridge"]().fit(Xtr, ytr).predict(Xte)
        b = models["forest"]().fit(Xtr, ytr).predict(Xte)
        return 0.5 * (a + b)
    return models[name]().fit(Xtr, ytr).predict(Xte)


def main():
    feats, P = load(PATH)
    gfeats, G = load(GUESS_PATH)
    if gfeats != feats:  # align columns by name
        gpos = {f: k for k, f in enumerate(gfeats)}
        G = np.array([[row[gpos[f]] if f in gpos else np.nan for f in feats] for row in G])
    col_mean = np.nanmean(np.vstack([P, G]), axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    P, G = fill_nan(P, col_mean), fill_nan(G, col_mean)
    P, G = engineer(P, feats), engineer(G, feats)
    print(f"Pool: {len(P)} players, new reports: {len(G)} players, {P.shape[1]} features.")

    scaler = StandardScaler().fit(np.vstack([P, G]))
    Ps, Gs = scaler.transform(P), scaler.transform(G)

    # Choose labels that cover the new reports (and the pool).
    both = np.vstack([Gs, Ps])
    w = np.concatenate([np.full(len(Gs), 2.0), np.ones(len(Ps))])
    k = min(BUDGET, len(Ps))
    km = KMeans(n_clusters=k, n_init=5, random_state=RNG).fit(both, sample_weight=w)
    chosen = []
    for c in km.cluster_centers_:
        d = np.linalg.norm(Ps - c, axis=1)
        for j in np.argsort(d):
            if int(j) not in chosen:
                chosen.append(int(j))
                break
    for j in chosen:
        if not buy(j):
            break
    print(f"Labels bought: {spent()} / {BUDGET}")

    idx = np.array(sorted(labels))
    y = np.array([labels[i]["OVR+"] for i in idx], dtype=float)
    Xl = Ps[idx]
    print(f"Labelled OVR range: {y.min():.1f} .. {y.max():.1f} (mean {y.mean():.1f})")

    # Compare models by cross-validated MAE.
    names = ["ridge", "forest", "average"]
    folds = KFold(n_splits=min(10, len(y)), shuffle=True, random_state=RNG)
    cv = {}
    for name in names:
        pred = np.zeros(len(y))
        for tr, te in folds.split(Xl):
            pred[te] = fit_predict(name, Xl[tr], y[tr], Xl[te])
        cv[name] = float(np.mean(np.abs(pred - y)))
        print(f"  CV MAE {name:>8}: {cv[name]:.2f}")
    best = min(cv, key=cv.get)
    print(f"Chosen model: {best}")

    guesses = fit_predict(best, Xl, y, Gs)
    span = y.max() - y.min()
    guesses = np.clip(guesses, y.min() - 0.25 * span, y.max() + 0.25 * span)
    guesses = [round(float(g), 2) for g in guesses]

    print("\nFirst 10 guesses (row: OVR):")
    for r, g in enumerate(guesses[:10]):
        print(f"  {r:>3}: {g:.1f}")
    print(f"Guess mean {np.mean(guesses):.1f}, min {min(guesses):.1f}, max {max(guesses):.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
