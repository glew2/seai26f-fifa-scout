"""Step 2: guess a player's overall rating (OVR) from his free stats.

Buys the OVR of 50 varied players from the 1,000, learns from them,
and guesses OVR for the new players in guess_reports.csv.
"""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
from sklearn.impute import KNNImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
NEW = "../../../data/guess_reports.csv"
BUDGET = 50
SEED = 1

GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]

# Rough, hand-set importance of each skill for each playing role.
ROLES = {
    "striker": {"Finishing": 18, "Positioning": 13, "Heading Accuracy": 10,
                "Shot Power": 10, "Ball Control": 10, "Reactions": 8, "Dribbling": 7,
                "Sprint Speed": 5, "Strength": 5, "Acceleration": 4, "Long Shots": 3},
    "winger": {"Dribbling": 16, "Ball Control": 14, "Finishing": 10, "Crossing": 9,
               "Short Passing": 9, "Positioning": 9, "Acceleration": 7, "Reactions": 7,
               "Sprint Speed": 6, "Vision": 6, "Long Shots": 4, "Agility": 3},
    "midfield": {"Short Passing": 17, "Ball Control": 14, "Long Passing": 13,
                 "Vision": 13, "Reactions": 8, "Dribbling": 7, "Positioning": 6,
                 "Long Shots": 6, "Stamina": 6, "Interceptions": 5,
                 "Standing Tackle": 5},
    "holding": {"Short Passing": 14, "Interceptions": 14, "Standing Tackle": 12,
                "Long Passing": 10, "Ball Control": 10, "Def Awareness": 9,
                "Reactions": 7, "Stamina": 6, "Sliding Tackle": 5, "Aggression": 5,
                "Strength": 4, "Vision": 4},
    "centre_back": {"Standing Tackle": 17, "Def Awareness": 14, "Interceptions": 13,
                    "Sliding Tackle": 10, "Heading Accuracy": 10, "Strength": 10,
                    "Aggression": 7, "Reactions": 5, "Short Passing": 5,
                    "Ball Control": 4, "Jumping": 3, "Sprint Speed": 2},
    "full_back": {"Sliding Tackle": 14, "Interceptions": 12, "Standing Tackle": 11,
                  "Crossing": 9, "Def Awareness": 8, "Stamina": 8, "Reactions": 8,
                  "Ball Control": 7, "Short Passing": 7, "Sprint Speed": 7,
                  "Acceleration": 5, "Heading Accuracy": 4},
}
KEEPER = {"GK Diving": 21, "GK Handling": 21, "GK Positioning": 21,
          "GK Reflexes": 21, "Reactions": 11, "GK Kicking": 5}


def read(path):
    """Free columns only: returns names and a matrix with NaN for blanks."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if r]
    header, body = [h.strip() for h in rows[0]], rows[1:]
    names = [h for h in header if not h.endswith(("+", "-"))]
    cols = [header.index(h) for h in names]

    def number(s):
        try:
            return float(s)
        except ValueError:
            return np.nan

    return names, np.array([[number(r[j]) for j in cols] for r in body])


def features(names, X):
    """Returns (all features, compact features used to pick and to model)."""
    col = {n: X[:, j] for j, n in enumerate(names)}
    keeper = ((col["Dribbling"] < 35) & (col["Standing Tackle"] < 35)
              & (col["Finishing"] < 35))

    def weighted(weights):
        return sum(w * col[n] for n, w in weights.items()) / sum(weights.values())

    roles = np.column_stack([weighted(w) for w in ROLES.values()])
    roles[keeper] = 0
    gk = np.where(keeper, weighted(KEEPER), 0)
    best = np.where(keeper, gk, roles.max(axis=1))

    raw = X.copy()
    for j, n in enumerate(names):
        if n in GK_COLS:
            raw[~keeper, j] = 0   # outfield keeper stats are only filler

    compact = np.column_stack([
        best, col["Reactions"], col["Composure"], keeper * 50.0,
        np.where(keeper, 0, roles.mean(axis=1))])
    full = np.column_stack([raw, roles, gk, compact])
    return full, compact


def choose(compact, full):
    """Label one typical player from each of BUDGET groups of similar players."""
    Z = np.column_stack([
        StandardScaler().fit_transform(compact) * 2.0,
        StandardScaler().fit_transform(full) * 0.3])
    km = KMeans(n_clusters=BUDGET, n_init=4, random_state=SEED).fit(Z)
    dist = km.transform(Z)
    chosen = []
    for k in range(BUDGET):
        for i in np.argsort(dist[:, k]):
            if int(i) not in chosen:
                chosen.append(int(i))
                break
    return chosen


def models():
    alphas = np.logspace(-2, 3, 30)
    kernel = (ConstantKernel(1.0) * DotProduct(1.0)
              + ConstantKernel(1.0) * RBF(10.0)
              + WhiteKernel(0.1))
    return {
        "ridge, role scores": (
            make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)), "compact"),
        "ridge, all stats": (
            make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)), "full"),
        "gaussian process": (
            make_pipeline(StandardScaler(), GaussianProcessRegressor(
                kernel=kernel, normalize_y=True, random_state=SEED)), "compact"),
    }


def main():
    names, pool = read(DATA)
    new_names, new = read(NEW)
    new = new[:, [new_names.index(n) for n in names]]

    imputer = KNNImputer(n_neighbors=5, keep_empty_features=True).fit(pool)
    pool_full, pool_compact = features(names, imputer.transform(pool))
    new_full, new_compact = features(names, imputer.transform(new))

    ids, y = [], []
    for i in choose(pool_compact, pool_full):
        try:
            y.append(label(i)["OVR+"])
            ids.append(i)
        except BudgetSpent:
            break
    y = np.array(y, dtype=float)

    train = {"full": pool_full[ids], "compact": pool_compact[ids]}
    test = {"full": new_full, "compact": new_compact}

    held_out, guesses, errors = [], [], []
    for name, (model, kind) in models().items():
        loo = cross_val_predict(model, train[kind], y, cv=LeaveOneOut())
        held_out.append(loo)
        errors.append(np.mean(np.abs(loo - y)))
        guesses.append(model.fit(train[kind], y).predict(test[kind]))

    weights = 1 / np.maximum(errors, 0.1) ** 2
    weights /= weights.sum()
    blend_loo = weights @ np.array(held_out)
    pred = np.clip(weights @ np.array(guesses), 40, 99)

    print(f"Learned from {len(ids)} labelled players (oracle count: {spent()}).")
    print("Leave-one-out average error, in OVR points:")
    for name, err, w in zip(models(), errors, weights):
        print(f"  {name:20s} {err:5.2f}  (weight {w:.2f})")
    print(f"  {'blend':20s} {np.mean(np.abs(blend_loo - y)):5.2f}")
    print("This is an estimate from only the labelled players; the true error on")
    print("the new players is unknown and may differ.\n")

    print(f"Guesses for {len(pred)} new players (first 10 shown):")
    print("row  guessed OVR")
    for i, p in enumerate(pred[:10]):
        print(f"{i:3d}  {p:8.1f}")
    print()
    print(json.dumps({"guesses": [round(float(p), 1) for p in pred]}))


if __name__ == "__main__":
    main()
