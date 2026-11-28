"""Step 2: guess a player's overall rating (OVR+) from his other stats.

Idea: learn OVR+ from all other columns in fifa1000.csv, compare a linear
model and a boosted-tree model with 5-fold cross-validation, keep the better
one, then predict OVR+ for every player in guess_reports.csv.
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from step1 import load

GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")


def load_guess(path=GUESS):
    """Like step1.load, but unknown '?' values become NaN."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], np.array([[np.nan if v.strip() == "?" else float(v)
                               for v in r] for r in rows[1:]])


def guess_ovr(header, X, Xg_header, Xg):
    """Fit on known players, return (guesses, best model name, CV MAE per model)."""
    y_col = header.index("OVR+")
    feats = [c for c in header if c != "OVR+"]
    Xtr = X[:, [header.index(c) for c in feats]]
    y = X[:, y_col]
    Xte = Xg[:, [Xg_header.index(c) for c in feats]]

    models = {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "boosted trees": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                                       random_state=0),
    }
    mae = {n: -cross_val_score(m, Xtr, y, cv=5,
                               scoring="neg_mean_absolute_error").mean()
           for n, m in models.items()}
    best = min(mae, key=mae.get)
    model = models[best].fit(Xtr, y)
    return model.predict(Xte), best, mae


def main():
    header, X = load()
    gh, Xg = load_guess()
    guesses, best, mae = guess_ovr(header, X, gh, Xg)
    print(f"Trained on {len(X)} players; guessing {len(Xg)} players")
    for n, e in mae.items():
        print(f"  5-fold CV mean abs error, {n:>13}: {e:.2f} OVR points")
    print(f"Using: {best}\n")
    print(f"{'row':>5} {'guess':>6}")
    for i, g in enumerate(guesses[:10]):
        print(f"{i:>5} {g:>6.1f}")
    print("  ...")
    print(json.dumps({"guesses": [round(float(g), 2) for g in guesses]}))


if __name__ == "__main__":
    main()
