"""Step 2: guess a player's overall rating (OVR+) from his stats.

Approach: learn OVR+ from all other columns in fifa1000.csv with a
gradient-boosted tree model, report cross-validated accuracy, then
predict OVR+ for each player in guess_reports.csv.
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score

from step1 import load

GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")
TARGET = "OVR+"


def load_guess(path=GUESS):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    data = [[np.nan if v.strip() == "?" else float(v) for v in r] for r in rows[1:] if r]
    return rows[0], np.array(data, dtype=float)


def guess_ovr(header, X, guess_header, G):
    t = header.index(TARGET)
    feats = [c for c in header if c != TARGET]
    Xf = X[:, [header.index(c) for c in feats]]
    Gf = G[:, [guess_header.index(c) for c in feats]]
    model = GradientBoostingRegressor(n_estimators=400, learning_rate=0.05,
                                      max_depth=3, subsample=0.9, random_state=0)
    mae = -cross_val_score(model, Xf, X[:, t], cv=5,
                           scoring="neg_mean_absolute_error").mean()
    model.fit(Xf, X[:, t])
    return model.predict(Gf), mae


def main():
    header, X = load()
    guess_header, G = load_guess()
    preds, mae = guess_ovr(header, X, guess_header, G)
    print(f"Trained on {len(X)} players; 5-fold CV mean absolute error: {mae:.2f} OVR points")
    print(f"Guessed OVR+ for {len(preds)} new players:")
    print(f"{'row':>5} {'guess':>6}")
    for i, p in enumerate(preds):
        print(f"{i:>5} {p:>6.1f}")
    print(json.dumps({"guesses": [round(float(p), 2) for p in preds]}))


if __name__ == "__main__":
    main()
