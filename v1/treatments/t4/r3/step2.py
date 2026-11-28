"""Step 2: guess a player's overall rating (OVR+) from his other stats.

Approach: learn OVR+ from all other columns of fifa1000.csv, using step1's loader.
1. Compare a few regressors with 5-fold cross-validation (mean absolute error).
2. Fit the best one on all 1,000 players.
3. Predict OVR+ for every row of guess_reports.csv, where OVR+ is "?".
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from step1 import load_data

GUESS_PATH = os.path.join("..", "..", "..", "data", "guess_reports.csv")
TARGET = "OVR+"


def load_unlabeled(path, header, target=TARGET):
    """Read a CSV whose target column is "?". Return the feature matrix in training column order."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        cols = next(reader)
        rows = [r for r in reader if r]
    keep = [c for c in header if c != target]
    idx = [cols.index(c) for c in keep]
    return np.array([[float(r[i]) for i in idx] for r in rows])


def candidate_models():
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "gboost": GradientBoostingRegressor(n_estimators=400, learning_rate=0.05,
                                            max_depth=3, subsample=0.8, random_state=0),
    }


def pick_and_fit(X, y):
    """Choose the model with the lowest cross-validated MAE, then fit it on all data."""
    results = {}
    for name, model in candidate_models().items():
        scores = cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
        results[name] = -scores.mean()
    best = min(results, key=results.get)
    model = candidate_models()[best].fit(X, y)
    return best, model, results


def main():
    header, data = load_data()
    t = header.index(TARGET)
    X, y = np.delete(data, t, axis=1), data[:, t]
    best, model, results = pick_and_fit(X, y)

    print(f"Trained on {len(y)} players, {X.shape[1]} stats each.")
    for name, mae in results.items():
        print(f"  5-fold CV mean abs error, {name:>6}: {mae:.2f} OVR points")
    print(f"Using: {best}\n")

    Xg = load_unlabeled(GUESS_PATH, header)
    guesses = [round(float(g), 1) for g in model.predict(Xg)]
    print(f"Guessed OVR+ for {len(guesses)} new players (first 10 shown):")
    print(f"{'Row':>5} {'Guess':>6}")
    for i, g in enumerate(guesses[:10]):
        print(f"{i:>5} {g:>6.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
