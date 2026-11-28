"""Step 2: Guess a player's overall rating (OVR) from his stats.

Approach:
  1. Load the 1,000 known players from fifa1000.csv.
  2. Use every column except OVR+ as input features.
  3. Compare a few regression models with 5-fold cross-validation
     (mean absolute error, in OVR points).
  4. Pick the model with the lowest error, train it on all 1,000 players,
     and guess OVR+ for each of the 200 players in guess_reports.csv.
     The "?" in OVR+ is ignored. Any other missing value is filled
     with the training mean for that column.
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")
TARGET = "OVR+"
SEED = 0


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[to_float(x) for x in r] for r in reader if r and any(c.strip() for c in r)]
    return header, np.array(rows, dtype=float)


def main():
    header, train = load(DATA)
    g_header, guess = load(GUESS)
    col = {h: i for i, h in enumerate(header)}
    g_col = {h: i for i, h in enumerate(g_header)}

    feats = [h for h in header if h != TARGET]
    X = train[:, [col[h] for h in feats]]
    y = train[:, col[TARGET]]
    keep = ~np.isnan(y)
    X, y = X[keep], y[keep]

    # Build guess matrix in the same column order as training features.
    Xg = np.full((guess.shape[0], len(feats)), np.nan)
    for j, h in enumerate(feats):
        if h in g_col:
            Xg[:, j] = guess[:, g_col[h]]

    models = {
        "ridge": make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                               RidgeCV(alphas=np.logspace(-3, 3, 25))),
        "random_forest": make_pipeline(SimpleImputer(strategy="mean"),
                                       RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)),
        "gradient_boosting": make_pipeline(SimpleImputer(strategy="mean"),
                                           GradientBoostingRegressor(n_estimators=500, learning_rate=0.05,
                                                                     max_depth=3, subsample=0.8,
                                                                     random_state=SEED)),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    print(f"Loaded {X.shape[0]} training players, {len(feats)} stats each, from {DATA}")
    print(f"Loaded {Xg.shape[0]} players to guess from {GUESS}")
    print()
    print("5-fold cross-validation (OVR points):")
    print(f"{'model':>18} {'MAE':>6} {'RMSE':>6} {'within 2':>9}")
    oof = {}
    scores = {}
    for name, m in models.items():
        p = cross_val_predict(m, X, y, cv=cv)
        oof[name] = p
        err = p - y
        mae = np.mean(np.abs(err))
        rmse = np.sqrt(np.mean(err ** 2))
        within = np.mean(np.abs(err) <= 2) * 100
        scores[name] = mae
        print(f"{name:>18} {mae:>6.2f} {rmse:>6.2f} {within:>8.1f}%")

    # Simple average of all models as a candidate too.
    avg = np.mean(list(oof.values()), axis=0)
    err = avg - y
    scores["average"] = np.mean(np.abs(err))
    print(f"{'average':>18} {scores['average']:>6.2f} {np.sqrt(np.mean(err ** 2)):>6.2f} "
          f"{np.mean(np.abs(err) <= 2) * 100:>8.1f}%")

    best = min(scores, key=scores.get)
    print()
    print(f"Chosen: {best} (MAE {scores[best]:.2f})")

    if best == "average":
        preds = np.mean([m.fit(X, y).predict(Xg) for m in models.values()], axis=0)
    else:
        preds = models[best].fit(X, y).predict(Xg)

    lo, hi = y.min(), y.max()
    preds = np.clip(preds, lo - 5, hi + 5)
    guesses = [round(float(v), 2) for v in preds]

    print()
    print("First 10 guesses:")
    print(f"{'row':>5} {'guess OVR':>10}")
    for i, v in enumerate(guesses[:10]):
        print(f"{i:>5} {v:>10.2f}")
    print(f"Guess range: {min(guesses):.1f} to {max(guesses):.1f}, mean {np.mean(guesses):.1f}")
    print()
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
