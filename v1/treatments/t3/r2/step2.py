"""Step 2: Guess a player's overall rating (OVR+) from his stats.

Approach
--------
1. Learn from fifa1000.csv: every column except OVR+ is a feature.
2. Compare a few regressors with 5-fold cross-validation:
   - Ridge regression (linear, with median imputation and scaling)
   - Histogram gradient boosting (non-linear, handles missing values)
   - Random forest
   - A simple average of the models
3. Pick the option with the lowest cross-validated mean absolute error.
4. Refit it on all 1,000 players and guess OVR+ for each player in
   guess_reports.csv. Its OVR+ column is all "?", so it is ignored.
   Feature columns are matched by name, so column order does not matter.
"""

import csv
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRAIN_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
GUESS_PATH = os.path.join("..", "..", "..", "data", "guess_reports.csv")
TARGET = "OVR+"
SEED = 0


def to_float(x):
    x = x.strip()
    if x == "" or x == "?":
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[to_float(x) for x in r] for r in reader if r and any(c.strip() for c in r)]
    return header, np.array(rows, dtype=float)


def make_models():
    return {
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               RidgeCV(alphas=np.logspace(-3, 3, 25))),
        "hgb": HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                             max_leaf_nodes=15, l2_regularization=1.0,
                                             random_state=SEED),
        "forest": make_pipeline(SimpleImputer(strategy="median"),
                                RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                                      n_jobs=-1, random_state=SEED)),
    }


def main():
    header, data = load_csv(TRAIN_PATH)
    col = {h: i for i, h in enumerate(header)}
    feats = [h for h in header if h != TARGET]
    X = data[:, [col[h] for h in feats]]
    y = data[:, col[TARGET]]
    keep = ~np.isnan(y)
    X, y = X[keep], y[keep]
    print(f"Training on {len(y)} players with {len(feats)} features.")

    # Cross-validated out-of-fold predictions for each model.
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    names = list(make_models().keys())
    oof = {n: np.zeros(len(y)) for n in names}
    for tr, te in kf.split(X):
        for n, m in make_models().items():
            m.fit(X[tr], y[tr])
            oof[n][te] = m.predict(X[te])

    def report(pred):
        mae = float(np.mean(np.abs(pred - y)))
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        return mae, rmse

    options = {n: [n] for n in names}
    options["average(all)"] = names
    options["average(ridge+hgb)"] = ["ridge", "hgb"]
    scores = {}
    print("\n5-fold cross-validation (OVR points):")
    print(f"{'model':>20} {'MAE':>6} {'RMSE':>6}")
    for label, members in options.items():
        pred = np.mean([oof[m] for m in members], axis=0)
        mae, rmse = report(pred)
        scores[label] = mae
        print(f"{label:>20} {mae:>6.3f} {rmse:>6.3f}")
    best = min(scores, key=scores.get)
    members = options[best]
    print(f"\nChosen: {best} (CV MAE {scores[best]:.3f})")

    # Refit chosen model(s) on all data and predict.
    g_header, g_data = load_csv(GUESS_PATH)
    g_col = {h: i for i, h in enumerate(g_header)}
    Xg = np.full((len(g_data), len(feats)), np.nan)
    for j, h in enumerate(feats):
        if h in g_col:
            Xg[:, j] = g_data[:, g_col[h]]
        else:
            print(f"Warning: column {h!r} missing in guess file; treated as unknown.")

    models = make_models()
    preds = []
    for m in members:
        models[m].fit(X, y)
        preds.append(models[m].predict(Xg))
    guess = np.mean(preds, axis=0)
    lo, hi = float(np.min(y)), float(np.max(y))
    guess = np.clip(guess, lo - 5, hi + 5)
    guesses = [round(float(v), 2) for v in guess]

    print(f"\nGuessed OVR+ for {len(guesses)} new players:")
    print(f"{'row':>5} {'guess':>7}")
    for i, v in enumerate(guesses):
        print(f"{i:>5} {v:>7.2f}")
    print(f"\nGuess range {min(guesses):.1f}-{max(guesses):.1f}, mean {np.mean(guesses):.2f} "
          f"(training mean {np.mean(y):.2f})")

    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
