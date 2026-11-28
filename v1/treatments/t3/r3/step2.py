"""Step 2: "Guess a player's overall rating from his stats".

Approach:
  * Learn OVR+ from every other column in fifa1000.csv (1,000 players).
  * Candidate models are compared with 5-fold cross-validation (MAE, RMSE):
      - Ridge regression on standardized features (linear baseline)
      - Gradient boosting trees
      - Random forest
      - An equal-weight blend of Ridge + Gradient boosting
  * The model with the lowest CV mean absolute error is refit on all 1,000 players.
    It then guesses OVR+ for each row of guess_reports.csv, where OVR+ is "?".
  * Any other missing or non-numeric cell is filled with the training median of
    that column. Guesses are clipped to the OVR range seen in training.
"""
import csv
import json
import os
import time

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
GUESS_PATH = os.path.join("..", "..", "..", "data", "guess_reports.csv")
TARGET = "OVR+"
SEED = 0


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[to_float(v.strip()) for v in r] for r in reader if r and any(c.strip() for c in r)]
    return header, np.array(rows, dtype=float)


def make_models():
    ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
    gbr = lambda: GradientBoostingRegressor(n_estimators=600, learning_rate=0.05, max_depth=3,
                                            subsample=0.8, random_state=SEED)
    rf = lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=1, n_jobs=-1,
                                       random_state=SEED)
    return {
        "ridge": [ridge],
        "gboost": [gbr],
        "forest": [rf],
        "ridge+gboost": [ridge, gbr],
    }


def fit_predict(builders, Xtr, ytr, Xte):
    preds = []
    for b in builders:
        m = b()
        m.fit(Xtr, ytr)
        preds.append(m.predict(Xte))
    return np.mean(preds, axis=0)


def main():
    t0 = time.time()
    header, D = load(DATA_PATH)
    col = {n: i for i, n in enumerate(header)}
    feats = [n for n in header if n != TARGET]

    y = D[:, col[TARGET]]
    keep = ~np.isnan(y)
    X = D[keep][:, [col[n] for n in feats]]
    y = y[keep]
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)

    ghead, G = load(GUESS_PATH)
    gcol = {n: i for i, n in enumerate(ghead)}
    Xg = np.column_stack([G[:, gcol[n]] if n in gcol else np.full(len(G), np.nan) for n in feats])
    n_missing = int(np.isnan(Xg).sum())
    Xg = np.where(np.isnan(Xg), med, Xg)

    print(f"Training: {X.shape[0]} players, {X.shape[1]} features from {DATA_PATH}")
    print(f"To guess: {Xg.shape[0]} players from {GUESS_PATH} "
          f"({n_missing} missing feature cells filled with training medians)")
    print()

    # Cross-validated comparison.
    models = make_models()
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    print(f"{'model':<14} {'CV MAE':>7} {'CV RMSE':>8} {'within 2':>9}")
    for name, builders in models.items():
        oof = np.zeros_like(y)
        for tr, te in kf.split(X):
            oof[te] = fit_predict(builders, X[tr], y[tr], X[te])
        err = oof - y
        mae = np.abs(err).mean()
        rmse = np.sqrt((err ** 2).mean())
        within2 = (np.abs(err) <= 2).mean()
        results[name] = mae
        print(f"{name:<14} {mae:>7.3f} {rmse:>8.3f} {within2:>8.1%}")

    best = min(results, key=results.get)
    print()
    print(f"Chosen model: {best} (CV MAE {results[best]:.3f} OVR points)")

    guesses = fit_predict(models[best], X, y, Xg)
    guesses = np.clip(guesses, y.min(), y.max())
    guesses = [round(float(g), 2) for g in guesses]

    print()
    print("First 15 guesses:")
    print(f"{'row':>4} {'guess':>6} {'age':>4}" + "".join(f" {c:>4}" for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]))
    fidx = {n: i for i, n in enumerate(feats)}
    for i in range(min(15, len(guesses))):
        print(f"{i:>4} {guesses[i]:>6.1f} {Xg[i, fidx['Age-']]:>4.0f}"
              + "".join(f" {Xg[i, fidx[c]]:>4.0f}" for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]))
    print(f"Guess range: {min(guesses):.1f} - {max(guesses):.1f}, mean {np.mean(guesses):.2f}")
    print(f"(done in {time.time() - t0:.1f}s)")
    print()
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
