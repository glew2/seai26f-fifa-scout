"""Step 9: spot scouting reports whose stats look like data entry errors (no labels needed)."""
import json
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from oracle import spent
from step1 import load

SUSPECT_PATH = "../../../data/suspect_reports.csv"
TOP_N = 10

if __name__ == "__main__":
    header, X, goals = load()
    _, S, _ = load(SUSPECT_PATH)
    feats = [h for h in header if not h.endswith(("+", "-"))]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    Ss = np.nan_to_num((S - mu) / sd, nan=1e3)  # a missing value is itself an entry error

    # Stats are tightly linked (e.g. PAC ~ Acceleration + Sprint Speed). Predict each stat from all
    # the others with ridge fitted on the scouting pool. A typo shows up as a big surprise on one stat.
    Z = np.zeros_like(Ss)
    for j in range(Xs.shape[1]):
        others = [k for k in range(Xs.shape[1]) if k != j]
        model = RidgeCV(alphas=np.logspace(-3, 3, 13))
        resid_sd = np.std(Xs[:, j] - cross_val_predict(model, Xs[:, others], Xs[:, j], cv=5)) + 1e-9
        model.fit(Xs[:, others], Xs[:, j])
        Z[:, j] = (Ss[:, j] - model.predict(Ss[:, others])) / resid_sd

    # Values outside the pool's range (e.g. 150 on a 0-99 stat) also count as surprises.
    lo, hi = X.min(0), X.max(0)
    out = np.nan_to_num(np.maximum(lo - S, S - hi) / sd, nan=1e3).clip(0)
    Z = np.abs(Z) + out

    worst = Z.argmax(1)
    score = Z.max(1)
    order = np.argsort(-score)[:TOP_N]

    print(f"Labels used: {spent()}; checked {len(S)} reports against {len(X)} pool players")
    print("Most suspicious reports (worst stat, value, expected-vs-actual surprise in residual SDs):")
    for i in order:
        j = worst[i]
        print(f"  report {i:3d}  {feats[j]:20s} = {S[i, j]:7.1f}  "
              f"(pool range {lo[j]:.0f}-{hi[j]:.0f})  surprise {score[i]:6.1f}")
    print(f"Typical surprise across all reports: median {np.median(score):.1f}")
    print(json.dumps({"suspects": [int(i) for i in order]}))
