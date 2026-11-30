"""Step 9: spot scouting reports whose free stats look like data entry errors (no labels needed)."""
import json
import os

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import load

SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
TOP = 10


def main():
    _, free, X, _ = load()
    _, _, S, _ = load(SUSPECT)
    # Learn what consistent stats look like from scout1000 only.
    scaler = StandardScaler().fit(X)
    Xs, Ss = scaler.transform(X), scaler.transform(S)

    # Each stat is predicted from all the others; a typo breaks this agreement.
    z = np.zeros_like(Ss)
    expect = np.zeros_like(S)
    for j in range(len(free)):
        others = [k for k in range(len(free)) if k != j]
        ridge = RidgeCV(alphas=np.logspace(-2, 3, 20))
        cv = cross_val_predict(ridge, Xs[:, others], Xs[:, j], cv=5)
        sd = max(np.std(Xs[:, j] - cv), 1e-6)
        ridge.fit(Xs[:, others], Xs[:, j])
        pred = ridge.predict(Ss[:, others])
        z[:, j] = (Ss[:, j] - pred) / sd
        expect[:, j] = pred * scaler.scale_[j] + scaler.mean_[j]

    # Values outside the range seen in scout1000 are suspicious on their own.
    lo, hi = X.min(0), X.max(0)
    out = np.abs(S - np.clip(S, lo, hi)) / scaler.scale_
    score_cols = np.abs(z) + 3 * out
    score = score_cols.max(1)
    worst = score_cols.argmax(1)

    # Reference: how high scores get on the (presumably clean) scout1000 pool itself.
    order = np.argsort(-score)[:TOP]
    print(f"Labels used: {spent()} (none needed). Checked {len(S)} reports against "
          f"{len(X)} scout1000 players.")
    print(f"{'rank':>4} {'row':>4} {'score':>7} {'odd stat':>20} {'value':>8} {'expected':>9}")
    for r, i in enumerate(order, 1):
        j = worst[i]
        print(f"{r:>4} {i:>4} {score[i]:>7.2f} {free[j]:>20} {S[i, j]:>8.1f} {expect[i, j]:>9.1f}")
    print(json.dumps({"suspects": [int(i) for i in order]}))


if __name__ == "__main__":
    main()
