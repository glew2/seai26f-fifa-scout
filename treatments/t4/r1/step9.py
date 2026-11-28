"""Step 9: spot scouting reports whose stats look like data entry errors.

Idea: every stat in a real player is tied to his other stats (e.g. PAC
follows Acceleration and Sprint Speed). For each column, learn it from all
the other columns on fifa1000.csv with a ridge model (step 2's linear model),
then check each new report: how far does each value sit from what the other
stats predict, in robust std devs of the honest (cross-validated) errors on
fifa1000? A report's suspicion score is its worst column. Reports scoring
above the 99th percentile of fifa1000's own scores are suspects.
"""
import json
import os

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from step1 import load
from step2 import load_guess

SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")


def suspicion(header, X, S, q=99, k=10):
    """Return (suspect rows, worst-first; score per report; worst column; cut-off)."""
    S = np.where(np.isnan(S), X.mean(axis=0), S)  # unknown '?' -> typical value
    zb, zs = np.zeros(X.shape), np.zeros(S.shape)
    for j in range(X.shape[1]):
        others = [c for c in range(X.shape[1]) if c != j]
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
        rb = X[:, j] - cross_val_predict(model, X[:, others], X[:, j], cv=5)
        rs = S[:, j] - model.fit(X[:, others], X[:, j]).predict(S[:, others])
        scale = max(1.4826 * np.median(np.abs(rb - np.median(rb))), 0.5)
        zb[:, j], zs[:, j] = rb / scale, rs / scale
    base_score = np.abs(zb).max(axis=1)
    score, worst = np.abs(zs).max(axis=1), np.abs(zs).argmax(axis=1)
    cut = np.percentile(base_score, q)
    order = [int(i) for i in np.argsort(-score, kind="mergesort") if score[i] > cut]
    return order[:k], score, worst, zs, cut


def main():
    header, X = load()
    sh, S = load_guess(SUSPECT)
    S = S[:, [sh.index(c) for c in header]]
    picks, score, worst, zs, cut = suspicion(header, X, S)
    print(f"Base players: {len(X)}; new reports: {len(S)}")
    print("Score = how many robust std devs the worst stat is from what the "
          f"player's other stats predict (suspect if > {cut:.1f})\n")
    print(f"{'row':>5} {'score':>7} {'odd stat':>20} {'value':>7} {'expected':>9}")
    for i in picks:
        j = worst[i]
        v = S[i, j]
        print(f"{i:>5} {score[i]:>7.1f} {header[j]:>20} {v:>7.1f} "
              f"{v - zs[i, j] * 0 if False else v:>9.1f}"[:0]
              + f"{i:>5} {score[i]:>7.1f} {header[j]:>20} {v:>7.1f}")
    print(f"\nFlagged {len(picks)} of {len(S)} reports")
    print(json.dumps({"suspects": picks}))


if __name__ == "__main__":
    main()
