"""Step 9: spot scouting reports whose stats look like data entry errors.

Reuses step1's loader to read the free columns of the pool and of the
suspect reports. No oracle labels are needed, because errors show up in the
free stats themselves. For each free column, a linear regression is fitted on
the 1,000 pool players to predict that column from all the others. FIFA stats
are tightly linked (for example, PAC with Acceleration and Sprint Speed), so a
mistyped value breaks the pattern and leaves a large residual. A report's
suspicion score is its largest residual, measured in pool residual standard
deviations. Reports scoring above the 99.5th percentile of pool scores are
flagged, most suspicious first, up to 10 of them.
"""
import json

import numpy as np
from sklearn.linear_model import LinearRegression

from oracle import spent
from step1 import load

SUSPECT_PATH = "../../../data/suspect_reports.csv"


def find_suspects(k=10, q=0.995):
    """Return (suspect rows most suspicious first, scores, worst column per row, names)."""
    head, X, goals = load()
    _, Xs, _ = load(SUSPECT_PATH)
    names = [h for h in head if h not in goals]

    z_pool = np.zeros_like(X)
    z_sus = np.zeros_like(Xs)
    for j in range(X.shape[1]):
        others = [c for c in range(X.shape[1]) if c != j]
        m = LinearRegression().fit(X[:, others], X[:, j])
        res = X[:, j] - m.predict(X[:, others])
        sd = res.std() + 1e-9
        z_pool[:, j] = np.abs(res) / sd
        z_sus[:, j] = np.abs(Xs[:, j] - m.predict(Xs[:, others])) / sd

    pool_score = z_pool.max(axis=1)
    score = z_sus.max(axis=1)
    worst = z_sus.argmax(axis=1)
    cut = np.quantile(pool_score, q)
    order = [int(r) for r in np.argsort(-score) if score[r] > cut][:k]
    return order, score, worst, names, cut


if __name__ == "__main__":
    suspects, score, worst, names, cut = find_suspects()
    _, Xs, _ = load(SUSPECT_PATH)
    print(f"Labelled {spent()} players (none needed). Flag cutoff = {cut:.2f} SDs.")
    print(f"{'row':>4} {'score':>7} {'odd column':>20} {'value':>8}")
    for r in suspects:
        j = worst[r]
        print(f"{r:>4} {score[r]:>7.2f} {names[j]:>20} {Xs[r, j]:>8.1f}")
    print(json.dumps({"suspects": suspects}))
