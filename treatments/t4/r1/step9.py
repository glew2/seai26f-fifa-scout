"""Step 9: spot scouting reports whose free stats look like data entry errors.

No oracle labels are needed: errors show up in the free columns themselves.
Using the scout1000 pool (step 1's loader), each free stat is predicted from all
the other free stats with a ridge model. A report is suspicious when a stat is far
from what its other stats imply (residual in pool residual SDs), or falls outside
the range ever seen in the pool. Its score is its worst such stat. Reports scoring
above the pool's own 99th percentile are flagged, most suspicious first.
"""
import json
import os

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import BUDGET, load

SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
TOP = 10


def scores(X, Xn):
    """Worst per-stat surprise (in SDs) for each row of Xn, plus which stat it is."""
    sc = StandardScaler().fit(X)
    Z, Zn = sc.transform(X), sc.transform(Xn)
    d = X.shape[1]
    pool_z, new_z = np.zeros_like(Z), np.zeros_like(Zn)
    for j in range(d):
        others = [k for k in range(d) if k != j]
        m = RidgeCV(alphas=np.logspace(-2, 3, 20))
        res = Z[:, j] - cross_val_predict(m, Z[:, others], Z[:, j], cv=5)
        s = res.std() + 1e-9
        m.fit(Z[:, others], Z[:, j])
        pool_z[:, j] = np.abs(res) / s
        new_z[:, j] = np.abs(Zn[:, j] - m.predict(Zn[:, others])) / s
    # Out-of-range values: distance beyond pool min/max, in pool SDs, added on top.
    lo, hi, sd = X.min(0), X.max(0), X.std(0) + 1e-9
    out = (np.maximum(lo - Xn, 0) + np.maximum(Xn - hi, 0)) / sd
    new_z = new_z + 10 * out
    return pool_z.max(1), new_z.max(1), new_z.argmax(1)


def main():
    _, names, X = load()
    _, _, Xn = load(SUSPECT)
    pool_s, s, worst = scores(X, Xn)
    thr = np.quantile(pool_s, 0.99)

    order = np.argsort(-s)
    suspects = [int(r) for r in order if s[r] > thr][:TOP]

    print(f"Labelled {spent()} players (budget {BUDGET}) - labels not needed for this check.")
    print(f"Suspicion threshold (pool 99th percentile of worst-stat surprise) = {thr:.2f} SD")
    print(f"{'row':>5} {'score':>7} {'worst stat':>20} {'value':>8}  flag")
    for r in order[:15]:
        print(f"{r:>5} {s[r]:>7.2f} {names[worst[r]]:>20} {Xn[r, worst[r]]:>8.1f}  "
              f"{'SUSPECT' if r in suspects else '-'}")
    print(f"Flagged {len(suspects)} of {len(Xn)} reports.")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
