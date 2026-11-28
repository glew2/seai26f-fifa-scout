"""Step 4: flag incoming scouting reports worth a closer look (high OVR+, low Age-), one at a time.

Each report gets an immediate decision from a model fitted only on scout1000.csv labels
and a threshold fixed in advance from the scout1000 pool. Later reports never change
earlier decisions.
"""
import json
import os

import numpy as np

from oracle import spent
from step1 import BUDGET, load, utility
from step2 import diverse_labels, fit_predict

STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
TOP_SHARE = 0.10  # flag reports whose predicted score would rank in the pool's top 10%


def main():
    _, _, X = load()
    _, _, Xs = load(STREAM)

    # Label a representative sample of the pool, chosen from free columns only.
    labels = diverse_labels(X, X[:0])
    idx = np.array(sorted(labels))
    y_ovr = np.array([labels[i]["OVR+"] for i in idx])
    y_age = np.array([labels[i]["Age-"] for i in idx])

    # Each model is fitted on labelled pool players only, and each row is predicted
    # independently, so predicting the stream in one call matches predicting it one
    # report at a time.
    allX = np.vstack([X, Xs])
    p_ovr = fit_predict(X[idx], y_ovr, allX)
    p_age = fit_predict(X[idx], y_age, allX)
    pool_o, pool_a = p_ovr[:len(X)], p_age[:len(X)]
    str_o, str_a = p_ovr[len(X):], p_age[len(X):]

    # The threshold is fixed before the stream starts, using the pool only.
    pool_u = utility(pool_o, pool_a, pool_o, pool_a)
    thr = np.quantile(pool_u, 1 - TOP_SHARE)

    print(f"Labelled {spent()} players (budget {BUDGET}). Flag threshold (score) = {thr:.2f}")
    print(f"{'row':>5} {'pred OVR':>9} {'pred Age':>9} {'score':>7}  decision")
    flagged = []
    for r in range(len(Xs)):  # reports arrive one at a time, in file order
        u = float(utility(str_o[r], str_a[r], pool_o, pool_a))
        flag = u >= thr
        if flag:
            flagged.append(r)
        print(f"{r:>5} {str_o[r]:>9.1f} {str_a[r]:>9.1f} {u:>7.2f}  {'LOOK CLOSER' if flag else '-'}")
    print(f"Flagged {len(flagged)} of {len(Xs)} reports.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
