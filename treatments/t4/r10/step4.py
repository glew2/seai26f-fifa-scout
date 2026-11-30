"""Step 4: flag streaming scouting reports worth a closer look (likely good AND young)."""
import json
import os

import numpy as np
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import Labeller, active_search, bounds_of, forest_predict, heaven_distance, load

STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
TOP_SHARE = 0.10  # flag reports that would rank in the best 10% of the scout1000 pool


def main():
    _, _, X, _ = load()
    _, _, S, _ = load(STREAM)
    # Fit the scaler only on scout1000, so no future stream report leaks into earlier decisions.
    scaler = StandardScaler().fit(X)
    Xs, Ss = scaler.transform(X), scaler.transform(S)

    # Spend the budget like step 1: aim the labels at the good-and-young region.
    lab = active_search(Xs, lab=Labeller())
    rows = list(lab.cache)
    ovr = np.array([lab.cache[i]["OVR+"] for i in rows])
    age = np.array([lab.cache[i]["Age-"] for i in rows])

    # Each forest prediction depends only on its own row, so predicting all rows at once
    # gives the same values as predicting each report when it arrives.
    both = np.r_[Xs, Ss]
    mo, _ = forest_predict(both, rows, ovr)
    ma, _ = forest_predict(both, rows, age)
    n = len(Xs)

    # Fixed bar decided before the stream starts, from the labelled and predicted scout1000 pool.
    b = bounds_of(np.r_[ovr, mo[:n]], np.r_[age, ma[:n]])
    pool_d = heaven_distance(mo[:n], ma[:n], b)
    bar = float(np.quantile(pool_d, TOP_SHARE))

    print(f"Labelled {spent()} players; flag bar (distance-to-ideal) = {bar:.3f}")
    print(f"{'row':>4} {'pred OVR+':>9} {'pred Age-':>9} {'dist':>6} decision")
    flagged = []
    for j in range(len(Ss)):  # reports arrive one at a time, in file order
        d = float(heaven_distance(mo[n + j], ma[n + j], b))
        flag = d <= bar
        if flag:
            flagged.append(j)
            print(f"{j:>4} {mo[n + j]:>9.1f} {ma[n + j]:>9.1f} {d:>6.3f} LOOK CLOSER")
    print(f"Flagged {len(flagged)} of {len(Ss)} incoming reports.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
