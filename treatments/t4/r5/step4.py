"""Step 4: flag streaming scouting reports worth a closer look (likely young stars), deciding on each report as it arrives."""
import json

import numpy as np
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import find_young_stars, fit_predict, load

STREAM_PATH = "../../../data/stream_reports.csv"
TOP_FRACTION = 0.10  # flag reports predicted to be in the top 10% of the scout1000 pool


def stream_flags(top_fraction=TOP_FRACTION):
    # Label up to 50 promising players and train the step-1 models (scout1000 only).
    _, lab = find_young_stars()
    X, _ = load()
    scaler = StandardScaler().fit(X)  # same scaling as step 1, fit on scout1000 only
    Xs = scaler.transform(X)
    n = len(Xs)

    # Fix the bar before any report arrives: top fraction of predicted pool scores.
    S = scaler.transform(load(STREAM_PATH)[0])
    _, _, mu_pool, _ = fit_predict(Xs, lab)
    threshold = float(np.quantile(mu_pool, 1 - top_fraction))

    # Read reports one at a time, in file order; each decision uses only that report.
    flagged, log = [], []
    for r in range(len(S)):
        _, _, mu, _ = fit_predict(np.vstack([Xs, S[r:r + 1]]), lab)
        score = float(mu[n])
        worth = score >= threshold
        if worth:
            flagged.append(r)
        log.append((r, score, worth))
    return flagged, threshold, log


if __name__ == "__main__":
    flagged, threshold, log = stream_flags()
    print(f"Labelled {spent()} players from scout1000 for training.")
    print(f"Flag threshold (predicted young-star score, top {TOP_FRACTION:.0%} of pool): {threshold:.2f}")
    for r, score, worth in log:
        print(f"  report {r:3d}  score {score:6.2f}  {'-> WORTH A CLOSER LOOK' if worth else ''}")
    print(f"Flagged {len(flagged)} of {len(log)} reports.")
    print(json.dumps({"flagged": flagged}))
