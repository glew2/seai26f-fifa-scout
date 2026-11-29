"""Step 9: spot scouting reports whose stats look like data entry errors (no oracle labels needed).

Each stat is predicted from all the other stats with a linear model trained on the scout1000 pool.
A report is suspicious when one of its stats is far from what its other stats imply (a big
standardized residual), or far outside the range seen in the pool.
"""
import json

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import load

SUSPECT_PATH = "../../../data/suspect_reports.csv"
Z_FLAG = 4.0  # only report rows with a stat at least this many standard deviations off
TOP_K = 10


def find_suspects(z_flag=Z_FLAG, top_k=TOP_K):
    X, feats = load()
    S, _ = load(SUSPECT_PATH)
    scaler = StandardScaler().fit(X)
    Xs, Ss = scaler.transform(X), scaler.transform(S)

    # Out-of-range check: how many pool standard deviations each raw value sits from the pool mean.
    range_z = np.abs(Ss)

    # Consistency check: predict each stat from the others and measure the surprise.
    resid_z = np.zeros_like(Ss)
    for j in range(len(feats)):
        rest = np.delete(np.arange(len(feats)), j)
        m = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(Xs[:, rest], Xs[:, j])
        sd = np.std(Xs[:, j] - m.predict(Xs[:, rest])) + 1e-9
        resid_z[:, j] = np.abs(Ss[:, j] - m.predict(Ss[:, rest])) / sd

    z = np.maximum(range_z, resid_z)
    score = z.max(1)
    worst = z.argmax(1)
    order = np.argsort(-score)
    suspects = [int(r) for r in order[:top_k] if score[r] >= z_flag] or [int(order[0])]
    details = [(r, float(score[r]), feats[worst[r]], float(S[r, worst[r]]),
                float(scaler.inverse_transform(np.where(np.arange(len(feats)) == worst[r], 0, Ss[r]).reshape(1, -1))[0, worst[r]]))
               for r in suspects]
    return suspects, details


if __name__ == "__main__":
    suspects, details = find_suspects()
    print(f"Labelled {spent()} players (no labels needed: errors are spotted from the free stats).")
    print("Most suspicious reports (row | surprise in SDs | stat | reported value | pool mean):")
    for r, sc, name, val, avg in details:
        print(f"  row {r:3d} | {sc:6.1f} | {name:20s} | {val:7.1f} | {avg:6.1f}")
    print(json.dumps({"suspects": suspects}))
