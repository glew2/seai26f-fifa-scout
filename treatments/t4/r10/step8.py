"""Step 8: for each youngster, which one stat should he train to raise his OVR+ the most?"""
import json

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import BUDGET, Labeller, forest_predict, initial_rows, load

YOUNG = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
SUMMARY = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}  # face stats summarise the detailed ones; not trained directly
STEP = 5  # training gain in rating points (1 star for the 1-5 scale columns)


def main():
    _, free, X, _ = load()
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    # Label the youngsters themselves, then fill the budget with a diverse sample (as in step 2).
    lab = Labeller()
    rows = list(dict.fromkeys(YOUNG + initial_rows(Xs, k=BUDGET)))[: lab.left()]
    y = np.array([lab.get(i)["OVR+"] for i in rows])

    # What-if rows: each youngster with one trainable stat raised by STEP, capped at the pool's max.
    cand = [j for j, c in enumerate(free) if c not in SUMMARY]
    hi = X.max(0)
    what_if = []
    for i in YOUNG:
        for j in cand:
            p = X[i].copy()
            p[j] = min(p[j] + (1 if hi[j] <= 5 else STEP), hi[j])
            what_if.append(p)
    P = scaler.transform(np.array(what_if))

    # Blend a linear model with step 1's random forest (as in step 2).
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Xs[rows], y)
    rf_mean, _ = forest_predict(np.r_[Xs, P], rows, y)
    pred = 0.5 * ridge.predict(np.r_[Xs, P]) + 0.5 * rf_mean
    base, after = pred[: len(Xs)], pred[len(Xs):].reshape(len(YOUNG), len(cand))

    print(f"Labelled {spent()} players; ridge alpha={ridge.alpha_:.3g}; "
          f"what-if: +{STEP} points (+1 on 1-5 scales), capped at the pool max.")
    print(f"{'row':>5} {'OVR+':>6} {'Age-':>5} {'best stat':>20} {'gain':>6} {'runner-up':>20} {'gain':>6}")
    advice = {}
    for k, i in enumerate(YOUNG):
        gain = after[k] - base[i]
        o = np.argsort(-gain)
        best, second = cand[o[0]], cand[o[1]]
        advice[str(i)] = free[best]
        lb = lab.get(i)
        print(f"{i:>5} {lb['OVR+']:>6.1f} {lb['Age-']:>5.1f} {free[best]:>20} {gain[o[0]]:>6.2f} "
              f"{free[second]:>20} {gain[o[1]]:>6.2f}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
