"""Step 8: which one stat should each youngster work on to raise his OVR+ the most?

With at most 50 oracle labels on a representative sample (step 2), step 2's ensemble
predicts OVR+ from the free stats. For each youngster, each stat is raised in turn by
one pool standard deviation (capped at the pool maximum), and the stat whose
improvement raises the predicted OVR+ the most is the advice.
"""
import json

import numpy as np

from oracle import spent
from step1 import BUDGET, load
from step2 import diverse_labels, fit_predict

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]


def main():
    _, names, X = load()
    labels = diverse_labels(X, X[:0])
    idx = np.array(sorted(labels))
    y = np.array([labels[i]["OVR+"] for i in idx])

    sd, top = X.std(0), X.max(0)
    d = len(names)
    rows = []
    for r in YOUNGSTERS:
        rows.append(X[r])
        for j in range(d):
            x = X[r].copy()
            x[j] = min(x[j] + sd[j], top[j])
            rows.append(x)
    pred = fit_predict(X[idx], y, np.array(rows)).reshape(len(YOUNGSTERS), d + 1)
    gains = pred[:, 1:] - pred[:, :1]

    print(f"Labelled {spent()} players (budget {BUDGET}). Each stat raised by 1 pool SD.")
    print(f"{'row':>5} {'pred OVR':>9} {'best stat':>20} {'gain':>6}  runner-up")
    advice = {}
    for k, r in enumerate(YOUNGSTERS):
        order = np.argsort(-gains[k])
        b, s = order[0], order[1]
        advice[str(r)] = names[b]
        print(f"{r:>5} {pred[k, 0]:>9.1f} {names[b]:>20} {gains[k, b]:>6.2f}  "
              f"{names[s]} ({gains[k, s]:.2f})")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
