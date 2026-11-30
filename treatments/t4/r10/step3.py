"""Step 3: do players with more skill moves really have higher overall ratings (OVR+)?"""
import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import BUDGET, Labeller, initial_rows, load


def main():
    _, free, X, _ = load()
    Xs = StandardScaler().fit_transform(X)
    sm = X[:, free.index("Skill moves")]
    levels = np.unique(sm)

    # Stratified, diverse sample: an equal share of labels for every skill-moves level.
    lab = Labeller()
    quota = BUDGET // len(levels)
    rows = []
    for v in levels:
        idx = np.where(sm == v)[0]
        rows += [int(idx[j]) for j in initial_rows(Xs[idx], k=min(quota, len(idx)))]
    rows += [i for i in initial_rows(Xs, k=BUDGET) if i not in rows][: BUDGET - len(rows)]
    ovr = np.array([lab.get(i)["OVR+"] for i in rows])
    s = sm[rows]

    print(f"Labelled {spent()} players, stratified by skill moves.")
    print(f"{'skill moves':>11} {'n':>3} {'mean OVR+':>10}")
    for v in levels:
        m = s == v
        if m.any():
            print(f"{int(v):>11} {m.sum():>3} {ovr[m].mean():>10.1f}")

    rho = spearmanr(s, ovr)[0]
    rng = np.random.default_rng(0)
    perm = np.array([spearmanr(rng.permutation(s), ovr)[0] for _ in range(2000)])
    p = (np.sum(perm >= rho) + 1) / (len(perm) + 1)
    print(f"Spearman rho = {rho:.3f}, one-sided permutation p = {p:.4f}")

    verdict = "yes" if rho > 0 and p < 0.05 else "no"
    print("More skill moves go with higher ratings." if verdict == "yes"
          else "No clear evidence that more skill moves mean higher ratings.")
    print(json.dumps({"verdict": verdict}))


if __name__ == "__main__":
    main()
