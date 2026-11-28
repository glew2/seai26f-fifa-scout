"""Step 3: do players with more skill moves really have higher OVR+? (at most 50 oracle labels)"""
import json

import numpy as np

from oracle import spent
from step1 import BUDGET, load
from step2 import diverse_labels


def avg_rank(v):
    """Ranks with ties averaged (for Spearman correlation)."""
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    for u in np.unique(v):
        m = v == u
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    return float(np.corrcoef(avg_rank(a), avg_rank(b))[0, 1])


def main():
    _, names, X = load()
    sm_col = names.index("Skill moves")
    # Representative sample of the pool, chosen from free columns only.
    labels = diverse_labels(X, X[:0])
    idx = np.array(sorted(labels))
    sm = X[idx, sm_col]
    ovr = np.array([labels[i]["OVR+"] for i in idx])

    print(f"Labelled {spent()} players (budget {BUDGET}).")
    print(f"{'skill moves':>11} {'n':>4} {'mean OVR':>9}")
    for s in np.unique(sm):
        m = sm == s
        print(f"{s:>11.0f} {m.sum():>4} {ovr[m].mean():>9.1f}")

    rho = spearman(sm, ovr)
    rng = np.random.default_rng(0)
    perm = np.array([spearman(rng.permutation(sm), ovr) for _ in range(2000)])
    p = (np.sum(perm >= rho) + 1) / (len(perm) + 1)  # one-sided: more moves -> higher OVR
    boot = []
    for _ in range(2000):
        b = rng.integers(0, len(idx), len(idx))
        if len(np.unique(sm[b])) > 1:
            boot.append(spearman(sm[b], ovr[b]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"Spearman rho(skill moves, OVR) = {rho:.2f}  (95% CI {lo:.2f}..{hi:.2f}), one-sided permutation p = {p:.4f}")

    yes = rho > 0 and p < 0.05
    print("Answer: " + ("yes - more skill moves goes with higher ratings." if yes
                        else "no - no reliable link between skill moves and ratings."))
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
