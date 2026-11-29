"""Step 3: do players with more skill moves really have higher ratings?

Reuses step1's loader to read the free columns. Labels a random sample of
up to 50 players, stratified across skill-move levels so every level gets
measured. It then reports the mean OVR+ for each level and the Spearman
rank correlation between skill moves and OVR+. A permutation test decides
whether the link is real: the verdict is "yes" only if the correlation is
positive and significant (p < 0.05).
"""
import json

import numpy as np

from oracle import label, spent, BudgetSpent
from step1 import load, BUDGET


def ranks(v):
    """Average ranks (ties share their mean rank), for Spearman correlation."""
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    for u in np.unique(v):
        m = v == u
        r[m] = r[m].mean()
    return r


def skill_moves_vs_ovr(budget=BUDGET, seed=0, n_perm=10000):
    """Return (labels {row: OVR+}, skill moves per row, rho, p-value)."""
    rng = np.random.default_rng(seed)
    head, X, goals = load()
    names = [h for h in head if h not in goals]
    sm = np.round(X[:, names.index("Skill moves")])

    # Stratified sample: share the budget evenly across skill-move levels.
    levels = np.unique(sm)
    pools = {lv: list(rng.permutation(np.where(sm == lv)[0])) for lv in levels}
    picks = []
    while len(picks) < budget and any(pools.values()):
        for lv in levels:
            if pools[lv] and len(picks) < budget:
                picks.append(int(pools[lv].pop()))

    labels = {}
    for i in picks:
        if spent() >= budget:
            break
        try:
            labels[i] = label(i)["OVR+"]
        except BudgetSpent:
            break

    idx = sorted(labels)
    s = sm[idx]
    o = np.array([labels[i] for i in idx])
    rs, ro = ranks(s), ranks(o)
    rho = np.corrcoef(rs, ro)[0, 1]
    perm = np.array([np.corrcoef(rs, rng.permutation(ro))[0, 1]
                     for _ in range(n_perm)])
    p = (np.sum(perm >= rho) + 1) / (n_perm + 1)  # one-sided: higher SM -> higher OVR
    return labels, sm, rho, p


if __name__ == "__main__":
    labels, sm, rho, p = skill_moves_vs_ovr()
    idx = sorted(labels)
    print(f"Labelled {spent()} players (stratified by skill moves).")
    print(f"{'skill moves':>11} {'n':>3} {'mean OVR+':>10}")
    for lv in np.unique(sm[idx]):
        vals = [labels[i] for i in idx if sm[i] == lv]
        print(f"{int(lv):>11} {len(vals):>3} {np.mean(vals):>10.1f}")
    print(f"Spearman rho = {rho:.3f}, one-sided permutation p = {p:.4f}")
    yes = rho > 0 and p < 0.05
    print("Answer: " + ("yes - more skill moves go with higher ratings."
                        if yes else "no - no reliable link between skill moves and ratings."))
    print(json.dumps({"verdict": "yes" if yes else "no"}))
