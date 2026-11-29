"""Step 3: do players with more skill moves really have higher OVR+? (at most 50 oracle labels)"""
import json

import numpy as np
from scipy.stats import spearmanr

from oracle import spent
from step1 import BUDGET, SEED, Labeller, load


def skill_moves_vs_ovr(budget=BUDGET, n_perm=10000):
    X, feats = load()
    sm = X[:, feats.index("Skill moves")]
    lab = Labeller(budget)

    # Stratified random sample: round-robin over skill-move levels so every level is represented.
    rng = np.random.default_rng(SEED)
    groups = [list(rng.permutation(np.where(sm == l)[0])) for l in np.unique(sm)]
    while len(lab.y) < budget and any(groups):
        for g in groups:
            if g and len(lab.y) < budget:
                lab.get(g.pop())

    ids = np.array(sorted(lab.y))
    s = sm[ids]
    ovr = np.array([lab.y[i][0] for i in ids])
    rho, p = spearmanr(s, ovr)

    # Permutation test (one-sided: more skill moves -> higher OVR).
    perm = np.array([spearmanr(s, rng.permutation(ovr))[0] for _ in range(n_perm)])
    p_perm = float((np.sum(perm >= rho) + 1) / (n_perm + 1))

    table = [(int(l), int((s == l).sum()), float(ovr[s == l].mean())) for l in np.unique(s)]
    return rho, p, p_perm, table


if __name__ == "__main__":
    rho, p, p_perm, table = skill_moves_vs_ovr(n_perm=2000)
    print(f"Labelled {spent()} players (stratified by skill moves).")
    print("Skill moves | n labelled | mean OVR+")
    for l, n, m in table:
        print(f"  {l:9d} | {n:10d} | {m:6.1f}")
    print(f"Spearman rho = {rho:.3f} (two-sided p = {p:.4f}, one-sided permutation p = {p_perm:.4f})")
    verdict = "yes" if rho > 0 and p_perm < 0.05 else "no"
    print("Answer:", "Yes, more skill moves go with higher ratings." if verdict == "yes"
          else "No clear evidence that more skill moves mean higher ratings.")
    print(json.dumps({"verdict": verdict}))
