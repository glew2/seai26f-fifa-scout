"""Step 3: do players with more skill moves really have higher OVR+? (<= 50 labels)"""
import json
import numpy as np
from scipy.stats import spearmanr
from oracle import label, spent
from step1 import load, BUDGET


def skill_vs_ovr(X, feats, budget=BUDGET, seed=0):
    # Stratified sample: spread the label budget evenly over skill-move levels.
    rng = np.random.default_rng(seed)
    sm = X[:, feats.index("Skill moves")]
    levels = np.unique(sm)
    per = budget // len(levels)
    idx = []
    for lv in levels:
        pool = np.flatnonzero(sm == lv)
        idx += list(rng.choice(pool, min(per, len(pool)), replace=False))
    rest = np.setdiff1d(np.arange(len(sm)), idx)
    idx += list(rng.choice(rest, budget - len(idx), replace=False))
    idx = np.array(idx, dtype=int)
    ovr = np.array([label(int(i))["OVR+"] for i in idx])
    rho, p = spearmanr(sm[idx], ovr)
    means = {int(lv): (int((sm[idx] == lv).sum()), float(ovr[sm[idx] == lv].mean()))
             for lv in levels if (sm[idx] == lv).any()}
    return rho, p, means


if __name__ == "__main__":
    X, feats = load()
    rho, p, means = skill_vs_ovr(X, feats)
    print(f"Labelled {spent()} players.")
    print(f"{'skill moves':>11} {'n':>4} {'mean OVR':>9}")
    for lv, (n, m) in means.items():
        print(f"{lv:>11} {n:>4} {m:>9.1f}")
    print(f"Spearman rho = {rho:.3f}, p = {p:.4f}")
    yes = rho > 0 and p < 0.05
    print("More skill moves go with higher ratings." if yes
          else "No clear evidence that more skill moves mean higher ratings.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))
