"""Step 3: do players with more skill moves really have higher OVR+? (<= 50 labels)"""
import json
import numpy as np
from scipy.stats import spearmanr
from oracle import label, spent
from step1 import load, BUDGET
from step2 import pick_diverse

if __name__ == "__main__":
    _, names, X = load()
    sm = X[:, names.index("Skill moves")]
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    levels = sorted(set(sm))
    per = BUDGET // len(levels)
    print(f"Loaded {len(X)} players; skill-move levels {[int(s) for s in levels]}.")

    # Stratified, diverse labelling: a similar number of players at each skill-move level.
    idx = []
    for s in levels:
        g = np.where(sm == s)[0]
        k = min(per, len(g))
        idx += [int(g[j]) for j in pick_diverse(Z[g], k)] if k > 1 else [int(i) for i in g[:k]]
    ovr = np.array([label(i)["OVR+"] for i in idx])
    s_lab = sm[idx]
    print(f"Labels bought: {spent()}")

    print("Skill moves -> mean OVR+ (n labelled, n in data):")
    means = []
    for s in levels:
        m = s_lab == s
        if m.any():
            means.append(ovr[m].mean())
            print(f"  {int(s)} stars: OVR {ovr[m].mean():5.1f}  (n={m.sum():2d}, of {int((sm == s).sum())})")

    rho, p = spearmanr(s_lab, ovr)
    print(f"Spearman rho = {rho:.3f}, p = {p:.4f}")
    yes = rho > 0 and p < 0.05
    print("Answer:", "Yes - more skill moves go with higher ratings." if yes
          else "No clear evidence that more skill moves mean higher ratings.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))
