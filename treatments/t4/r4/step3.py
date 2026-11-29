"""Step 3: do players with more skill moves really have higher OVR+? (at most 50 labels)"""
import json
import numpy as np
from oracle import spent
from step1 import load, get_labels, BUDGET

if __name__ == "__main__":
    header, X, goals = load()
    feats = [h for h in header if not h.endswith(("+", "-"))]
    sm = X[:, feats.index("Skill moves")]
    levels = np.unique(sm)
    rng = np.random.default_rng(0)

    # Stratified random sample: about equal labels per skill-moves level, so every level is represented.
    per = BUDGET // len(levels)
    rows = []
    for v in levels:
        idx = np.flatnonzero(sm == v)
        rows += list(rng.choice(idx, min(per, len(idx)), replace=False))
    rest = np.setdiff1d(np.arange(len(sm)), rows)
    rows += list(rng.choice(rest, BUDGET - len(rows), replace=False))
    known = get_labels(rows, {})
    rows = sorted(known)
    s = sm[rows]
    y = np.array([known[r]["OVR+"] for r in rows])

    print(f"Labels used: {spent()}")
    print("Mean OVR+ by skill-moves level (labelled sample):")
    for v in levels:
        m = s == v
        if m.any():
            print(f"  {int(v)} stars: n={m.sum():2d}  mean OVR {y[m].mean():5.1f}")

    # Spearman correlation with a permutation test.
    rank = lambda a: np.argsort(np.argsort(a + rng.uniform(0, 1e-6, len(a)))).astype(float)
    rho = np.corrcoef(rank(s), rank(y))[0, 1]
    ry = rank(y)
    perm = np.array([np.corrcoef(rank(s), rng.permutation(ry))[0, 1] for _ in range(5000)])
    p = (np.sum(perm >= rho) + 1) / (len(perm) + 1)
    print(f"Spearman rho = {rho:+.2f}, one-sided permutation p = {p:.4f}")

    verdict = "yes" if rho > 0 and p < 0.05 else "no"
    print("Answer:", "Yes, more skill moves goes with higher ratings." if verdict == "yes"
          else "No clear evidence that more skill moves means higher ratings.")
    print(json.dumps({"verdict": verdict}))
