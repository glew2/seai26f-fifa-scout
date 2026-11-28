"""Step 3: do players with more skill moves really have higher ratings?

Reuses step1's loader/proxy and budget. We label 50 players spread evenly
across the skill-move levels (random within each level), then compare mean
OVR per level and test the rank correlation with a permutation test.
As free supporting evidence we also correlate skill moves with step1's proxy
on all 1,000 players.
"""
import json
import random

from oracle import label, spent, BudgetSpent
from step1 import load, proxy, BUDGET


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else 0.0


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def stratified_labels(rows, budget=BUDGET, seed=0):
    rng = random.Random(seed)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["Skill moves"], []).append(i)
    for g in groups.values():
        rng.shuffle(g)
    levels = sorted(groups)
    picks, k = [], 0
    while len(picks) < budget and any(groups.values()):
        g = groups[levels[k % len(levels)]]
        if g:
            picks.append(g.pop())
        k += 1
    out = {}
    for i in picks:
        try:
            out[i] = label(i)["OVR+"]
        except BudgetSpent:
            break
    return out


def main():
    rows = load()
    sm_all = [r["Skill moves"] for r in rows]
    rho_proxy = spearman(sm_all, [proxy(r) for r in rows])

    labelled = stratified_labels(rows)
    ids = list(labelled)
    sm = [rows[i]["Skill moves"] for i in ids]
    ovr = [labelled[i] for i in ids]
    rho = spearman(sm, ovr)

    rng = random.Random(1)
    perm = ovr[:]
    n_perm, hits = 2000, 0
    for _ in range(n_perm):
        rng.shuffle(perm)
        if spearman(sm, perm) >= rho:
            hits += 1
    p = (hits + 1) / (n_perm + 1)

    print(f"Labelled {spent()} players (stratified by skill moves)")
    print(f"{'skill moves':>11} {'n':>3} {'mean OVR':>9}")
    for lvl in sorted(set(sm)):
        v = [o for s, o in zip(sm, ovr) if s == lvl]
        print(f"{lvl:>11.0f} {len(v):>3} {sum(v) / len(v):>9.2f}")
    print(f"Spearman rho(skill moves, OVR) on labelled sample: {rho:.3f}, "
          f"one-sided permutation p = {p:.4f}")
    print(f"Spearman rho(skill moves, quality proxy) on all {len(rows)}: {rho_proxy:.3f}")
    yes = rho > 0 and p < 0.05
    print("Answer:", "yes - more skill moves go with higher ratings."
          if yes else "no - no clear evidence that more skill moves mean higher ratings.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
