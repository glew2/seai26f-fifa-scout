"""Step 3: do players with more skill moves really have higher ratings?"""
import json
import random

from oracle import label, spent
from step1 import load, BUDGET


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / ((sxx * syy) ** 0.5 or 1.0)


def skill_moves_vs_ovr(seed=0, perms=5000):
    _, data = load()
    rng = random.Random(seed)

    # Stratified random sample: spread the budget evenly over skill-move levels
    groups = {}
    for i, r in enumerate(data):
        groups.setdefault(r["Skill moves"], []).append(i)
    for g in groups.values():
        rng.shuffle(g)
    ids, k = [], 0
    while len(ids) < BUDGET and any(k < len(g) for g in groups.values()):
        for lvl in sorted(groups):
            if k < len(groups[lvl]) and len(ids) < BUDGET:
                ids.append(groups[lvl][k])
        k += 1

    sm = [data[i]["Skill moves"] for i in ids]
    ovr = [label(i)["OVR+"] for i in ids]

    r = pearson(sm, ovr)
    shuffled = ovr[:]
    hits = 0
    for _ in range(perms):
        rng.shuffle(shuffled)
        if pearson(sm, shuffled) >= r:
            hits += 1
    p = (hits + 1) / (perms + 1)

    means = {}
    for s, o in zip(sm, ovr):
        means.setdefault(s, []).append(o)
    means = {s: (sum(v) / len(v), len(v)) for s, v in sorted(means.items())}
    return r, p, means


if __name__ == "__main__":
    r, p, means = skill_moves_vs_ovr()
    print(f"Labelled {spent()} players (stratified random sample by skill moves).")
    print(f"{'skill moves':>11} {'n':>4} {'mean OVR':>9}")
    for s, (m, n) in means.items():
        print(f"{s:>11.0f} {n:>4} {m:>9.1f}")
    print(f"Pearson r = {r:.3f}, one-sided permutation p = {p:.4f}")
    verdict = "yes" if r > 0 and p < 0.05 else "no"
    print("Answer:", "Yes, more skill moves go with higher ratings."
          if verdict == "yes" else "No clear evidence that more skill moves mean higher ratings.")
    print(json.dumps({"verdict": verdict}))
