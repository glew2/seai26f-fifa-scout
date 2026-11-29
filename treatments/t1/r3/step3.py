"""step3.py - Do players with more skill moves really have higher ratings?

Approach:
  1. Skill moves is a free column, so we know every player's level (1-5 stars).
  2. Spend at most 50 labels with a stratified random sample: about the same
     number of players per skill-move level. Random picks inside a level keep
     each level's average OVR+ unbiased.
  3. Estimate the average OVR+ per level. Fit a population-weighted line of
     OVR+ on skill moves, where each level is weighted by how many players in
     the pool have it.
  4. Bootstrap inside each level to get a 95% interval for the slope.
     Verdict "yes" if the slope is positive and its interval stays above 0.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SM = "Skill moves"
BOOT = 2000


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def load():
    with open(DATA, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    k = header.index(SM)
    sm = []
    for r in rows:
        v = to_float(r[k]) if k < len(r) else None
        sm.append(int(round(v)) if v is not None else None)
    return sm


def allocate(sizes, budget):
    """Spread the budget evenly over levels, capped by each level's size."""
    alloc = {l: 0 for l in sizes}
    left = budget
    while left > 0:
        open_ = [l for l in sorted(sizes) if alloc[l] < sizes[l]]
        if not open_:
            break
        for l in open_:
            if left == 0:
                break
            alloc[l] += 1
            left -= 1
    return alloc


def weighted_slope(levels, means, weights):
    W = sum(weights[l] for l in levels)
    xb = sum(weights[l] * l for l in levels) / W
    yb = sum(weights[l] * means[l] for l in levels) / W
    sxx = sum(weights[l] * (l - xb) ** 2 for l in levels)
    sxy = sum(weights[l] * (l - xb) * (means[l] - yb) for l in levels)
    return sxy / sxx if sxx > 0 else 0.0


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    syy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return sxy / (sxx * syy) if sxx and syy else 0.0


def main():
    random.seed(3)
    sm = load()
    groups = {}
    for i, s in enumerate(sm):
        if s is not None:
            groups.setdefault(s, []).append(i)
    sizes = {l: len(v) for l, v in groups.items()}
    print("Players per skill-move level in the pool:")
    for l in sorted(sizes):
        print(f"  {l} stars: {sizes[l]}")

    alloc = allocate(sizes, BUDGET)
    labels = {}
    stop = False
    for l in sorted(groups):
        picks = random.sample(groups[l], alloc[l])
        for i in picks:
            try:
                lab = label(i)
            except BudgetSpent:
                stop = True
                break
            o = to_float(lab.get("OVR+"))
            if o is not None:
                labels[i] = o
        if stop:
            break
    print(f"\nLabelled {spent()} players (budget {BUDGET})")

    by_level = {}
    for i, o in labels.items():
        by_level.setdefault(sm[i], []).append(o)
    levels = sorted(l for l in by_level if by_level[l])
    means = {l: sum(by_level[l]) / len(by_level[l]) for l in levels}

    print(f"\n{'stars':>5} {'pool':>5} {'labelled':>8} {'mean OVR':>9} {'sd':>6}")
    for l in levels:
        v = by_level[l]
        m = means[l]
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
        print(f"{l:>5} {sizes[l]:>5} {len(v):>8} {m:>9.2f} {sd:>6.2f}")

    if len(levels) < 2:
        print("\nNot enough distinct skill-move levels to compare.")
        print(json.dumps({"verdict": "no"}))
        return

    slope = weighted_slope(levels, means, sizes)

    boots = []
    for _ in range(BOOT):
        bm = {}
        for l in levels:
            v = by_level[l]
            s = [random.choice(v) for _ in v]
            bm[l] = sum(s) / len(s)
        boots.append(weighted_slope(levels, bm, sizes))
    boots.sort()
    lo = boots[int(0.025 * BOOT)]
    hi = boots[int(0.975 * BOOT) - 1]
    p_pos = sum(1 for b in boots if b > 0) / BOOT

    ids = list(labels)
    rho = spearman([sm[i] for i in ids], [labels[i] for i in ids])

    lo_l, hi_l = levels[0], levels[-1]
    print(f"\nPopulation-weighted slope: {slope:+.2f} OVR per extra skill-move star")
    print(f"95% bootstrap interval: [{lo:+.2f}, {hi:+.2f}]  (share of bootstraps > 0: {p_pos:.3f})")
    print(f"Mean OVR {lo_l}-star: {means[lo_l]:.1f}  vs  {hi_l}-star: {means[hi_l]:.1f} "
          f"(gap {means[hi_l] - means[lo_l]:+.1f})")
    print(f"Spearman rank correlation in labelled sample: {rho:+.2f}")

    yes = slope > 0 and lo > 0
    if yes:
        print("\nAnswer: yes - players with more skill moves have higher ratings on average.")
    else:
        print("\nAnswer: no - the data does not show reliably higher ratings for more skill moves.")
    print("(This is an association across the pool. It does not show that skill moves cause higher ratings.)")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
