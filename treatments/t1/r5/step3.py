"""Step 3: do players with more skill moves really have higher ratings?

Approach:
  1. Skill moves (1-5 stars) is a free column, so group all 1,000 players
     by their skill-move level before buying any labels.
  2. Spend the 50-label budget as a stratified random sample. Every level
     gets some labels (at least 3 where possible) so each group can be
     compared, and larger groups get more labels.
  3. Buy OVR+ for the sampled players and estimate:
       - the mean rating per skill-move level, weighted back to the pool;
       - a population-weighted regression slope of OVR on skill moves;
       - a Spearman rank correlation, with a permutation test for its
         p-value.
     Repeat the check for outfield players only, because goalkeepers almost
     always have 1 skill move.
  4. Verdict "yes" if the trend is positive and significant (p < 0.05).
"""
import csv
import json
import os
import random

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
MIN_PER_LEVEL = 3
N_PERM = 5000
ALPHA = 0.05
SEED = 3


def load():
    with open(PATH, newline="") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = []
        for line in r:
            if not line or all(not v.strip() for v in line):
                continue
            rows.append([None if v.strip() in ("?", "") else float(v) for v in line])
    return header, rows


def mean(xs):
    return sum(xs) / len(xs)


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / (sxx * syy) ** 0.5


def spearman_perm(x, y, n_perm, rng):
    """Spearman rho and one-sided permutation p-value for rho > 0."""
    rx, ry = ranks(x), ranks(y)
    rho = pearson(rx, ry)
    ry2 = ry[:]
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(ry2)
        if pearson(rx, ry2) >= rho - 1e-12:
            hits += 1
    return rho, (hits + 1) / (n_perm + 1)


def weighted_slope(x, y, w):
    sw = sum(w)
    mx = sum(a * c for a, c in zip(x, w)) / sw
    my = sum(b * c for b, c in zip(y, w)) / sw
    sxy = sum(c * (a - mx) * (b - my) for a, b, c in zip(x, y, w))
    sxx = sum(c * (a - mx) ** 2 for a, c in zip(x, w))
    return sxy / sxx if sxx > 0 else 0.0


def allocate(counts, budget):
    """Allocate labels across levels: a floor per level, rest by sqrt(size)."""
    levels = sorted(counts)
    alloc = {lv: min(MIN_PER_LEVEL, counts[lv]) for lv in levels}
    left = budget - sum(alloc.values())
    while left > 0:
        cand = [lv for lv in levels if alloc[lv] < counts[lv]]
        if not cand:
            break
        # give next label to the level most under its sqrt-proportional share
        tot = sum(counts[lv] ** 0.5 for lv in cand)
        lv = max(cand, key=lambda v: (counts[v] ** 0.5) / tot - alloc[v] / budget)
        alloc[lv] += 1
        left -= 1
    return alloc


def main():
    header, rows = load()
    col = {h: i for i, h in enumerate(header)}
    n = len(rows)
    sm_col = col["Skill moves"]
    face = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
    gk = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]

    def is_keeper(r):
        fs = sorted((r[col[c]] for c in face), reverse=True)
        return mean([r[col[c]] for c in gk]) > mean(fs[:4])

    sm = [int(round(r[sm_col])) for r in rows]
    keeper = [is_keeper(r) for r in rows]

    groups = {}
    for i in range(n):
        groups.setdefault(sm[i], []).append(i)
    counts = {lv: len(v) for lv, v in groups.items()}
    print("Players in the pool by skill moves:")
    for lv in sorted(counts):
        gks = sum(1 for i in groups[lv] if keeper[i])
        print(f"  {lv} stars: {counts[lv]:>4} players ({gks} goalkeepers)")

    alloc = allocate(counts, BUDGET)
    rng = random.Random(SEED)
    sample = []
    for lv in sorted(groups):
        sample += rng.sample(groups[lv], alloc[lv])

    labels = {}
    for i in sample:
        if spent() >= BUDGET and i not in labels:
            break
        try:
            labels[i] = label(i)
        except BudgetSpent:
            break
    print(f"\nLabelled {len(labels)} players (spent {spent()}/{BUDGET})")

    L = list(labels)
    # inverse-probability weight: pool size / sample size within the level
    got = {}
    for i in L:
        got[sm[i]] = got.get(sm[i], 0) + 1
    wt = {i: counts[sm[i]] / got[sm[i]] for i in L}

    print("\nOVR by skill moves (labelled sample):")
    print(f"{'stars':>5} {'pool':>5} {'labelled':>8} {'mean OVR':>9} {'min':>5} {'max':>5}")
    for lv in sorted(groups):
        ys = [labels[i]["OVR+"] for i in L if sm[i] == lv]
        if ys:
            print(f"{lv:>5} {counts[lv]:>5} {len(ys):>8} {mean(ys):>9.1f} "
                  f"{min(ys):>5.0f} {max(ys):>5.0f}")

    def analyse(idx, name):
        x = [float(sm[i]) for i in idx]
        y = [labels[i]["OVR+"] for i in idx]
        w = [wt[i] for i in idx]
        if len(set(x)) < 2 or len(idx) < 4:
            print(f"\n{name}: not enough variety to test")
            return None
        slope = weighted_slope(x, y, w)
        rho, p = spearman_perm(x, y, N_PERM, random.Random(SEED + 1))
        print(f"\n{name} (n={len(idx)}):")
        print(f"  pool-weighted slope: {slope:+.2f} OVR points per extra skill-move star")
        print(f"  Spearman rho = {rho:+.3f}, one-sided permutation p = {p:.4f}")
        return slope, rho, p

    res_all = analyse(L, "All labelled players")
    outfield = [i for i in L if not keeper[i]]
    res_out = analyse(outfield, "Outfield players only")

    yes = False
    if res_all is not None:
        slope, rho, p = res_all
        yes = slope > 0 and rho > 0 and p < ALPHA

    print()
    if yes:
        print("Answer: YES - players with more skill moves tend to have higher "
              "overall ratings (positive, statistically significant trend).")
    else:
        print("Answer: NO - the labelled sample shows no clear, significant rise "
              "in overall rating with more skill moves.")
    if res_out is not None:
        s2, r2, p2 = res_out
        agree = (s2 > 0 and r2 > 0 and p2 < ALPHA) == yes
        print(f"Outfield-only check {'agrees' if agree else 'differs'} "
              f"(rho {r2:+.3f}, p {p2:.4f}).")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
