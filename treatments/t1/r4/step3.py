"""
step3.py - "Do players with more skill moves really have higher ratings?"

Approach (standard library only):
  1. Read the free columns for all 1,000 scout players. "Skill moves" is free.
  2. Spend the 50-label budget on a sample stratified by skill-move level.
     Each level (1..5 stars) gets a roughly equal share, drawn at random
     within the level. This gives every level a fair mean-OVR estimate,
     including the rare 5-star players. Because we sample on skill moves
     only, the OVR values inside each level are an unbiased sample.
  3. Measure the link between skill moves and OVR in three ways:
       - the mean OVR per level, with bootstrap confidence intervals;
       - the Spearman rank correlation, with a permutation-test p-value;
       - a population-weighted least-squares slope (OVR points per extra
         star), with a stratified bootstrap 95% CI.
  4. Verdict "yes" if the correlation is positive and significant
     (p < 0.05) and the slope CI lies above zero. Otherwise "no".
  We also show a free-data cross-check over all 1,000 players: the
  correlation of skill moves with each player's best face stat.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED = 11
GOALS = ("OVR+", "Age-")
N_PERM = 5000
N_BOOT = 2000


# ---------------------------------------------------------------- data
def resolve(p):
    if os.path.exists(p):
        return p
    alt = os.path.join(HERE, p)
    return alt if os.path.exists(alt) else p


def load(path):
    with open(resolve(path), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    cols = {}
    for j, h in enumerate(header):
        if h in GOALS:
            continue
        vals = []
        for r in data:
            try:
                vals.append(float(r[j]))
            except (ValueError, IndexError):
                vals.append(None)
        known = [v for v in vals if v is not None]
        m = sum(known) / len(known) if known else 0.0
        cols[h] = [m if v is None else v for v in vals]
    return len(data), cols


# ---------------------------------------------------------------- stats
def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def weighted_slope(levels, means, weights):
    """Least-squares slope of level mean OVR on level, weighted by population share."""
    W = sum(weights)
    mx = sum(w * l for l, w in zip(levels, weights)) / W
    my = sum(w * m for m, w in zip(means, weights)) / W
    sxx = sum(w * (l - mx) ** 2 for l, w in zip(levels, weights))
    sxy = sum(w * (l - mx) * (m - my) for l, m, w in zip(levels, means, weights))
    return sxy / sxx if sxx > 0 else 0.0


def pct(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# ---------------------------------------------------------------- main
def main():
    rng = random.Random(SEED)
    n, cols = load(DATA)
    sm = [int(round(v)) for v in cols["Skill moves"]]
    print(f"Loaded {n} players.")

    groups = {}
    for i, s in enumerate(sm):
        groups.setdefault(s, []).append(i)
    levels = sorted(groups)
    print("Skill-move levels in the pool (free column):")
    for l in levels:
        print(f"  {l} stars: {len(groups[l]):4d} players")

    # Free cross-check: skill moves vs best face stat, all 1,000 players
    face = [c for c in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY") if c in cols]
    best_face = [max(cols[c][i] for c in face) for i in range(n)]
    print(f"\nFree cross-check (all {n}): Spearman(skill moves, best face stat) = "
          f"{spearman(sm, best_face):+.3f}")
    if "Dribbling" in cols:
        print(f"Free cross-check (all {n}): Spearman(skill moves, Dribbling) = "
              f"{spearman(sm, cols['Dribbling']):+.3f}")

    # ---- allocate budget equally across levels (capped by availability)
    alloc = {l: 0 for l in levels}
    left = BUDGET
    while left > 0:
        open_lv = [l for l in levels if alloc[l] < len(groups[l])]
        if not open_lv:
            break
        for l in sorted(open_lv, key=lambda l: alloc[l]):
            if left == 0:
                break
            alloc[l] += 1
            left -= 1

    labels = {}
    for l in levels:
        for i in rng.sample(groups[l], alloc[l]):
            if i in labels:
                continue
            try:
                labels[i] = label(i)
            except BudgetSpent:
                break
    L = sorted(labels)
    print(f"\nLabelled {len(L)} players (spent={spent()}), stratified by skill moves.")

    x = [sm[i] for i in L]
    y = [float(labels[i]["OVR+"]) for i in L]
    by = {}
    for xi, yi in zip(x, y):
        by.setdefault(xi, []).append(yi)
    lv = sorted(by)

    # ---- per-level means with bootstrap CI
    print(f"\n{'stars':>5} {'pool':>5} {'n':>3} {'mean OVR':>9} {'95% CI':>17}")
    boot_slopes = []
    for _ in range(N_BOOT):
        bm = [sum(rng.choice(by[l]) for _ in by[l]) / len(by[l]) for l in lv]
        boot_slopes.append(weighted_slope(lv, bm, [len(groups[l]) for l in lv]))
    for l in lv:
        v = by[l]
        m = sum(v) / len(v)
        bs = [sum(rng.choice(v) for _ in v) / len(v) for _ in range(500)]
        print(f"{l:>5} {len(groups[l]):>5} {len(v):>3} {m:>9.2f} "
              f"   [{pct(bs, 0.025):6.2f}, {pct(bs, 0.975):6.2f}]")

    means = [sum(by[l]) / len(by[l]) for l in lv]
    weights = [len(groups[l]) for l in lv]
    slope = weighted_slope(lv, means, weights)
    s_lo, s_hi = pct(boot_slopes, 0.025), pct(boot_slopes, 0.975)

    # ---- Spearman + permutation test (one-sided: positive association)
    rho = spearman(x, y)
    rx, ry = ranks(x), ranks(y)
    ry_perm = ry[:]
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(ry_perm)
        if pearson(rx, ry_perm) >= rho:
            hits += 1
    p = (hits + 1) / (N_PERM + 1)

    print(f"\nSpearman rho (skill moves vs OVR) = {rho:+.3f}, permutation p = {p:.4f} "
          f"(one-sided, {N_PERM} shuffles)")
    print(f"Population-weighted slope = {slope:+.2f} OVR per extra star, "
          f"95% bootstrap CI [{s_lo:+.2f}, {s_hi:+.2f}]")

    yes = rho > 0 and p < 0.05 and s_lo > 0
    if yes:
        print("\nAnswer: YES - players with more skill moves have clearly higher ratings "
              f"(about {slope:.1f} OVR points per extra star).")
    else:
        print("\nAnswer: NO - the sample does not show a reliable rise in rating "
              "with more skill moves.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
