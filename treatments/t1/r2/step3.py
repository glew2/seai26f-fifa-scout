"""step3.py - "Do players with more skill moves really have higher ratings?"

Approach (at most 50 labels):
1. Read the free 'Skill moves' column for all 1,000 players.
2. Stratified sample: split the 50-label budget as evenly as possible across the
   skill-move levels present (random within each level, fixed seed), so every
   level is represented even if it is rare in the data.
3. Buy OVR+ for the sampled players.
4. Measure the relationship between skill moves and OVR+:
   - mean OVR per skill-move level,
   - Pearson r, Spearman rho, OLS slope (OVR points per extra star),
   - one-sided permutation test for a positive association,
   - bootstrap 95% CI for the slope,
   - for context, the slope after controlling for a free quality heuristic.
   Because the levels were sampled with equal allocation, the per-level means are
   combined with population weights to also report a population-weighted trend.
5. Verdict "yes" if the association is positive and significant (perm p < 0.05
   and the bootstrap CI for the slope lies above 0), otherwise "no".
"""
import csv
import json
import math
import os
import random
import sys

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED = 12345
N_PERM = 20000
N_BOOT = 5000


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load():
    with open(DATA, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = [row for row in r if row]
    idx = {h: i for i, h in enumerate(header)}

    def col(name):
        j = idx.get(name)
        return [to_float(row[j]) if j is not None and j < len(row) else None for row in rows]

    return header, rows, col


def heuristic(vals_main, vals_gk):
    main = sorted(v for v in vals_main if v is not None)
    gk = [v for v in vals_gk if v is not None]
    out = sum(main[-4:]) / len(main[-4:]) if main else 0.0
    g = sum(gk) / len(gk) if gk else 0.0
    return max(out, g)


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def slope(x, y):
    mx, my = mean(x), mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx <= 0:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        if abs(piv) < 1e-12:
            continue
        for r in range(n):
            if r != c:
                f = M[r][c] / piv
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def ols_multi(Xcols, y):
    n = len(y)
    X = [[1.0] + [c[i] for c in Xcols] for i in range(n)]
    d = len(X[0])
    A = [[sum(X[k][i] * X[k][j] for k in range(n)) for j in range(d)] for i in range(d)]
    b = [sum(X[k][i] * y[k] for k in range(n)) for i in range(d)]
    return solve(A, b)


def main():
    header, rows, col = load()
    n = len(rows)
    sm = col("Skill moves")
    if all(v is None for v in sm):
        print("No 'Skill moves' column found.")
        print(json.dumps({"verdict": "no"}))
        return

    main_cols = [col(h) for h in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY") if h in header]
    gk_cols = [col(h) for h in header if h.startswith("GK")]
    heur = [heuristic([c[i] for c in main_cols], [c[i] for c in gk_cols]) for i in range(n)]

    # group rows by skill-move level
    groups = {}
    for i, v in enumerate(sm):
        if v is not None:
            groups.setdefault(int(round(v)), []).append(i)
    levels = sorted(groups)
    pop_counts = {lv: len(groups[lv]) for lv in levels}

    # equal allocation across levels, capped by availability
    rng = random.Random(SEED)
    alloc = {lv: 0 for lv in levels}
    left = BUDGET
    while left > 0:
        progressed = False
        for lv in levels:
            if left > 0 and alloc[lv] < pop_counts[lv]:
                alloc[lv] += 1
                left -= 1
                progressed = True
        if not progressed:
            break
    chosen = []
    for lv in levels:
        pool = groups[lv][:]
        rng.shuffle(pool)
        chosen.extend(pool[:alloc[lv]])

    labels = {}
    for i in chosen:
        if spent() >= BUDGET:
            break
        try:
            lab = label(i)
        except BudgetSpent:
            break
        o = to_float(lab.get("OVR+"))
        if o is not None:
            labels[i] = o

    ids = list(labels)
    x = [float(int(round(sm[i]))) for i in ids]
    y = [labels[i] for i in ids]
    h = [heur[i] for i in ids]

    print(f"Labelled {spent()} players (budget {BUDGET}).")
    print("Skill-move levels in the full file (count) and sample results:")
    print(f"{'stars':>5} {'pop':>5} {'n':>3} {'mean OVR':>9} {'min':>5} {'max':>5}")
    level_means = {}
    for lv in levels:
        ys = [labels[i] for i in ids if int(round(sm[i])) == lv]
        if ys:
            level_means[lv] = mean(ys)
            print(f"{lv:>5} {pop_counts[lv]:>5} {len(ys):>3} {mean(ys):>9.2f} {min(ys):>5.0f} {max(ys):>5.0f}")
        else:
            print(f"{lv:>5} {pop_counts[lv]:>5} {0:>3} {'-':>9}")

    if len(ids) < 5 or len(set(x)) < 2:
        print("Not enough variation to test.")
        print(json.dumps({"verdict": "no"}))
        return

    r = pearson(x, y)
    rho = pearson(ranks(x), ranks(y))
    b = slope(x, y)

    # permutation test (one-sided: positive association)
    prng = random.Random(SEED + 1)
    yp = y[:]
    ge = 0
    for _ in range(N_PERM):
        prng.shuffle(yp)
        if pearson(ranks(x), ranks(yp)) >= rho - 1e-12:
            ge += 1
    p_perm = (ge + 1) / (N_PERM + 1)

    # bootstrap CI of slope (stratified by level to keep design)
    by_lv = {}
    for xi, yi in zip(x, y):
        by_lv.setdefault(xi, []).append(yi)
    brng = random.Random(SEED + 2)
    boots = []
    for _ in range(N_BOOT):
        bx, by = [], []
        for lv, ys in by_lv.items():
            for _ in range(len(ys)):
                bx.append(lv)
                by.append(ys[brng.randrange(len(ys))])
        boots.append(slope(bx, by))
    boots.sort()
    lo = boots[int(0.025 * N_BOOT)]
    hi = boots[int(0.975 * N_BOOT) - 1]

    # population-weighted trend from level means
    lvs = [lv for lv in levels if lv in level_means]
    wtot = sum(pop_counts[lv] for lv in lvs)
    wx = sum(pop_counts[lv] * lv for lv in lvs) / wtot
    wy = sum(pop_counts[lv] * level_means[lv] for lv in lvs) / wtot
    sxx = sum(pop_counts[lv] * (lv - wx) ** 2 for lv in lvs)
    wslope = (sum(pop_counts[lv] * (lv - wx) * (level_means[lv] - wy) for lv in lvs) / sxx
              if sxx > 0 else 0.0)

    # context: controlling for a free quality heuristic
    coef = ols_multi([x, h], y)

    print()
    print(f"Pearson r (skill moves vs OVR):   {r:+.3f}")
    print(f"Spearman rho:                     {rho:+.3f}")
    print(f"OLS slope: {b:+.2f} OVR per extra star  (bootstrap 95% CI {lo:+.2f} .. {hi:+.2f})")
    print(f"Population-weighted slope:        {wslope:+.2f} OVR per star")
    print(f"One-sided permutation p-value:    {p_perm:.4f}")
    print(f"Slope controlling for stat-quality heuristic: {coef[1]:+.2f} OVR per star")

    yes = rho > 0 and p_perm < 0.05 and lo > 0
    if yes:
        print("Answer: YES - players with more skill moves have significantly higher ratings "
              f"(about {b:+.1f} OVR per extra star in this sample).")
    else:
        print("Answer: NO - the sample does not show a clear, significant rise in rating "
              "with more skill moves.")
    sys.stdout.flush()
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
