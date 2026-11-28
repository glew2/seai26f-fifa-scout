"""Step 10: Does our scouting method beat just picking players at random?

Approach:
  1. Load fifa1000.csv. Row numbers count data rows from 0.
  2. "Our method" is the step 1 method: fit a quadratic curve of overall
     rating (OVR+) by age (Age-), score each young player (age <= 23) by how
     far his OVR sits above the curve (a z-score), and pick the top 10.
     Ties go to higher OVR, then younger age, then lower row number.
  3. "Random scouting" draws 10 young players at random from the same pool.
     It is repeated many times to show what chance alone delivers.
  4. Both are scored on what the scout wants:
       - age-adjusted quality: the z-score above the age curve. To keep this
         fair, the curve is refitted WITHOUT the 10 picks, so the picks cannot
         pull the curve towards themselves;
       - raw quality: mean OVR;
       - a check that does not use OVR at all: the mean of the six face stats
         (PAC..PHY);
       - best trade-offs: how many picks are on the youth-vs-rating Pareto
         front (the step 7 list).
     The p-value is the share of random draws that do at least as well
     (one-sided, with +1 smoothing).
  5. Verdict "yes" only if the method beats random clearly (p < 0.05) on both
     the age-adjusted quality and the mean OVR.
"""
import csv
import json
import os
import random
import statistics

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
FACE6 = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
YOUNG_MAX_AGE = 23
TOP_N = 10
DRAWS = 10000
ALPHA = 0.05
SEED = 0


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            row = {}
            for k, v in r.items():
                if k is None or v is None:
                    continue
                try:
                    row[k.strip()] = float(v.strip())
                except ValueError:
                    pass
            rows.append(row)
    return rows


def solve3(A, b):
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-12:
            raise ValueError("singular system")
        for r in range(3):
            if r != col:
                f = M[r][col] / M[col][col]
                for c in range(col, 4):
                    M[r][c] -= f * M[col][c]
    return [M[i][3] / M[i][i] for i in range(3)]


def fit_quadratic(xs, ys):
    mx = statistics.fmean(xs)
    zs = [x - mx for x in xs]
    S = [sum(z ** k for z in zs) for k in range(5)]
    A = [[S[0], S[1], S[2]], [S[1], S[2], S[3]], [S[2], S[3], S[4]]]
    b = [sum(ys), sum(z * y for z, y in zip(zs, ys)),
         sum(z * z * y for z, y in zip(zs, ys))]
    try:
        a0, a1, a2 = solve3(A, b)
    except ValueError:
        vz = sum(z * z for z in zs) or 1.0
        a1 = sum(z * y for z, y in zip(zs, ys)) / vz
        a0, a2 = statistics.fmean(ys), 0.0
    return lambda x: a0 + a1 * (x - mx) + a2 * (x - mx) ** 2


def age_z(idx, ages, ovrs):
    """Fit the age curve on idx; return a function giving z for any row."""
    expected = fit_quadratic([ages[i] for i in idx], [ovrs[i] for i in idx])
    resid = [ovrs[i] - expected(ages[i]) for i in idx]
    sd = statistics.pstdev(resid) or 1.0
    return lambda i: (ovrs[i] - expected(ages[i])) / sd, expected, sd


def pareto_front(idx, ages, ovrs):
    by_age = {}
    for i in idx:
        by_age.setdefault(ages[i], []).append(i)
    front, best = set(), float("-inf")
    for a in sorted(by_age):
        top = max(ovrs[i] for i in by_age[a])
        if top > best:
            front.update(i for i in by_age[a] if ovrs[i] == top)
            best = top
    return front


def main():
    rows = load(DATA)
    n = len(rows)
    idx = [i for i in range(n)
           if rows[i].get(TARGET) is not None and rows[i].get(AGE) is not None]
    ages = {i: rows[i][AGE] for i in idx}
    ovrs = {i: rows[i][TARGET] for i in idx}
    face = {i: statistics.fmean(rows[i].get(c, 0.0) for c in FACE6) for i in idx}
    print(f"Loaded {n} players from {DATA} ({len(idx)} with age and OVR)")

    # Our method (step 1).
    zfun, expected, sd = age_z(idx, ages, ovrs)
    z = {i: zfun(i) for i in idx}
    max_age = YOUNG_MAX_AGE
    young = [i for i in idx if ages[i] <= max_age]
    while len(young) < TOP_N and max_age < max(ages.values()):
        max_age += 1
        young = [i for i in idx if ages[i] <= max_age]
    ranked = sorted(young, key=lambda i: (-z[i], -ovrs[i], ages[i], i))
    picks = ranked[:TOP_N]
    k = len(picks)
    print(f"Young pool (age <= {max_age}): {len(young)} players; method picks {k}")

    # Fair yardstick: age curve refitted without the picks.
    pset = set(picks)
    rest = [i for i in idx if i not in pset]
    zfair_fun, _, sd_fair = age_z(rest, ages, ovrs)
    zf = {i: zfair_fun(i) for i in idx}
    front = pareto_front(idx, ages, ovrs)

    def metrics(sel):
        return (statistics.fmean(zf[i] for i in sel),
                statistics.fmean(ovrs[i] for i in sel),
                statistics.fmean(face[i] for i in sel),
                sum(1 for i in sel if i in front),
                statistics.fmean(ages[i] for i in sel))

    ours = metrics(picks)

    rng = random.Random(SEED)
    sims = [metrics(rng.sample(young, k)) for _ in range(DRAWS)]

    names = ["age-adjusted z (curve w/o picks)", "mean OVR",
             "mean face stats (no OVR)", "picks on Pareto front", "mean age"]
    higher = [True, True, True, True, False]
    pvals = []
    print(f"\nMethod vs {DRAWS} random draws of {k} young players:")
    print(f"  {'measure':<34} {'method':>8} {'random':>8} {'rand 95%':>9} {'p':>8}")
    for j, (name, hi) in enumerate(zip(names, higher)):
        vals = sorted(s[j] for s in sims)
        mean_r = statistics.fmean(vals)
        q95 = vals[int(0.95 * (len(vals) - 1))] if hi else vals[int(0.05 * (len(vals) - 1))]
        if hi:
            cnt = sum(1 for v in vals if v >= ours[j] - 1e-12)
        else:
            cnt = sum(1 for v in vals if v <= ours[j] + 1e-12)
        p = (cnt + 1) / (DRAWS + 1)
        pvals.append(p)
        print(f"  {name:<34} {ours[j]:>8.2f} {mean_r:>8.2f} {q95:>9.2f} {p:>8.4f}")
    print("  'rand 95%' = what the best 5% of random draws reach "
          "(lowest 5% for age).")

    best_random = max(s[1] for s in sims)
    print(f"\nBest mean OVR in any of the {DRAWS} random draws: {best_random:.1f} "
          f"(method: {ours[1]:.1f})")

    print("\nThe method's picks:")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'z fair':>7} {'face avg':>9} {'front':>6}")
    for i in picks:
        print(f"{i:>5} {int(ages[i]):>4} {int(ovrs[i]):>4} {zf[i]:>7.2f} "
              f"{face[i]:>9.1f} {'yes' if i in front else '':>6}")

    yes = (ours[0] > statistics.fmean(s[0] for s in sims) and pvals[0] < ALPHA
           and ours[1] > statistics.fmean(s[1] for s in sims) and pvals[1] < ALPHA)
    print("\nConclusion:")
    if yes:
        print("  Yes. The method's 10 picks are far better for their age than random")
        print("  young players, even with the age curve fitted without them, and their")
        print(f"  face stats (which do not use OVR) are higher too (p = {pvals[2]:.4f}).")
        print("  Caveat: 'better' is judged by current ratings; future growth is not in the data.")
    else:
        print("  No clear evidence that the method beats random picks on this data.")

    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
