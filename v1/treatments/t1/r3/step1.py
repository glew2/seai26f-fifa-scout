"""Step 1: Find unusually good young players.

Approach:
  1. Load fifa1000.csv. Row numbers count data rows from 0.
  2. Model the "normal" overall rating (OVR+) for each age (Age-).
     Fit a quadratic curve OVR ~ a + b*age + c*age^2 by least squares.
  3. A player's surprise is how far his OVR sits above that curve,
     scaled by the typical spread of the curve's errors (a z-score).
     A high score means the player is unusually good for his age.
  4. Keep only young players (age <= 23). Rank them by surprise score.
     Break ties by higher OVR, then by younger age.
"""
import csv
import json
import os
import statistics

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
YOUNG_MAX_AGE = 23
TOP_N = 10


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            rows.append({k.strip(): float(v) for k, v in r.items() if k is not None and v not in (None, "")})
    return rows


def solve3(A, b):
    """Solve a 3x3 linear system with Gaussian elimination and partial pivoting."""
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    n = 3
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-12:
            raise ValueError("singular system")
        for r in range(n):
            if r != col:
                f = M[r][col] / M[col][col]
                for c in range(col, n + 1):
                    M[r][c] -= f * M[col][c]
    return [M[i][n] / M[i][i] for i in range(n)]


def fit_quadratic(xs, ys):
    # Center x to keep the system well-conditioned.
    mx = statistics.fmean(xs)
    zs = [x - mx for x in xs]
    S = [sum(z ** k for z in zs) for k in range(5)]
    A = [[S[0], S[1], S[2]],
         [S[1], S[2], S[3]],
         [S[2], S[3], S[4]]]
    b = [sum(y for y in ys),
         sum(z * y for z, y in zip(zs, ys)),
         sum(z * z * y for z, y in zip(zs, ys))]
    try:
        a0, a1, a2 = solve3(A, b)
    except ValueError:
        # Fall back to a linear fit.
        vz = sum(z * z for z in zs) or 1.0
        a1 = sum(z * y for z, y in zip(zs, ys)) / vz
        a0, a2 = statistics.fmean(ys), 0.0
    return lambda x: a0 + a1 * (x - mx) + a2 * (x - mx) ** 2


def main():
    rows = load(DATA)
    ages = [r["Age-"] for r in rows]
    ovrs = [r["OVR+"] for r in rows]

    expected = fit_quadratic(ages, ovrs)
    resid = [o - expected(a) for o, a in zip(ovrs, ages)]
    sd = statistics.pstdev(resid) or 1.0
    z = [e / sd for e in resid]

    print(f"Loaded {len(rows)} players from {DATA}")
    print(f"Expected OVR by age (fitted curve): "
          + ", ".join(f"{a}->{expected(a):.1f}" for a in (17, 19, 21, 23, 25, 28, 31, 34)))
    print(f"Spread of OVR around the age curve: sd = {sd:.2f}")

    max_age = YOUNG_MAX_AGE
    young = [i for i in range(len(rows)) if ages[i] <= max_age]
    while len(young) < TOP_N and max_age < max(ages):
        max_age += 1
        young = [i for i in range(len(rows)) if ages[i] <= max_age]
    print(f"Young players (age <= {max_age}): {len(young)}")

    ranked = sorted(young, key=lambda i: (-z[i], -ovrs[i], ages[i], i))
    picks = ranked[:TOP_N]

    print()
    print("Unusually good young players (best first):")
    print(f"{'rank':>4} {'row':>5} {'age':>4} {'OVR':>4} {'expect':>7} {'above':>6} {'z':>5}"
          f" {'PAC':>4} {'SHO':>4} {'PAS':>4} {'DRI':>4} {'DEF':>4} {'PHY':>4}")
    for k, i in enumerate(picks, 1):
        r = rows[i]
        print(f"{k:>4} {i:>5} {int(ages[i]):>4} {int(ovrs[i]):>4} {expected(ages[i]):>7.1f}"
              f" {resid[i]:>+6.1f} {z[i]:>5.2f}"
              f" {int(r.get('PAC', 0)):>4} {int(r.get('SHO', 0)):>4} {int(r.get('PAS', 0)):>4}"
              f" {int(r.get('DRI', 0)):>4} {int(r.get('DEF', 0)):>4} {int(r.get('PHY', 0)):>4}")
    print()
    print("'above' = OVR minus the typical OVR for that age; z = that gap in standard deviations.")

    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
