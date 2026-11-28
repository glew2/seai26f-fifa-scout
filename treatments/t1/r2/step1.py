"""Step 1: find unusually good young players.

The scout wants players who are much better than is normal for their age.

How it works:
  1. Fit the typical overall rating (OVR+) as a function of age (Age-),
     using quadratic least squares over all 1,000 players.
  2. For each player, the residual is actual OVR minus expected OVR for their
     age. It is scaled by the spread of all residuals to get a z-score
     ("how unusual is this rating for this age").
  3. Only young players are kept (age <= 23). They are ranked by z-score,
     then by younger age, then by higher OVR.
  4. The script also marks which picks are on the Pareto front of
     (max OVR, min Age). No player on that front is both older and worse
     than someone else.
"""
import csv
import json
import os

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
YOUNG_MAX_AGE = 23
TOP_N = 10


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            rows.append({k.strip(): float(v) for k, v in r.items()
                         if k is not None and v not in (None, "")})
    return rows


def solve3(a, b):
    """Solve a 3x3 linear system with Gaussian elimination."""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    n = 3
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        if abs(m[c][c]) < 1e-12:
            raise ValueError("singular system")
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit_quadratic(xs, ys):
    # Center age to keep the system well conditioned.
    mx = sum(xs) / len(xs)
    s = [[0.0] * 3 for _ in range(3)]
    t = [0.0] * 3
    for x, y in zip(xs, ys):
        d = x - mx
        v = [1.0, d, d * d]
        for i in range(3):
            t[i] += v[i] * y
            for j in range(3):
                s[i][j] += v[i] * v[j]
    c = solve3(s, t)
    return lambda x: c[0] + c[1] * (x - mx) + c[2] * (x - mx) ** 2


def pareto_front(rows):
    """Indices not dominated in (OVR higher, Age lower)."""
    front = set()
    for i, a in enumerate(rows):
        dominated = False
        for b in rows:
            if (b["OVR+"] >= a["OVR+"] and b["Age-"] <= a["Age-"]
                    and (b["OVR+"] > a["OVR+"] or b["Age-"] < a["Age-"])):
                dominated = True
                break
        if not dominated:
            front.add(i)
    return front


def main():
    rows = load(DATA_PATH)
    ages = [r["Age-"] for r in rows]
    ovrs = [r["OVR+"] for r in rows]

    expected = fit_quadratic(ages, ovrs)
    resid = [o - expected(a) for o, a in zip(ovrs, ages)]
    mean_r = sum(resid) / len(resid)
    sd = (sum((x - mean_r) ** 2 for x in resid) / (len(resid) - 1)) ** 0.5 or 1.0
    z = [(x - mean_r) / sd for x in resid]

    front = pareto_front(rows)

    young = [i for i in range(len(rows)) if ages[i] <= YOUNG_MAX_AGE]
    if len(young) < TOP_N:  # fallback: widen to everyone
        young = list(range(len(rows)))
    ranked = sorted(young, key=lambda i: (-z[i], ages[i], -ovrs[i], i))
    picks = ranked[:TOP_N]

    print(f"Loaded {len(rows)} players from {DATA_PATH}")
    print(f"Young = age <= {YOUNG_MAX_AGE}: {len(young)} players")
    print("Expected OVR by age (fitted):",
          ", ".join(f"{a}:{expected(a):.1f}" for a in range(17, 36, 3)))
    print(f"Residual spread (sd): {sd:.2f} OVR points\n")
    print("Unusually good young players (OVR far above typical for their age):")
    print(f"{'rank':>4} {'row':>5} {'age':>4} {'OVR':>4} {'expect':>7} "
          f"{'+pts':>6} {'z':>6}  pareto")
    for k, i in enumerate(picks, 1):
        print(f"{k:>4} {i:>5} {ages[i]:>4.0f} {ovrs[i]:>4.0f} "
              f"{expected(ages[i]):>7.1f} {resid[i]:>+6.1f} {z[i]:>6.2f}  "
              f"{'yes' if i in front else ''}")
    print()
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
