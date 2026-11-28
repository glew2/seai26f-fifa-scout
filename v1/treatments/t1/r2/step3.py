"""Step 3: do players with more skill moves really have higher ratings?

How it works:
  1. Group all 1,000 players by "Skill moves" (1-5 stars) and show the
     count, mean, median and spread of OVR+ in each group.
  2. Measure the trend with Spearman's rank correlation (rho) between skill
     moves and OVR+. Rank correlation fits here because skill moves is an
     ordered 1-5 scale, not a true measurement.
  3. Test whether the trend could be luck with a one-sided permutation test.
     Skill moves are shuffled 2,000 times with a fixed seed, so the run is
     repeatable.
  4. Robustness checks (reported, not used for the verdict):
       - Excluding likely goalkeepers. Keepers almost always have 1 star,
         which could distort the comparison.
       - Controlling for age. OVR+ is first adjusted for age with a quadratic
         fit, as in step 1.
  5. Verdict: "yes" if rho > 0, the permutation p-value is < 0.05, and the
     average OVR of players with 4-5 stars is higher than for 1-2 stars.
"""
import csv
import json
import os
import random

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
SKILL = "Skill moves"
AGE = "Age-"
N_PERM = 2000
ALPHA = 0.05
SEED = 12345


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            d = {}
            for k, v in r.items():
                if k is None:
                    continue
                try:
                    d[k.strip()] = float(v)
                except (TypeError, ValueError):
                    pass
            rows.append(d)
    return rows


def ranks(vals):
    """Ranks starting at 1. Tied values share their average rank."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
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
    if sxx == 0 or syy == 0:
        return 0.0
    return sxy / (sxx * syy) ** 0.5


def spearman_perm(x, y, n_perm, rng):
    """Spearman rho and a one-sided permutation p-value for rho > 0."""
    rx, ry = ranks(x), ranks(y)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    cx = [a - mx for a in rx]
    cy = [b - my for b in ry]
    sxx = sum(a * a for a in cx)
    syy = sum(b * b for b in cy)
    denom = (sxx * syy) ** 0.5 or 1.0
    obs = sum(a * b for a, b in zip(cx, cy)) / denom
    perm = cx[:]
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(perm)
        s = sum(a * b for a, b in zip(perm, cy)) / denom
        if s >= obs - 1e-12:
            hits += 1
    p = (hits + 1) / (n_perm + 1)
    return obs, p


def solve3(a, b):
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        if abs(m[c][c]) < 1e-12:
            m[c][c] = 1e-12
        for r in range(3):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, 4):
                    m[r][k] -= f * m[c][k]
    return [m[i][3] / m[i][i] for i in range(3)]


def age_adjusted(ages, ovrs):
    """OVR minus the expected OVR for the player's age (quadratic fit)."""
    mx = sum(ages) / len(ages)
    s = [[0.0] * 3 for _ in range(3)]
    t = [0.0] * 3
    for x, y in zip(ages, ovrs):
        d = x - mx
        v = [1.0, d, d * d]
        for i in range(3):
            t[i] += v[i] * y
            for j in range(3):
                s[i][j] += v[i] * v[j]
    c = solve3(s, t)
    return [y - (c[0] + c[1] * (x - mx) + c[2] * (x - mx) ** 2)
            for x, y in zip(ages, ovrs)]


def median(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return float("nan")
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def sd(v):
    if len(v) < 2:
        return 0.0
    m = sum(v) / len(v)
    return (sum((a - m) ** 2 for a in v) / (len(v) - 1)) ** 0.5


def is_likely_gk(r):
    """Keeper-like profile: strong GK diving, weak outfield tackling."""
    gk = r.get("GK Diving", 0.0)
    tackle = max(r.get("Standing Tackle", 0.0), r.get("Sliding Tackle", 0.0))
    return gk >= 55 and tackle < 30 and r.get(SKILL, 0) <= 1


def main():
    rows = [r for r in load(DATA_PATH)
            if TARGET in r and SKILL in r and AGE in r]
    sm = [r[SKILL] for r in rows]
    ovr = [r[TARGET] for r in rows]
    ages = [r[AGE] for r in rows]

    print(f"Loaded {len(rows)} players from {DATA_PATH}\n")
    print("OVR+ by number of skill moves:")
    print(f"{'stars':>5} {'count':>6} {'mean':>7} {'median':>7} {'sd':>6}")
    levels = sorted(set(sm))
    means = {}
    for lv in levels:
        g = [o for s, o in zip(sm, ovr) if s == lv]
        means[lv] = sum(g) / len(g)
        print(f"{lv:>5.0f} {len(g):>6} {means[lv]:>7.2f} {median(g):>7.1f} "
              f"{sd(g):>6.2f}")

    low = [o for s, o in zip(sm, ovr) if s <= 2]
    high = [o for s, o in zip(sm, ovr) if s >= 4]
    low_m = sum(low) / len(low) if low else float("nan")
    high_m = sum(high) / len(high) if high else float("nan")
    gap = high_m - low_m if low and high else 0.0
    print(f"\n1-2 stars: n={len(low)}, mean OVR={low_m:.2f}")
    print(f"4-5 stars: n={len(high)}, mean OVR={high_m:.2f}")
    print(f"Gap (4-5 minus 1-2): {gap:+.2f} OVR points")

    rng = random.Random(SEED)
    rho, p = spearman_perm(sm, ovr, N_PERM, rng)
    print(f"\nAll players: Spearman rho={rho:+.3f}, "
          f"permutation p={p:.4f} ({N_PERM} shuffles, one-sided)")

    # Robustness 1: drop likely goalkeepers.
    keep = [i for i, r in enumerate(rows) if not is_likely_gk(r)]
    rho_o, p_o = spearman_perm([sm[i] for i in keep], [ovr[i] for i in keep],
                               N_PERM, random.Random(SEED + 1))
    print(f"Outfield only (dropped {len(rows) - len(keep)} likely keepers): "
          f"rho={rho_o:+.3f}, p={p_o:.4f}")

    # Robustness 2: control for age.
    adj = age_adjusted(ages, ovr)
    rho_a, p_a = spearman_perm(sm, adj, N_PERM, random.Random(SEED + 2))
    print(f"Age-adjusted OVR: rho={rho_a:+.3f}, p={p_a:.4f}")

    yes = rho > 0 and p < ALPHA and gap > 0
    print()
    if yes:
        print("Answer: YES. Players with more skill moves tend to have higher "
              "overall ratings, and the trend is unlikely to be chance.")
    else:
        print("Answer: NO. The data do not show a reliable link between more "
              "skill moves and higher overall ratings.")
    print("(Correlation, not causation: better players may simply be given "
          "more skill moves.)")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
