import random
import statistics

from step1 import load, DATA_PATH, OVR, AGE
from step3 import solve

SM = "Skill moves"
PERMS = 2000
BOOTS = 1000
SKIP = {OVR, AGE, SM, "_id", "_z", "_type"}


def pearson(x, y):
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else 0.0


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def slope(x, y):
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx if sxx else 0.0


def perm_p(x, y, stat, rng, reps=PERMS):
    obs = abs(stat(x, y))
    ys = y[:]
    hits = 0
    for _ in range(reps):
        rng.shuffle(ys)
        if abs(stat(x, ys)) >= obs:
            hits += 1
    return (hits + 1) / (reps + 1)


def boot_ci(x, y, stat, rng, reps=BOOTS):
    n = len(x)
    vals = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(stat([x[i] for i in idx], [y[i] for i in idx]))
    vals.sort()
    return vals[int(0.025 * reps)], vals[int(0.975 * reps)]


def residualize(players, target, feats, lam=1.0):
    """Residuals of target after ridge regression on feats."""
    y = [p[target] for p in players]
    if not feats:
        m = statistics.fmean(y)
        return [v - m for v in y]
    mu = {f: statistics.fmean(p[f] for p in players) for f in feats}
    sd = {f: (statistics.pstdev(p[f] for p in players) or 1.0) for f in feats}
    X = [[(p[f] - mu[f]) / sd[f] for f in feats] for p in players]
    ym = statistics.fmean(y)
    d = len(feats)
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for x, t in zip(X, y):
        t -= ym
        for i in range(d):
            b[i] += x[i] * t
            for j in range(i, d):
                A[i][j] += x[i] * x[j]
    for i in range(d):
        for j in range(i):
            A[i][j] = A[j][i]
        A[i][i] += lam
    w = solve(A, b)
    return [t - ym - sum(wi * xi for wi, xi in zip(w, x)) for x, t in zip(X, y)]


def main():
    players = load(DATA_PATH)
    n = len(players)
    print(f"Loaded {n} players\n")
    sm = [p[SM] for p in players]
    ovr = [p[OVR] for p in players]
    rng = random.Random(6)

    print("Average rating by number of skill moves:")
    print(f"{'skill':>6} {'players':>8} {'avg OVR':>8} {'avg age':>8}")
    levels = sorted(set(sm))
    for lv in levels:
        g = [p for p in players if p[SM] == lv]
        print(f"{int(lv):>6} {len(g):>8} {statistics.fmean(p[OVR] for p in g):>8.1f} "
              f"{statistics.fmean(p[AGE] for p in g):>8.1f}")

    print("\nRaw association (skill moves vs OVR):")
    r = pearson(sm, ovr)
    rho = pearson(ranks(sm), ranks(ovr))
    lo, hi = boot_ci(sm, ovr, pearson, rng)
    sl = slope(sm, ovr)
    slo, shi = boot_ci(sm, ovr, slope, rng)
    p_raw = perm_p(sm, ovr, pearson, rng)
    print(f"  Pearson r = {r:+.3f} (95% CI {lo:+.3f}..{hi:+.3f}), permutation p = {p_raw:.4f}")
    print(f"  Spearman rho = {rho:+.3f}")
    print(f"  Each extra skill move ~ {sl:+.2f} OVR (95% CI {slo:+.2f}..{shi:+.2f})")

    # Adjusted analyses
    stat_feats = [k for k in players[0] if k not in SKIP]
    print("\nIs it just a side effect of something else? Adjusted associations")
    print("(correlation of what is left of skill moves and OVR after removing the controls):")
    results = {}
    for label, feats in [("controlling for age", [AGE]),
                         ("controlling for age + all other stats", [AGE] + stat_feats)]:
        rs = residualize(players, SM, feats)
        ro = residualize(players, OVR, feats)
        pr = pearson(rs, ro)
        lo2, hi2 = boot_ci(rs, ro, pearson, rng, reps=500)
        pp = perm_p(rs, ro, pearson, rng, reps=1000)
        sl2 = slope(rs, ro)
        results[label] = (pr, lo2, hi2, pp)
        print(f"  {label}: r = {pr:+.3f} (95% CI {lo2:+.3f}..{hi2:+.3f}), "
              f"p = {pp:.4f}, ~{sl2:+.2f} OVR per extra skill move")

    # Within-age comparison: high vs low skill players of the same age band
    print("\nSame-age check: OVR gap, players with skill moves >= 3 vs <= 2, by age band:")
    bands = [(0, 21), (22, 25), (26, 29), (30, 99)]
    for a, b in bands:
        g = [p for p in players if a <= p[AGE] <= b]
        hi_g = [p[OVR] for p in g if p[SM] >= 3]
        lo_g = [p[OVR] for p in g if p[SM] <= 2]
        if len(hi_g) >= 5 and len(lo_g) >= 5:
            print(f"  age {a}-{b}: {statistics.fmean(hi_g) - statistics.fmean(lo_g):+.1f} "
                  f"(n={len(hi_g)} vs {len(lo_g)})")
        else:
            print(f"  age {a}-{b}: too few players to compare")

    print("\nAnswer:")
    if p_raw < 0.05 and r > 0:
        print(f"  Yes, as a pattern: players with more skill moves have higher ratings "
              f"(r = {r:+.2f}, about {sl:+.1f} OVR per extra skill move).")
    else:
        print("  No clear raw link between skill moves and rating in this data.")
    pr, _, _, pp = results["controlling for age + all other stats"]
    if pp < 0.05 and pr > 0.1:
        print("  The link remains after accounting for age and other abilities.")
    else:
        print(f"  But much of it is explained by overall ability: after controlling for age and "
              f"other stats the link is r = {pr:+.2f}. Skill moves go with good dribbling/"
              "technical players; it is not evidence that adding tricks raises a rating.")


if __name__ == "__main__":
    main()
