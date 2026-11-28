import math
import random

from step1 import load, PATH
from step3 import solve

SEED = 11
Y = "OVR+"
X = "Skill moves"
SMALL_CONTROLS = ["Age-", "Dribbling", "Ball Control", "Agility"]


def mean(v):
    return sum(v) / len(v)


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sxx * syy)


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


def ols_coef(rows, xname, controls):
    """OLS of OVR on skill moves + controls; returns coefficient of skill moves."""
    cols = [xname] + controls
    d = len(cols) + 1
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for r in rows:
        v = [1.0] + [r[c] for c in cols]
        t = r[Y]
        for i in range(d):
            b[i] += v[i] * t
            for j in range(d):
                A[i][j] += v[i] * v[j]
    for i in range(1, d):
        A[i][i] += 1e-6
    return solve(A, b)[1]


def main():
    rng = random.Random(SEED)
    players = load(PATH)
    n = len(players)
    print(f"Loaded {n} players")
    xs = [p[X] for p in players]
    ys = [p[Y] for p in players]

    print(f"\n1) Average rating by number of skill moves:")
    print(f"  {'stars':>5} {'players':>8} {'avg OVR':>8} {'avg age':>8}")
    for s in sorted(set(xs)):
        g = [p for p in players if p[X] == s]
        print(f"  {s:5.0f} {len(g):8d} {mean([p[Y] for p in g]):8.1f} {mean([p['Age-'] for p in g]):8.1f}")

    r = pearson(xs, ys)
    rx, ry = ranks(xs), ranks(ys)
    rho = pearson(rx, ry)
    print(f"\n2) Raw association: Pearson r = {r:+.3f}, Spearman rho = {rho:+.3f}")

    # permutation test on rho
    hits = 0
    B = 2000
    ry_s = ry[:]
    for _ in range(B):
        rng.shuffle(ry_s)
        if abs(pearson(rx, ry_s)) >= abs(rho):
            hits += 1
    p_perm = (hits + 1) / (B + 1)
    print(f"  permutation test p = {p_perm:.4f}")

    # bootstrap CI for slope
    def slope(rows):
        a = [q[X] for q in rows]
        b = [q[Y] for q in rows]
        ma, mb = mean(a), mean(b)
        sxx = sum((u - ma) ** 2 for u in a)
        return sum((u - ma) * (v - mb) for u, v in zip(a, b)) / sxx if sxx else 0.0

    sl = slope(players)
    bs = sorted(slope([rng.choice(players) for _ in range(n)]) for _ in range(500))
    print(f"  simple slope: {sl:+.2f} OVR per extra skill-move star, "
          f"95% CI [{bs[12]:+.2f}, {bs[486]:+.2f}]")

    print("\n3) Is it just a side effect of other things? (adjusted slopes)")
    c_age = ["Age-"]
    all_other = [k for k in players[0] if k not in {Y, X, "id"}]
    adj_age = ols_coef(players, X, c_age)
    adj_small = ols_coef(players, X, SMALL_CONTROLS)
    bs2 = []
    for _ in range(300):
        sample = [rng.choice(players) for _ in range(n)]
        bs2.append(ols_coef(sample, X, SMALL_CONTROLS))
    bs2.sort()
    lo, hi = bs2[7], bs2[291]
    print(f"  controlling for age:                         {adj_age:+.2f} OVR per star")
    print(f"  controlling for age + dribbling/control/agility: {adj_small:+.2f} "
          f"95% CI [{lo:+.2f}, {hi:+.2f}]")
    # full control: point estimate only (many variables)
    adj_all = ols_coef(players, X, all_other)
    print(f"  controlling for all {len(all_other)} other stats:           {adj_all:+.2f} OVR per star")

    print("\nVerdict:")
    if p_perm < 0.01 and sl > 0:
        print(f"  Yes - players with more skill moves do have higher ratings "
              f"(about {sl:+.1f} OVR per star, p = {p_perm:.4f}).")
    else:
        print(f"  No clear link in this data (p = {p_perm:.3f}).")
    if lo > 0:
        print(f"  The link persists after comparing similar-skill players "
              f"({adj_small:+.1f} per star), so it is not only a dribbling-stat effect.")
    else:
        print("  After accounting for related stats the extra effect is small or unclear:")
        print("  skill moves mostly go along with generally skilled players.")
    print("  Note: this is an association, not proof that adding skill moves raises a rating.")


if __name__ == "__main__":
    main()
