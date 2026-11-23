import math
import random
import statistics

from step1 import load, DATA_PATH

SEED = 6
PERMS = 2000
BOOTS = 200
CONTROLS = ["Age-", "PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


def pearson(x, y):
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else 0.0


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


def ols(X, y):
    """Least squares with intercept; returns coefficients (intercept first)."""
    p = len(X[0]) + 1
    A = [[0.0] * (p + 1) for _ in range(p)]
    for row, t in zip(X, y):
        v = [1.0] + list(row)
        for i in range(p):
            vi = v[i]
            Ai = A[i]
            for j in range(p):
                Ai[j] += vi * v[j]
            Ai[p] += vi * t
    for c in range(p):
        piv = max(range(c, p), key=lambda r: abs(A[r][c]))
        A[c], A[piv] = A[piv], A[c]
        d = A[c][c] or 1e-12
        for r in range(c + 1, p):
            f = A[r][c] / d
            if f:
                for k in range(c, p + 1):
                    A[r][k] -= f * A[c][k]
    w = [0.0] * p
    for i in range(p - 1, -1, -1):
        s = A[i][p] - sum(A[i][k] * w[k] for k in range(i + 1, p))
        w[i] = s / (A[i][i] or 1e-12)
    return w


def partial_corr(x, y, controls):
    """Correlation of x and y after removing linear effect of controls."""
    def resid(t):
        w = ols(controls, t)
        return [t[i] - w[0] - sum(wc * c for wc, c in zip(w[1:], controls[i]))
                for i in range(len(t))]
    return pearson(resid(x), resid(y))


def pct(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(p * len(s)))]


def main():
    header, rows = load(DATA_PATH)
    idx = {h: i for i, h in enumerate(header)}
    n = len(rows)
    sm = [r[idx["Skill moves"]] for r in rows]
    ovr = [r[idx["OVR+"]] for r in rows]
    age = [r[idx["Age-"]] for r in rows]
    rng = random.Random(SEED)

    print(f"Question: do players with more skill moves have higher OVR? ({n} players)")

    print()
    print("=== 1) Average rating by skill-move level ===")
    print(f"{'Skill':>6} {'Players':>8} {'Mean OVR':>9} {'SD':>6} {'Mean age':>9}")
    levels = sorted(set(sm))
    means = {}
    for lv in levels:
        m = [i for i in range(n) if sm[i] == lv]
        o = [ovr[i] for i in m]
        means[lv] = statistics.fmean(o)
        sd = statistics.pstdev(o) if len(o) > 1 else 0.0
        print(f"{lv:>6.0f} {len(m):>8} {means[lv]:>9.1f} {sd:>6.1f} "
              f"{statistics.fmean(age[i] for i in m):>9.1f}")

    print()
    print("=== 2) Raw association ===")
    r = pearson(sm, ovr)
    rho = pearson(ranks(sm), ranks(ovr))
    slope = r * statistics.pstdev(ovr) / (statistics.pstdev(sm) or 1.0)
    cnt = 0
    ys = ovr[:]
    for _ in range(PERMS):
        rng.shuffle(ys)
        if abs(pearson(sm, ys)) >= abs(r):
            cnt += 1
    p = (cnt + 1) / (PERMS + 1)
    bs = []
    for _ in range(BOOTS):
        s = [rng.randrange(n) for _ in range(n)]
        bs.append(pearson([sm[i] for i in s], [ovr[i] for i in s]))
    print(f"  Pearson r = {r:.3f} (95% CI {pct(bs, .025):.3f} to {pct(bs, .975):.3f}), "
          f"Spearman rho = {rho:.3f}")
    print(f"  Each extra skill move goes with {slope:+.2f} OVR points; "
          f"permutation p = {p:.4f}")

    print()
    print("=== 3) Is it just age or general ability? (controls) ===")
    ctrl_age = [[a] for a in age]
    pc_age = partial_corr(sm, ovr, ctrl_age)
    print(f"  Controlling for age:               partial r = {pc_age:.3f}")
    cols = [idx[c] for c in CONTROLS]
    ctrl_all = [[r_[c] for c in cols] for r_ in rows]
    pc_all = partial_corr(sm, ovr, ctrl_all)
    print(f"  Controlling for age + 6 main stats: partial r = {pc_all:.3f}")
    X = [[sm[i]] + ctrl_all[i] for i in range(n)]
    coef = ols(X, ovr)[1]
    boots = []
    for _ in range(BOOTS):
        s = [rng.randrange(n) for _ in range(n)]
        boots.append(ols([X[i] for i in s], [ovr[i] for i in s])[1])
    print(f"  Adjusted effect of one extra skill move: {coef:+.2f} OVR "
          f"(95% CI {pct(boots, .025):+.2f} to {pct(boots, .975):+.2f})")

    print()
    print("=== 4) Same-age comparison (correlation within age bands) ===")
    srt = sorted(age)
    cuts = [srt[n // 3], srt[2 * n // 3]]
    bands = [("younger", lambda a: a <= cuts[0]),
             ("middle", lambda a: cuts[0] < a <= cuts[1]),
             ("older", lambda a: a > cuts[1])]
    for name, f in bands:
        m = [i for i in range(n) if f(age[i])]
        if len(m) > 10:
            rr = pearson([sm[i] for i in m], [ovr[i] for i in m])
            print(f"  {name:<8} (n={len(m):>3}, age {min(age[i] for i in m):.0f}-"
                  f"{max(age[i] for i in m):.0f}): r = {rr:.3f}")

    print()
    print("=== Verdict ===")
    if p < 0.05 and r > 0:
        print(f"  Yes, in this data higher skill-move players do have higher ratings "
              f"(r = {r:.2f}).")
    else:
        print("  No clear raw link between skill moves and rating in this data.")
    if pct(boots, .025) > 0:
        print(f"  The link persists after controlling for age and core stats "
              f"({coef:+.2f} OVR per skill move), so it is not only age.")
    else:
        print("  After controlling for age and core stats the effect is small or "
              "uncertain: skill moves mostly travel with other strong stats "
              "(e.g. dribbling), so they are a marker, not a cause, of higher OVR.")
    print("  Note: this is observational; correlation does not show that learning "
          "skill moves raises a rating.")


if __name__ == "__main__":
    main()
