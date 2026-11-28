"""Step 3: Do players with more skill moves really have higher ratings?

Approach:
  1. Load fifa1000.csv. Row numbers count data rows from 0.
  2. Show the average overall rating (OVR+) for each skill-moves level (1-5).
  3. Measure the link with a rank correlation (Spearman rho). Check that it
     is not luck with a permutation test: shuffle skill moves many times and
     count how often a link at least as strong appears by chance.
  4. Guard against two hidden causes:
       - Goalkeepers almost always have 1 skill move, and their ratings follow
         different rules. So the test is repeated on outfield players only.
       - Age changes both rating and skill. So the test is repeated after
         removing the age effect from both (partial correlation).
  5. Verdict "yes" only if outfield players with more skill moves have
     clearly higher ratings (positive rho, p < 0.05), and the link stays
     positive after the age adjustment.
"""
import csv
import json
import os
import random
import statistics

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF"]
GKS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
PERMS = 2000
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
                v = v.strip()
                if v == "":
                    continue
                try:
                    row[k.strip()] = float(v)
                except ValueError:
                    pass
            rows.append(row)
    return rows


def is_gk(r):
    hits = 0
    for a, b in zip(FACE, GKS):
        x, y = r.get(a), r.get(b)
        if x is not None and y is not None and abs(x - y) < 0.5:
            hits += 1
    return hits >= 4


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    rk = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            rk[order[k]] = avg
        i = j + 1
    return rk


def pearson(x, y):
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / (sxx * syy) ** 0.5


def perm_test(x, y, seed=SEED, n=PERMS):
    """Two-sided permutation p-value for Pearson correlation of x and y."""
    obs = pearson(x, y)
    mx, my = statistics.fmean(x), statistics.fmean(y)
    xc = [a - mx for a in x]
    yc = [b - my for b in y]
    denom = (sum(a * a for a in xc) * sum(b * b for b in yc)) ** 0.5 or 1.0
    rng = random.Random(seed)
    ys = yc[:]
    count = 0
    for _ in range(n):
        rng.shuffle(ys)
        r = sum(a * b for a, b in zip(xc, ys)) / denom
        if abs(r) >= abs(obs) - 1e-12:
            count += 1
    return obs, (count + 1) / (n + 1)


def residualize_on_age(vals, ages):
    """Remove a quadratic age trend (least squares) and return residuals."""
    ma = statistics.fmean(ages)
    z = [a - ma for a in ages]
    X = [[1.0, t, t * t] for t in z]
    A = [[sum(r[i] * r[j] for r in X) for j in range(3)] for i in range(3)]
    b = [sum(r[i] * v for r, v in zip(X, vals)) for i in range(3)]
    M = [A[i][:] + [b[i]] for i in range(3)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            continue
        for r in range(3):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, 4):
                    M[r][k] -= f * M[c][k]
    coef = [M[i][3] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(3)]
    return [v - (coef[0] + coef[1] * t + coef[2] * t * t) for v, t in zip(vals, z)]


def table(name, sm, ovr):
    print(f"\n{name}: average OVR by skill moves")
    print(f"{'skill':>6} {'n':>5} {'mean OVR':>9} {'median':>7} {'sd':>6}")
    for lvl in sorted(set(sm)):
        vals = [o for s, o in zip(sm, ovr) if s == lvl]
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        print(f"{int(lvl):>6} {len(vals):>5} {statistics.fmean(vals):>9.1f}"
              f" {statistics.median(vals):>7.1f} {sd:>6.1f}")


def analyse(name, idx, rows):
    sm = [rows[i]["Skill moves"] for i in idx]
    ovr = [rows[i]["OVR+"] for i in idx]
    age = [rows[i]["Age-"] for i in idx]
    table(name, sm, ovr)
    rho, p = perm_test(ranks(sm), ranks(ovr))
    print(f"  Spearman rho (skill moves vs OVR) = {rho:+.3f}, permutation p = {p:.4f}")
    r_sm = residualize_on_age(sm, age)
    r_ov = residualize_on_age(ovr, age)
    prho, pp = perm_test(r_sm, r_ov, seed=SEED + 1)
    print(f"  Age-adjusted partial correlation    = {prho:+.3f}, permutation p = {pp:.4f}")
    return rho, p, prho, pp


def main():
    rows = load(DATA)
    rows_ok = [i for i, r in enumerate(rows)
               if all(r.get(c) is not None for c in ("OVR+", "Skill moves", "Age-"))]
    print(f"Loaded {len(rows)} players from {DATA} ({len(rows_ok)} usable)")

    gk = {i for i in rows_ok if is_gk(rows[i])}
    outfield = [i for i in rows_ok if i not in gk]
    print(f"Goalkeepers detected: {len(gk)}; outfield players: {len(outfield)}")

    analyse("All players", rows_ok, rows)
    if len(outfield) >= 30:
        rho, p, prho, pp = analyse("Outfield players only", outfield, rows)
    else:
        rho, p, prho, pp = analyse("All players (too few outfield)", rows_ok, rows)

    yes = rho > 0 and p < ALPHA and prho > 0 and pp < ALPHA
    print("\nConclusion:")
    if yes:
        print("  Yes. Among outfield players, more skill moves go with a higher overall")
        print(f"  rating (rho = {rho:+.2f}), and the link holds after accounting for age.")
        print("  Note: this is an association; skilful players tend to be better overall,")
        print("  not proof that tricks themselves raise the rating.")
    else:
        print("  No clear evidence. Once goalkeepers are set aside and age is accounted for,")
        print("  skill moves do not reliably go with a higher overall rating.")

    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
