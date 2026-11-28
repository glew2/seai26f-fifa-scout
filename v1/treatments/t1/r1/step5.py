"""Step 5: why are the low-rated players low-rated?

Method (standard library only):
  * Goalkeepers are set aside, because a goalkeeper's rating comes from
    different stats. They are detected as in steps 2-3: their face stats
    equal their whole-number GK stats. Outfield players have filled-in,
    fractional GK stats, so those columns are not used for them.
  * "Low-rated" means the bottom 25% of outfield players by OVR+.
    Everyone else is the comparison group.
  * Only the detailed attributes are used as explanations. That means
    Acceleration ... Strength, plus Weak foot and Skill moves. The six
    face stats (PAC..PHY) are summaries of these, so they are left out.
    OVR+ is the target. Age is not a skill.
  * A ridge regression predicts OVR+ from the attributes. Features are
    standardized, and the ridge strength is chosen by 5-fold CV.
    Each stat's coefficient says how many OVR points one unit of that
    stat is worth, while the other stats are held fixed.
  * Blame for a stat = coefficient * (mean of comparison group - mean of
    low-rated group). This is the number of OVR points the low-rated
    players lose because they are weaker in that stat. The blame values
    add up to the regression's explained part of the rating gap.
  * The 3 stats with the largest blame are the answer.
    This shows association, not cause.
"""
import csv
import json
import math
import os

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
LOW_FRACTION = 0.25
FOLDS = 5
LAMBDAS = [0.1, 1.0, 3.0, 10.0, 30.0, 100.0]
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GKS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
EXCLUDE = set([TARGET, "Age-"] + FACE + GKS)


def to_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            vals = [to_float(c.strip()) for c in r]
            vals += [None] * (len(header) - len(vals))
            rows.append(vals[:len(header)])
    return header, rows


def is_gk(r, idx):
    d = r[idx["GK Diving"]]
    p = r[idx["PAC"]]
    if d is None or p is None:
        return False
    return abs(d - round(d)) < 1e-6 and abs(p - d) < 1e-6


def mean(v):
    return sum(v) / len(v) if v else 0.0


def std(v):
    if len(v) < 2:
        return 1.0
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) or 1.0


def gram(Z, y):
    p = len(Z[0])
    G = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for z, t in zip(Z, y):
        for a in range(p):
            za = z[a]
            if za == 0.0:
                continue
            Ga = G[a]
            for c in range(a, p):
                Ga[c] += za * z[c]
            b[a] += za * t
    for a in range(p):
        for c in range(a):
            G[a][c] = G[c][a]
    return G, b


def solve(G, b, lam):
    p = len(b)
    A = [G[i][:] + [b[i]] for i in range(p)]
    for i in range(1, p):  # no penalty on the intercept
        A[i][i] += lam
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(A[r][col]))
        if abs(A[piv][col]) < 1e-12:
            continue
        A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        rowc = A[col]
        for r in range(p):
            if r != col:
                f = A[r][col] / pv
                if f != 0.0:
                    rr = A[r]
                    for c in range(col, p + 1):
                        rr[c] -= f * rowc[c]
    return [A[i][p] / A[i][i] if abs(A[i][i]) > 1e-12 else 0.0 for i in range(p)]


def predict(w, z):
    return sum(a * b for a, b in zip(w, z))


def choose_lambda(Z, y):
    n = len(Z)
    folds = [list(range(k, n, FOLDS)) for k in range(FOLDS)]
    parts = [gram([Z[i] for i in f], [y[i] for i in f]) for f in folds]
    p = len(Z[0])
    Gt = [[sum(P[0][a][c] for P in parts) for c in range(p)] for a in range(p)]
    bt = [sum(P[1][a] for P in parts) for a in range(p)]
    res = {}
    for lam in LAMBDAS:
        err = 0.0
        for f, (G, b) in zip(folds, parts):
            Gs = [[Gt[a][c] - G[a][c] for c in range(p)] for a in range(p)]
            bs = [bt[a] - b[a] for a in range(p)]
            w = solve(Gs, bs, lam)
            err += sum(abs(predict(w, Z[i]) - y[i]) for i in f)
        res[lam] = err / n
    best = min(LAMBDAS, key=lambda l: (res[l], l))
    return best, res, (Gt, bt)


def main():
    header, rows = load(DATA)
    idx = {h: j for j, h in enumerate(header)}
    it = idx[TARGET]
    rows = [r for r in rows if r[it] is not None]
    gk = [r for r in rows if is_gk(r, idx)]
    out = [r for r in rows if not is_gk(r, idx)]

    cols = [h for h in header if h not in EXCLUDE]
    cj = [idx[h] for h in cols]
    means = {j: mean([r[j] for r in out if r[j] is not None]) for j in cj}
    X = [[(r[j] if r[j] is not None else means[j]) for j in cj] for r in out]
    y = [r[it] for r in out]

    print(f"Loaded {len(rows)} players from {DATA}")
    print(f"Analysing {len(out)} outfield players "
          f"({len(gk)} goalkeepers set aside: different rating formula)")

    cut = sorted(y)[max(0, int(len(y) * LOW_FRACTION) - 1)]
    low = [i for i in range(len(y)) if y[i] <= cut]
    rest = [i for i in range(len(y)) if y[i] > cut]
    if not rest:
        rest = [i for i in range(len(y)) if i not in set(low)]
    print(f"Low-rated = OVR <= {cut:.0f} (bottom {LOW_FRACTION:.0%}): "
          f"{len(low)} players, mean OVR {mean([y[i] for i in low]):.1f}; "
          f"others: {len(rest)}, mean OVR {mean([y[i] for i in rest]):.1f}\n")

    p = len(cols)
    mu = [mean([x[k] for x in X]) for k in range(p)]
    sd = [std([x[k] for x in X]) for k in range(p)]
    Z = [[1.0] + [(x[k] - mu[k]) / sd[k] for k in range(p)] for x in X]

    lam, res, (G, b) = choose_lambda(Z, y)
    w = solve(G, b, lam)
    cv = ", ".join(f"{l:g}:{res[l]:.2f}" for l in LAMBDAS)
    print(f"Ridge model of OVR+ from {p} attributes; CV MAE by lambda: {cv}")
    print(f"Chosen lambda = {lam:g} (CV MAE {res[lam]:.2f} OVR points)\n")

    gap = mean([y[i] for i in rest]) - mean([y[i] for i in low])
    rows_out = []
    for k, name in enumerate(cols):
        ml = mean([X[i][k] for i in low])
        mr = mean([X[i][k] for i in rest])
        per_unit = w[k + 1] / sd[k]
        blame = per_unit * (mr - ml)
        effect = (mr - ml) / sd[k]
        rows_out.append((blame, name, ml, mr, effect, per_unit))
    rows_out.sort(key=lambda t: (-t[0], t[1]))
    explained = sum(t[0] for t in rows_out)

    print(f"OVR gap to explain: {gap:.2f} points; model attributes "
          f"account for {explained:.2f}\n")
    print(f"{'stat':>20} {'low avg':>8} {'others':>8} {'gap(sd)':>8} "
          f"{'OVR/pt':>7} {'blame':>7} {'share':>6}")
    for blame, name, ml, mr, eff, pu in rows_out[:12]:
        share = blame / explained if explained else 0.0
        print(f"{name:>20} {ml:>8.1f} {mr:>8.1f} {eff:>8.2f} "
              f"{pu:>7.3f} {blame:>7.2f} {share:>6.0%}")

    top = [t[1] for t in rows_out[:3]]
    print("\nAnswer: low-rated outfield players lose the most rating points "
          f"through weak {top[0]}, {top[1]} and {top[2]}.")
    print("Blame = OVR points per stat point * how far behind they are. "
          "This is an association, not proof of cause.")
    print()
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
