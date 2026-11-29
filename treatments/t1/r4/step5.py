"""
step5.py - "Why are the low-rated players low-rated?"

Approach (standard library only):
  1. Read the free columns for all 1,000 scout players.
  2. Spot goalkeepers from free columns (high GK skills, very low defending).
     Keepers are rated on GK skills, so mixing them in would hide what drives
     outfield ratings. The analysis is about outfield players.
  3. Spend the 50-label budget on a sample stratified by a free "quality"
     heuristic: 5 random outfield players from each of 10 quality bands.
     This gives plenty of weak players and enough strong ones to compare.
  4. On the labelled players, find the low-rated group (bottom third by true
     OVR) and compare it with the rest. For every free column:
       gap   = (mean of the rest - mean of the low group) / pool std,
       rho   = Spearman correlation of the column with OVR,
       blame = gap * max(rho, 0).
     A column is "to blame" when weak players clearly lack it AND it tracks
     rating. A ridge model of OVR gives a cross-check (how many OVR points
     each column's deficit costs the low group).
  5. Print the table and the 3 columns most to blame.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED = 5
GOALS = ("OVR+", "Age-")
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GKCOLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


# ---------------------------------------------------------------- data
def resolve(p):
    if os.path.exists(p):
        return p
    alt = os.path.join(HERE, p)
    return alt if os.path.exists(alt) else p


def load(path):
    with open(resolve(path), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    cols, order = {}, []
    for j, h in enumerate(header):
        if h in GOALS:
            continue
        vals = []
        for r in data:
            try:
                vals.append(float(r[j]))
            except (ValueError, IndexError):
                vals.append(None)
        known = [v for v in vals if v is not None]
        m = sum(known) / len(known) if known else 0.0
        cols[h] = [m if v is None else v for v in vals]
        order.append(h)
    return len(data), cols, order


# ---------------------------------------------------------------- stats
def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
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
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def mean(v):
    return sum(v) / len(v) if v else 0.0


def std(v):
    m = mean(v)
    return math.sqrt(sum((a - m) ** 2 for a in v) / len(v)) if v else 0.0


# ---------------------------------------------------------------- ridge
def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] or 1e-12
        for r in range(n):
            if r != c:
                f = M[r][c] / piv
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / (M[i][i] or 1e-12) for i in range(n)]


def ridge_weights(X, y, lam):
    d, n = len(X[0]), len(X)
    xm = [sum(x[j] for x in X) / n for j in range(d)]
    ym = sum(y) / n
    Xc = [[x[j] - xm[j] for j in range(d)] for x in X]
    A = [[sum(x[i] * x[j] for x in Xc) + (lam if i == j else 0.0) for j in range(d)]
         for i in range(d)]
    b = [sum(x[i] * (yy - ym) for x, yy in zip(Xc, y)) for i in range(d)]
    return solve(A, b), xm, ym


def loo_rmse(X, y, lam):
    err = 0.0
    for k in range(len(X)):
        w, xm, ym = ridge_weights(X[:k] + X[k + 1:], y[:k] + y[k + 1:], lam)
        p = ym + sum(wi * (xi - mj) for wi, xi, mj in zip(w, X[k], xm))
        err += (p - y[k]) ** 2
    return math.sqrt(err / len(X))


# ---------------------------------------------------------------- main
def main():
    rng = random.Random(SEED)
    n, cols, order = load(DATA)
    print(f"Loaded {n} players, {len(order)} free columns.")

    gk_cols = [c for c in GKCOLS if c in cols]
    def is_gk(i):
        if not gk_cols:
            return False
        g = mean([cols[c][i] for c in gk_cols])
        de = cols["Def Awareness"][i] if "Def Awareness" in cols else 50.0
        st = cols["Standing Tackle"][i] if "Standing Tackle" in cols else 50.0
        return g >= 55 and max(de, st) <= 30
    gks = [i for i in range(n) if is_gk(i)]
    outf = [i for i in range(n) if not is_gk(i)]
    print(f"Goalkeepers spotted from free columns: {len(gks)}; outfield players: {len(outf)}.")

    # candidate columns: outfield stats (GK skills say nothing about outfield ratings)
    feats = [c for c in order if c not in gk_cols]

    # quality heuristic (free): top-3 face stats + half of Reactions
    face = [c for c in FACE if c in cols]
    def q(i):
        six = sorted((cols[c][i] for c in face), reverse=True)
        return sum(six[:3]) / 3 + 0.5 * cols.get("Reactions", [0.0] * n)[i]
    ordered = sorted(outf, key=q)
    bands = 10
    per = BUDGET // bands
    labels = {}
    for b in range(bands):
        band = ordered[b * len(ordered) // bands:(b + 1) * len(ordered) // bands]
        for i in rng.sample(band, min(per, len(band))):
            if i in labels:
                continue
            try:
                labels[i] = float(label(i)["OVR+"])
            except BudgetSpent:
                break
    L = sorted(labels)
    y = [labels[i] for i in L]
    print(f"Labelled {len(L)} outfield players (spent={spent()}), stratified by quality.")
    print(f"OVR among labelled: min {min(y):.0f}, median {sorted(y)[len(y)//2]:.0f}, max {max(y):.0f}")

    # low-rated group = bottom third by true OVR
    cut = sorted(y)[len(y) // 3]
    low = [i for i in L if labels[i] <= cut]
    rest = [i for i in L if labels[i] > cut]
    print(f"Low-rated group: OVR <= {cut:.0f} ({len(low)} players); rest: {len(rest)} players.")

    rows = []
    for c in feats:
        sd = std([cols[c][i] for i in outf]) or 1.0
        gap = (mean([cols[c][i] for i in rest]) - mean([cols[c][i] for i in low])) / sd
        rho = spearman([cols[c][i] for i in L], y)
        rows.append((c, gap, rho, gap * max(rho, 0.0)))

    # ridge cross-check: OVR points lost by the low group per column
    sds = {c: (std([cols[c][i] for i in outf]) or 1.0) for c in feats}
    mus = {c: mean([cols[c][i] for i in outf]) for c in feats}
    X = [[(cols[c][i] - mus[c]) / sds[c] for c in feats] for i in L]
    best = (None, float("inf"))
    for lam in (3.0, 10.0, 30.0, 100.0):
        e = loo_rmse(X, y, lam)
        if e < best[1]:
            best = (lam, e)
    w, _, _ = ridge_weights(X, y, best[0])
    print(f"Ridge cross-check: lambda={best[0]}, LOO RMSE={best[1]:.2f} OVR points.")
    cost = {c: w[j] * rows[j][1] for j, c in enumerate(feats)}

    rows.sort(key=lambda r: -r[3])
    print(f"\n{'column':<20} {'gap(sd)':>8} {'rho':>6} {'blame':>7} {'ridge pts':>10}")
    for c, gap, rho, bl in rows[:12]:
        print(f"{c:<20} {gap:>8.2f} {rho:>+6.2f} {bl:>7.2f} {cost[c]:>10.2f}")

    top = [r[0] for r in rows[:3]]
    print("\nAnswer: low-rated outfield players mainly fall short on "
          f"{top[0]}, {top[1]} and {top[2]}. These are the stats where weak players")
    print("lag furthest behind the rest, and they rise most steadily with rating.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
