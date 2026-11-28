"""step5.py - "Why are the low-rated players low-rated?"

Approach (at most 50 labels):
1. Label 50 players spread evenly across a free-column quality heuristic, so
   both low and high ratings are well covered.
2. Fit a ridge regression of OVR+ on all standardised free columns. The penalty
   is chosen by exact leave-one-out error, using the kernel form because there
   are fewer labels than columns.
3. Define the "low-rated" group as the bottom 25% of all 1,000 players by
   predicted OVR. For a cross-check, also look at the labelled players in the
   bottom quarter of the real OVR.
4. Blame for column j = w_j * (mean z_j in the low group - mean z_j overall).
   This is how many OVR points that column costs the low group on average.
   The most negative values are the most to blame.
5. For context, also report the raw z-gap and the univariate correlation of each
   column with OVR among the labelled players.
"""
import csv
import json
import math
import os
import sys

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
LOW_Q = 0.25


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load():
    with open(DATA, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = [row for row in r if row]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    feats = [h for h in header if h not in goals]
    idx = {h: i for i, h in enumerate(header)}
    X = [[to_float(row[idx[h]]) if idx[h] < len(row) else None for h in feats]
         for row in rows]
    for j in range(len(feats)):
        vals = [x[j] for x in X if x[j] is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for x in X:
            if x[j] is None:
                x[j] = m
    return feats, X


def heuristic(feats, x):
    fi = {h: i for i, h in enumerate(feats)}
    main = sorted(x[fi[h]] for h in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY") if h in fi)
    gk = [x[fi[h]] for h in feats if h.startswith("GK")]
    out = sum(main[-4:]) / len(main[-4:]) if main else 0.0
    g = sum(gk) / len(gk) if gk else 0.0
    return max(out, g)


def dot(a, b):
    return sum(p * q for p, q in zip(a, b))


def invert(A):
    n = len(A)
    M = [A[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        if abs(piv) < 1e-12:
            piv = 1e-12
        inv = 1.0 / piv
        M[c] = [v * inv for v in M[c]]
        for r in range(n):
            if r != c:
                f = M[r][c]
                if f:
                    Mr, Mc = M[r], M[c]
                    for k in range(2 * n):
                        Mr[k] -= f * Mc[k]
    return [row[n:] for row in M]


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else 0.0


def main():
    feats, X = load()
    n, d = len(X), len(feats)
    mu = [sum(x[j] for x in X) / n for j in range(d)]
    sd = [math.sqrt(sum((x[j] - mu[j]) ** 2 for x in X) / n) or 1.0 for j in range(d)]
    Z = [[(x[j] - mu[j]) / sd[j] for j in range(d)] for x in X]

    # 1. label players spread evenly across the heuristic
    h = [heuristic(feats, x) for x in X]
    order = sorted(range(n), key=lambda i: h[i])
    chosen = []
    for k in range(BUDGET):
        i = order[int(round(k * (n - 1) / (BUDGET - 1)))]
        if i not in chosen:
            chosen.append(i)
    labels = {}
    for i in chosen:
        if spent() >= BUDGET:
            break
        try:
            lab = label(i)
        except BudgetSpent:
            break
        o = to_float(lab.get("OVR+"))
        if o is not None:
            labels[i] = o

    ids = list(labels)
    Zt = [Z[i] for i in ids]
    y = [labels[i] for i in ids]
    m = len(ids)
    ym = sum(y) / m
    yc = [t - ym for t in y]

    # 2. ridge regression in kernel form, penalty chosen by LOO
    G = [[dot(Zt[i], Zt[j]) for j in range(m)] for i in range(m)]
    best = None
    for lam in (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0):
        K = [[G[i][j] + (lam if i == j else 0.0) for j in range(m)] for i in range(m)]
        Kinv = invert(K)
        alpha = [dot(Kinv[i], yc) for i in range(m)]
        loo = sum((alpha[i] / Kinv[i][i]) ** 2 for i in range(m)) / m
        if best is None or loo < best[0]:
            best = (loo, lam, alpha)
    loo, lam, alpha = best
    w = [sum(alpha[k] * Zt[k][j] for k in range(m)) for j in range(d)]

    # 3. low group = bottom 25% by predicted OVR, over all players
    pred = [ym + dot(w, z) for z in Z]
    porder = sorted(range(n), key=lambda i: pred[i])
    low = porder[:max(1, int(LOW_Q * n))]
    zlow = [sum(Z[i][j] for i in low) / len(low) for j in range(d)]  # overall mean z = 0
    blame = [w[j] * zlow[j] for j in range(d)]

    # cross-check with the real labelled low players
    ycut = sorted(y)[max(0, int(LOW_Q * m) - 1)]
    lab_low = [i for i in ids if labels[i] <= ycut]
    zl2 = [sum(Z[i][j] for i in lab_low) / len(lab_low) - sum(Z[i][j] for i in ids) / m
           for j in range(d)]
    blame2 = [w[j] * zl2[j] for j in range(d)]
    corr = [pearson([Z[i][j] for i in ids], y) for j in range(d)]

    rank = sorted(range(d), key=lambda j: blame[j])
    print(f"Labelled {spent()} players (budget {BUDGET}); OVR range {min(y):.0f}-{max(y):.0f}.")
    print(f"Ridge model on {d} free columns: lambda={lam}, LOO RMSE={math.sqrt(loo):.2f}")
    print(f"Low-rated group: bottom {int(LOW_Q * 100)}% by predicted OVR "
          f"({len(low)} players, mean pred OVR "
          f"{sum(pred[i] for i in low) / len(low):.1f} vs {sum(pred) / n:.1f} overall).")
    print(f"Cross-check group: {len(lab_low)} labelled players with OVR <= {ycut:.0f}.")
    print()
    print("Blame = OVR points lost vs an average player (weight x z-gap); most negative = most to blame")
    print(f"{'column':<20} {'blame':>7} {'z-gap':>7} {'weight':>7} {'labelled-low':>13} {'corr':>6}")
    for j in rank[:12]:
        print(f"{feats[j]:<20} {blame[j]:>7.2f} {zlow[j]:>7.2f} {w[j]:>7.2f} "
              f"{blame2[j]:>13.2f} {corr[j]:>6.2f}")
    top = [feats[j] for j in rank[:3]]
    print()
    print("Answer: low-rated players are low-rated mainly because of weak "
          + ", ".join(top) + ".")
    sys.stdout.flush()
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
