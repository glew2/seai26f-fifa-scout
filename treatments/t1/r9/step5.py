"""step5.py - Why are the low-rated players low-rated?

Approach (standard library only):
1. Read the free columns (everything except OVR+ and Age-) for all 1,000 players
   and standardize them.
2. Spend the 50 labels evenly across a skill-heuristic ranking. The labelled
   players then cover the whole range from weakest to strongest, including the
   low end we want to explain.
3. Fit a ridge model of OVR+ on the free stats. The penalty is chosen by 5-fold
   cross-validation. Use the model to predict OVR+ for all 1,000 players.
   The "low-rated" group is the bottom 25% of predicted OVR, with the labelled
   low players shown as a check.
4. Blame each stat. Multiply how far the low group falls below everyone else
   (gap in pool standard deviations, free to measure on all 1,000 players) by
   how strongly that stat tracks OVR (Spearman correlation on the labelled
   players). A stat is blamed only if the low group is behind on it and it
   matters for rating. A ridge-based deficit attribution is printed alongside
   as a cross-check.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
LOW_FRAC = 0.25
LAMBDAS = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
random.seed(5)


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def mean_sd(v):
    m = sum(v) / len(v)
    s = math.sqrt(sum((a - m) ** 2 for a in v) / max(len(v) - 1, 1))
    return m, (s if s > 1e-9 else 1.0)


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            continue
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        for k in range(c, n + 1):
            M[c][k] /= piv
        for r in range(n):
            if r != c and M[r][c] != 0.0:
                f = M[r][c]
                Mr, Mc = M[r], M[c]
                for k in range(c, n + 1):
                    Mr[k] -= f * Mc[k]
    return [M[i][n] for i in range(n)]


def ridge_fit(X, y, lam):
    n, d = len(X), len(X[0])
    xm = [sum(r[j] for r in X) / n for j in range(d)]
    ym = sum(y) / n
    Xc = [[r[j] - xm[j] for j in range(d)] for r in X]
    yc = [v - ym for v in y]
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for r, t in zip(Xc, yc):
        for i in range(d):
            ri = r[i]
            if ri == 0.0:
                continue
            Ai = A[i]
            for j in range(d):
                Ai[j] += ri * r[j]
            b[i] += ri * t
    for i in range(d):
        A[i][i] += lam
    w = solve(A, b)
    w0 = ym - sum(w[j] * xm[j] for j in range(d))
    return w0, w


def predict(model, x):
    w0, w = model
    return w0 + sum(a * b for a, b in zip(w, x))


def cv_rmse(X, y, lam, folds):
    err, cnt = 0.0, 0
    for f in folds:
        fs = set(f)
        Xt = [X[k] for k in range(len(X)) if k not in fs]
        yt = [y[k] for k in range(len(X)) if k not in fs]
        m = ridge_fit(Xt, yt, lam)
        for k in f:
            err += (predict(m, X[k]) - y[k]) ** 2
            cnt += 1
    return math.sqrt(err / max(cnt, 1))


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def pearson(x, y):
    n = len(x)
    if n < 3:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def main():
    with open(PATH, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]
    idx = {h: k for k, h in enumerate(header)}
    col = {h: j for j, h in enumerate(free)}
    d = len(free)
    raw = [[to_float(r[idx[h]]) if idx[h] < len(r) else None for h in free] for r in rows]
    for j in range(d):
        vals = [x[j] for x in raw if x[j] is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for x in raw:
            if x[j] is None:
                x[j] = m
    n = len(raw)
    print(f"Loaded {n} players with {d} free columns.")

    mu, sd = [], []
    for j in range(d):
        m, s = mean_sd([r[j] for r in raw])
        mu.append(m)
        sd.append(s)
    Z = [[(r[j] - mu[j]) / sd[j] for j in range(d)] for r in raw]

    # ---- heuristic ranking, label evenly spaced along it
    face = [c for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if c in col]
    gkc = [c for c in free if c.startswith("GK ")]
    prior = []
    for r in raw:
        out = sum(r[col[c]] for c in face) / len(face) if face else 0.0
        gk = sum(r[col[c]] for c in gkc) / len(gkc) if gkc else 0.0
        react = r[col["Reactions"]] if "Reactions" in col else out
        prior.append(0.7 * max(out, gk) + 0.3 * react)
    order = sorted(range(n), key=lambda i: prior[i])
    k = min(BUDGET, n)
    chosen = []
    for t in range(k):
        i = order[int(round(t * (n - 1) / max(k - 1, 1)))]
        if i not in chosen:
            chosen.append(i)

    ovr = {}
    for i in chosen:
        if spent() >= BUDGET:
            break
        try:
            lab = label(i)
        except BudgetSpent:
            break
        v = to_float(lab.get("OVR+"))
        if v is not None:
            ovr[i] = v
    print(f"Labels used: {spent()} / {BUDGET}")

    ids = list(ovr)
    y = [ovr[i] for i in ids]
    X = [Z[i] for i in ids]

    # ---- ridge model with 5-fold CV for the penalty
    perm = list(range(len(ids)))
    random.shuffle(perm)
    folds = [perm[f::5] for f in range(5)]
    best = None
    for lam in LAMBDAS:
        e = cv_rmse(X, y, lam, folds)
        if best is None or e < best[0]:
            best = (e, lam)
    _, ysd = mean_sd(y)
    print(f"OVR model: lambda={best[1]}, 5-fold CV RMSE={best[0]:.2f} (label sd {ysd:.2f})")
    model = ridge_fit(X, y, best[1])
    pred = [predict(model, z) for z in Z]

    # ---- low-rated group (bottom quarter of predicted OVR)
    cut = sorted(pred)[int(LOW_FRAC * (n - 1))]
    low = [i for i in range(n) if pred[i] <= cut]
    rest = [i for i in range(n) if pred[i] > cut]
    lab_cut = sorted(y)[int(LOW_FRAC * (len(y) - 1))]
    lab_low = [i for i in ids if ovr[i] <= lab_cut]
    print(f"Low-rated group: {len(low)} players with predicted OVR <= {cut:.1f}; "
          f"{len(lab_low)} labelled players with OVR <= {lab_cut:.1f} "
          f"(their mean OVR {sum(ovr[i] for i in lab_low) / max(len(lab_low), 1):.1f} "
          f"vs overall {sum(y) / len(y):.1f}).")

    # ---- blame per stat
    w = model[1]
    rows_out = []
    for j, h in enumerate(free):
        gap = (sum(Z[i][j] for i in low) / len(low)) - (sum(Z[i][j] for i in rest) / max(len(rest), 1))
        lab_gap = ((sum(Z[i][j] for i in lab_low) / max(len(lab_low), 1))
                   - (sum(Z[i][j] for i in ids) / len(ids)))
        rho = spearman([Z[i][j] for i in ids], y)
        blame = max(0.0, -gap) * max(0.0, rho)
        ridge_def = w[j] * (sum(Z[i][j] for i in low) / len(low)
                            - sum(Z[i][j] for i in range(n)) / n)
        rows_out.append((blame, h, gap, lab_gap, rho, ridge_def))
    rows_out.sort(key=lambda t: -t[0])

    print(f"\n{'stat':>20} {'gap(sd)':>8} {'labGap':>7} {'rho':>6} {'ridgeDef':>9} {'blame':>7}")
    for blame, h, gap, lab_gap, rho, rd in rows_out[:12]:
        print(f"{h:>20} {gap:>8.2f} {lab_gap:>7.2f} {rho:>6.2f} {rd:>9.2f} {blame:>7.3f}")

    top3 = [t[1] for t in rows_out[:3]]
    print("\nLow-rated players are mainly held back by weak "
          + ", ".join(top3)
          + ": they sit well below the rest of the pool on these stats, and these "
            "stats track OVR most closely among labelled players.")
    print(json.dumps({"stats": top3}))


if __name__ == "__main__":
    main()
