"""step4.py - "As new scouting reports come in one at a time, tell me right away
if each player is worth a closer look".

Approach (at most 50 labels, all bought BEFORE the stream starts):
1. Label 50 players from scout1000.csv:
   - 25 spread across a free-column quality heuristic (denser near the top,
     where the "worth a look" decisions are made),
   - 25 by farthest-first traversal in standardised feature space for coverage.
2. Fit kernel ridge models (linear / RBF / mix, chosen by leave-one-out error)
   for OVR+ and Age-.
3. Build a fixed decision rule from scout1000 only. Each player gets
   score = z(pred OVR) - z(pred Age), with z computed over the predictions for
   all 1,000 scout1000 players. The threshold is the 90th percentile of those
   scores, so roughly the top 10% "good and young" profiles get flagged.
4. Stream stream_reports.csv one row at a time in file order. Each report is
   standardised and imputed with scout1000 statistics only. It is scored and
   flagged immediately. No later report influences an earlier decision.
"""
import csv
import json
import math
import os
import sys

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
BUDGET = 50
STRAT_N = 25
FLAG_QUANTILE = 0.90


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = [row for row in r if row]
    return header, rows


def row_vec(idx, row, feats):
    return [to_float(row[idx[h]]) if h in idx and idx[h] < len(row) else None
            for h in feats]


def engineer(feats, x):
    fi = {h: i for i, h in enumerate(feats)}
    main = sorted(x[fi[h]] for h in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY") if h in fi)
    gk = [x[fi[h]] for h in feats if h.startswith("GK")]
    top4 = sum(main[-4:]) / max(1, len(main[-4:])) if main else 0.0
    top3 = sum(main[-3:]) / max(1, len(main[-3:])) if main else 0.0
    gkm = sum(gk) / len(gk) if gk else 0.0
    return x + [top4, top3, gkm, max(top4, gkm)]


def dot(a, b):
    return sum(p * q for p, q in zip(a, b))


def sqdist(a, b):
    return sum((p - q) ** 2 for p, q in zip(a, b))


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


def fit_best(Zt, y):
    n, d = len(Zt), len(Zt[0])
    ym = sum(y) / n
    yc = [t - ym for t in y]
    lin = [[dot(Zt[i], Zt[j]) + 1.0 for j in range(n)] for i in range(n)]
    sq = [[sqdist(Zt[i], Zt[j]) for j in range(n)] for i in range(n)]
    best = None
    configs = [("lin", None)]
    for g in (0.1 / d, 0.3 / d, 1.0 / d, 3.0 / d):
        configs += [("rbf", g), ("mix", g)]
    for kind, g in configs:
        if kind == "lin":
            K0 = lin
        elif kind == "rbf":
            K0 = [[math.exp(-g * sq[i][j]) for j in range(n)] for i in range(n)]
        else:
            K0 = [[lin[i][j] + 25.0 * math.exp(-g * sq[i][j]) for j in range(n)]
                  for i in range(n)]
        for lam in (0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
            K = [[K0[i][j] + (lam if i == j else 0.0) for j in range(n)] for i in range(n)]
            Kinv = invert(K)
            alpha = [dot(Kinv[i], yc) for i in range(n)]
            loo = sum((alpha[i] / Kinv[i][i]) ** 2 for i in range(n)) / n
            if best is None or loo < best[0]:
                best = (loo, kind, g, lam, alpha)
    loo, kind, g, lam, alpha = best
    if kind == "lin":
        kern = lambda a, b: dot(a, b) + 1.0
    elif kind == "rbf":
        kern = lambda a, b: math.exp(-g * sqdist(a, b))
    else:
        kern = lambda a, b: dot(a, b) + 1.0 + 25.0 * math.exp(-g * sqdist(a, b))
    lo, hi = min(y), max(y)
    span = hi - lo

    def predict(z):
        p = ym + sum(a * kern(zt, z) for a, zt in zip(alpha, Zt))
        return max(lo - 0.25 * span, min(hi + 0.25 * span, p))

    return predict, (kind, g, lam, math.sqrt(loo))


def main():
    t_header, t_rows = read(DATA)
    goals = [h for h in t_header if h.endswith("+") or h.endswith("-")]
    feats = [h for h in t_header if h not in goals]
    tidx = {h: i for i, h in enumerate(t_header)}
    X = [row_vec(tidx, r, feats) for r in t_rows]
    d0 = len(feats)
    means = []
    for j in range(d0):
        vals = [x[j] for x in X if x[j] is not None]
        means.append(sum(vals) / len(vals) if vals else 0.0)

    def prep(x):
        x = [means[j] if x[j] is None else x[j] for j in range(d0)]
        return engineer(feats, x)

    X = [prep(x) for x in X]
    n, d = len(X), len(X[0])
    mu = [sum(x[j] for x in X) / n for j in range(d)]
    sd = [math.sqrt(sum((x[j] - mu[j]) ** 2 for x in X) / n) or 1.0 for j in range(d)]

    def std(x):
        return [(x[j] - mu[j]) / sd[j] for j in range(d)]

    Z = [std(x) for x in X]

    # ---- 1. choose and buy labels ----
    hcol = d - 1
    order = sorted(range(n), key=lambda i: -X[i][hcol])
    chosen = []
    for k in range(STRAT_N):
        q = (k / (STRAT_N - 1)) ** 1.5
        i = order[min(n - 1, int(q * (n - 1)))]
        if i not in chosen:
            chosen.append(i)
    mind = [min(sqdist(Z[i], Z[c]) for c in chosen) for i in range(n)]
    while len(chosen) < BUDGET:
        i = max(range(n), key=lambda t: mind[t])
        if mind[i] <= 0:
            break
        chosen.append(i)
        for t in range(n):
            dd = sqdist(Z[t], Z[i])
            if dd < mind[t]:
                mind[t] = dd

    labels = {}
    for i in chosen:
        if spent() >= BUDGET:
            break
        try:
            lab = label(i)
        except BudgetSpent:
            break
        o, a = to_float(lab.get("OVR+")), to_float(lab.get("Age-"))
        if o is not None and a is not None:
            labels[i] = (o, a)

    ids = list(labels)
    Zt = [Z[i] for i in ids]
    pred_o, info_o = fit_best(Zt, [labels[i][0] for i in ids])
    pred_a, info_a = fit_best(Zt, [labels[i][1] for i in ids])

    # ---- 2. fixed decision rule from scout1000 predictions ----
    po_all = [pred_o(z) for z in Z]
    pa_all = [pred_a(z) for z in Z]

    def msd(v):
        m = sum(v) / len(v)
        return m, math.sqrt(sum((t - m) ** 2 for t in v) / len(v)) or 1.0

    mo, so = msd(po_all)
    ma, sa = msd(pa_all)
    scores = sorted((o - mo) / so - (a - ma) / sa for o, a in zip(po_all, pa_all))
    thr = scores[min(n - 1, int(FLAG_QUANTILE * n))]

    print(f"Labelled {spent()} players (budget {BUDGET}).")
    print(f"OVR model: kernel={info_o[0]} gamma={info_o[1]} lambda={info_o[2]} "
          f"LOO RMSE={info_o[3]:.2f}")
    print(f"Age model: kernel={info_a[0]} gamma={info_a[1]} lambda={info_a[2]} "
          f"LOO RMSE={info_a[3]:.2f}")
    print(f"Flag rule: z(predOVR) - z(predAge) >= {thr:.2f} "
          f"(top {100 * (1 - FLAG_QUANTILE):.0f}% of scout1000)")
    print()

    # ---- 3. stream, deciding one report at a time ----
    s_header, s_rows = read(STREAM)
    sidx = {h: i for i, h in enumerate(s_header)}
    flagged = []
    print(f"{'row':>4} {'predOVR':>8} {'predAge':>8} {'score':>7}  decision")
    for r, row in enumerate(s_rows):
        z = std(prep(row_vec(sidx, row, feats)))
        o, a = pred_o(z), pred_a(z)
        s = (o - mo) / so - (a - ma) / sa
        flag = s >= thr
        if flag:
            flagged.append(r)
        print(f"{r:>4} {o:>8.1f} {a:>8.1f} {s:>7.2f}  {'LOOK CLOSER' if flag else '-'}")
    print()
    print(f"Flagged {len(flagged)} of {len(s_rows)} reports.")
    sys.stdout.flush()
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
