"""step7.py - "Show me the best trade-offs between how good a player is and how young he is".

Answer: the Pareto front of (OVR+ high, Age- low). A player is on the front if no
other player is at least as good AND at least as young, and strictly better in one.

Approach (at most 50 labels):
1. Seed 20 labels: 10 spread across a free-column quality heuristic (denser near
   the top), 10 by farthest-first traversal in standardised feature space.
2. Active rounds of 6 labels:
   - fit kernel ridge models for OVR+ and Age- (kernel and penalty picked by
     leave-one-out error),
   - for every unlabelled player, form an optimistic point
     (pred OVR + rmse_OVR, pred Age - rmse_Age),
   - greedily pick the players whose optimistic point adds the most hypervolume
     to the current labelled front. Each pick is added to the front before the
     next pick, so one batch does not crowd a single spot.
3. Report the Pareto front among labelled players, using true labels only.
"""
import csv
import json
import math
import os
import sys

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED_HEUR = 10
SEED_FF = 10
ROUND_N = 6
BETA = 1.0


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


def pareto(points):
    """points: dict id -> (ovr, age). Returns ids not dominated (max ovr, min age)."""
    front = []
    for i, (o, a) in points.items():
        dom = False
        for j, (o2, a2) in points.items():
            if j != i and o2 >= o and a2 <= a and (o2 > o or a2 < a):
                dom = True
                break
        if not dom:
            front.append(i)
    return front


def hypervolume(pts, ref):
    """2D HV for maximise o, minimise a; ref = (o_ref, a_ref) worst corner."""
    ro, ra = ref
    P = sorted((a, o) for o, a in pts if o > ro and a < ra)
    hv, best_o = 0.0, ro
    for k, (a, o) in enumerate(P):
        if o > best_o:
            best_o = o
        a_next = P[k + 1][0] if k + 1 < len(P) else ra
        hv += (a_next - a) * (best_o - ro)
    return hv


def main():
    feats, Xraw = load()
    X = [engineer(feats, x) for x in Xraw]
    N, d = len(X), len(X[0])
    mu = [sum(x[j] for x in X) / N for j in range(d)]
    sd = [math.sqrt(sum((x[j] - mu[j]) ** 2 for x in X) / N) or 1.0 for j in range(d)]
    Z = [[(x[j] - mu[j]) / sd[j] for j in range(d)] for x in X]

    labels = {}
    DOT, SQ = {}, {}

    def cache(c):
        if c not in DOT:
            zc = Z[c]
            DOT[c] = [dot(zc, z) for z in Z]
            SQ[c] = [sqdist(zc, z) for z in Z]

    def buy(i):
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            lab = label(i)
        except BudgetSpent:
            return False
        o, a = to_float(lab.get("OVR+")), to_float(lab.get("Age-"))
        if o is not None and a is not None:
            labels[i] = (o, a)
            cache(i)
        return True

    # ---- 1. seed ----
    hcol = d - 1
    order = sorted(range(N), key=lambda i: -X[i][hcol])
    chosen = []
    for k in range(SEED_HEUR):
        q = (k / (SEED_HEUR - 1)) ** 1.5
        i = order[min(N - 1, int(q * (N - 1)))]
        if i not in chosen:
            chosen.append(i)
    mind = [min(sqdist(Z[i], Z[c]) for c in chosen) for i in range(N)]
    while len(chosen) < SEED_HEUR + SEED_FF:
        i = max(range(N), key=lambda t: mind[t])
        if mind[i] <= 0:
            break
        chosen.append(i)
        for t in range(N):
            dd = sqdist(Z[t], Z[i])
            if dd < mind[t]:
                mind[t] = dd
    for i in chosen:
        if not buy(i):
            break

    # ---- model ----
    def fit_predict(ids, y):
        n = len(ids)
        ym = sum(y) / n
        yc = [t - ym for t in y]
        lin = [[DOT[ids[i]][ids[j]] + 1.0 for j in range(n)] for i in range(n)]
        sq = [[SQ[ids[i]][ids[j]] for j in range(n)] for i in range(n)]
        configs = [("lin", None), ("rbf", 1.0 / d), ("mix", 0.3 / d), ("mix", 1.0 / d)]
        best = None
        for kind, g in configs:
            if kind == "lin":
                K0 = lin
            elif kind == "rbf":
                K0 = [[math.exp(-g * sq[i][j]) for j in range(n)] for i in range(n)]
            else:
                K0 = [[lin[i][j] + 25.0 * math.exp(-g * sq[i][j]) for j in range(n)]
                      for i in range(n)]
            for lam in (0.1, 1.0, 10.0, 100.0):
                K = [[K0[i][j] + (lam if i == j else 0.0) for j in range(n)] for i in range(n)]
                Kinv = invert(K)
                alpha = [dot(Kinv[i], yc) for i in range(n)]
                loo = sum((alpha[i] / Kinv[i][i]) ** 2 for i in range(n)) / n
                if best is None or loo < best[0]:
                    best = (loo, kind, g, lam, alpha)
        loo, kind, g, lam, alpha = best
        lo, hi = min(y), max(y)
        span = hi - lo
        preds = []
        for t in range(N):
            p = ym
            for a_, c in zip(alpha, ids):
                if kind == "lin":
                    kv = DOT[c][t] + 1.0
                elif kind == "rbf":
                    kv = math.exp(-g * SQ[c][t])
                else:
                    kv = DOT[c][t] + 1.0 + 25.0 * math.exp(-g * SQ[c][t])
                p += a_ * kv
            preds.append(max(lo - 0.25 * span, min(hi + 0.25 * span, p)))
        return preds, (kind, g, lam, math.sqrt(loo))

    # ---- 2. active rounds ----
    info_o = info_a = None
    rnd = 0
    while spent() < BUDGET:
        rnd += 1
        ids = list(labels)
        po, info_o = fit_predict(ids, [labels[i][0] for i in ids])
        pa, info_a = fit_predict(ids, [labels[i][1] for i in ids])
        ro_, ra_ = info_o[3], info_a[3]
        all_o = [labels[i][0] for i in ids] + po
        all_a = [labels[i][1] for i in ids] + pa
        ref = (min(all_o) - 1.0, max(all_a) + 1.0)
        cur = [labels[i] for i in pareto(labels)]
        k = min(ROUND_N, BUDGET - spent())
        bought = 0
        picked = set()
        for _ in range(k):
            base = hypervolume(cur, ref)
            best = None
            for t in range(N):
                if t in labels or t in picked:
                    continue
                pt = (po[t] + BETA * ro_, pa[t] - BETA * ra_)
                gain = hypervolume(cur + [pt], ref) - base
                # tie-break: closeness to the front in standardised predicted space
                key = (gain, po[t] / max(ro_, 1e-9) - pa[t] / max(ra_, 1e-9))
                if best is None or key > best[0]:
                    best = (key, t, pt)
            if best is None:
                break
            _, t, pt = best
            picked.add(t)
            cur.append(pt)
            if not buy(t):
                break
            bought += 1
        print(f"Round {rnd}: bought {bought}, total labelled {spent()}; "
              f"OVR RMSE {ro_:.2f}, Age RMSE {ra_:.2f}")
        if bought == 0:
            break

    # ---- 3. Pareto front among labelled (true labels) ----
    front = pareto(labels)
    front.sort(key=lambda i: (labels[i][1], -labels[i][0]))
    print()
    print(f"Labelled {spent()} players (budget {BUDGET}).")
    if info_o:
        print(f"OVR model: kernel={info_o[0]} lambda={info_o[2]} LOO RMSE={info_o[3]:.2f}")
        print(f"Age model: kernel={info_a[0]} lambda={info_a[2]} LOO RMSE={info_a[3]:.2f}")
    print()
    print("Best trade-offs (Pareto front: nobody labelled is both better and younger):")
    print(f"{'row':>5} {'Age':>5} {'OVR':>6}")
    for i in front:
        o, a = labels[i]
        print(f"{i:>5} {a:>5.0f} {o:>6.1f}")
    print()
    print("Read top to bottom: each older player on the list is rated higher than every "
          "younger one above him.")
    sys.stdout.flush()
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
