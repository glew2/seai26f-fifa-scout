"""step8.py - Which one stat should each youngster work on to raise his rating the most?

"This youngster" = scout1000.csv rows 8, 263, 311, 398, 433, 443, 466, 477, 501, 899.

Approach (standard library only):
1. Read the free columns for all 1,000 players. The trainable stats are the
   detailed attributes. The six face stats (PAC..PHY) are left out because they
   are built from the detailed ones. Weak foot and Skill moves are left out too.
   Goalkeeper stats are candidates only for goalkeepers, and outfield stats only
   for outfield players.
2. Spend the 50 labels where they inform these 10 players:
   - the 10 youngsters themselves;
   - 40 players with the most similar stat profile, filled round-robin across
     the youngsters. The profile is the stat shape (each stat minus the
     player's own mean), so players in similar positions are grouped together.
3. For each youngster, fit a locally weighted ridge regression of OVR+ on the
   raw detailed stats. Similar players weigh more, using a Gaussian kernel on
   profile distance. The ridge penalty is chosen by weighted 5-fold CV. Each
   coefficient is then the OVR points gained per extra stat point for this
   kind of player.
4. Expected gain from working on a stat = max(coef, 0) * min(10, 99 - current
   value): a realistic +10 training push, capped by headroom. Advise the stat
   with the largest expected gain.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 10.0
CAP = 99.0
LAMBDAS = [30.0, 100.0, 300.0, 1000.0, 3000.0]
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
NON_TRAINABLE = set(FACE + ["Weak foot", "Skill moves"])
random.seed(8)


# ---------------------------------------------------------------- utils
def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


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


def wridge_fit(X, y, w, lam):
    """Weighted ridge regression with an unpenalized intercept."""
    d = len(X[0])
    sw = sum(w)
    xm = [sum(wi * r[j] for wi, r in zip(w, X)) / sw for j in range(d)]
    ym = sum(wi * t for wi, t in zip(w, y)) / sw
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for r, t, wi in zip(X, y, w):
        rc = [r[j] - xm[j] for j in range(d)]
        tc = t - ym
        for i in range(d):
            ri = wi * rc[i]
            if ri == 0.0:
                continue
            Ai = A[i]
            for j in range(d):
                Ai[j] += ri * rc[j]
            b[i] += ri * tc
    for i in range(d):
        A[i][i] += lam
    coef = solve(A, b)
    w0 = ym - sum(coef[j] * xm[j] for j in range(d))
    return w0, coef


def predict(model, x):
    w0, c = model
    return w0 + sum(a * b for a, b in zip(c, x))


def wcv_rmse(X, y, w, lam, folds):
    err, tot = 0.0, 0.0
    for f in folds:
        fs = set(f)
        tr = [k for k in range(len(X)) if k not in fs]
        if len(tr) < 3:
            continue
        m = wridge_fit([X[k] for k in tr], [y[k] for k in tr], [w[k] for k in tr], lam)
        for k in f:
            err += w[k] * (predict(m, X[k]) - y[k]) ** 2
            tot += w[k]
    return math.sqrt(err / tot) if tot > 0 else float("inf")


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# ---------------------------------------------------------------- main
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

    youngsters = [y for y in YOUNGSTERS if 0 <= y < n]
    face = [c for c in FACE if c in col]
    gkc = [c for c in free if c.startswith("GK ")]
    detail = [c for c in free if c not in NON_TRAINABLE]  # trainable stats (incl. GK)
    outfield_stats = [c for c in detail if c not in gkc]
    det_idx = [col[c] for c in detail]

    def is_gk(i):
        r = raw[i]
        out = sum(r[col[c]] for c in face) / len(face) if face else 0.0
        gk = sum(r[col[c]] for c in gkc) / len(gkc) if gkc else 0.0
        return gk > out

    # profile = stat shape (detailed stats minus the player's own mean)
    def profile(i):
        v = [raw[i][j] for j in det_idx]
        m = sum(v) / len(v)
        return [x - m for x in v]

    prof = [profile(i) for i in range(n)]

    # ---- choose labels: youngsters + nearest profile neighbours, round-robin
    chosen = list(dict.fromkeys(youngsters))
    neigh = {}
    for y in youngsters:
        neigh[y] = sorted((i for i in range(n) if i != y),
                          key=lambda i: dist(prof[i], prof[y]))
    ptr = {y: 0 for y in youngsters}
    cs = set(chosen)
    while len(chosen) < BUDGET and youngsters:
        progressed = False
        for y in youngsters:
            if len(chosen) >= BUDGET:
                break
            lst = neigh[y]
            while ptr[y] < len(lst) and lst[ptr[y]] in cs:
                ptr[y] += 1
            if ptr[y] < len(lst):
                i = lst[ptr[y]]
                chosen.append(i)
                cs.add(i)
                ptr[y] += 1
                progressed = True
        if not progressed:
            break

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
    yv = [ovr[i] for i in ids]
    perm = list(range(len(ids)))
    random.shuffle(perm)
    folds = [perm[f::5] for f in range(5)]

    advice = {}
    print()
    for y in youngsters:
        gk = is_gk(y)
        cand = [c for c in gkc] if gk else outfield_stats
        if gk and "Reactions" in col:
            cand = cand + ["Reactions"]
        cand_idx = [col[c] for c in cand]
        X = [[raw[i][j] for j in cand_idx] for i in ids]
        ds = [dist(prof[i], prof[y]) for i in ids]
        pos = sorted(x for x in ds if x > 0)
        h = pos[len(pos) // 2] if pos else 1.0
        w = [math.exp(-(dd / h) ** 2) + 0.02 for dd in ds]

        best = None
        for lam in LAMBDAS:
            e = wcv_rmse(X, yv, w, lam, folds)
            if best is None or e < best[0]:
                best = (e, lam)
        model = wridge_fit(X, yv, w, best[1])
        coefs = model[1]

        gains = []
        for c, j, b in zip(cand, cand_idx, coefs):
            cur = raw[y][j]
            room = max(0.0, min(STEP, CAP - cur))
            gains.append((max(b, 0.0) * room, c, b, cur))
        gains.sort(key=lambda t: -t[0])
        if gains[0][0] <= 0:  # fallback: biggest positive-ish coefficient
            gains.sort(key=lambda t: -t[2])
        pick = gains[0][1]
        advice[str(y)] = pick

        true_o = ovr.get(y)
        pred_o = predict(model, [raw[y][j] for j in cand_idx])
        tag = "GK" if gk else "outfield"
        o_str = f"{true_o:.0f}" if true_o is not None else "?"
        print(f"Row {y} ({tag}): OVR {o_str} (model {pred_o:.1f}), "
              f"lambda={best[1]}, weighted CV RMSE={best[0]:.2f}")
        for g, c, b, cur in gains[:3]:
            print(f"   {c:>20}: now {cur:5.1f}, {b:+.3f} OVR/pt, +{STEP:.0f} pts -> +{g:.2f} OVR")
        print(f"   -> work on {pick}")

    print("\nAdvice (one stat per youngster):")
    for k, v in advice.items():
        print(f"  row {k}: {v}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
