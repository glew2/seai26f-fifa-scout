"""step6.py - A simple rule of thumb for spotting a future star.

"Future star" follows step 1: a player who is unusually good for his age
(high OVR+, low Age-). The rule may only use free columns, so it can be
applied by hand to a new report.

Approach (standard library only):
1. Read the free columns for all 1,000 players and standardize them. Add a few
   engineered features (outfield face mean, GK mean, their max, GK flag,
   top-3 face mean) for modelling only. The rule itself uses raw columns.
2. Spend the 50 labels in two parts:
   - 25 strong players by a skill heuristic, spread out by farthest-point picks.
   - 25 farthest-point picks over the whole pool, so the age model sees variety.
3. Fit ridge models for OVR+ and Age-. The feature set and penalty are chosen
   by 5-fold cross-validation. Each player gets a star score
   z(OVR) - z(Age). Labelled players use their true values; the rest use the
   model's predictions. "Star" = top 10% star score with OVR above the median.
4. Search rules. Each condition is one raw free column compared with an integer
   threshold (decile cut points) using >= or <=. Rules have 1 to 3 conditions,
   each on a different column, and all must hold. Rules are scored by F0.5
   (precision weighted more than recall). The rule must match at least 10
   players. A longer rule must beat a shorter one by a margin.
5. Report how the chosen rule does on the whole pool and on the 50 labelled
   players, who have true labels.
"""
import csv
import json
import math
import os
import random
from itertools import combinations

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_STRONG = 25
STRONG_POOL = 150
STAR_FRAC = 0.10
MIN_SUPPORT = 10
BETA = 0.5
TOP_SINGLES = 40
LEN_PENALTY = 0.02
LAMBDAS = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
random.seed(6)


# ---------------------------------------------------------------- utils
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


def quantile(v, q):
    s = sorted(v)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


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
        tr = [k for k in range(len(X)) if k not in fs]
        m = ridge_fit([X[k] for k in tr], [y[k] for k in tr], lam)
        for k in f:
            err += (predict(m, X[k]) - y[k]) ** 2
            cnt += 1
    return math.sqrt(err / max(cnt, 1))


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def farthest_points(Z, candidates, start, k):
    chosen = list(start)
    dmin = {}
    for i in candidates:
        if i in chosen:
            continue
        dmin[i] = min((dist(Z[i], Z[c]) for c in chosen), default=float("inf"))
    picks = []
    while len(picks) < k and dmin:
        best = max(dmin, key=lambda i: dmin[i])
        picks.append(best)
        del dmin[best]
        for i in dmin:
            dd = dist(Z[i], Z[best])
            if dd < dmin[i]:
                dmin[i] = dd
    return picks


def popcount(x):
    return bin(x).count("1")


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

    face = [c for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if c in col]
    gkc = [c for c in free if c.startswith("GK ")]

    def engineered(r):
        out = sum(r[col[c]] for c in face) / len(face) if face else 0.0
        gk = sum(r[col[c]] for c in gkc) / len(gkc) if gkc else 0.0
        top = sorted((r[col[c]] for c in face), reverse=True)[:3] if face else [0.0]
        return [out, gk, max(out, gk), 1.0 if gk > out else 0.0, sum(top) / len(top)]

    full = [r + engineered(r) for r in raw]
    D = len(full[0])
    mu, sdv = [], []
    for j in range(D):
        m, s = mean_sd([r[j] for r in full])
        mu.append(m)
        sdv.append(s)
    Z = [[(r[j] - mu[j]) / sdv[j] for j in range(D)] for r in full]

    # ---- choose labels
    react = col.get("Reactions")
    prior = [0.7 * r[d + 2] + 0.3 * (r[react] if react is not None else r[d + 2])
             for r in full]
    order = sorted(range(n), key=lambda i: -prior[i])
    chosen = [order[0]]
    chosen += farthest_points(Z, order[:STRONG_POOL], chosen, N_STRONG - 1)
    chosen += farthest_points(Z, range(n), chosen, BUDGET - len(chosen))

    labelled = {}
    for i in chosen:
        if spent() >= BUDGET:
            break
        try:
            lab = label(i)
        except BudgetSpent:
            break
        o, a = to_float(lab.get("OVR+")), to_float(lab.get("Age-"))
        if o is not None and a is not None:
            labelled[i] = (o, a)
    print(f"Labels used: {spent()} / {BUDGET}")

    ids = list(labelled)
    yO = [labelled[i][0] for i in ids]
    yA = [labelled[i][1] for i in ids]

    # ---- models
    eng_idx = list(range(d, D))
    key_names = face + ["Reactions", "Composure", "Ball Control", "Acceleration",
                        "Sprint Speed", "Stamina", "Strength", "Agility",
                        "Skill moves", "Weak foot"]
    key_idx = sorted(set([col[c] for c in key_names if c in col] + eng_idx))
    sets = {"all": list(range(D)), "key": key_idx}
    perm = list(range(len(ids)))
    random.shuffle(perm)
    folds = [perm[f::5] for f in range(5)]

    def choose(y, tag):
        best = None
        for name, cols in sets.items():
            X = [[Z[i][j] for j in cols] for i in ids]
            for lam in LAMBDAS:
                e = cv_rmse(X, y, lam, folds)
                if best is None or e < best[0]:
                    best = (e, name, lam)
        e, name, lam = best
        cols = sets[name]
        model = ridge_fit([[Z[i][j] for j in cols] for i in ids], y, lam)
        _, ysd = mean_sd(y)
        print(f"{tag}: features={name}, lambda={lam}, 5-fold CV RMSE={e:.2f} "
              f"(label sd {ysd:.2f})")
        return cols, model

    colsO, mO = choose(yO, "OVR model")
    colsA, mA = choose(yA, "Age model")

    predO = [predict(mO, [z[j] for j in colsO]) for z in Z]
    predA = [predict(mA, [z[j] for j in colsA]) for z in Z]
    for i in ids:  # true values where we have them
        predO[i], predA[i] = labelled[i]
    oM, oS = mean_sd(predO)
    aM, aS = mean_sd(predA)
    score = [(predO[i] - oM) / oS - (predA[i] - aM) / aS for i in range(n)]
    s_cut = quantile(score, 1.0 - STAR_FRAC)
    o_med = quantile(predO, 0.5)
    star = [score[i] >= s_cut and predO[i] > o_med for i in range(n)]
    star_mask = 0
    for i in range(n):
        if star[i]:
            star_mask |= 1 << i
    n_star = popcount(star_mask)
    print(f"Star target: score >= {s_cut:.2f} and OVR > {o_med:.1f}: {n_star} players "
          f"({sum(1 for i in ids if star[i])} of them labelled).")

    # ---- candidate conditions
    def fbeta(mask):
        sup = popcount(mask)
        if sup < MIN_SUPPORT:
            return -1.0, 0.0, 0.0, sup
        tp = popcount(mask & star_mask)
        if tp == 0:
            return 0.0, 0.0, 0.0, sup
        p, r = tp / sup, tp / n_star
        b2 = BETA * BETA
        return (1 + b2) * p * r / (b2 * p + r), p, r, sup

    conds = []
    for j, h in enumerate(free):
        vals = [r[j] for r in raw]
        ths = sorted(set(int(round(quantile(vals, q / 20.0))) for q in range(2, 19)))
        for t in ths:
            for op in (">=", "<="):
                m = 0
                for i in range(n):
                    v = vals[i]
                    if (v >= t) if op == ">=" else (v <= t):
                        m |= 1 << i
                if m == 0 or popcount(m) == n:
                    continue
                conds.append((h, op, t, m))

    scored = sorted(conds, key=lambda c: -fbeta(c[3])[0])
    # keep the best few thresholds per column/op for the combinatorial search
    seen, top = {}, []
    for c in scored:
        key = (c[0], c[1])
        if seen.get(key, 0) >= 3:
            continue
        seen[key] = seen.get(key, 0) + 1
        top.append(c)
        if len(top) >= TOP_SINGLES:
            break

    best = None  # (adjusted score, rule conds, stats)
    for k in (1, 2, 3):
        pool = scored if k == 1 else top
        it = ((c,) for c in pool) if k == 1 else combinations(pool, k)
        for combo in it:
            if len(set(c[0] for c in combo)) < k:
                continue
            m = combo[0][3]
            for c in combo[1:]:
                m &= c[3]
            f, p, r, sup = fbeta(m)
            adj = f - LEN_PENALTY * (k - 1)
            if best is None or adj > best[0]:
                best = (adj, combo, (f, p, r, sup), m)

    _, combo, (f, p, r, sup), m = best
    rule = [[c[0], c[1], c[2]] for c in combo]

    print("\nRule of thumb (all must hold):")
    for h, op, t in rule:
        print(f"  {h} {op} {t}")
    print(f"Pool (stars from labels + model): matches {sup} players, "
          f"precision {p:.2f}, recall {r:.2f}, F{BETA} {f:.2f} "
          f"(base rate {n_star / n:.2f}).")

    lab_hit = [i for i in ids if (m >> i) & 1]
    lab_star = [i for i in ids if star[i]]
    tp = sum(1 for i in lab_hit if star[i])
    print(f"Labelled players (true values): rule matches {len(lab_hit)}, "
          f"{tp} are stars; {len(lab_star)} labelled stars in total.")
    if lab_hit:
        mo = sum(labelled[i][0] for i in lab_hit) / len(lab_hit)
        ma = sum(labelled[i][1] for i in lab_hit) / len(lab_hit)
        print(f"  Matched labelled players: mean OVR {mo:.1f}, mean age {ma:.1f} "
              f"(all labelled: OVR {sum(yO) / len(yO):.1f}, age {sum(yA) / len(yA):.1f}).")

    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
