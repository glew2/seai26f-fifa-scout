"""step1.py - Find unusually good young players.

Approach (standard library only):
1. Read the free columns (everything except OVR+ and Age-) for all 1,000 players.
2. Seed the labels with players a simple skill heuristic rates highly, plus a few
   strong-but-varied players so the age model sees a range of ages.
3. Active learning: refit ridge regressions for OVR and Age on the labelled rows,
   then label the unlabelled player with the best predicted (high OVR, low Age)
   score plus an exploration bonus. Stop when the 50-label budget is used.
4. Rank the labelled players by Pareto layer (higher OVR, lower Age), then by a
   combined z-score, and return the top 10.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_SEED_TOP = 10
N_SEED_DIVERSE = 5
RIDGE_LAMBDA = 5.0
random.seed(0)


# ---------------------------------------------------------------- data
def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]
    idx = {h: k for k, h in enumerate(header)}
    raw = []
    for r in rows:
        raw.append([to_float(r[idx[h]]) if idx[h] < len(r) else None for h in free])
    # impute missing values with column means
    for j in range(len(free)):
        vals = [x[j] for x in raw if x[j] is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for x in raw:
            if x[j] is None:
                x[j] = m
    return header, free, raw


def standardize(raw):
    n, d = len(raw), len(raw[0])
    mu = [sum(r[j] for r in raw) / n for j in range(d)]
    sd = []
    for j in range(d):
        v = sum((r[j] - mu[j]) ** 2 for r in raw) / max(n - 1, 1)
        sd.append(math.sqrt(v) if v > 1e-12 else 1.0)
    return [[(r[j] - mu[j]) / sd[j] for j in range(d)] for r in raw]


# ---------------------------------------------------------------- ridge regression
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


def mean_sd(v):
    m = sum(v) / len(v)
    s = math.sqrt(sum((a - m) ** 2 for a in v) / max(len(v) - 1, 1))
    return m, (s if s > 1e-9 else 1.0)


# ---------------------------------------------------------------- main
def main():
    header, free, raw = load(PATH)
    n = len(raw)
    Z = standardize(raw)
    col = {h: j for j, h in enumerate(free)}
    print(f"Loaded {n} players with {len(free)} free columns.")

    # Heuristic prior for overall quality (outfield face stats vs goalkeeper stats)
    out_cols = [c for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if c in col]
    gk_cols = [c for c in free if c.startswith("GK ")]
    prior = []
    for r in raw:
        out = sum(r[col[c]] for c in out_cols) / len(out_cols) if out_cols else 0.0
        gk = sum(r[col[c]] for c in gk_cols) / len(gk_cols) if gk_cols else 0.0
        react = r[col["Reactions"]] if "Reactions" in col else out
        prior.append(0.7 * max(out, gk) + 0.3 * react)

    labelled = {}

    def buy(i):
        if i in labelled:
            return True
        try:
            lab = label(i)
        except BudgetSpent:
            return False
        labelled[i] = (float(lab["OVR+"]), float(lab["Age-"]))
        return True

    # Seeds: top by heuristic, plus a few varied strong players
    order = sorted(range(n), key=lambda i: -prior[i])
    for i in order[:N_SEED_TOP]:
        if spent() >= BUDGET or not buy(i):
            break
    pool = order[N_SEED_TOP:200]
    for i in random.sample(pool, min(N_SEED_DIVERSE, len(pool))):
        if spent() >= BUDGET or not buy(i):
            break
    print(f"Seeded with {len(labelled)} labels.")

    # Active learning loop
    while spent() < BUDGET:
        ids = list(labelled)
        X = [Z[i] for i in ids]
        mO = ridge_fit(X, [labelled[i][0] for i in ids], RIDGE_LAMBDA)
        mA = ridge_fit(X, [labelled[i][1] for i in ids], RIDGE_LAMBDA)
        oM, oS = mean_sd([labelled[i][0] for i in ids])
        aM, aS = mean_sd([labelled[i][1] for i in ids])
        frac_left = (BUDGET - spent()) / BUDGET
        kappa = 0.6 * frac_left
        best, best_score = None, -1e18
        dists = {}
        for i in range(n):
            if i in labelled:
                continue
            d = min(math.sqrt(sum((a - b) ** 2 for a, b in zip(Z[i], Z[k]))) for k in ids)
            dists[i] = d
        dmax = max(dists.values()) if dists else 1.0
        for i, d in dists.items():
            zo = (predict(mO, Z[i]) - oM) / oS
            za = (predict(mA, Z[i]) - aM) / aS
            score = zo - za + kappa * (d / dmax)
            if score > best_score:
                best, best_score = i, score
        if best is None or not buy(best):
            break
    print(f"Labels used: {spent()} / {BUDGET}")

    # Rank labelled players: Pareto layers (max OVR, min Age), then combined z-score
    ids = list(labelled)
    oM, oS = mean_sd([labelled[i][0] for i in ids])
    aM, aS = mean_sd([labelled[i][1] for i in ids])
    combo = {i: (labelled[i][0] - oM) / oS - (labelled[i][1] - aM) / aS for i in ids}

    def dominates(a, b):
        oa, ga = labelled[a]
        ob, gb = labelled[b]
        return oa >= ob and ga <= gb and (oa > ob or ga < gb)

    layer = {}
    remaining = set(ids)
    L = 0
    while remaining:
        front = [i for i in remaining if not any(dominates(j, i) for j in remaining if j != i)]
        for i in front:
            layer[i] = L
        remaining -= set(front)
        L += 1

    ranked = sorted(ids, key=lambda i: (layer[i], -combo[i]))
    picks = ranked[:10]

    print("\nUnusually good young players (labelled, best first):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'layer':>5} {'score':>7}")
    for k, i in enumerate(picks, 1):
        o, a = labelled[i]
        print(f"{k:>4} {i:>5} {o:>6.1f} {a:>5.1f} {layer[i]:>5} {combo[i]:>7.2f}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
