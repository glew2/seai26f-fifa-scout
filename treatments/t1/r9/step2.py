"""step2.py - Guess a player's overall rating (OVR+) from his free stats.

Approach (standard library only):
1. Read the free columns for the 1,000 labellable players and the 200 new reports.
2. Build features: standardized raw stats plus a few engineered ones
   (outfield face-stat mean, goalkeeper mean, the larger of the two, and a GK flag).
3. Choose 50 players to label by greedy facility location. Each pick is the pool
   player that most reduces the total distance from the 200 new players to their
   nearest labelled player. The training set then covers the players we must guess.
4. Fit ridge regressions on several feature sets and penalty strengths.
   Pick the combination with the best leave-one-out error, then predict OVR+
   for the 200 reports.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

POOL_PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
GUESS_PATH = os.path.join("..", "..", "..", "data", "guess_reports.csv")
BUDGET = 50
LAMBDAS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


# ---------------------------------------------------------------- data
def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    return header, rows


def extract(header, rows, free):
    idx = {h: k for k, h in enumerate(header)}
    out = []
    for r in rows:
        out.append([to_float(r[idx[h]]) if h in idx and idx[h] < len(r) else None
                    for h in free])
    return out


def impute(raw_all, d):
    for j in range(d):
        vals = [x[j] for x in raw_all if x[j] is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for x in raw_all:
            if x[j] is None:
                x[j] = m


def col_stats(raw, d):
    n = len(raw)
    mu = [sum(r[j] for r in raw) / n for j in range(d)]
    sd = []
    for j in range(d):
        v = sum((r[j] - mu[j]) ** 2 for r in raw) / max(n - 1, 1)
        sd.append(math.sqrt(v) if v > 1e-12 else 1.0)
    return mu, sd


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


def loo_rmse(X, y, lam):
    err = 0.0
    for k in range(len(X)):
        Xt = X[:k] + X[k + 1:]
        yt = y[:k] + y[k + 1:]
        m = ridge_fit(Xt, yt, lam)
        err += (predict(m, X[k]) - y[k]) ** 2
    return math.sqrt(err / len(X))


# ---------------------------------------------------------------- main
def main():
    ph, prow = read_csv(POOL_PATH)
    gh, grow = read_csv(GUESS_PATH)
    goals = [h for h in ph if h.endswith("+") or h.endswith("-")]
    free = [h for h in ph if h not in goals]
    d = len(free)
    pool = extract(ph, prow, free)
    guess = extract(gh, grow, free)
    impute(pool + guess, d)
    n, m = len(pool), len(guess)
    print(f"Pool: {n} players, new reports: {m}, free columns: {d}")

    col = {h: j for j, h in enumerate(free)}
    face = [c for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if c in col]
    gkc = [c for c in free if c.startswith("GK ")]

    def engineered(r):
        out = sum(r[col[c]] for c in face) / len(face) if face else 0.0
        gk = sum(r[col[c]] for c in gkc) / len(gkc) if gkc else 0.0
        top = sorted((r[col[c]] for c in face), reverse=True)[:3] if face else [0.0]
        return [out, gk, max(out, gk), 1.0 if gk > out else 0.0, sum(top) / len(top)]

    full_raw = [r + engineered(r) for r in pool + guess]
    D = len(full_raw[0])
    mu, sd = col_stats(full_raw, D)
    Zall = [[(r[j] - mu[j]) / sd[j] for j in range(D)] for r in full_raw]
    Zp, Zg = Zall[:n], Zall[n:]

    # ---- select labels: greedy facility location covering the guess set
    dist = [[math.sqrt(sum((a - b) ** 2 for a, b in zip(Zp[i], Zg[g]))) for g in range(m)]
            for i in range(n)]
    cur = [float("inf")] * m
    chosen = []
    for _ in range(BUDGET):
        best, best_cost = None, float("inf")
        for i in range(n):
            if i in chosen:
                continue
            di = dist[i]
            cost = sum(c if c < x else x for c, x in zip(cur, di))
            if cost < best_cost:
                best, best_cost = i, cost
        if best is None:
            break
        chosen.append(best)
        cur = [min(c, x) for c, x in zip(cur, dist[best])]

    labelled = {}
    for i in chosen:
        try:
            lab = label(i)
        except BudgetSpent:
            break
        v = to_float(lab.get("OVR+"))
        if v is not None:
            labelled[i] = v
    print(f"Labels used: {spent()} / {BUDGET}")

    ids = list(labelled)
    y = [labelled[i] for i in ids]

    # ---- feature sets
    eng_idx = list(range(d, D))
    key_names = face + ["Reactions", "Composure", "Ball Control"]
    key_idx = [col[c] for c in key_names if c in col] + eng_idx
    sets = {
        "all": list(range(D)),
        "key": key_idx,
        "engineered": eng_idx,
    }

    best = None
    print(f"\n{'features':>11} {'lambda':>7} {'LOO RMSE':>9}")
    for name, cols in sets.items():
        X = [[Zp[i][j] for j in cols] for i in ids]
        for lam in LAMBDAS:
            e = loo_rmse(X, y, lam)
            if best is None or e < best[0]:
                best = (e, name, lam)
        sel = min(LAMBDAS, key=lambda l: loo_rmse(X, y, l)) if name == best[1] else None
        if sel is not None:
            print(f"{name:>11} {best[2]:>7} {best[0]:>9.3f}")
    err, name, lam = best
    print(f"Chosen: features={name}, lambda={lam}, LOO RMSE={err:.3f}")

    cols = sets[name]
    X = [[Zp[i][j] for j in cols] for i in ids]
    model = ridge_fit(X, y, lam)
    lo, hi = min(y) - 10, max(y) + 10
    guesses = []
    for z in Zg:
        p = predict(model, [z[j] for j in cols])
        guesses.append(round(min(max(p, lo), hi), 2))

    print("\nFirst 10 guesses (row: OVR+):")
    for k, g in enumerate(guesses[:10]):
        print(f"  {k:>3}: {g:.2f}")
    print(f"Mean guess: {sum(guesses) / len(guesses):.2f}, "
          f"range {min(guesses):.2f}-{max(guesses):.2f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
