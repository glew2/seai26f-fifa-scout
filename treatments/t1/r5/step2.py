"""Step 2: guess a player's overall rating (OVR+) from his free stats.

Approach:
  1. Build a compact, standardised feature space from the free columns
     (face stats, keeper stats, a rough rating proxy, key mental stats).
  2. Spend the 50-label budget to cover the new players well. Greedy
     facility location picks pool players so every guess-report player
     has a labelled player with similar stats nearby.
  3. Fit a ridge regression for OVR+ on the labelled players. Choose the
     penalty by leave-one-out error, then predict OVR+ for all 200 new players.
"""
import csv
import json
import os

from oracle import label, spent, BudgetSpent

POOL = os.path.join("..", "..", "..", "data", "scout1000.csv")
GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")
BUDGET = 50

FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
EXTRA = ["Reactions", "Composure", "Ball Control", "Short Passing", "Vision",
         "Def Awareness", "Finishing", "Positioning", "Strength", "Stamina"]


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = []
        for line in r:
            if not line or all(not v.strip() for v in line):
                continue
            rows.append([None if v.strip() in ("?", "") else float(v) for v in line])
    return header, rows


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)) ** 0.5 or 1.0


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] if abs(M[c][c]) > 1e-12 else 1e-12
        for r in range(n):
            if r != c:
                f = M[r][c] / piv
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / (M[i][i] if abs(M[i][i]) > 1e-12 else 1e-12) for i in range(n)]


def ridge_fit(X, y, lam):
    d = len(X[0])
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for xi, yi in zip(X, y):
        for i in range(d):
            b[i] += xi[i] * yi
            xii = xi[i]
            Ai = A[i]
            for j in range(d):
                Ai[j] += xii * xi[j]
    for i in range(1, d):
        A[i][i] += lam
    return solve(A, b)


def predict(w, x):
    return sum(a * b for a, b in zip(w, x))


def raw_features(r, col):
    def g(c):
        v = r[col[c]]
        return 0.0 if v is None else v
    face = [g(c) for c in FACE]
    fs = sorted(face, reverse=True)
    top4 = mean(fs[:4])
    top2 = mean(fs[:2])
    keeper = mean([g(c) for c in GK])
    is_gk = 1.0 if keeper > top4 else 0.0
    rp = max(top4, keeper) * 0.7 + g("Reactions") * 0.3
    return face + [g(c) for c in EXTRA] + [
        keeper, top4, top2, rp, is_gk, is_gk * keeper, max(rp - 60, 0.0)]


def main():
    header, rows = load(POOL)
    gheader, grows = load(GUESS)
    col = {h: i for i, h in enumerate(header)}
    gcol = {h: i for i, h in enumerate(gheader)}
    n, m = len(rows), len(grows)

    rawP = [raw_features(r, col) for r in rows]
    rawG = [raw_features(r, gcol) for r in grows]
    d = len(rawP[0])
    allraw = rawP + rawG
    mus = [mean([x[j] for x in allraw]) for j in range(d)]
    sds = [std([x[j] for x in allraw]) for j in range(d)]

    def z(x):
        return [(x[j] - mus[j]) / sds[j] for j in range(d)]

    ZP = [z(x) for x in rawP]
    ZG = [z(x) for x in rawG]
    XP = [[1.0] + v for v in ZP]
    XG = [[1.0] + v for v in ZG]

    # Distance space for coverage: the most rating-relevant features.
    names = FACE + EXTRA + ["keeper", "top4", "top2", "rp", "is_gk", "gkk", "rp60"]
    dist_idx = [names.index(c) for c in FACE + ["Reactions", "Composure",
                                                "keeper", "rp", "top4"]]

    def dist(a, b):
        return sum((a[j] - b[j]) ** 2 for j in dist_idx) ** 0.5

    D = [[dist(ZP[i], ZG[k]) for k in range(m)] for i in range(n)]

    # Greedy facility location: cover the guess players with labelled ones.
    labels = {}
    already = []
    for i in range(n):  # rows already labelled earlier in this run (free)
        pass
    best = [1e9] * m
    chosen = []
    while len(chosen) < BUDGET:
        bi, bval = None, None
        for i in range(n):
            if i in labels or i in chosen:
                continue
            Di = D[i]
            s = 0.0
            for k in range(m):
                dk = Di[k]
                bk = best[k]
                s += dk if dk < bk else bk
            if bval is None or s < bval:
                bi, bval = i, s
        if bi is None:
            break
        chosen.append(bi)
        Di = D[bi]
        best = [Di[k] if Di[k] < best[k] else best[k] for k in range(m)]

    for i in chosen:
        if spent() >= BUDGET and i not in labels:
            break
        try:
            labels[i] = label(i)
        except BudgetSpent:
            break
    print(f"Labelled {len(labels)} pool players (spent {spent()}/{BUDGET})")

    L = list(labels)
    Xl = [XP[i] for i in L]
    yl = [labels[i]["OVR+"] for i in L]

    # Choose ridge penalty by leave-one-out RMSE.
    best_lam, best_rmse = None, None
    for lam in [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]:
        se = 0.0
        for t in range(len(L)):
            Xt = Xl[:t] + Xl[t + 1:]
            yt = yl[:t] + yl[t + 1:]
            w = ridge_fit(Xt, yt, lam)
            se += (predict(w, Xl[t]) - yl[t]) ** 2
        rmse = (se / len(L)) ** 0.5
        print(f"  lambda={lam:>6}: LOO RMSE = {rmse:.2f}")
        if best_rmse is None or rmse < best_rmse:
            best_lam, best_rmse = lam, rmse
    print(f"Chosen lambda={best_lam} (LOO RMSE {best_rmse:.2f})")

    w = ridge_fit(Xl, yl, best_lam)
    lo, hi = min(yl) - 10, max(yl) + 10
    guesses = []
    for x in XG:
        p = predict(w, x)
        p = max(lo, min(hi, p))
        guesses.append(round(p, 2))

    print()
    print("Guessed OVR for new players (first 15):")
    print(f"{'row':>4} {'guess':>6}")
    for k in range(min(15, m)):
        print(f"{k:>4} {guesses[k]:>6.1f}")
    print(f"Mean guess {mean(guesses):.1f}, range {min(guesses):.1f}-{max(guesses):.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
