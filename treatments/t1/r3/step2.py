"""step2.py - Guess a player's overall rating (OVR+) from his free stats.

Approach:
  1. Build position-rating features from the free stats. These are rough
     FIFA-style weighted averages for ST, W, CAM, CM, FB, CB and GK, and
     "best position" is the max of them.
  2. Spend at most 50 labels on pool players. They are spread evenly across
     the best-position rating, and within each slice we pick the player who
     is most different from those already chosen.
  3. Fit several ridge models (small to large feature sets, several lambdas).
     Pick the one with the lowest leave-one-out error.
  4. Predict OVR+ for the 200 players in guess_reports.csv.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")
BUDGET = 50
GOALS = ("OVR+", "Age-")

POS = {
    "ST": {"Finishing": 18, "Positioning": 13, "Heading Accuracy": 10, "Shot Power": 10,
           "Reactions": 8, "Dribbling": 7, "Ball Control": 10, "Volleys": 2,
           "Long Shots": 3, "Acceleration": 4, "Sprint Speed": 5, "Strength": 5},
    "W": {"Crossing": 9, "Dribbling": 16, "Ball Control": 14, "Short Passing": 9,
          "Acceleration": 7, "Sprint Speed": 6, "Agility": 3, "Reactions": 7,
          "Positioning": 9, "Vision": 6, "Finishing": 10, "Long Shots": 4},
    "CAM": {"Short Passing": 16, "Vision": 14, "Ball Control": 15, "Dribbling": 13,
            "Positioning": 9, "Reactions": 7, "Agility": 3, "Long Shots": 5,
            "Finishing": 7, "Shot Power": 5, "Acceleration": 4},
    "CM": {"Short Passing": 17, "Long Passing": 13, "Vision": 13, "Ball Control": 14,
           "Dribbling": 7, "Reactions": 8, "Interceptions": 5, "Positioning": 6,
           "Standing Tackle": 5, "Stamina": 6, "Long Shots": 4},
    "FB": {"Sliding Tackle": 14, "Standing Tackle": 11, "Interceptions": 12,
           "Def Awareness": 8, "Crossing": 9, "Short Passing": 7, "Ball Control": 7,
           "Sprint Speed": 7, "Acceleration": 5, "Reactions": 8, "Stamina": 8,
           "Heading Accuracy": 4},
    "CB": {"Def Awareness": 17, "Standing Tackle": 17, "Sliding Tackle": 13,
           "Heading Accuracy": 10, "Strength": 10, "Interceptions": 13, "Aggression": 7,
           "Reactions": 5, "Jumping": 3, "Short Passing": 5, "Ball Control": 4},
    "GK": {"GK Diving": 21, "GK Handling": 21, "GK Kicking": 5, "GK Positioning": 21,
           "GK Reflexes": 21, "Reactions": 11},
}
MAIN6 = ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY")


def read(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def raw_matrix(header, rows, names):
    idx = {h: k for k, h in enumerate(header)}
    out = []
    for r in rows:
        v = []
        for n in names:
            k = idx.get(n)
            v.append(to_float(r[k]) if k is not None and k < len(r) else None)
        out.append(v)
    return out


def fill(X, means):
    for x in X:
        for j, v in enumerate(x):
            if v is None:
                x[j] = means[j]


def engineer(names, x):
    idx = {n: k for k, n in enumerate(names)}
    feats = []
    for p, w in POS.items():
        tot = s = 0.0
        for a, wt in w.items():
            if a in idx:
                s += wt * x[idx[a]]
                tot += wt
        feats.append(s / tot if tot else 0.0)
    best = max(feats)
    main = [x[idx[c]] for c in MAIN6 if c in idx]
    mm = sum(main) / len(main) if main else 0.0
    return [best] + feats + [mm]


def stats(cols):
    mu = [sum(c) / len(c) for c in cols]
    sd = [math.sqrt(sum((v - m) ** 2 for v in c) / len(c)) or 1.0 for c, m in zip(cols, mu)]
    return mu, sd


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] if abs(M[c][c]) > 1e-12 else 1e-12
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c] / piv
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / (M[i][i] if abs(M[i][i]) > 1e-12 else 1e-12) for i in range(n)]


def ridge(Xs, ys, lam):
    m = len(Xs[0])
    ybar = sum(ys) / len(ys)
    xbar = [sum(x[j] for x in Xs) / len(Xs) for j in range(m)]
    Xc = [[x[j] - xbar[j] for j in range(m)] for x in Xs]
    yc = [y - ybar for y in ys]
    A = [[sum(r[i] * r[j] for r in Xc) + (lam if i == j else 0.0) for j in range(m)]
         for i in range(m)]
    b = [sum(r[i] * y for r, y in zip(Xc, yc)) for i in range(m)]
    w = solve(A, b)
    return lambda x: ybar + sum(wj * (xj - xb) for wj, xj, xb in zip(w, x, xbar))


def loo_rmse(Xs, ys, lam):
    err = 0.0
    for k in range(len(Xs)):
        f = ridge(Xs[:k] + Xs[k + 1:], ys[:k] + ys[k + 1:], lam)
        err += (f(Xs[k]) - ys[k]) ** 2
    return math.sqrt(err / len(Xs))


def main():
    header, rows = read(DATA)
    names = [h for h in header if h not in GOALS]
    R = raw_matrix(header, rows, names)
    means = []
    for j in range(len(names)):
        vals = [x[j] for x in R if x[j] is not None]
        means.append(sum(vals) / len(vals) if vals else 0.0)
    fill(R, means)
    n = len(R)

    gh, grows = read(GUESS)
    G = raw_matrix(gh, grows, names)
    fill(G, means)

    # Engineered features + full features, standardised with pool stats.
    E = [engineer(names, x) for x in R]
    GE = [engineer(names, x) for x in G]
    full = [e + x for e, x in zip(E, R)]
    gfull = [e + x for e, x in zip(GE, G)]
    mu, sd = stats([[r[j] for r in full] for j in range(len(full[0]))])
    Z = [[(v - m) / s for v, m, s in zip(r, mu, sd)] for r in full]
    GZ = [[(v - m) / s for v, m, s in zip(r, mu, sd)] for r in gfull]
    ne = len(E[0])

    # Selection: stratify by best-position rating, then pick diverse players
    # within each slice.
    order = sorted(range(n), key=lambda i: E[i][0])
    chosen = []

    def dist(a, b):
        return sum((Z[a][j] - Z[b][j]) ** 2 for j in range(ne))

    step = n / BUDGET
    for k in range(BUDGET):
        lo, hi = int(k * step), max(int((k + 1) * step), int(k * step) + 1)
        bin_ = order[lo:hi]
        if not chosen:
            pick = bin_[len(bin_) // 2]
        else:
            pick = max(bin_, key=lambda i: min(dist(i, c) for c in chosen))
        chosen.append(pick)

    labels = {}
    for i in chosen:
        if i in labels:
            continue
        try:
            lab = label(i)
        except BudgetSpent:
            break
        o = to_float(lab.get("OVR+"))
        if o is not None:
            labels[i] = o
    print(f"Labelled {spent()} players (budget {BUDGET})")

    ids = list(labels)
    ys = [labels[i] for i in ids]

    # Model selection by leave-one-out RMSE.
    feature_sets = {
        "best-position": list(range(1)),
        "position ratings": list(range(ne)),
        "all stats": list(range(len(Z[0]))),
    }
    lams = [0.1, 1.0, 3.0, 10.0, 30.0, 100.0]
    results = []
    for fname, cols in feature_sets.items():
        Xs = [[Z[i][j] for j in cols] for i in ids]
        for lam in lams:
            if fname == "all stats" and lam < 1.0:
                continue
            r = loo_rmse(Xs, ys, lam)
            results.append((r, fname, lam))
            print(f"  model {fname:<17} lambda={lam:<6} LOO RMSE={r:.3f}")
    results.sort()
    best_r, best_f, best_lam = results[0]
    print(f"Chosen: {best_f}, lambda={best_lam}, LOO RMSE={best_r:.3f}")

    cols = feature_sets[best_f]
    f = ridge([[Z[i][j] for j in cols] for i in ids], ys, best_lam)
    lo_y, hi_y = min(ys) - 10, max(ys) + 10
    guesses = []
    for g in GZ:
        p = f([g[j] for j in cols])
        guesses.append(round(min(max(p, lo_y), hi_y), 2))

    print("\nGuessed OVR+ for new players (first 10):")
    print(f"{'row':>4} {'guess':>7}")
    for k, p in enumerate(guesses[:10]):
        print(f"{k:>4} {p:>7.2f}")
    print(f"... {len(guesses)} guesses total. Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
