"""
step2.py - "Guess a player's overall rating from his stats"

Approach (standard library only):
  1. Read the free columns of the 1,000 scout players and the 200 new reports.
  2. Engineer features. OVR in this kind of data is roughly the player's rating
     at his best position. So we build approximate position ratings
     (ST, W, CAM, CM, CDM, CB, FB, GK) as weighted attribute averages, plus
     their maximum and the top face stats.
  3. Spend the 50-label budget on a spread-out sample. We use greedy k-center
     (farthest-point) selection in feature space, over the scout pool, so the
     model sees every kind of player.
  4. Fit ridge regression (free features -> OVR+). Choose lambda by
     leave-one-out CV, then report the CV error and predict the 200 new players.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")
BUDGET = 50
GOALS = ("OVR+", "Age-")

POSITIONS = {
    "ST": {"Finishing": 18, "Positioning": 13, "Heading Accuracy": 10, "Shot Power": 10,
           "Reactions": 8, "Dribbling": 7, "Ball Control": 10, "Volleys": 2,
           "Long Shots": 3, "Acceleration": 4, "Sprint Speed": 5, "Strength": 5},
    "W": {"Crossing": 9, "Dribbling": 16, "Ball Control": 14, "Short Passing": 9,
          "Positioning": 7, "Vision": 6, "Acceleration": 7, "Sprint Speed": 6,
          "Agility": 3, "Reactions": 7, "Finishing": 10, "Long Shots": 4},
    "CAM": {"Short Passing": 16, "Vision": 14, "Ball Control": 15, "Dribbling": 13,
            "Agility": 3, "Reactions": 7, "Positioning": 9, "Long Shots": 5,
            "Finishing": 7, "Shot Power": 5, "Acceleration": 4},
    "CM": {"Short Passing": 17, "Long Passing": 13, "Vision": 13, "Ball Control": 14,
           "Dribbling": 7, "Reactions": 8, "Interceptions": 5, "Positioning": 6,
           "Stamina": 6, "Long Shots": 4, "Standing Tackle": 5},
    "CDM": {"Short Passing": 14, "Long Passing": 10, "Interceptions": 14,
            "Def Awareness": 14, "Standing Tackle": 12, "Sliding Tackle": 5,
            "Ball Control": 10, "Reactions": 7, "Stamina": 6, "Strength": 4,
            "Aggression": 5},
    "CB": {"Heading Accuracy": 10, "Def Awareness": 14, "Interceptions": 13,
           "Standing Tackle": 17, "Sliding Tackle": 14, "Strength": 10,
           "Aggression": 7, "Reactions": 5, "Ball Control": 4, "Short Passing": 5,
           "Jumping": 3},
    "FB": {"Acceleration": 5, "Sprint Speed": 7, "Stamina": 8, "Reactions": 8,
           "Ball Control": 7, "Crossing": 9, "Heading Accuracy": 4, "Short Passing": 7,
           "Interceptions": 12, "Def Awareness": 8, "Standing Tackle": 11,
           "Sliding Tackle": 14},
    "GK": {"GK Diving": 21, "GK Handling": 21, "GK Kicking": 5, "GK Positioning": 21,
           "GK Reflexes": 21, "Reactions": 11},
}
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


# ---------------------------------------------------------------- data
def resolve(p):
    if os.path.exists(p):
        return p
    alt = os.path.join(HERE, p)
    return alt if os.path.exists(alt) else p


def load(path):
    with open(resolve(path), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    cols = {}
    for j, h in enumerate(header):
        if h in GOALS:
            continue
        vals = []
        for r in data:
            try:
                vals.append(float(r[j]))
            except (ValueError, IndexError):
                vals.append(None)
        cols[h] = vals
    return len(data), cols


def fill_missing(cols_list):
    """Fill missing values with the column mean over all files together."""
    names = set(cols_list[0])
    for c in cols_list[1:]:
        names &= set(c)
    for h in names:
        known = [v for cols in cols_list for v in cols[h] if v is not None]
        m = sum(known) / len(known) if known else 0.0
        for cols in cols_list:
            cols[h] = [m if v is None else v for v in cols[h]]
    return sorted(names)


def raw_features(n, cols):
    feats = []
    for i in range(n):
        g = lambda k: cols[k][i] if k in cols else 0.0
        row = []
        pos = []
        for name, w in POSITIONS.items():
            ws = [(k, v) for k, v in w.items() if k in cols]
            tot = sum(v for _, v in ws) or 1.0
            pos.append(sum(g(k) * v for k, v in ws) / tot)
        row += pos
        row.append(max(pos))              # best position
        row.append(max(pos[:-1]))         # best outfield position
        six = sorted((g(c) for c in FACE if c in cols), reverse=True)
        row += six[:3] if len(six) >= 3 else six + [0.0] * (3 - len(six))
        row.append(g("Reactions"))
        row.append(g("Composure"))
        row.append(g("Skill moves"))
        row.append(g("Weak foot"))
        feats.append(row)
    return feats


def standardize(train_rows, *others):
    d = len(train_rows[0])
    n = len(train_rows)
    mu = [sum(r[j] for r in train_rows) / n for j in range(d)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in train_rows) / n) or 1.0 for j in range(d)]
    f = lambda rows: [[(r[j] - mu[j]) / sd[j] for j in range(d)] for r in rows]
    return [f(train_rows)] + [f(o) for o in others]


# ---------------------------------------------------------------- ridge
def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] or 1e-12
        for r in range(n):
            if r != c:
                f = M[r][c] / piv
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / (M[i][i] or 1e-12) for i in range(n)]


def ridge_fit(X, y, lam):
    d = len(X[0])
    n = len(X)
    xm = [sum(x[j] for x in X) / n for j in range(d)]
    ym = sum(y) / n
    Xc = [[x[j] - xm[j] for j in range(d)] for x in X]
    A = [[sum(x[i] * x[j] for x in Xc) + (lam if i == j else 0.0) for j in range(d)] for i in range(d)]
    b = [sum(x[i] * (yy - ym) for x, yy in zip(Xc, y)) for i in range(d)]
    w = solve(A, b)
    return lambda x: ym + sum(wi * (xi - mj) for wi, xi, mj in zip(w, x, xm))


def loo_rmse(X, y, lam):
    err = 0.0
    for k in range(len(X)):
        Xt = X[:k] + X[k + 1:]
        yt = y[:k] + y[k + 1:]
        f = ridge_fit(Xt, yt, lam)
        err += (f(X[k]) - y[k]) ** 2
    return math.sqrt(err / len(X))


# ---------------------------------------------------------------- selection
def kcenter(X, k, start):
    n = len(X)
    dist = lambda a, b: sum((p - q) ** 2 for p, q in zip(a, b))
    chosen = [start]
    best = [dist(X[i], X[start]) for i in range(n)]
    while len(chosen) < k:
        nxt = max(range(n), key=lambda i: best[i])
        chosen.append(nxt)
        for i in range(n):
            d = dist(X[i], X[nxt])
            if d < best[i]:
                best[i] = d
    return chosen


def main():
    n, cols = load(DATA)
    m, gcols = load(GUESS)
    fill_missing([cols, gcols])
    R = raw_features(n, cols)
    G = raw_features(m, gcols)
    Xs, Xg = standardize(R + G, R, G)[1:]
    print(f"Loaded {n} scout players and {m} new reports; {len(Xs[0])} features.")

    # pick a spread-out set to label, starting from the most "central" player
    d = len(Xs[0])
    centre = [sum(x[j] for x in Xs) / n for j in range(d)]
    start = min(range(n), key=lambda i: sum((a - b) ** 2 for a, b in zip(Xs[i], centre)))
    pick = kcenter(Xs, BUDGET, start)

    labels = {}
    for i in pick:
        if i in labels:
            continue
        try:
            labels[i] = label(i)
        except BudgetSpent:
            break
    L = sorted(labels)
    print(f"Labelled {len(L)} players (spent={spent()}).")

    Xl = [Xs[i] for i in L]
    yl = [float(labels[i]["OVR+"]) for i in L]

    best_lam, best_err = None, float("inf")
    for lam in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        e = loo_rmse(Xl, yl, lam)
        print(f"  lambda={lam:>5}: LOO RMSE = {e:.3f}")
        if e < best_err:
            best_lam, best_err = lam, e
    print(f"Chosen lambda={best_lam}, LOO RMSE={best_err:.3f} OVR points.")

    f = ridge_fit(Xl, yl, best_lam)
    lo, hi = min(yl) - 10, max(yl) + 10
    guesses = [round(min(hi, max(lo, f(x))), 2) for x in Xg]

    print("\nFirst 15 guesses (row: OVR):")
    for i, g in enumerate(guesses[:15]):
        print(f"  {i:>3}: {g:6.2f}")
    print(f"Guess range {min(guesses):.1f} - {max(guesses):.1f}, "
          f"mean {sum(guesses) / len(guesses):.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
