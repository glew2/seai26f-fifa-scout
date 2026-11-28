"""Step 2: guess a player's overall rating (OVR+) from his free stats.

Approach (standard library only):
  1. Read the 1,000 scout players and the 200 new report players.
  2. Turn the free stats into FIFA-style position ratings (ST, winger, CAM,
     CM, CDM, full-back, CB, GK). The best of these is a strong OVR proxy.
     Goalkeepers are detected so outfielders with filled-in GK numbers
     are not rated as keepers.
  3. Spend the label budget on a spread-out sample. Players are taken at
     evenly spaced points of the proxy range, with goalkeepers and
     outfielders sampled separately so both are covered.
  4. Fit a small ridge regression of OVR on the proxy plus a few extras.
     The ridge strength is chosen by leave-one-out error.
  5. Predict OVR for the 200 report players and print the guesses.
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


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        rec = {}
        for h, v in zip(header, r):
            try:
                rec[h] = float(v)
            except ValueError:
                rec[h] = None
        data.append(rec)
    return header, data


header, players = load(DATA)
_, reports = load(GUESS)
N = len(players)
free_cols = [h for h in header if h not in GOALS]

# fill any missing free values with the column mean (over both files)
col_mean = {}
for c in free_cols:
    vals = [p.get(c) for p in players + reports if p.get(c) is not None]
    col_mean[c] = sum(vals) / len(vals) if vals else 50.0
for p in players + reports:
    for c in free_cols:
        if p.get(c) is None:
            p[c] = col_mean[c]

POS = {
    "ST": {"Finishing": 18, "Positioning": 13, "Heading Accuracy": 10,
           "Shot Power": 10, "Reactions": 8, "Dribbling": 7,
           "Ball Control": 10, "Volleys": 2, "Long Shots": 3,
           "Acceleration": 4, "Sprint Speed": 5, "Strength": 5},
    "W": {"Crossing": 9, "Dribbling": 16, "Ball Control": 14,
          "Acceleration": 7, "Sprint Speed": 6, "Agility": 3,
          "Reactions": 7, "Short Passing": 9, "Vision": 6,
          "Finishing": 10, "Positioning": 9, "Long Shots": 4},
    "CAM": {"Short Passing": 16, "Vision": 14, "Ball Control": 15,
            "Dribbling": 13, "Agility": 3, "Reactions": 7,
            "Positioning": 9, "Shot Power": 5, "Long Shots": 5,
            "Finishing": 7, "Acceleration": 4},
    "CM": {"Short Passing": 17, "Long Passing": 13, "Vision": 13,
           "Ball Control": 14, "Dribbling": 7, "Reactions": 8,
           "Interceptions": 5, "Positioning": 6, "Standing Tackle": 5,
           "Stamina": 6, "Long Shots": 4},
    "CDM": {"Short Passing": 14, "Long Passing": 10, "Interceptions": 14,
            "Def Awareness": 14, "Standing Tackle": 12, "Sliding Tackle": 5,
            "Reactions": 7, "Ball Control": 10, "Stamina": 6,
            "Strength": 4, "Aggression": 5},
    "FB": {"Sliding Tackle": 14, "Standing Tackle": 11, "Interceptions": 12,
           "Def Awareness": 8, "Crossing": 9, "Stamina": 8, "Reactions": 8,
           "Ball Control": 7, "Short Passing": 7, "Sprint Speed": 7,
           "Heading Accuracy": 4},
    "CB": {"Def Awareness": 17, "Standing Tackle": 17, "Sliding Tackle": 13,
           "Heading Accuracy": 10, "Strength": 10, "Interceptions": 13,
           "Aggression": 7, "Reactions": 5, "Jumping": 3, "Short Passing": 5},
}
GKW = {"GK Diving": 21, "GK Handling": 21, "GK Kicking": 5,
       "GK Positioning": 21, "GK Reflexes": 21, "Reactions": 11}
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


def wavg(p, w):
    return sum(p[k] * v for k, v in w.items()) / sum(w.values())


def describe(p):
    out_best = max(wavg(p, w) for w in POS.values())
    gk_rating = wavg(p, GKW)
    integer_gk = all(abs(p[c] - round(p[c])) < 1e-9 for c in GK)
    is_gk = 1.0 if (integer_gk and gk_rating > out_best) else 0.0
    best = gk_rating if is_gk else out_best
    main = sorted((p[c] for c in MAIN), reverse=True)
    top4 = sum(main[:4]) / 4.0
    return best, is_gk, [best, is_gk, best * is_gk, p["Reactions"],
                         p["Composure"], top4, p["Skill moves"],
                         p["Weak foot"]]


P_info = [describe(p) for p in players]
R_info = [describe(p) for p in reports]

# standardise features using all 1,200 players (free columns only)
allF = [d[2] for d in P_info + R_info]
nf = len(allF[0])
mu = [sum(r[j] for r in allF) / len(allF) for j in range(nf)]
sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in allF) / len(allF)) or 1.0
      for j in range(nf)]


def design(f):
    return [1.0] + [(f[j] - mu[j]) / sd[j] for j in range(nf)]


XP = [design(d[2]) for d in P_info]
XR = [design(d[2]) for d in R_info]

# ---- 1. choose whom to label: spread over proxy, GK/outfield stratified ----
gk_idx = sorted([i for i in range(N) if P_info[i][1]], key=lambda i: P_info[i][0])
of_idx = sorted([i for i in range(N) if not P_info[i][1]], key=lambda i: P_info[i][0])
frac_gk = (len(gk_idx) + sum(d[1] for d in R_info)) / (N + len(reports))
n_gk = min(len(gk_idx), max(4 if gk_idx else 0, round(BUDGET * frac_gk)))
n_of = BUDGET - n_gk


def spread(idx, k):
    if k <= 0 or not idx:
        return []
    if k >= len(idx):
        return list(idx)
    return [idx[round(j * (len(idx) - 1) / (k - 1))] if k > 1
            else idx[len(idx) // 2] for j in range(k)]


chosen = []
for i in spread(of_idx, n_of) + spread(gk_idx, n_gk):
    if i not in chosen:
        chosen.append(i)
# top up if duplicates left room
for i in sorted(range(N), key=lambda i: -P_info[i][0]):
    if len(chosen) >= BUDGET:
        break
    if i not in chosen:
        chosen.append(i)

labels = {}
for i in chosen:
    if spent() >= BUDGET and i not in labels:
        break
    try:
        labels[i] = label(i)["OVR+"]
    except BudgetSpent:
        break
print(f"Labelled {spent()} players "
      f"({sum(P_info[i][1] for i in labels):.0f} goalkeepers)")


# ---- 2. ridge regression with LOO-chosen strength ----
def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        if abs(M[c][c]) < 1e-12:
            continue
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0
            for i in range(n)]


def ridge(rows, ys, lam, cols):
    d = len(cols)
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for x, y in zip(rows, ys):
        xs = [x[c] for c in cols]
        for a in range(d):
            b[a] += xs[a] * y
            for c in range(d):
                A[a][c] += xs[a] * xs[c]
    for a in range(1, d):
        A[a][a] += lam
    return solve(A, b)


def pred(w, x, cols):
    return sum(wi * x[c] for wi, c in zip(w, cols))


idx = list(labels)
rows = [XP[i] for i in idx]
ys = [labels[i] for i in idx]
feature_sets = {
    "proxy": [0, 1],
    "proxy+gk": [0, 1, 2, 3],
    "full": list(range(nf + 1)),
}
best = None
for name, cols in feature_sets.items():
    for lam in (0.01, 0.1, 0.5, 1, 2, 5, 10, 25):
        err = 0.0
        for k in range(len(idx)):
            w = ridge(rows[:k] + rows[k + 1:], ys[:k] + ys[k + 1:], lam, cols)
            err += (pred(w, rows[k], cols) - ys[k]) ** 2
        rmse = math.sqrt(err / len(idx))
        if best is None or rmse < best[0]:
            best = (rmse, name, lam, cols)
rmse, name, lam, cols = best
print(f"Model: features={name}, lambda={lam}, LOO RMSE={rmse:.2f}")
w = ridge(rows, ys, lam, cols)

lo, hi = min(ys) - 5, max(ys) + 5
guesses = [round(min(hi, max(lo, pred(w, x, cols))), 2) for x in XR]

print("\nFirst 10 guesses:")
print(f"{'row':>4} {'proxy':>6} {'GK':>3} {'guess':>6}")
for r in range(min(10, len(guesses))):
    print(f"{r:>4} {R_info[r][0]:>6.1f} {int(R_info[r][1]):>3} {guesses[r]:>6.1f}")

print(json.dumps({"guesses": guesses}))
