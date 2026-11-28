"""Step 1: find unusually good young players.

Approach (standard library only):
  1. Read the free columns for all 1,000 players.
  2. Build a cheap "quality proxy" from the free stats (best of an outfield
     composite and a goalkeeper composite).
  3. Spend part of the 50-label budget on a seed set: mostly top-proxy
     players plus a few spread across the range so the models see variety.
  4. Fit small ridge regressions (OVR+ and Age-) on the labelled players.
     Spend the rest of the budget in batches on the players with the highest
     predicted "good and young" score.
  5. Rank only labelled players, using their true labels:
       score = z(OVR) - z(Age)
     Return the top 10, best first.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED_N = 20
BATCH = 5
TOP_K = 10

random.seed(1)


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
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
N = len(players)
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


def proxy(p):
    main = sorted((p[c] for c in MAIN), reverse=True)
    outfield = sum(main[:4]) / 4.0
    gk = sum(p[c] for c in GK) / len(GK)
    return max(outfield, gk)


def features(p):
    main = sorted((p[c] for c in MAIN), reverse=True)
    gk = sum(p[c] for c in GK) / len(GK)
    return [
        proxy(p), main[0], sum(main[:4]) / 4.0, gk,
        p["Reactions"], p["Composure"], p["Ball Control"],
        p["Stamina"], p["Strength"], p["Acceleration"],
        p["Skill moves"], p["Weak foot"],
    ]


X_raw = [features(p) for p in players]
nf = len(X_raw[0])
means = [sum(r[j] for r in X_raw) / N for j in range(nf)]
sds = [math.sqrt(sum((r[j] - means[j]) ** 2 for r in X_raw) / N) or 1.0
       for j in range(nf)]
X = [[1.0] + [(r[j] - means[j]) / sds[j] for j in range(nf)] for r in X_raw]
proxies = [proxy(p) for p in players]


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


def ridge(idx, y, lam=2.0):
    d = len(X[0])
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for i, yi in zip(idx, y):
        xi = X[i]
        for a in range(d):
            b[a] += xi[a] * yi
            for c in range(d):
                A[a][c] += xi[a] * xi[c]
    for a in range(1, d):  # do not penalise intercept
        A[a][a] += lam
    return solve(A, b)


def predict(w, i):
    return sum(a * b for a, b in zip(w, X[i]))


labels = {}


def buy(i):
    if i in labels:
        return True
    if spent() >= BUDGET:
        return False
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


# ---- 1. seed set ----
order = sorted(range(N), key=lambda i: -proxies[i])
seed = order[:SEED_N - 6]
step = N // 6
seed += [order[min(N - 1, SEED_N + k * step + random.randrange(step // 2))]
         for k in range(6)]
for i in seed:
    buy(i)
print(f"Seed labelled: {len(labels)} players")


def zstats(vals):
    m = sum(vals) / len(vals)
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1.0
    return m, s


# ---- 2. model-guided labelling ----
while spent() < BUDGET:
    idx = list(labels)
    yo = [labels[i]["OVR+"] for i in idx]
    ya = [labels[i]["Age-"] for i in idx]
    wo, wa = ridge(idx, yo), ridge(idx, ya)
    mo, so = zstats(yo)
    ma, sa = zstats(ya)
    cand = [i for i in range(N) if i not in labels]
    if not cand:
        break
    scored = sorted(
        cand,
        key=lambda i: -((predict(wo, i) - mo) / so - (predict(wa, i) - ma) / sa),
    )
    got = 0
    for i in scored:
        if got >= BATCH or spent() >= BUDGET:
            break
        if buy(i):
            got += 1
    if got == 0:
        break

print(f"Total labelled: {spent()} players")

# ---- 3. final ranking on true labels ----
idx = list(labels)
mo, so = zstats([labels[i]["OVR+"] for i in idx])
ma, sa = zstats([labels[i]["Age-"] for i in idx])


def score(i):
    return ((labels[i]["OVR+"] - mo) / so) - ((labels[i]["Age-"] - ma) / sa)


ranked = sorted(idx, key=lambda i: -score(i))
picks = ranked[:TOP_K]

print("\nUnusually good young players (score = z(OVR) - z(Age)):")
print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}")
for r, i in enumerate(picks, 1):
    print(f"{r:>4} {i:>5} {labels[i]['OVR+']:>6.1f} "
          f"{labels[i]['Age-']:>5.1f} {score(i):>7.2f}")

print(json.dumps({"picks": picks}))
