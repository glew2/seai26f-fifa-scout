"""
step1.py - "Find me unusually good young players"

Approach (standard library only):
  1. Read the free columns for all 1,000 players.
  2. Spend the 50-label budget in rounds:
       - Round 0: label 20 players spread across a free-column "quality" heuristic
         (stratified), so the first models see good and weak players alike.
       - Later rounds: fit ridge regressions (free columns -> OVR+ and Age-) on
         the labelled players, predict everyone, and label the unlabelled players
         with the best predicted "good AND young" score (mostly greedy, a little
         exploration).
  3. Rank the labelled players by true labels: Pareto rank on (OVR high, Age low)
     first, then a composite score z(OVR) - z(Age). Report the top 10.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
FIRST_ROUND = 20
BATCH = 10
SEED = 7
GOALS = ("OVR+", "Age-")


# ---------------------------------------------------------------- data
def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r]
    free = [h for h in header if h not in GOALS]
    idx = {h: header.index(h) for h in header}
    cols = {}
    for h in free:
        vals = []
        for r in data:
            try:
                vals.append(float(r[idx[h]]))
            except (ValueError, IndexError):
                vals.append(None)
        known = [v for v in vals if v is not None]
        mean = sum(known) / len(known) if known else 0.0
        cols[h] = [mean if v is None else v for v in vals]
    return len(data), cols


def build_features(n, cols):
    face = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
    base = face + ["Reactions", "Composure", "Ball Control", "Acceleration",
                   "Sprint Speed", "Agility", "Balance", "Stamina", "Strength",
                   "Weak foot", "Skill moves", "Vision", "Positioning"]
    base = [b for b in base if b in cols]
    gk = [g for g in ("GK Diving", "GK Handling", "GK Kicking",
                      "GK Positioning", "GK Reflexes") if g in cols]
    feats = []
    for i in range(n):
        row = [cols[b][i] for b in base]
        six = sorted((cols[c][i] for c in face if c in cols), reverse=True)
        row.append(six[0] if six else 0.0)
        row.append(sum(six[:3]) / max(1, len(six[:3])))
        row.append(sum(cols[g][i] for g in gk) / len(gk) if gk else 0.0)
        # pace vs. experience: young players tend to be quick but less composed
        pace = (cols.get("Acceleration", [0] * n)[i] + cols.get("Sprint Speed", [0] * n)[i]) / 2
        exp_ = (cols.get("Reactions", [0] * n)[i] + cols.get("Composure", [0] * n)[i]) / 2
        row.append(pace - exp_)
        feats.append(row)
    # standardise
    d = len(feats[0])
    mu = [sum(r[j] for r in feats) / n for j in range(d)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in feats) / n) or 1.0 for j in range(d)]
    return [[(r[j] - mu[j]) / sd[j] for j in range(d)] for r in feats]


def heuristic(n, cols):
    face = [c for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if c in cols]
    out = []
    for i in range(n):
        six = sorted((cols[c][i] for c in face), reverse=True)
        q = sum(six[:3]) / 3 + 0.5 * cols.get("Reactions", [0] * n)[i]
        out.append(q)
    return out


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
    ym = sum(y) / len(y)
    A = [[sum(x[i] * x[j] for x in X) + (lam if i == j else 0.0) for j in range(d)] for i in range(d)]
    b = [sum(x[i] * (yy - ym) for x, yy in zip(X, y)) for i in range(d)]
    w = solve(A, b)
    return lambda x: ym + sum(wi * xi for wi, xi in zip(w, x))


def zstats(v):
    m = sum(v) / len(v)
    s = math.sqrt(sum((a - m) ** 2 for a in v) / len(v)) or 1.0
    return m, s


# ---------------------------------------------------------------- labelling
def get_label(i, labels):
    if i in labels:
        return
    if spent() >= BUDGET:
        raise BudgetSpent("local budget guard")
    labels[i] = label(i)


def pareto_ranks(items):
    """items: list of (row, ovr, age). Returns dict row -> front number (0 best)."""
    remaining = list(items)
    rank, front_no = {}, 0
    while remaining:
        front = [a for a in remaining
                 if not any((b[1] >= a[1] and b[2] <= a[2]) and (b[1] > a[1] or b[2] < a[2])
                            for b in remaining)]
        for a in front:
            rank[a[0]] = front_no
        ids = {a[0] for a in front}
        remaining = [a for a in remaining if a[0] not in ids]
        front_no += 1
    return rank


def main():
    rng = random.Random(SEED)
    n, cols = load(DATA)
    X = build_features(n, cols)
    h = heuristic(n, cols)
    print(f"Loaded {n} players, {len(X[0])} engineered free features.")

    labels = {}
    # Round 0: stratified over heuristic quality, biased to the upper half
    order = sorted(range(n), key=lambda i: -h[i])
    strata = [order[: n // 10], order[n // 10: n // 4], order[n // 4: n // 2], order[n // 2:]]
    quota = [8, 6, 4, 2]
    for s, q in zip(strata, quota):
        for i in rng.sample(s, min(q, len(s))):
            get_label(i, labels)
    print(f"Round 0: labelled {len(labels)} players (stratified).")

    rnd = 1
    while len(labels) < BUDGET:
        L = sorted(labels)
        Xl = [X[i] for i in L]
        fo = ridge_fit(Xl, [labels[i]["OVR+"] for i in L], lam=3.0)
        fa = ridge_fit(Xl, [labels[i]["Age-"] for i in L], lam=3.0)
        po = [fo(x) for x in X]
        pa = [fa(x) for x in X]
        mo, so = zstats(po)
        ma, sa = zstats(pa)
        score = [(po[i] - mo) / so - (pa[i] - ma) / sa + 0.5 * (po[i] - mo) / so for i in range(n)]
        cand = sorted((i for i in range(n) if i not in labels), key=lambda i: -score[i])
        k = min(BATCH, BUDGET - len(labels))
        greedy = cand[: max(1, k - 2)]
        pool = [c for c in cand[len(greedy): len(greedy) + 60]]
        explore = rng.sample(pool, min(k - len(greedy), len(pool)))
        for i in greedy + explore:
            get_label(i, labels)
        print(f"Round {rnd}: labelled {len(labels)} (spent={spent()}).")
        rnd += 1

    # Final ranking on true labels
    items = [(i, labels[i]["OVR+"], labels[i]["Age-"]) for i in labels]
    mo, so = zstats([t[1] for t in items])
    ma, sa = zstats([t[2] for t in items])
    pr = pareto_ranks(items)
    comp = {i: (o - mo) / so - (a - ma) / sa for i, o, a in items}
    ranked = sorted(items, key=lambda t: (pr[t[0]], -comp[t[0]]))
    picks = [t[0] for t in ranked[:10]]

    print("\nTop 10 unusually good young players (labelled, true values):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'front':>6} {'score':>7}")
    for r, (i, o, a) in enumerate(ranked[:10], 1):
        print(f"{r:>4} {i:>5} {o:>6.1f} {a:>5.1f} {pr[i]:>6} {comp[i]:>7.2f}")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
