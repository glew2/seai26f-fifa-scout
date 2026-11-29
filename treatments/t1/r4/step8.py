"""
step8.py - "Which one stat should this youngster work on to raise his rating
            the most?"

Approach (standard library only):
  1. Read the free columns for all 1,000 scout players.
  2. OVR in this kind of data is the player's rating at his best position. That
     rating is a weighted average of his detailed attributes. So we model OVR as
     a calibrated "best position rating":
         OVR ~ a + b * max over positions of (weighted attribute average).
     We use the same position weights (ST, W, CAM, CM, CDM, CB, FB, GK) as the
     earlier steps.
  3. Spend the 50-label budget in two parts:
       - all 10 youngsters, so we know their true rating and age;
       - 40 players by greedy k-center, so the calibration sees every kind
         of player.
     We fit a and b by least squares on the labelled players. We report how
     well this model tracks the true OVR (RMSE and correlation). As a
     cross-check, we also fit a ridge model on the position ratings.
  4. For each youngster, simulate a realistic training gain on each detailed
     attribute that the position formulas use: +5 points, capped at 99.
     Recompute his best position rating. The best position is allowed to
     change, because a player can grow into a new role. The predicted OVR gain
     is b * (new best - old best). The advice is the attribute with the largest
     gain. Ties go to the attribute with more room left to grow.
     Face stats (PAC, SHO, ...) are summaries of the detailed attributes, so we
     do not advise them. Weak foot and Skill moves are on a 1-5 scale, so we
     leave them out too.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
GOALS = ("OVR+", "Age-")
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 5.0
CAP = 99.0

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
        known = [v for v in vals if v is not None]
        m = sum(known) / len(known) if known else 0.0
        cols[h] = [m if v is None else v for v in vals]
    return len(data), cols


# ---------------------------------------------------------------- model
def pos_ratings(get, has):
    out = {}
    for name, w in POSITIONS.items():
        ws = [(k, v) for k, v in w.items() if has(k)]
        tot = sum(v for _, v in ws) or 1.0
        out[name] = sum(get(k) * v for k, v in ws) / tot
    return out


def player_attrs(cols, i):
    return {k: cols[k][i] for k in cols}


def best_pos(attrs):
    pr = pos_ratings(lambda k: attrs.get(k, 0.0), lambda k: k in attrs)
    name = max(pr, key=lambda p: pr[p])
    return name, pr[name], pr


def linfit(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    b = sxy / sxx if sxx > 0 else 1.0
    return my - b * mx, b


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else 0.0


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
    d, n = len(X[0]), len(X)
    xm = [sum(x[j] for x in X) / n for j in range(d)]
    ym = sum(y) / n
    Xc = [[x[j] - xm[j] for j in range(d)] for x in X]
    A = [[sum(x[i] * x[j] for x in Xc) + (lam if i == j else 0.0) for j in range(d)]
         for i in range(d)]
    b = [sum(x[i] * (yy - ym) for x, yy in zip(Xc, y)) for i in range(d)]
    w = solve(A, b)
    return lambda x: ym + sum(wi * (xi - mj) for wi, xi, mj in zip(w, x, xm))


def kcenter(X, k, start, skip=()):
    n = len(X)
    dist = lambda a, b: sum((p - q) ** 2 for p, q in zip(a, b))
    chosen = list(start)
    best = [min(dist(X[i], X[s]) for s in chosen) for i in range(n)]
    out = []
    while len(out) < k:
        nxt = max(range(n), key=lambda i: best[i])
        if best[nxt] <= 0:
            break
        out.append(nxt)
        for i in range(n):
            d = dist(X[i], X[nxt])
            if d < best[i]:
                best[i] = d
    return out


def get_label(i, labels):
    if i in labels:
        return True
    if spent() >= BUDGET:
        return False
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


# ---------------------------------------------------------------- main
def main():
    n, cols = load(DATA)
    print(f"Loaded {n} players.")
    has = lambda k: k in cols

    # position-rating features for every player
    P = []
    for i in range(n):
        pr = pos_ratings(lambda k, i=i: cols[k][i] if k in cols else 0.0, has)
        P.append([pr[p] for p in POSITIONS])
    bests = [max(r) for r in P]

    # ---- labels: the youngsters, then spread-out players
    labels = {}
    for i in YOUNGSTERS:
        get_label(i, labels)
    d = len(P[0])
    mu = [sum(r[j] for r in P) / n for j in range(d)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in P) / n) or 1.0 for j in range(d)]
    Z = [[(r[j] - mu[j]) / sd[j] for j in range(d)] + [(bests[i] - sum(bests) / n) / 5.0]
         for i, r in enumerate(P)]
    for i in kcenter(Z, BUDGET - len(labels), list(labels)):
        if len(labels) >= BUDGET or not get_label(i, labels):
            break
    L = sorted(labels)
    print(f"Labelled {len(L)} players (spent={spent()}): the 10 youngsters + spread-out sample.")

    # ---- calibrate OVR ~ a + b * best position rating
    x = [bests[i] for i in L]
    y = [float(labels[i]["OVR+"]) for i in L]
    a, b = linfit(x, y)
    rmse = math.sqrt(sum((a + b * xi - yi) ** 2 for xi, yi in zip(x, y)) / len(y))
    print(f"Model: OVR = {a:.2f} + {b:.3f} * best-position rating; "
          f"RMSE {rmse:.2f}, r = {pearson(x, y):.3f} on labelled players.")
    # cross-check: ridge on all position ratings
    Xl = [P[i] + [bests[i]] for i in L]
    err = 0.0
    for k in range(len(L)):
        f = ridge_fit(Xl[:k] + Xl[k + 1:], y[:k] + y[k + 1:], 10.0)
        err += (f(Xl[k]) - y[k]) ** 2
    print(f"Cross-check: ridge on all position ratings, LOO RMSE {math.sqrt(err / len(L)):.2f}.")
    slope = b if b > 0 else 1.0

    # ---- trainable attributes
    trainable = sorted({k for w in POSITIONS.values() for k in w if k in cols})
    trainable = [k for k in trainable if k not in FACE and k not in ("Weak foot", "Skill moves")]

    advice = {}
    print(f"\nEach attribute raised by +{STEP:.0f} (capped at {CAP:.0f}); "
          f"predicted OVR gain shown.")
    print(f"{'row':>5} {'OVR':>5} {'Age':>4} {'pos':>4}  {'advice':<18} {'gain':>5}   runners-up")
    for i in YOUNGSTERS:
        attrs = player_attrs(cols, i)
        pname, cur, _ = best_pos(attrs)
        gains = []
        for k in trainable:
            v = attrs[k]
            nv = min(CAP, v + STEP)
            if nv <= v:
                gains.append((0.0, 0.0, k, pname))
                continue
            new = dict(attrs)
            new[k] = nv
            np_, nb, _ = best_pos(new)
            gains.append((slope * (nb - cur), CAP - v, k, np_))
        gains.sort(key=lambda t: (-round(t[0], 6), -t[1], t[2]))
        top = gains[0]
        advice[str(i)] = top[2]
        o = float(labels[i]["OVR+"]) if i in labels else float("nan")
        ag = float(labels[i]["Age-"]) if i in labels else float("nan")
        ru = ", ".join(f"{g[2]} +{g[0]:.2f}" for g in gains[1:3])
        note = f" (-> {top[3]})" if top[3] != pname else ""
        print(f"{i:>5} {o:>5.0f} {ag:>4.0f} {pname:>4}  {top[2]:<18} {top[0]:>+5.2f}   {ru}{note}")

    print("\nRead it as: the advised stat carries the most weight in the player's best "
          "role (or lifts him into a better one), with room left to grow.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
