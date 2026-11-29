"""step5.py - Why are the low-rated players low-rated?

Approach:
  1. Low-rated players can only be found with the label oracle, so we spend at
     most 50 labels on a sample that covers the whole range. Pool players are
     sorted by a free "best position" rating (FIFA-style weighted averages, as
     in step 2). We cut that order into 50 equal slices and pick one player at
     random from each slice. This gives plenty of weak and strong players.
  2. We split the labelled players by their true OVR+. The bottom 30% are
     "low-rated" and everyone else is the comparison group.
  3. For every free stat we compute the gap between the groups:
     gap = (mean of others - mean of low-rated) / pooled SD (Cohen's d).
     A stat "is to blame" when low-rated players fall far behind on it.
     The goal columns OVR+ and Age- are not free stats, so they are excluded.
  4. A bootstrap over the labelled players shows how stable each stat's rank
     is. We also report each stat's Spearman correlation with OVR+.
  5. Blame ranking: the largest gap comes first. Only stats where low-rated
     players are actually lower count.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
GOALS = ("OVR+", "Age-")
LOW_SHARE = 0.30
BOOT = 500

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


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def load():
    with open(DATA, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    names = [h for h in header if h not in GOALS]
    idx = {h: k for k, h in enumerate(header)}
    X = []
    for r in rows:
        X.append([to_float(r[idx[n]]) if idx[n] < len(r) else None for n in names])
    for j in range(len(names)):
        vals = [x[j] for x in X if x[j] is not None]
        mu = sum(vals) / len(vals) if vals else 0.0
        for x in X:
            if x[j] is None:
                x[j] = mu
    return names, X


def best_position(names, x):
    idx = {n: k for k, n in enumerate(names)}
    best = None
    for w in POS.values():
        tot = s = 0.0
        for a, wt in w.items():
            if a in idx:
                s += wt * x[idx[a]]
                tot += wt
        if tot:
            v = s / tot
            best = v if best is None else max(best, v)
    return best if best is not None else 0.0


def gaps(names, X, ids, ovr):
    """Cohen's d (others minus low-rated) for every stat."""
    order = sorted(ids, key=lambda i: ovr[i])
    k = max(2, int(round(LOW_SHARE * len(order))))
    low, rest = order[:k], order[k:]
    out = {}
    for j, n in enumerate(names):
        a = [X[i][j] for i in low]
        b = [X[i][j] for i in rest]
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        va = sum((v - ma) ** 2 for v in a) / max(len(a) - 1, 1)
        vb = sum((v - mb) ** 2 for v in b) / max(len(b) - 1, 1)
        sp = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(len(a) + len(b) - 2, 1))
        out[n] = ((mb - ma) / sp if sp > 1e-9 else 0.0, ma, mb)
    return out, low, rest


def spearman(xs, ys):
    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    syy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return sxy / (sxx * syy) if sxx and syy else 0.0


def main():
    random.seed(5)
    names, X = load()
    n = len(X)

    # 1. Label a sample that is spread over the free best-position rating.
    order = sorted(range(n), key=lambda i: best_position(names, X[i]))
    step = n / BUDGET
    chosen = []
    for k in range(BUDGET):
        lo, hi = int(k * step), max(int((k + 1) * step), int(k * step) + 1)
        sl = order[lo:hi]
        if sl:
            chosen.append(random.choice(sl))
    ovr = {}
    for i in chosen:
        if i in ovr:
            continue
        try:
            lab = label(i)
        except BudgetSpent:
            break
        o = to_float(lab.get("OVR+"))
        if o is not None:
            ovr[i] = o
    ids = list(ovr)
    print(f"Labelled {spent()} players (budget {BUDGET})")

    # 2-3. Gap between low-rated and other players.
    g, low, rest = gaps(names, X, ids, ovr)
    cut = max(ovr[i] for i in low)
    print(f"Low-rated group: bottom {LOW_SHARE:.0%} of labelled players "
          f"({len(low)} players, OVR+ <= {cut:.1f}); comparison group: {len(rest)} players")

    # 4. Bootstrap rank stability.
    top3_count = {nm: 0 for nm in names}
    for _ in range(BOOT):
        bs = [random.choice(ids) for _ in ids]
        # Give duplicate picks unique keys so they count separately.
        keys = list(range(len(bs)))
        Xb = [X[i] for i in bs]
        ob = {k: ovr[i] for k, i in zip(keys, bs)}
        gb, _, _ = gaps(names, Xb, keys, ob)
        for nm in sorted(names, key=lambda s: -gb[s][0])[:3]:
            top3_count[nm] += 1

    rho = {nm: spearman([X[i][j] for i in ids], [ovr[i] for i in ids])
           for j, nm in enumerate(names)}

    # 5. Ranking.
    ranked = sorted(names, key=lambda s: -g[s][0])
    print(f"\n{'stat':<20} {'low mean':>9} {'others':>8} {'gap(d)':>7} {'rho':>6} {'top3 %':>7}")
    for nm in ranked[:12]:
        d, ma, mb = g[nm]
        print(f"{nm:<20} {ma:>9.1f} {mb:>8.1f} {d:>7.2f} {rho[nm]:>+6.2f} "
              f"{100 * top3_count[nm] / BOOT:>6.0f}%")
    print("...")
    print("Stats where low-rated players are NOT behind (least blame):")
    for nm in ranked[-3:]:
        d, ma, mb = g[nm]
        print(f"  {nm:<20} gap {d:+.2f}")

    blame = [nm for nm in ranked if g[nm][0] > 0][:3]
    print("\nAnswer: low-rated players are low-rated mostly because they fall furthest behind on:")
    for r, nm in enumerate(blame, 1):
        d, ma, mb = g[nm]
        print(f"  {r}. {nm}: {ma:.1f} vs {mb:.1f} for the rest ({d:.2f} SD lower)")
    print("(This is an association in a labelled sample of 50 players. It does not prove cause.)")
    print(json.dumps({"stats": blame}))


if __name__ == "__main__":
    main()
