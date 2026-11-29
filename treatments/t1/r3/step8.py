"""step8.py - Which one stat should each youngster work on to raise his rating the most?

How the answer is built:
  1. Overall rating (OVR+) in FIFA-style games is a weighted mix of the detailed
     stats, and the weights depend on the player's position. We use the
     FIFA-style position templates from step 2. Each youngster's best position
     is the template with the highest score on his free stats.
  2. Labels (at most 50):
       - the 10 youngsters themselves, to see their true rating and age;
       - 40 pool players who share a youngster's best position and look like
         him. They are chosen to be spread out, so the slopes can be estimated.
  3. Model for each position group:
       OVR = intercept + b * (position template score) + small corrections.
     b is fitted on all labelled players. The corrections are fitted with
     ridge on the group's labelled players, using all detailed stats. Lambda
     is chosen by leave-one-out error. Large lambda keeps the template.
     Every stat's weight = template weight + correction, and it is never
     allowed below 0.
  4. Advice: for each stat the player can train, gain = weight * (+5 points,
     capped at 99). The stat with the biggest gain is the advice. Face stats
     (PAC, SHO, ...) are summaries of detailed stats, so they are left out.
     Weak foot and Skill moves do not feed into OVR, so they are left out too.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
GOALS = ("OVR+", "Age-")
YOUNG = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 5.0
CAP = 99.0
POOL_NEAR = 60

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
NOT_OVR = ("Weak foot", "Skill moves")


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
    X = [[to_float(r[idx[n]]) if idx[n] < len(r) else None for n in names] for r in rows]
    for j in range(len(names)):
        vals = [x[j] for x in X if x[j] is not None]
        mu = sum(vals) / len(vals) if vals else 0.0
        for x in X:
            if x[j] is None:
                x[j] = mu
    return names, X


def pos_ratings(idx, x):
    out = {}
    for p, w in POS.items():
        tot = s = 0.0
        for a, wt in w.items():
            if a in idx:
                s += wt * x[idx[a]]
                tot += wt
        out[p] = s / tot if tot else 0.0
    return out


def inverse(A):
    n = len(A)
    M = [A[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] if abs(M[c][c]) > 1e-12 else 1e-12
        inv = 1.0 / piv
        M[c] = [v * inv for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                Mr, Mc = M[r], M[c]
                for k in range(2 * n):
                    Mr[k] -= f * Mc[k]
    return [row[n:] for row in M]


def dual_ridge(Xs, ys, lam):
    """Ridge in dual form. Returns (weights, closed-form LOO RMSE)."""
    n, m = len(Xs), len(Xs[0])
    ybar = sum(ys) / n
    xbar = [sum(x[j] for x in Xs) / n for j in range(m)]
    Xc = [[x[j] - xbar[j] for j in range(m)] for x in Xs]
    yc = [y - ybar for y in ys]
    K = [[sum(a * b for a, b in zip(Xc[i], Xc[j])) for j in range(n)] for i in range(n)]
    A = [[K[i][j] + (lam if i == j else 0.0) for j in range(n)] for i in range(n)]
    Ainv = inverse(A)
    alpha = [sum(Ainv[i][j] * yc[j] for j in range(n)) for i in range(n)]
    w = [sum(alpha[i] * Xc[i][j] for i in range(n)) for j in range(m)]
    err = 0.0
    for i in range(n):
        fit = sum(K[i][j] * alpha[j] for j in range(n))
        h = sum(K[i][j] * Ainv[j][i] for j in range(n)) + 1.0 / n
        res = (yc[i] - fit) / max(1.0 - h, 1e-6)
        err += res * res
    return w, math.sqrt(err / n)


def main():
    names, R = load()
    n = len(R)
    idx = {nm: k for k, nm in enumerate(names)}
    young = [i for i in YOUNG if 0 <= i < n]

    PR = [pos_ratings(idx, x) for x in R]
    best = [max(pr, key=pr.get) for pr in PR]

    # Trainable detailed stats per group.
    detailed = [nm for nm in names if nm not in MAIN6 and nm not in NOT_OVR]
    gk_stats = [nm for nm in detailed if nm.startswith("GK ")]
    out_stats = [nm for nm in detailed if not nm.startswith("GK ")]

    def stats_for(g):
        return gk_stats + ["Reactions"] if g == "GK" else out_stats

    # Pool spread of each stat (for distances).
    sd = []
    for j in range(len(names)):
        col = [x[j] for x in R]
        m_ = sum(col) / n
        sd.append(math.sqrt(sum((c - m_) ** 2 for c in col) / n) or 1.0)

    def tdist(a, b, g):
        cols = [idx[s] for s in POS[g] if s in idx]
        return sum(((R[a][j] - R[b][j]) / sd[j]) ** 2 for j in cols)

    labels = {}

    def buy(i):
        if i in labels:
            return True
        try:
            lab = label(i)
        except BudgetSpent:
            return False
        o, a = to_float(lab.get("OVR+")), to_float(lab.get("Age-"))
        if o is not None:
            labels[i] = (o, a)
        return True

    # 1. Label the youngsters.
    for i in young:
        buy(i)
    print(f"Youngsters labelled: {spent()}")

    # 2. Label look-alike players from each youngster's position group.
    groups = {}
    for i in young:
        groups.setdefault(best[i], []).append(i)
    left = BUDGET - spent()
    quota = {}
    tot_y = sum(len(v) for v in groups.values())
    for g, ys_ in groups.items():
        quota[g] = int(left * len(ys_) / tot_y)
    extra = left - sum(quota.values())
    for g in sorted(groups, key=lambda g: -len(groups[g])):
        if extra <= 0:
            break
        quota[g] += 1
        extra -= 1

    yset = set(young)
    for g, ys_ in groups.items():
        members = [i for i in range(n) if best[i] == g and i not in yset]
        members.sort(key=lambda i: min(tdist(i, y, g) for y in ys_))
        near = members[:max(POOL_NEAR, quota[g] * 4)]
        chosen = list(ys_)
        picks = []
        while len(picks) < quota[g] and near:
            p = max(near, key=lambda i: min(tdist(i, c, g) for c in chosen)
                    - 0.3 * min(tdist(i, y, g) for y in ys_))
            near.remove(p)
            chosen.append(p)
            picks.append(p)
        for p in picks:
            if spent() >= BUDGET or not buy(p):
                break
    print(f"Labelled {spent()} pool players (budget {BUDGET})")

    # 3a. Global slope of OVR on best-position template score.
    ids = list(labels)
    xs = [PR[i][best[i]] for i in ids]
    ys = [labels[i][0] for i in ids]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else 1.0
    if not (0.2 <= b <= 2.0):
        b = min(max(b, 0.2), 2.0)
    res = [y - (my + b * (x - mx)) for x, y in zip(xs, ys)]
    rmse0 = math.sqrt(sum(r * r for r in res) / len(res))
    print(f"Template model: OVR ~ {b:.2f} x best-position score (RMSE {rmse0:.2f})")

    # 3b. Per-group corrections.
    weights = {}
    for g in groups:
        st = stats_for(g)
        tmpl = POS[g]
        tot = sum(wt for a, wt in tmpl.items() if a in idx)
        prior = {s: b * tmpl.get(s, 0) / tot for s in st}
        gids = [i for i in ids if best[i] == g]
        corr = {s: 0.0 for s in st}
        info = "template only"
        if len(gids) >= 5:
            Xs = [[R[i][idx[s]] for s in st] for i in gids]
            rs = [labels[i][0] - b * PR[i][g] for i in gids]
            bestfit = None
            for lam in (300.0, 1000.0, 3000.0, 10000.0, 30000.0, 1e5, 1e6):
                w, r = dual_ridge(Xs, rs, lam)
                if bestfit is None or r < bestfit[0]:
                    bestfit = (r, lam, w)
            r, lam, w = bestfit
            corr = {s: wv for s, wv in zip(st, w)}
            info = f"{len(gids)} labels, lambda={lam:g}, LOO RMSE={r:.2f}"
        weights[g] = {s: max(0.0, prior[s] + corr[s]) for s in st}
        print(f"  group {g:<3}: {info}")

    # 4. Advice.
    advice = {}
    print(f"\nGain in OVR from +{STEP:.0f} points on one stat (capped at {CAP:.0f}):")
    for i in young:
        g = best[i]
        w = weights[g]
        gains = {}
        for s, wv in w.items():
            room = max(0.0, min(STEP, CAP - R[i][idx[s]]))
            gains[s] = wv * room
        ranked = sorted(gains, key=lambda s: (-gains[s], -POS[g].get(s, 0), s))
        top = ranked[0]
        advice[str(i)] = top
        o, a = labels.get(i, (None, None))
        lab = (f"OVR {o:.0f}, age {a:.0f}" if o is not None and a is not None
               else "label unavailable")
        print(f"row {i:>4} ({g}, {lab}): work on {top}")
        for s in ranked[:3]:
            print(f"     {s:<20} now {R[i][idx[s]]:>5.1f}  gain +{gains[s]:.2f}")
    print("(Gains come from a model fitted on labelled look-alike players; "
          "they are estimates, not guarantees.)")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
