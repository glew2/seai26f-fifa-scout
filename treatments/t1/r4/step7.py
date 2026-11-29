"""
step7.py - "Show me the best trade-offs between how good a player is and how
            young he is"

Approach (standard library only):
  1. Read the free columns for all 1,000 scout players. Build features as in
     earlier steps: rough position ratings (the best position drives OVR), top
     face stats, and a pace-vs-experience signal (young players tend to be
     quick but less composed).
  2. The answer is the Pareto front on (OVR high, Age low). A player is on the
     front when no other player is at least as good AND at least as young, and
     strictly better in one of the two. Only true labels can confirm that, so
     we spend the 50-label budget to find front players:
       - 20 labels by greedy k-center (farthest point), so the models see
         every kind of player;
       - then rounds of 5. In each round we fit ridge models
         (free features -> OVR+ and Age-) and give every unlabelled player an
         optimistic point: pred OVR + k*err and pred Age - k*err. We then
         label the players whose optimistic point adds the most hypervolume
         to the current labelled front. Within a batch the choice is greedy,
         and each pick is added at its predicted value, so the batch spreads
         along the front.
  3. The front is the non-dominated set of the labelled players, using their
     true OVR and Age. We list it from youngest to best rated. We also list
     unlabelled players that the models think might still reach the front,
     as leads for the scout. These are not part of the answer.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
PHASE1 = 20
BATCH = 5
LAM = 3.0
KAPPA = 1.0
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
        known = [v for v in vals if v is not None]
        m = sum(known) / len(known) if known else 0.0
        cols[h] = [m if v is None else v for v in vals]
    return len(data), cols


def features(n, cols):
    has = lambda k: k in cols
    out = []
    for i in range(n):
        g = lambda k: cols[k][i] if k in cols else 0.0
        pos = []
        for _, w in POSITIONS.items():
            ws = [(k, v) for k, v in w.items() if has(k)]
            tot = sum(v for _, v in ws) or 1.0
            pos.append(sum(g(k) * v for k, v in ws) / tot)
        row = pos + [max(pos), max(pos[:-1])]
        six = sorted((g(c) for c in FACE if has(c)), reverse=True)
        row += (six + [0.0] * 3)[:3]
        for k in ("Reactions", "Composure", "Skill moves", "Weak foot",
                  "Acceleration", "Sprint Speed", "Agility", "Stamina", "Strength"):
            row.append(g(k))
        pace = (g("Acceleration") + g("Sprint Speed")) / 2
        exp_ = (g("Reactions") + g("Composure")) / 2
        row.append(pace - exp_)
        row.append(max(pos) - exp_)
        out.append(row)
    d = len(out[0])
    mu = [sum(r[j] for r in out) / n for j in range(d)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in out) / n) or 1.0 for j in range(d)]
    return [[(r[j] - mu[j]) / sd[j] for j in range(d)] for r in out]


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
    d, n = len(X[0]), len(X)
    xm = [sum(x[j] for x in X) / n for j in range(d)]
    ym = sum(y) / n
    Xc = [[x[j] - xm[j] for j in range(d)] for x in X]
    A = [[sum(x[i] * x[j] for x in Xc) + (lam if i == j else 0.0) for j in range(d)]
         for i in range(d)]
    b = [sum(x[i] * (yy - ym) for x, yy in zip(Xc, y)) for i in range(d)]
    w = solve(A, b)
    return lambda x: ym + sum(wi * (xi - mj) for wi, xi, mj in zip(w, x, xm))


def fit_with_err(X, y, lam, loo=False):
    """Fit, and estimate the prediction error (LOO if asked, else inflated train RMSE)."""
    f = ridge_fit(X, y, lam)
    if loo:
        err = 0.0
        for k in range(len(X)):
            g = ridge_fit(X[:k] + X[k + 1:], y[:k] + y[k + 1:], lam)
            err += (g(X[k]) - y[k]) ** 2
        e = math.sqrt(err / len(X))
    else:
        tr = math.sqrt(sum((f(x) - t) ** 2 for x, t in zip(X, y)) / len(X))
        d = len(X[0])
        e = tr * math.sqrt(len(X) / max(1.0, len(X) - min(d, len(X) - 2) * 0.5))
    return f, max(e, 1e-6)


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


# ---------------------------------------------------------------- pareto
def dominates(a, b):
    """a, b = (ovr, age). a dominates b: at least as good and young, better in one."""
    return a[0] >= b[0] and a[1] <= b[1] and (a[0] > b[0] or a[1] < b[1])


def front_of(points):
    """points: dict key -> (ovr, age). Returns the keys on the non-dominated front."""
    keys = list(points)
    return [k for k in keys
            if not any(dominates(points[j], points[k]) for j in keys if j != k)]


def hypervolume(pts, ref_o, ref_a):
    """2-D hypervolume (maximise ovr, minimise age) relative to (ref_o, ref_a)."""
    p = [(o - ref_o, ref_a - a) for o, a in pts if o > ref_o and a < ref_a]
    if not p:
        return 0.0
    p.sort(key=lambda t: -t[0])
    hv, best_v = 0.0, 0.0
    for u, v in p:
        if v > best_v:
            hv += u * (v - best_v)
            best_v = v
    return hv


# ---------------------------------------------------------------- main
def main():
    n, cols = load(DATA)
    X = features(n, cols)
    d = len(X[0])
    print(f"Loaded {n} players; {d} engineered free features.")

    labels = {}
    centre = [sum(x[j] for x in X) / n for j in range(d)]
    start = min(range(n), key=lambda i: sum((a - b) ** 2 for a, b in zip(X[i], centre)))
    for i in kcenter(X, PHASE1, start):
        if not get_label(i, labels):
            break
    print(f"Phase 1: labelled {len(labels)} spread-out players.")

    def models(loo=False):
        L = sorted(labels)
        Xl = [X[i] for i in L]
        fo, eo = fit_with_err(Xl, [float(labels[i]["OVR+"]) for i in L], LAM, loo)
        fa, ea = fit_with_err(Xl, [float(labels[i]["Age-"]) for i in L], LAM, loo)
        return fo, fa, eo, ea

    rnd = 1
    while len(labels) < BUDGET and spent() < BUDGET:
        fo, fa, eo, ea = models()
        po = [fo(x) for x in X]
        pa = [fa(x) for x in X]
        ref_o = min(min(po), min(float(v["OVR+"]) for v in labels.values())) - 1.0
        ref_a = max(max(pa), max(float(v["Age-"]) for v in labels.values())) + 1.0
        cur = [(float(labels[i]["OVR+"]), float(labels[i]["Age-"])) for i in labels]
        cur = [cur[k] for k in range(len(cur))
               if not any(dominates(cur[j], cur[k]) for j in range(len(cur)) if j != k)]
        k = min(BATCH, BUDGET - len(labels))
        picks = []
        for _ in range(k):
            base = hypervolume(cur, ref_o, ref_a)
            best_i, best_g = None, -1.0
            for i in range(n):
                if i in labels or i in picks:
                    continue
                opt = (po[i] + KAPPA * eo, pa[i] - KAPPA * ea)
                if any(dominates(c, opt) for c in cur):
                    g = 0.0
                else:
                    g = hypervolume(cur + [opt], ref_o, ref_a) - base
                # tie-break toward optimistic quality-and-youth
                g2 = g + 1e-6 * (opt[0] - opt[1])
                if g2 > best_g:
                    best_i, best_g = i, g2
            if best_i is None:
                break
            picks.append(best_i)
            cur = cur + [(po[best_i], pa[best_i])]
        got = 0
        for i in picks:
            if get_label(i, labels):
                got += 1
        print(f"Round {rnd}: labelled {got} front candidates "
              f"(total {len(labels)}, spent={spent()}; model err OVR {eo:.1f}, Age {ea:.1f}).")
        rnd += 1
        if got == 0:
            break

    # ---- final front on true labels
    pts = {i: (float(labels[i]["OVR+"]), float(labels[i]["Age-"])) for i in labels}
    front = sorted(front_of(pts), key=lambda i: (pts[i][1], -pts[i][0]))

    fo, fa, eo, ea = models(loo=True)
    print(f"Final models (lambda={LAM}): LOO RMSE OVR {eo:.2f}, Age {ea:.2f}.")

    print("\nBest trade-offs between rating and youth (true labels, Pareto front):")
    print(f"{'#':>3} {'row':>5} {'OVR':>6} {'Age':>5}  note")
    for r, i in enumerate(front, 1):
        o, a = pts[i]
        note = ""
        if r == 1:
            note = "youngest on the front"
        if r == len(front):
            note = (note + "; " if note else "") + "highest rated on the front"
        print(f"{r:>3} {i:>5} {o:>6.1f} {a:>5.1f}  {note}")
    print("Read it as: to get a higher rating you must accept an older player; "
          "every player not listed is beaten on both counts by someone listed.")

    # ---- leads: unlabelled players the models think could still be on the front
    fpts = [pts[i] for i in front]
    leads = []
    for i in range(n):
        if i in labels:
            continue
        o, a = fo(X[i]), fa(X[i])
        if not any(dominates(p, (o, a)) for p in fpts):
            leads.append((i, o, a))
    leads.sort(key=lambda t: (t[2], -t[1]))
    if leads:
        print(f"\nUnlabelled leads whose predictions are not beaten by the front "
              f"({len(leads)}; predictions only, not in the answer):")
        for i, o, a in leads[:10]:
            print(f"  row {i:>4}: pred OVR {o:5.1f}, pred Age {a:4.1f}")
    print(f"\nFront size: {len(front)} of {len(labels)} labelled players.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
