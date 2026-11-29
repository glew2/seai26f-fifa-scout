"""step7.py - Best trade-offs between how good a player is (OVR+) and how young he is (Age-).

The answer is a Pareto front. A player is on it when no other player is both
at least as good and at least as young, and strictly better on one of the two.

Both goals are hidden, so:
  1. Exploration: spend 20 labels spread over a free "best position" rating
     (FIFA-style position averages, as in step 2). Within each slice we pick
     the player most different from those already chosen.
  2. Front-hunting rounds of 6 labels each:
       - Fit ridge models for OVR+ and Age- from the free stats. Lambda and
         the feature set are chosen by closed-form leave-one-out error.
       - Drop every unlabelled player who is dominated by a labelled player
         even in an optimistic case (predicted OVR + 1 LOO error, predicted
         Age - 1 LOO error). Such a player cannot be on the front.
       - Among the rest, find the predicted Pareto front. Label players
         spread along it, from the youngest to the strongest. If the front
         has too few players, use the next layer.
  3. The final front uses true labels only. It is the set of non-dominated
     labelled players. We also count unlabelled players that could still
     beat it in the optimistic case, so the scout knows how complete it is.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
EXPLORE = 20
BATCH = 6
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


def engineer(names, x):
    idx = {n: k for k, n in enumerate(names)}
    feats = []
    for w in POS.values():
        tot = s = 0.0
        for a, wt in w.items():
            if a in idx:
                s += wt * x[idx[a]]
                tot += wt
        feats.append(s / tot if tot else 0.0)
    main = [x[idx[c]] for c in MAIN6 if c in idx]
    mm = sum(main) / len(main) if main else 0.0
    return [max(feats)] + feats + [mm]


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


def kernel_ridge(Xs, ys, lam):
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
    loo = math.sqrt(err / n)
    return (lambda x: ybar + sum(wj * (xj - xb) for wj, xj, xb in zip(w, x, xbar))), loo


def fit_best(Z, ids, ys, feature_sets, lams, tag, verbose=True):
    best = None
    for fname, cols in feature_sets.items():
        Xs = [[Z[i][j] for j in cols] for i in ids]
        for lam in lams:
            f, r = kernel_ridge(Xs, ys, lam)
            if best is None or r < best[0]:
                best = (r, fname, lam, f, cols)
    r, fname, lam, f, cols = best
    if verbose:
        print(f"  {tag}: chosen {fname}, lambda={lam}, LOO RMSE={r:.3f}")
    return (lambda z: f([z[j] for j in cols])), r


def dominates(a, b):
    """a, b = (ovr, age). a dominates b: at least as good and young, better on one."""
    return a[0] >= b[0] and a[1] <= b[1] and (a[0] > b[0] or a[1] < b[1])


def pareto_layers(pts):
    """pts: dict id -> (ovr, age). Returns list of layers (lists of ids)."""
    remaining = set(pts)
    layers = []
    while remaining:
        # Sweep: sort by OVR desc, then age asc; keep players younger than all before.
        order = sorted(remaining, key=lambda i: (-pts[i][0], pts[i][1]))
        layer = [i for i in order
                 if not any(dominates(pts[j], pts[i]) for j in remaining)]
        layers.append(layer)
        remaining -= set(layer)
    return layers


def spread_pick(ids, pts, k):
    """Pick k ids spread evenly along the front (sorted by age)."""
    s = sorted(ids, key=lambda i: (pts[i][1], -pts[i][0]))
    if len(s) <= k:
        return s
    if k == 1:
        return [s[len(s) // 2]]
    out = []
    for t in range(k):
        i = s[round(t * (len(s) - 1) / (k - 1))]
        if i not in out:
            out.append(i)
    for i in s:
        if len(out) >= k:
            break
        if i not in out:
            out.append(i)
    return out


def main():
    names, R = load()
    n = len(R)

    E = [engineer(names, x) for x in R]
    full = [e + x for e, x in zip(E, R)]
    m = len(full[0])
    mu = [sum(r[j] for r in full) / n for j in range(m)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in full) / n) or 1.0 for j in range(m)]
    Z = [[(v - a) / s for v, a, s in zip(r, mu, sd)] for r in full]
    ne = len(E[0])
    feature_sets = {
        "best-position": [0],
        "position ratings": list(range(ne)),
        "all stats": list(range(m)),
    }
    lams = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]

    labels = {}

    def buy(i):
        if i in labels:
            return True
        try:
            lab = label(i)
        except BudgetSpent:
            return False
        o, a = to_float(lab.get("OVR+")), to_float(lab.get("Age-"))
        if o is not None and a is not None:
            labels[i] = (o, a)
        return True

    # 1. Exploration.
    order = sorted(range(n), key=lambda i: E[i][0])
    chosen = []

    def dist(a, b):
        return sum((Z[a][j] - Z[b][j]) ** 2 for j in range(ne))

    step = n / EXPLORE
    for k in range(EXPLORE):
        lo, hi = int(k * step), max(int((k + 1) * step), int(k * step) + 1)
        bin_ = order[lo:hi]
        if not bin_:
            continue
        if not chosen:
            pick = bin_[len(bin_) // 2]
        else:
            pick = max(bin_, key=lambda i: min(dist(i, c) for c in chosen))
        chosen.append(pick)
    for i in chosen:
        if not buy(i):
            break
    print(f"Exploration labelled: {spent()} players")

    # 2. Front-hunting rounds.
    def predict():
        ids = list(labels)
        fo, ro = fit_best(Z, ids, [labels[i][0] for i in ids], feature_sets, lams, "", False)
        fa, ra = fit_best(Z, ids, [labels[i][1] for i in ids], feature_sets, lams, "", False)
        return [fo(z) for z in Z], [fa(z) for z in Z], ro, ra

    def open_candidates(po, pa, ro, ra):
        lab_front = pareto_layers(labels)[0] if labels else []
        out = []
        for i in range(n):
            if i in labels:
                continue
            opt = (po[i] + ro, pa[i] - ra)
            if not any(dominates(labels[j], opt) for j in lab_front):
                out.append(i)
        return out

    rnd = 0
    while spent() < BUDGET:
        rnd += 1
        po, pa, ro, ra = predict()
        cand = open_candidates(po, pa, ro, ra)
        if not cand:
            cand = [i for i in range(n) if i not in labels]
        if not cand:
            break
        pts = {i: (po[i], pa[i]) for i in cand}
        layers = pareto_layers(pts) if len(cand) <= 400 else None
        if layers is None:
            # Keep it fast: only rank the most promising candidates.
            top = sorted(cand, key=lambda i: -(po[i] - pa[i]))[:200]
            top += sorted(cand, key=lambda i: pa[i])[:100]
            top += sorted(cand, key=lambda i: -po[i])[:100]
            pts = {i: pts[i] for i in set(top)}
            layers = pareto_layers(pts)
        take = min(BATCH, BUDGET - spent())
        picks = []
        for layer in layers:
            if len(picks) >= take:
                break
            picks += spread_pick(layer, pts, take - len(picks))
        got = 0
        for i in picks:
            if not buy(i):
                break
            got += 1
        print(f"  round {rnd}: {len(cand)} players could still reach the front; "
              f"labelled {got}, total {spent()}")
        if got == 0:
            break
    print(f"Labelled {spent()} pool players (budget {BUDGET})")

    # 3. Final front on true labels.
    print("Final models:")
    ids = list(labels)
    fo, ro = fit_best(Z, ids, [labels[i][0] for i in ids], feature_sets, lams, "OVR+")
    fa, ra = fit_best(Z, ids, [labels[i][1] for i in ids], feature_sets, lams, "Age-")
    po = [fo(z) for z in Z]
    pa = [fa(z) for z in Z]
    still_open = open_candidates(po, pa, ro, ra)

    front = pareto_layers(labels)[0]
    front.sort(key=lambda i: (labels[i][1], -labels[i][0]))

    print("\nBest trade-offs between rating and age (youngest first).")
    print("Each player: nobody labelled is both better and younger.")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5}  note")
    for k, i in enumerate(front):
        o, a = labels[i]
        note = ""
        if k == 0:
            note = "youngest on the front"
        if k == len(front) - 1:
            note = "highest rated on the front" if not note else note + ", highest rated"
        print(f"{i:>5} {o:>6.1f} {a:>5.1f}  {note}")
    for k in range(1, len(front)):
        prev, cur = labels[front[k - 1]], labels[front[k]]
        da, do = cur[1] - prev[1], cur[0] - prev[0]
        if da > 0:
            print(f"  {front[k - 1]} -> {front[k]}: +{da:.0f} years buys +{do:.1f} OVR "
                  f"({do / da:.1f} OVR per year)")
    print(f"\n{len(front)} players on the front out of {len(labels)} labelled.")
    print(f"{len(still_open)} unlabelled players could still join it in an optimistic case "
          f"(pred OVR + {ro:.1f}, pred Age - {ra:.1f}); the front is built from true labels only.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
