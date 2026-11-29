"""Step 7: the best trade-offs between how good a player is and how young he is.

Approach:
  1. The two goals are OVR+ (maximise) and Age- (minimise). A "best
     trade-off" is a Pareto-optimal player: no other player is at least as
     good AND at least as young, and strictly better on one of the two.
  2. Spend the 50-label budget on the pool (scout1000.csv):
     - Seed round: a stratified random sample across a rough rating proxy,
       so the models see weak and strong, old and young players.
     - Active rounds: fit ridge regressions for OVR+ and Age- on the
       labelled players and predict both goals for everyone. Each unlabelled
       player gets an additive-epsilon score: how far his predicted point
       sits behind the current labelled front, with age scaled into OVR
       units. A negative value means he would extend the front. The best
       candidates are bought one at a time. After each pick, his predicted
       point joins the front for the rest of that round ("believer"), so
       the picks spread along the front instead of bunching together.
  3. The final front uses true labels only: the non-dominated labelled
     players, listed from youngest to oldest.
"""
import csv
import json
import os
import random

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED_N = 20
STRATA = 10
ROUND_N = 6
SEED = 7

FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
EXTRA = ["Reactions", "Composure", "Ball Control", "Short Passing", "Vision",
         "Def Awareness", "Finishing", "Positioning", "Strength", "Stamina",
         "Acceleration", "Sprint Speed", "Agility", "Balance", "Jumping",
         "Weak foot", "Skill moves"]


def load():
    with open(PATH, newline="") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = []
        for line in r:
            if not line or all(not v.strip() for v in line):
                continue
            vals = []
            for v in line:
                v = v.strip()
                try:
                    vals.append(None if v in ("?", "") else float(v))
                except ValueError:
                    vals.append(None)
            rows.append(vals)
    return header, rows


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def std(xs):
    if len(xs) < 2:
        return 1.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 or 1.0


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] if abs(M[c][c]) > 1e-12 else 1e-12
        Mc = M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / piv
                if f:
                    Mr = M[r]
                    for k in range(c, n + 1):
                        Mr[k] -= f * Mc[k]
    return [M[i][n] / (M[i][i] if abs(M[i][i]) > 1e-12 else 1e-12) for i in range(n)]


def gram(X, y):
    d = len(X[0])
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for xi, yi in zip(X, y):
        for i in range(d):
            xii = xi[i]
            b[i] += xii * yi
            Ai = A[i]
            for j in range(d):
                Ai[j] += xii * xi[j]
    return A, b


def ridge_from_gram(A, b, lam):
    d = len(b)
    A2 = [row[:] for row in A]
    for i in range(1, d):
        A2[i][i] += lam
    return solve(A2, b)


def ridge_fit(X, y, lam):
    A, b = gram(X, y)
    return ridge_from_gram(A, b, lam)


def predict(w, x):
    return sum(a * b for a, b in zip(w, x))


def loo_lambda(X, y, lams=(1.0, 3.0, 10.0, 30.0)):
    A, b = gram(X, y)
    d = len(b)
    best_lam, best_rmse = None, None
    for lam in lams:
        se = 0.0
        for t in range(len(y)):
            xt, yt = X[t], y[t]
            At = [[A[i][j] - xt[i] * xt[j] for j in range(d)] for i in range(d)]
            bt = [b[i] - xt[i] * yt for i in range(d)]
            w = ridge_from_gram(At, bt, lam)
            se += (predict(w, xt) - yt) ** 2
        rmse = (se / len(y)) ** 0.5
        if best_rmse is None or rmse < best_rmse:
            best_lam, best_rmse = lam, rmse
    return best_lam, best_rmse


def dominates(p, q):
    """p = (ovr, age). p dominates q: at least as good and young, better on one."""
    return p[0] >= q[0] and p[1] <= q[1] and (p[0] > q[0] or p[1] < q[1])


def pareto(points):
    """points: dict id -> (ovr, age). Returns the non-dominated ids."""
    ids = list(points)
    return [i for i in ids
            if not any(dominates(points[j], points[i]) for j in ids if j != i)]


def main():
    header, rows = load()
    col = {h: i for i, h in enumerate(header)}
    n = len(rows)
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]

    col_means = {}
    for c in free:
        vals = [r[col[c]] for r in rows if r[col[c]] is not None]
        col_means[c] = mean(vals)

    def g(r, c):
        v = r[col[c]]
        return col_means[c] if v is None else v

    def feats(r):
        face = [g(r, c) for c in FACE]
        fs = sorted(face, reverse=True)
        top4 = mean(fs[:4])
        top2 = mean(fs[:2])
        keeper = mean([g(r, c) for c in GK])
        is_gk = 1.0 if keeper > top4 else 0.0
        rp = max(top4, keeper) * 0.7 + g(r, "Reactions") * 0.3
        youth = mean([g(r, c) for c in ["Acceleration", "Sprint Speed",
                                         "Agility", "Stamina"]])
        return face + [g(r, c) for c in EXTRA] + [
            keeper, top4, top2, rp, is_gk, is_gk * keeper,
            max(rp - 60, 0.0), youth]

    raw = [feats(r) for r in rows]
    d = len(raw[0])
    mus = [mean([x[j] for x in raw]) for j in range(d)]
    sds = [std([x[j] for x in raw]) for j in range(d)]
    X = [[1.0] + [(x[j] - mus[j]) / sds[j] for j in range(d)] for x in raw]
    rp_idx = 6 + len(EXTRA) + 3
    rp = [x[rp_idx] for x in raw]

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

    # Seed round: stratified random sample over the rating proxy.
    order = sorted(range(n), key=lambda i: rp[i])
    rng = random.Random(SEED)
    per = SEED_N // STRATA
    seed = []
    for s in range(STRATA):
        lo, hi = s * n // STRATA, (s + 1) * n // STRATA
        seed += rng.sample(order[lo:hi], min(per, hi - lo))
    for i in seed:
        buy(i)
    print(f"Seed round: labelled {len(labels)} pool players")

    def true_pt(i):
        return (labels[i]["OVR+"], labels[i]["Age-"])

    # Active rounds: buy players predicted to extend the current front.
    while spent() < BUDGET:
        L = list(labels)
        Xl = [X[i] for i in L]
        yo = [labels[i]["OVR+"] for i in L]
        ya = [labels[i]["Age-"] for i in L]
        wo = ridge_fit(Xl, yo, 10.0)
        wa = ridge_fit(Xl, ya, 10.0)
        k_scale = std(yo) / std(ya)  # converts one year of age into OVR units
        pred = {i: (predict(wo, X[i]), predict(wa, X[i]))
                for i in range(n) if i not in labels}
        front_pts = [true_pt(i) for i in pareto({i: true_pt(i) for i in L})]

        def eps(p):
            # additive epsilon: how much p trails the front (negative = extends it)
            return min(max(f[0] - p[0], (p[1] - f[1]) * k_scale) for f in front_pts)

        k = min(ROUND_N, BUDGET - spent())
        got = 0
        for _ in range(k):
            if not pred:
                break
            best = min(pred, key=lambda i: (eps(pred[i]), -pred[i][0]))
            p = pred.pop(best)
            if buy(best):
                got += 1
            front_pts.append(p)  # believer: treat the guess as on the front
        print(f"Active round: labelled {got} more (total {spent()})")
        if got == 0:
            break

    # Report model quality (for the scout's confidence in the search).
    L = list(labels)
    Xl = [X[i] for i in L]
    lam_o, rm_o = loo_lambda(Xl, [labels[i]["OVR+"] for i in L])
    lam_a, rm_a = loo_lambda(Xl, [labels[i]["Age-"] for i in L])
    print(f"Search models: OVR LOO RMSE {rm_o:.2f} (lambda={lam_o}), "
          f"Age LOO RMSE {rm_a:.2f} (lambda={lam_a})")

    # Final front from true labels only.
    pts = {i: true_pt(i) for i in L}
    front = sorted(pareto(pts), key=lambda i: (pts[i][1], -pts[i][0], i))

    print()
    print("Best trade-offs between rating and youth (Pareto front, youngest first):")
    print(f"{'row':>5} {'OVR':>5} {'Age':>5}")
    for i in front:
        print(f"{i:>5} {pts[i][0]:>5.0f} {pts[i][1]:>5.0f}")
    print("Each listed player: nobody labelled is both at least as good and at "
          "least as young (and strictly better on one).")
    print(f"Front size: {len(front)} of {len(L)} labelled players. "
          f"Labels used: {spent()}/{BUDGET}")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
