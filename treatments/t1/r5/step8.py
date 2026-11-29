"""Step 8: which one stat should each youngster work on to raise his rating most?

Approach:
  1. The youngsters are pool rows 8, 263, 311, 398, 433, 443, 466, 477, 501
     and 899. Their OVR+ and Age- are bought first (10 labels). This anchors
     every local model at the player himself.
  2. A player's rating depends on stats that matter for his kind of player.
     The free stats describe that kind. Each player gets a profile: his
     standardised face and keeper stats minus his own average, so the
     profile is about shape, not level. The other 40 labels go round-robin
     to the unlabelled pool players whose profile is closest to each
     youngster (4 neighbours each). Every local model then has nearby
     examples.
  3. For each youngster, fit a ridge regression of OVR+ on the detailed
     trainable stats (sub-stats only). Face stats (PAC, SHO, ...) are left
     out because they are summaries of the sub-stats. Weak foot and Skill
     moves are left out because they are star ratings, not trainable stats.
     Outfield players do not use the keeper stats; keepers use only keeper
     stats plus a few general stats. Labelled players are weighted by a
     Gaussian kernel on profile distance to the youngster. The penalty is
     chosen once by leave-one-out error on the unweighted fit.
  4. Each stat's coefficient is the rating gain per extra point. The
     expected gain from training it is
         coef * min(10, 99 - current value),
     so a stat that is already near its ceiling cannot gain much. The advice
     is the stat with the largest expected gain.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
YOUNG = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 10.0
CAP = 99.0

FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
NOT_TRAINABLE = set(FACE) | {"Weak foot", "Skill moves"}
GK_GENERAL = ["Reactions", "Composure", "Jumping", "Strength", "Long Passing",
              "Short Passing", "Agility"]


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


def gram(X, y, w=None):
    d = len(X[0])
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    if w is None:
        w = [1.0] * len(y)
    for xi, yi, wi in zip(X, y, w):
        for i in range(d):
            xii = xi[i] * wi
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


def predict(w, x):
    return sum(a * b for a, b in zip(w, x))


def loo_lambda(X, y, lams=(1.0, 3.0, 10.0, 30.0, 100.0)):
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

    def g(i, c):
        v = rows[i][col[c]]
        return col_means[c] if v is None else v

    pool_mu = {c: mean([g(i, c) for i in range(n)]) for c in free}
    pool_sd = {c: std([g(i, c) for i in range(n)]) for c in free}

    def is_keeper(i):
        fs = sorted((g(i, c) for c in FACE), reverse=True)
        return mean([g(i, c) for c in GK]) > mean(fs[:4])

    keeper = [is_keeper(i) for i in range(n)]

    # Profile: shape of the face + keeper stats, level removed.
    prof_cols = FACE + GK
    prof = []
    for i in range(n):
        z = [(g(i, c) - pool_mu[c]) / pool_sd[c] for c in prof_cols]
        m = mean(z)
        prof.append([v - m for v in z])

    def pdist(a, b):
        return math.sqrt(sum((p - q) ** 2 for p, q in zip(prof[a], prof[b])))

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

    young = [i for i in YOUNG if 0 <= i < n]
    for i in young:
        buy(i)
    print(f"Labelled the {len(labels)} youngsters")

    # Neighbours of each youngster, round-robin until the budget is spent.
    neigh = {y: sorted((j for j in range(n) if j not in young),
                       key=lambda j: pdist(y, j)) for y in young}
    ptr = {y: 0 for y in young}
    while spent() < BUDGET:
        progress = False
        for y in young:
            if spent() >= BUDGET:
                break
            lst = neigh[y]
            while ptr[y] < len(lst) and lst[ptr[y]] in labels:
                ptr[y] += 1
            if ptr[y] < len(lst):
                if buy(lst[ptr[y]]):
                    progress = True
                ptr[y] += 1
        if not progress:
            break
    print(f"Labelled neighbours too (total {spent()}/{BUDGET})")

    L = list(labels)
    yo = [labels[i]["OVR+"] for i in L]

    trainable = [c for c in free if c not in NOT_TRAINABLE]
    out_feats = [c for c in trainable if c not in GK]
    gk_feats = GK + [c for c in GK_GENERAL if c in col]

    def design(i, feats):
        return [1.0] + [(g(i, c) - pool_mu[c]) / pool_sd[c] for c in feats]

    lam_cache = {}

    def lam_for(feats_key, feats):
        if feats_key not in lam_cache:
            Xl = [design(i, feats) for i in L]
            lam_cache[feats_key] = loo_lambda(Xl, yo)
            print(f"  {feats_key} model: lambda={lam_cache[feats_key][0]}, "
                  f"LOO RMSE {lam_cache[feats_key][1]:.2f}")
        return lam_cache[feats_key][0]

    advice = {}
    print()
    print("Advice per youngster (expected OVR gain from +"
          f"{STEP:.0f} points, capped at {CAP:.0f}):")
    for y in young:
        kp = keeper[y]
        feats = gk_feats if kp else out_feats
        key = "keeper" if kp else "outfield"
        lam = lam_for(key, feats)
        ds = [pdist(y, j) for j in L]
        others = sorted(d for j, d in zip(L, ds) if j != y)
        h = others[len(others) // 2] if others else 1.0
        h = h if h > 1e-6 else 1.0
        wts = [math.exp(-0.5 * (d / h) ** 2) + 0.05 for d in ds]
        sw = sum(wts)
        wts = [w * len(wts) / sw for w in wts]
        Xl = [design(i, feats) for i in L]
        A, b = gram(Xl, yo, wts)
        w = ridge_from_gram(A, b, lam)
        gains = []
        for k, c in enumerate(feats):
            per_pt = w[k + 1] / pool_sd[c]
            room = max(0.0, min(STEP, CAP - g(y, c)))
            gains.append((per_pt * room, per_pt, c))
        gains.sort(key=lambda t: -t[0])
        best = gains[0][2]
        advice[str(y)] = best
        ovr, age = labels[y]["OVR+"], labels[y]["Age-"]
        top3 = ", ".join(f"{c} ({gn:+.2f}, now {g(y, c):.0f})"
                         for gn, _, c in gains[:3])
        print(f"  row {y:>4} ({key}, OVR {ovr:.0f}, age {age:.0f}): "
              f"work on {best}")
        print(f"      top stats: {top3}")

    print(f"Labels used: {spent()}/{BUDGET}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
