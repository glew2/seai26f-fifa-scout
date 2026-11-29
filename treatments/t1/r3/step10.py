"""step10.py - Does our scouting method beat just picking players at random?

How the test works (at most 50 labels in total):
  1. Random baseline: label 15 players drawn uniformly at random from the
     pool. Because they are random, they show what "just picking at random"
     gives. They also give fair estimates of the pool's mean and spread of
     OVR+ and Age-.
  2. Our method: the scouting method from the earlier steps. It uses
     FIFA-style position ratings plus all free stats, and ridge models for
     OVR+ and Age-. Lambda and the feature set are chosen by closed-form
     leave-one-out error. Training starts on the random labels. In rounds of
     7, it labels the players the models think are most "good and young".
     That is 35 more labels.
  3. Our picks: the 10 best players the method itself chose, ranked by true
     labels.
     Quality score = z(OVR) - z(Age). The z-scores use the random sample's
     mean and SD, which estimate the pool.
  4. Comparison on true labels:
       - mean score, OVR and age of our 10 picks vs the random players;
       - bootstrap 95% interval for the difference in mean score;
       - the chance that 10 random players would score as well as our picks;
       - a tougher baseline: label 35 players at random, then keep the best 10.
     Verdict "yes" if our picks beat random and the interval stays above 0.
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
RANDOM_N = 15
BATCH = 7
N_PICKS = 10
BOOT = 4000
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


def fit_best(Z, ids, ys, feature_sets, lams):
    best = None
    for fname, cols in feature_sets.items():
        Xs = [[Z[i][j] for j in cols] for i in ids]
        for lam in lams:
            f, r = kernel_ridge(Xs, ys, lam)
            if best is None or r < best[0]:
                best = (r, fname, lam, f, cols)
    r, fname, lam, f, cols = best
    return (lambda z: f([z[j] for j in cols])), r, fname, lam


def mean_sd(v):
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1))
    return m, sd


def main():
    random.seed(10)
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

    # 1. Random baseline sample.
    rand_ids = random.sample(range(n), RANDOM_N)
    for i in rand_ids:
        if not buy(i):
            break
    rand_ids = [i for i in rand_ids if i in labels]
    print(f"Random baseline: labelled {len(rand_ids)} players picked uniformly at random")

    # 2. Our method: model-guided picks.
    method_ids = []
    rnd = 0
    while spent() < BUDGET:
        rnd += 1
        ids = list(labels)
        fo, ro, fno, lo_ = fit_best(Z, ids, [labels[i][0] for i in ids], feature_sets, lams)
        fa, ra, fna, la_ = fit_best(Z, ids, [labels[i][1] for i in ids], feature_sets, lams)
        po = [fo(z) for z in Z]
        pa = [fa(z) for z in Z]
        mo, so = mean_sd(po)
        ma, sa = mean_sd(pa)
        so, sa = so or 1.0, sa or 1.0
        cand = sorted((i for i in range(n) if i not in labels),
                      key=lambda i: -((po[i] - mo) / so - (pa[i] - ma) / sa))
        take = min(BATCH, BUDGET - spent())
        got = 0
        for i in cand[:take]:
            if not buy(i):
                break
            if i in labels:
                method_ids.append(i)
            got += 1
        print(f"  method round {rnd}: OVR model {fno} (LOO {ro:.2f}), "
              f"Age model {fna} (LOO {ra:.2f}); labelled {got}, total {spent()}")
        if got == 0:
            break
    print(f"Labels used: {spent()} / {BUDGET} "
          f"({len(rand_ids)} random, {len(method_ids)} chosen by the method)")

    if len(rand_ids) < 3 or not method_ids:
        print("Not enough labels to compare.")
        print(json.dumps({"verdict": "no", "picks": method_ids[:N_PICKS]}))
        return

    # 3. Quality score on a pool scale estimated from the random sample.
    mo, so = mean_sd([labels[i][0] for i in rand_ids])
    ma, sa = mean_sd([labels[i][1] for i in rand_ids])
    so, sa = so or 1.0, sa or 1.0

    def score(i):
        o, a = labels[i]
        return (o - mo) / so - (a - ma) / sa

    picks = sorted(method_ids, key=lambda i: -score(i))[:N_PICKS]
    ps = [score(i) for i in picks]
    rs = [score(i) for i in rand_ids]
    ms = [score(i) for i in method_ids]

    print(f"\nPool estimate (random sample): OVR {mo:.1f} +/- {so:.1f}, Age {ma:.1f} +/- {sa:.1f}")
    print("Score = z(OVR) - z(Age): higher means better and younger.")
    print(f"\n{'group':<34} {'n':>3} {'mean OVR':>9} {'mean Age':>9} {'mean score':>11}")

    def line(tag, ids_):
        o = sum(labels[i][0] for i in ids_) / len(ids_)
        a = sum(labels[i][1] for i in ids_) / len(ids_)
        s = sum(score(i) for i in ids_) / len(ids_)
        print(f"{tag:<34} {len(ids_):>3} {o:>9.1f} {a:>9.1f} {s:>+11.2f}")
    line("Our 10 picks", picks)
    line("All players our method labelled", method_ids)
    line("Random players", rand_ids)

    # 4. Bootstrap comparisons.
    diff = sum(ps) / len(ps) - sum(rs) / len(rs)
    boots = []
    for _ in range(BOOT):
        bp = [random.choice(ps) for _ in ps]
        br = [random.choice(rs) for _ in rs]
        boots.append(sum(bp) / len(bp) - sum(br) / len(br))
    boots.sort()
    lo = boots[int(0.025 * BOOT)]
    hi = boots[int(0.975 * BOOT) - 1]

    our_mean = sum(ps) / len(ps)
    beat = 0
    beat_best = 0
    k_tough = len(method_ids)
    for _ in range(BOOT):
        r10 = [random.choice(rs) for _ in range(N_PICKS)]
        if sum(r10) / N_PICKS >= our_mean:
            beat += 1
        rk = sorted((random.choice(rs) for _ in range(k_tough)), reverse=True)[:N_PICKS]
        if sum(rk) / len(rk) >= our_mean:
            beat_best += 1
    p_rand = beat / BOOT
    p_best = beat_best / BOOT

    # Hit rate: how many picks beat the best random player.
    best_rand = max(rs)
    above = sum(1 for s in ps if s > best_rand)

    print(f"\nDifference in mean score (our picks - random): {diff:+.2f}")
    print(f"95% bootstrap interval: [{lo:+.2f}, {hi:+.2f}]")
    print(f"Chance 10 random players do as well as our picks: {p_rand:.3f}")
    print(f"Chance 'label {k_tough} at random, keep best 10' does as well: {p_best:.3f} "
          f"(rough: resampled from only {len(rs)} random players)")
    print(f"{above} of our 10 picks score higher than the best of the {len(rs)} random players.")

    print("\nOur picks (true labels):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}")
    for k, i in enumerate(picks, 1):
        o, a = labels[i]
        print(f"{k:>4} {i:>5} {o:>6.1f} {a:>5.1f} {score(i):>+7.2f}")

    yes = diff > 0 and lo > 0
    if yes:
        print("\nAnswer: yes - our scouting method finds clearly better young players "
              "than picking at random.")
    else:
        print("\nAnswer: no - with this budget the method's picks are not reliably better "
              "than random picks.")
    print("(Based on true labels of 50 players; the random group is small, so the interval is wide.)")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
