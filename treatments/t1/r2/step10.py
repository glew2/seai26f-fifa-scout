"""step10.py - "Does our scouting method beat just picking players at random?"

The test is a fair head-to-head inside one 50-label budget. Only free columns
are used to choose whom to label.

1. Random arm (25 labels). Draw 25 players uniformly at random with a fixed
   seed and buy their labels. This sample has two jobs:
     - it gives an unbiased picture of the population, which is what a scout
       gets by "just picking at random",
     - it is the seed training set for the method.
2. Method arm (25 labels). This is the scouting method from step 1. Fit ridge
   models (linear or linear+RBF kernel, chosen by leave-one-out error) for OVR+
   and Age- on the free columns. Then run 5 rounds of 5 labels each. Every
   round buys the unlabelled players with the best predicted "good and young"
   score, z(OVR) - z(Age), and then refits.
3. Picks. The method's 10 picks are the best 10 players by true score among
   the 25 players that the method itself chose. Random-arm players are not
   eligible, so the random sample stays a clean comparison group.
4. Scoring. score = z(OVR) - z(Age). The z-values use the mean and SD of the
   random sample, which estimate the population.
5. Comparison against random picking. The random baseline is "pick 10 players
   at random". Its distribution is simulated by drawing 10 players from the
   random sample 20,000 times (bootstrap). The p-value is the share of random
   10-player squads that score at least as well as the method's 10. A Welch
   t-test is reported as a cross-check.
   Verdict "yes" if the method's mean score is higher and p < 0.05.
"""
import csv
import json
import math
import os
import random
import sys

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
RANDOM_N = 25
ROUND_N = 5
N_PICKS = 10
N_BOOT = 20000
SEED = 2024


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load():
    with open(DATA, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = [row for row in r if row]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    feats = [h for h in header if h not in goals]
    idx = {h: i for i, h in enumerate(header)}
    X = [[to_float(row[idx[h]]) if idx[h] < len(row) else None for h in feats]
         for row in rows]
    for j in range(len(feats)):
        vals = [x[j] for x in X if x[j] is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for x in X:
            if x[j] is None:
                x[j] = m
    return feats, X


def engineer(feats, x):
    fi = {h: i for i, h in enumerate(feats)}
    main = sorted(x[fi[h]] for h in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY") if h in fi)
    gk = [x[fi[h]] for h in feats if h.startswith("GK")]
    top4 = sum(main[-4:]) / max(1, len(main[-4:])) if main else 0.0
    top3 = sum(main[-3:]) / max(1, len(main[-3:])) if main else 0.0
    gkm = sum(gk) / len(gk) if gk else 0.0
    return x + [top4, top3, gkm, max(top4, gkm)]


def dot(a, b):
    return sum(p * q for p, q in zip(a, b))


def sqdist(a, b):
    return sum((p - q) ** 2 for p, q in zip(a, b))


def invert(A):
    n = len(A)
    M = [A[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        if abs(piv) < 1e-12:
            piv = 1e-12
        inv = 1.0 / piv
        M[c] = [v * inv for v in M[c]]
        for r in range(n):
            if r != c:
                f = M[r][c]
                if f:
                    Mr, Mc = M[r], M[c]
                    for k in range(2 * n):
                        Mr[k] -= f * Mc[k]
    return [row[n:] for row in M]


def msd(v):
    m = sum(v) / len(v)
    return m, math.sqrt(sum((t - m) ** 2 for t in v) / len(v)) or 1.0


def main():
    feats, Xraw = load()
    X = [engineer(feats, x) for x in Xraw]
    N, d = len(X), len(X[0])
    mu = [sum(x[j] for x in X) / N for j in range(d)]
    sd = [math.sqrt(sum((x[j] - mu[j]) ** 2 for x in X) / N) or 1.0 for j in range(d)]
    Z = [[(x[j] - mu[j]) / sd[j] for j in range(d)] for x in X]
    gamma = 1.0 / d

    labels = {}
    DOT, SQ = {}, {}

    def buy(i):
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            lab = label(i)
        except BudgetSpent:
            return False
        o, a = to_float(lab.get("OVR+")), to_float(lab.get("Age-"))
        if o is not None and a is not None:
            labels[i] = (o, a)
            zi = Z[i]
            DOT[i] = [dot(zi, z) for z in Z]
            SQ[i] = [sqdist(zi, z) for z in Z]
        return True

    # ---- 1. random arm ----
    rng = random.Random(SEED)
    random_ids = rng.sample(range(N), min(RANDOM_N, N))
    for i in random_ids:
        if not buy(i):
            break
    random_ids = [i for i in random_ids if i in labels]

    # Population z-scales are estimated from the random sample only.
    pmo, pso = msd([labels[i][0] for i in random_ids])
    pma, psa = msd([labels[i][1] for i in random_ids])

    def score_of(o, a):
        return (o - pmo) / pso - (a - pma) / psa

    # ---- model ----
    def fit_predict(ids, y):
        n = len(ids)
        ym = sum(y) / n
        yc = [t - ym for t in y]
        lin = [[DOT[ids[i]][ids[j]] + 1.0 for j in range(n)] for i in range(n)]
        best = None
        for kind in ("lin", "mix"):
            if kind == "lin":
                K0 = lin
            else:
                K0 = [[lin[i][j] + 25.0 * math.exp(-gamma * SQ[ids[i]][ids[j]])
                       for j in range(n)] for i in range(n)]
            for lam in (0.3, 3.0, 30.0, 300.0):
                K = [[K0[i][j] + (lam if i == j else 0.0) for j in range(n)]
                     for i in range(n)]
                Kinv = invert(K)
                alpha = [dot(Kinv[i], yc) for i in range(n)]
                loo = sum((alpha[i] / Kinv[i][i]) ** 2 for i in range(n)) / n
                if best is None or loo < best[0]:
                    best = (loo, kind, lam, alpha)
        loo, kind, lam, alpha = best
        preds = []
        for t in range(N):
            p = ym
            for a_, c in zip(alpha, ids):
                kv = DOT[c][t] + 1.0
                if kind == "mix":
                    kv += 25.0 * math.exp(-gamma * SQ[c][t])
                p += a_ * kv
            preds.append(p)
        return preds, (kind, lam, math.sqrt(loo))

    # ---- 2. method arm: active rounds ----
    method_ids = []
    info_o = info_a = None
    rnd = 0
    while spent() < BUDGET:
        rnd += 1
        ids = list(labels)
        po, info_o = fit_predict(ids, [labels[i][0] for i in ids])
        pa, info_a = fit_predict(ids, [labels[i][1] for i in ids])
        cand = sorted(((score_of(po[t], pa[t]), t) for t in range(N) if t not in labels),
                      reverse=True)
        k = min(ROUND_N, BUDGET - spent())
        bought = 0
        for _, t in cand:
            if bought >= k:
                break
            if not buy(t):
                break
            if t in labels:
                method_ids.append(t)
            bought += 1
        print(f"Round {rnd}: bought {bought}; OVR LOO RMSE {info_o[2]:.2f} ({info_o[0]}), "
              f"Age LOO RMSE {info_a[2]:.2f} ({info_a[0]})")
        if bought == 0:
            break

    # ---- 3. picks: best 10 among the method's own labelled players ----
    true_score = {i: score_of(*labels[i]) for i in labels}
    pool = method_ids if len(method_ids) >= N_PICKS else list(labels)
    picks = sorted(pool, key=lambda i: -true_score[i])[:N_PICKS]
    pick_scores = [true_score[i] for i in picks]
    rand_scores = [true_score[i] for i in random_ids]

    m_mean = sum(pick_scores) / len(pick_scores)
    r_mean = sum(rand_scores) / len(rand_scores)

    # ---- 4. compare with picking 10 at random (bootstrap) ----
    brng = random.Random(SEED + 1)
    k = len(picks)
    ge = 0
    boot_means = []
    for _ in range(N_BOOT):
        s = sum(rand_scores[brng.randrange(len(rand_scores))] for _ in range(k)) / k
        boot_means.append(s)
        if s >= m_mean - 1e-12:
            ge += 1
    p_boot = (ge + 1) / (N_BOOT + 1)
    boot_means.sort()
    r_lo = boot_means[int(0.025 * N_BOOT)]
    r_hi = boot_means[int(0.975 * N_BOOT) - 1]

    def var(v):
        m = sum(v) / len(v)
        return sum((t - m) ** 2 for t in v) / max(1, len(v) - 1)

    se = math.sqrt(var(pick_scores) / len(pick_scores) + var(rand_scores) / len(rand_scores))
    t_stat = (m_mean - r_mean) / se if se > 0 else 0.0

    # Hit rate: how many picks would sit in the top 20% of the random sample.
    cut = sorted(rand_scores)[int(0.8 * len(rand_scores))] if rand_scores else 0.0
    hits = sum(1 for s in pick_scores if s >= cut)

    po_m = sum(labels[i][0] for i in picks) / k
    pa_m = sum(labels[i][1] for i in picks) / k
    ro_m = sum(labels[i][0] for i in random_ids) / len(random_ids)
    ra_m = sum(labels[i][1] for i in random_ids) / len(random_ids)

    print()
    print(f"Labelled {spent()} players (budget {BUDGET}): {len(random_ids)} at random, "
          f"{len(method_ids)} chosen by the method.")
    print("Score = z(OVR) - z(Age), z-scales from the random sample (population estimate).")
    print()
    print("Method's 10 picks (true labels):")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}")
    for i in picks:
        o, a = labels[i]
        print(f"{i:>5} {o:>6.1f} {a:>5.1f} {true_score[i]:>7.2f}")
    print()
    print(f"{'':<22} {'mean OVR':>9} {'mean Age':>9} {'mean score':>11}")
    print(f"{'Method picks':<22} {po_m:>9.1f} {pa_m:>9.1f} {m_mean:>11.2f}")
    print(f"{'Random players':<22} {ro_m:>9.1f} {ra_m:>9.1f} {r_mean:>11.2f}")
    print(f"Random 10-player squads: 95% of mean scores fall in {r_lo:+.2f} .. {r_hi:+.2f}")
    print(f"Share of random squads at least as good as the method: p = {p_boot:.4f}")
    print(f"Welch t-statistic (method vs random): {t_stat:+.2f}")
    print(f"{hits} of {k} picks are in the top 20% of the random sample "
          f"(random expectation ~{0.2 * k:.0f}).")

    yes = m_mean > r_mean and p_boot < 0.05
    print()
    if yes:
        print("Answer: YES - the scouting method's picks are clearly better (higher rated "
              "and/or younger) than picking players at random.")
    else:
        print("Answer: NO - the method's picks are not clearly better than random picks "
              "in this test.")
    sys.stdout.flush()
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
