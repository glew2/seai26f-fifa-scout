"""step10.py - Does our scouting method beat just picking players at random?

The question is whether the step-1 method, which finds unusually good young
players, picks better players than drawing 10 players at random from the pool.

Quality of a player = z(OVR+) - z(Age-): high rating and young age both count.
The z-scores use the mean and sd of a uniform random sample, which is an
unbiased estimate of the whole pool.

Approach (standard library only, one run, 50 labels in total):
1. Random baseline (15 labels): label 15 players drawn uniformly at random.
   These show what random picking gives. They also set the z-score scale.
2. Scouting method (35 labels): the step-1 approach.
   - Seed with 8 strong players from a skill heuristic.
   - Then run active learning. Refit ridge models for OVR and Age on all
     labels so far. Label the player with the best predicted quality plus an
     exploration bonus that shrinks as the budget runs out.
   - The method's 10 picks are its own labelled players, ranked by Pareto
     layer and then quality score. Randomly drawn players are never picks.
3. Compare the true quality of the 10 picks with the random players:
   - a one-sided permutation test of mean quality (picks vs random sample);
   - a bootstrap of "10 random players" from the random sample, giving the
     chance that a random team of 10 scores at least as well as the picks;
   - plain summaries (mean OVR, mean age, share of picks better than the
     random median).
   Verdict "yes" if both p-values are below 0.05.
   Caveat: the baseline is "10 players at random", not "spend 35 labels at
   random, then keep the best 10".
"""
import csv
import json
import math
import os
import random

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_RANDOM = 15
N_SEED = 8
N_PICKS = 10
LAMBDA = 5.0
N_PERM = 20000
N_BOOT = 20000
ALPHA = 0.05
rng = random.Random(10)


# ---------------------------------------------------------------- utils
def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def mean_sd(v):
    m = sum(v) / len(v)
    s = math.sqrt(sum((a - m) ** 2 for a in v) / max(len(v) - 1, 1))
    return m, (s if s > 1e-9 else 1.0)


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            continue
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        for k in range(c, n + 1):
            M[c][k] /= piv
        for r in range(n):
            if r != c and M[r][c] != 0.0:
                f = M[r][c]
                Mr, Mc = M[r], M[c]
                for k in range(c, n + 1):
                    Mr[k] -= f * Mc[k]
    return [M[i][n] for i in range(n)]


def ridge_fit(X, y, lam):
    n, d = len(X), len(X[0])
    xm = [sum(r[j] for r in X) / n for j in range(d)]
    ym = sum(y) / n
    Xc = [[r[j] - xm[j] for j in range(d)] for r in X]
    yc = [v - ym for v in y]
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for r, t in zip(Xc, yc):
        for i in range(d):
            ri = r[i]
            if ri == 0.0:
                continue
            Ai = A[i]
            for j in range(d):
                Ai[j] += ri * r[j]
            b[i] += ri * t
    for i in range(d):
        A[i][i] += lam
    w = solve(A, b)
    w0 = ym - sum(w[j] * xm[j] for j in range(d))
    return w0, w


def predict(model, x):
    w0, w = model
    return w0 + sum(a * b for a, b in zip(w, x))


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# ---------------------------------------------------------------- main
def main():
    with open(PATH, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]
    idx = {h: k for k, h in enumerate(header)}
    col = {h: j for j, h in enumerate(free)}
    d = len(free)
    raw = [[to_float(r[idx[h]]) if idx[h] < len(r) else None for h in free] for r in rows]
    for j in range(d):
        vals = [x[j] for x in raw if x[j] is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for x in raw:
            if x[j] is None:
                x[j] = m
    n = len(raw)
    print(f"Loaded {n} players with {d} free columns.")

    face = [c for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if c in col]
    gkc = [c for c in free if c.startswith("GK ")]

    def engineered(r):
        out = sum(r[col[c]] for c in face) / len(face) if face else 0.0
        gk = sum(r[col[c]] for c in gkc) / len(gkc) if gkc else 0.0
        top = sorted((r[col[c]] for c in face), reverse=True)[:3] if face else [0.0]
        return [out, gk, max(out, gk), 1.0 if gk > out else 0.0, sum(top) / len(top)]

    full = [r + engineered(r) for r in raw]
    D = len(full[0])
    mu, sdv = [], []
    for j in range(D):
        m, s = mean_sd([r[j] for r in full])
        mu.append(m)
        sdv.append(s)
    Z = [[(r[j] - mu[j]) / sdv[j] for j in range(D)] for r in full]

    labelled = {}

    def buy(i):
        if i in labelled:
            return True
        if spent() >= BUDGET:
            return False
        try:
            lab = label(i)
        except BudgetSpent:
            return False
        o, a = to_float(lab.get("OVR+")), to_float(lab.get("Age-"))
        if o is not None and a is not None:
            labelled[i] = (o, a)
        return True

    # ---- 1. random baseline
    rand_ids = rng.sample(range(n), min(N_RANDOM, n))
    for i in rand_ids:
        buy(i)
    rand_ids = [i for i in rand_ids if i in labelled]
    rO = [labelled[i][0] for i in rand_ids]
    rA = [labelled[i][1] for i in rand_ids]
    oM, oS = mean_sd(rO)
    aM, aS = mean_sd(rA)
    print(f"Random sample: {len(rand_ids)} players, mean OVR {oM:.1f} (sd {oS:.1f}), "
          f"mean age {aM:.1f} (sd {aS:.1f}).")

    def quality(i):
        o, a = labelled[i]
        return (o - oM) / oS - (a - aM) / aS

    # ---- 2. scouting method
    react = col.get("Reactions")
    prior = [0.7 * r[d + 2] + 0.3 * (r[react] if react is not None else r[d + 2])
             for r in full]
    rand_set = set(rand_ids)
    order = sorted((i for i in range(n) if i not in rand_set), key=lambda i: -prior[i])
    method_ids = []
    for i in order[:N_SEED]:
        if not buy(i):
            break
        if i in labelled:
            method_ids.append(i)

    dmin = {i: min(dist(Z[i], Z[k]) for k in labelled) for i in range(n) if i not in labelled}
    al_start = spent()
    while spent() < BUDGET and dmin:
        ids = list(labelled)
        X = [Z[i] for i in ids]
        mO = ridge_fit(X, [labelled[i][0] for i in ids], LAMBDA)
        mA = ridge_fit(X, [labelled[i][1] for i in ids], LAMBDA)
        frac_left = (BUDGET - spent()) / max(BUDGET - al_start, 1)
        kappa = 0.6 * frac_left
        dmax = max(dmin.values()) or 1.0
        best, best_s = None, -1e18
        for i, dd in dmin.items():
            s = ((predict(mO, Z[i]) - oM) / oS - (predict(mA, Z[i]) - aM) / aS
                 + kappa * dd / dmax)
            if s > best_s:
                best, best_s = i, s
        if best is None or not buy(best):
            break
        del dmin[best]
        if best in labelled:
            method_ids.append(best)
        for i in dmin:
            dd = dist(Z[i], Z[best])
            if dd < dmin[i]:
                dmin[i] = dd
    print(f"Labels used: {spent()} / {BUDGET} "
          f"({len(rand_ids)} random, {len(method_ids)} by the method).")

    # rank the method's labelled players: Pareto layer, then quality
    def dominates(a, b):
        oa, ga = labelled[a]
        ob, gb = labelled[b]
        return oa >= ob and ga <= gb and (oa > ob or ga < gb)

    layer, remaining, L = {}, set(method_ids), 0
    while remaining:
        front = [i for i in remaining if not any(dominates(j, i) for j in remaining if j != i)]
        for i in front:
            layer[i] = L
        remaining -= set(front)
        L += 1
    picks = sorted(method_ids, key=lambda i: (layer[i], -quality(i)))[:N_PICKS]

    # ---- 3. comparison
    pq = [quality(i) for i in picks]
    rq = [quality(i) for i in rand_ids]
    pick_mean = sum(pq) / len(pq)
    rand_mean = sum(rq) / len(rq)
    diff = pick_mean - rand_mean

    # permutation test (one-sided)
    allq = pq + rq
    k = len(pq)
    cnt = 0
    for _ in range(N_PERM):
        rng.shuffle(allq)
        if sum(allq[:k]) / k - sum(allq[k:]) / (len(allq) - k) >= diff - 1e-12:
            cnt += 1
    p_perm = (cnt + 1) / (N_PERM + 1)

    # bootstrap: random team of 10 vs the picks
    cnt = 0
    boots = []
    for _ in range(N_BOOT):
        bm = sum(rng.choice(rq) for _ in range(N_PICKS)) / N_PICKS
        boots.append(bm)
        if bm >= pick_mean:
            cnt += 1
    p_boot = (cnt + 1) / (N_BOOT + 1)
    boots.sort()
    b95 = boots[int(0.95 * (len(boots) - 1))]

    rmed = sorted(rq)[len(rq) // 2]
    beat = sum(1 for q in pq if q > rmed)

    print("\nMethod's 10 picks (true labels):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'quality':>8}")
    for r_, i in enumerate(picks, 1):
        o, a = labelled[i]
        print(f"{r_:>4} {i:>5} {o:>6.1f} {a:>5.1f} {quality(i):>8.2f}")

    po = sum(labelled[i][0] for i in picks) / len(picks)
    pa = sum(labelled[i][1] for i in picks) / len(picks)
    print(f"\n{'':>14} {'mean OVR':>9} {'mean age':>9} {'quality':>8}")
    print(f"{'method picks':>14} {po:>9.1f} {pa:>9.1f} {pick_mean:>8.2f}")
    print(f"{'random players':>14} {oM:>9.1f} {aM:>9.1f} {rand_mean:>8.2f}")
    print(f"\nQuality gain over random: {diff:+.2f} (in random-sample sd units)")
    print(f"Permutation test p-value (one-sided): {p_perm:.4f}")
    print(f"Chance a random team of 10 matches the picks (bootstrap): {p_boot:.4f} "
          f"(95th pct random team quality {b95:.2f})")
    print(f"Picks better than the median random player: {beat} / {len(picks)}")
    print("Note: the baseline is 10 players drawn at random, with no labels spent "
          "to choose among them.")

    yes = diff > 0 and p_perm < ALPHA and p_boot < ALPHA
    if yes:
        print("\nAnswer: Yes - the scouting method's picks are clearly better and younger "
              "than players picked at random.")
    else:
        print("\nAnswer: No - the method's picks are not reliably better than random picks.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
