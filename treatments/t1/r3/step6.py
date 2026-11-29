"""step6.py - A simple rule of thumb for spotting a future star.

A "future star" is a player who is unusually good for his age: a high overall
rating (OVR+) while still young (Age-). Both are hidden, so:

  1. Spend at most 50 labels. 30 are spread over a free "best position"
     rating (FIFA-style position averages, as in step 2) so the models see
     the whole range. The other 20 go to the players the first models think
     are most star-like, so the sample contains enough real stars.
  2. Fit ridge models for OVR+ and Age- from the free stats. Lambda and the
     feature set are chosen by closed-form leave-one-out error.
  3. Star score = z(OVR) - z(Age). Each z uses an estimate of the true
     spread: the spread of the predictions plus the LOO error. Labelled
     players use their true values, the rest use predictions. The top 10% of
     the pool are "stars", and they must also have an OVR at or above the
     pool median.
  4. Search hand-usable rules with a beam search: at most 3 conditions, each
     "free column <= / >= whole number". The score is F1 against the star
     tags over all 1,000 players, and each rule must cover >= 10 players. A
     condition is added only if it clearly helps (+0.01 F1).
  5. Report how well the rule does on the pool and on the labelled players
     (true labels).
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
EXPLORE = 30
GOALS = ("OVR+", "Age-")
TOP_SHARE = 0.10
MAX_CONDS = 3
BEAM = 15
MIN_SUPPORT = 10
MIN_GAIN = 0.01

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


def mean_sd(v):
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / len(v))


def popcount(x):
    return bin(x).count("1")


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

    # 1a. Exploration: stratified on best-position, diverse within slices.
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

    # 1b. Exploitation: label the most star-like players by current models.
    while spent() < BUDGET:
        ids = list(labels)
        fo, _ = fit_best(Z, ids, [labels[i][0] for i in ids], feature_sets, lams, "", False)
        fa, _ = fit_best(Z, ids, [labels[i][1] for i in ids], feature_sets, lams, "", False)
        po = [fo(z) for z in Z]
        pa = [fa(z) for z in Z]
        mo, so = mean_sd(po)
        ma, sa = mean_sd(pa)
        cand = sorted((i for i in range(n) if i not in labels),
                      key=lambda i: -((po[i] - mo) / (so or 1) - (pa[i] - ma) / (sa or 1)))
        take = min(10, BUDGET - spent())
        got = 0
        for i in cand[:take]:
            if not buy(i):
                break
            got += 1
        if got == 0:
            break
    print(f"Labelled {spent()} pool players (budget {BUDGET})")

    # 2. Final models.
    ids = list(labels)
    print("Model selection:")
    f_ovr, r_ovr = fit_best(Z, ids, [labels[i][0] for i in ids], feature_sets, lams, "OVR+")
    f_age, r_age = fit_best(Z, ids, [labels[i][1] for i in ids], feature_sets, lams, "Age-")

    # 3. Star tags (true values where known, predictions elsewhere).
    po = [f_ovr(z) for z in Z]
    pa = [f_age(z) for z in Z]
    mo, so = mean_sd(po)
    ma, sa = mean_sd(pa)
    so_t = math.sqrt(so ** 2 + r_ovr ** 2) or 1.0
    sa_t = math.sqrt(sa ** 2 + r_age ** 2) or 1.0
    ov = list(po)
    ag = list(pa)
    for i, (o, a) in labels.items():
        ov[i], ag[i] = o, a
    score = [(ov[i] - mo) / so_t - (ag[i] - ma) / sa_t for i in range(n)]
    thr = sorted(score)[min(n - 1, int((1 - TOP_SHARE) * n))]
    ovr_med = sorted(ov)[n // 2]
    star = [score[i] >= thr and ov[i] >= ovr_med for i in range(n)]
    star_mask = 0
    for i in range(n):
        if star[i]:
            star_mask |= 1 << i
    n_star = popcount(star_mask)
    print(f"Star tag: score >= {thr:.2f} (top {TOP_SHARE:.0%}) and OVR >= {ovr_med:.1f}; "
          f"{n_star} stars among {n} pool players")

    # 4. Candidate conditions (whole-number thresholds at pool quantiles).
    conds = []  # (col, op, value, mask)
    for j, nm in enumerate(names):
        col = sorted(R[i][j] for i in range(n))
        seen = set()
        for q in range(5, 100, 5):
            v = col[min(n - 1, int(q / 100 * n))]
            for op, t in ((">=", math.ceil(v)), ("<=", math.floor(v))):
                if (op, t) in seen:
                    continue
                seen.add((op, t))
                mask = 0
                for i in range(n):
                    x = R[i][j]
                    if (x >= t) if op == ">=" else (x <= t):
                        mask |= 1 << i
                c = popcount(mask)
                if MIN_SUPPORT <= c < n:
                    conds.append((j, op, int(t), mask))

    def f1(mask):
        cov = popcount(mask)
        if cov < MIN_SUPPORT:
            return -1.0
        tp = popcount(mask & star_mask)
        if tp == 0:
            return 0.0
        p, r = tp / cov, tp / n_star
        return 2 * p * r / (p + r)

    # Beam search.
    all_mask = (1 << n) - 1
    beam = [((), all_mask)]
    best_by_len = {}
    for depth in range(1, MAX_CONDS + 1):
        cand = {}
        for rule, mask in beam:
            used = {conds[c][0] for c in rule}
            for ci, (j, op, t, cm) in enumerate(conds):
                if j in used:
                    continue
                key = tuple(sorted(rule + (ci,)))
                if key in cand:
                    continue
                nm_ = mask & cm
                cand[key] = (f1(nm_), nm_)
        if not cand:
            break
        top = sorted(cand.items(), key=lambda kv: -kv[1][0])[:BEAM]
        beam = [(k, v[1]) for k, v in top]
        best_by_len[depth] = (top[0][1][0], top[0][0], top[0][1][1])
        print(f"  best {depth}-condition rule F1 = {top[0][1][0]:.3f}")

    best = best_by_len[1]
    for d in range(2, MAX_CONDS + 1):
        if d in best_by_len and best_by_len[d][0] > best[0] + MIN_GAIN:
            best = best_by_len[d]
    f1v, rule_ids, rmask = best
    rule = [[names[conds[c][0]], conds[c][1], conds[c][2]] for c in rule_ids]

    # 5. Report.
    cov = popcount(rmask)
    tp = popcount(rmask & star_mask)
    print("\nRule of thumb - a report looks like a future star if ALL hold:")
    for nm, op, t in rule:
        print(f"  {nm} {op} {t}")
    print(f"\nPool: rule picks {cov} players, {tp} of them stars "
          f"(precision {tp / cov:.0%}, recall {tp / max(n_star, 1):.0%}, F1 {f1v:.2f}); "
          f"base rate {n_star / n:.0%}")
    lab_in = [i for i in ids if (rmask >> i) & 1]
    lab_star = [i for i in ids if star[i]]
    hit = [i for i in lab_in if star[i]]
    print(f"Labelled players (true OVR/Age): rule picks {len(lab_in)}, "
          f"{len(hit)} true stars; {len(hit)} of {len(lab_star)} labelled stars caught")
    if lab_in:
        print(f"{'row':>5} {'OVR':>6} {'Age':>5}  star")
        for i in sorted(lab_in, key=lambda i: -score[i]):
            o, a = labels[i]
            print(f"{i:>5} {o:>6.1f} {a:>5.1f}  {'yes' if star[i] else 'no'}")
    print("(Star tags for unlabelled players come from models, so treat the rule "
          "as a screening aid, not a guarantee.)")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
