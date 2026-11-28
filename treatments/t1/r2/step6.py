"""step6.py - "Give me a simple rule of thumb for spotting a future star".

A "future star" is a player who is both good and young. This script finds a
hand-checkable rule for spotting one, spending at most 50 labels.

Approach:
1. Label 50 players from scout1000.csv. 25 are spread across a free-column
   quality heuristic, denser near the top where the stars are. The other 25
   are chosen by farthest-first traversal in standardised feature space, so
   the labelled players cover the whole range of profiles.
2. Fit kernel ridge models for OVR+ and Age-. The kernel and penalty are
   chosen by leave-one-out error.
3. Give every one of the 1,000 players a star score:
   z(OVR) - z(Age). True labels are used where they were bought, and model
   predictions are used everywhere else. The top 10% by this score are
   called "stars".
4. Search for rules over the free columns. Each condition is one column
   compared with an integer threshold (taken from that column's quantiles)
   using >= or <=. The search covers:
     - every single condition,
     - every pair of conditions on different columns,
     - a beam of the best pairs, each extended by a third condition.
   Each rule is scored by its F1 against the star set. Every extra condition
   costs a small penalty, so a simpler rule wins unless a longer one is
   clearly better.
5. Report the rule's coverage, precision and recall on all players. As an
   honest check, also report how it does on the labelled players alone,
   using only their true labels.
"""
import csv
import json
import math
import os
import sys

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
STRAT_N = 25
STAR_Q = 0.10
MIN_SUPPORT = 15
COMPLEXITY_PENALTY = 0.01
BEAM = 40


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


def fit_best(Zt, y):
    n, d = len(Zt), len(Zt[0])
    ym = sum(y) / n
    yc = [t - ym for t in y]
    lin = [[dot(Zt[i], Zt[j]) + 1.0 for j in range(n)] for i in range(n)]
    sq = [[sqdist(Zt[i], Zt[j]) for j in range(n)] for i in range(n)]
    configs = [("lin", None)]
    for g in (0.1 / d, 0.3 / d, 1.0 / d, 3.0 / d):
        configs += [("rbf", g), ("mix", g)]
    best = None
    for kind, g in configs:
        if kind == "lin":
            K0 = lin
        elif kind == "rbf":
            K0 = [[math.exp(-g * sq[i][j]) for j in range(n)] for i in range(n)]
        else:
            K0 = [[lin[i][j] + 25.0 * math.exp(-g * sq[i][j]) for j in range(n)]
                  for i in range(n)]
        for lam in (0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
            K = [[K0[i][j] + (lam if i == j else 0.0) for j in range(n)] for i in range(n)]
            Kinv = invert(K)
            alpha = [dot(Kinv[i], yc) for i in range(n)]
            loo = sum((alpha[i] / Kinv[i][i]) ** 2 for i in range(n)) / n
            if best is None or loo < best[0]:
                best = (loo, kind, g, lam, alpha)
    loo, kind, g, lam, alpha = best
    if kind == "lin":
        kern = lambda a, b: dot(a, b) + 1.0
    elif kind == "rbf":
        kern = lambda a, b: math.exp(-g * sqdist(a, b))
    else:
        kern = lambda a, b: dot(a, b) + 1.0 + 25.0 * math.exp(-g * sqdist(a, b))
    lo, hi = min(y), max(y)
    span = hi - lo

    def predict(z):
        p = ym + sum(a * kern(zt, z) for a, zt in zip(alpha, Zt))
        return max(lo - 0.25 * span, min(hi + 0.25 * span, p))

    return predict, (kind, g, lam, math.sqrt(loo))


def popcount(x):
    return bin(x).count("1")


def main():
    feats, Xraw = load()
    d0 = len(feats)
    X = [engineer(feats, x) for x in Xraw]
    n, d = len(X), len(X[0])
    mu = [sum(x[j] for x in X) / n for j in range(d)]
    sd = [math.sqrt(sum((x[j] - mu[j]) ** 2 for x in X) / n) or 1.0 for j in range(d)]
    Z = [[(x[j] - mu[j]) / sd[j] for j in range(d)] for x in X]

    # ---- 1. choose and buy labels ----
    hcol = d - 1
    order = sorted(range(n), key=lambda i: -X[i][hcol])
    chosen = []
    for k in range(STRAT_N):
        q = (k / (STRAT_N - 1)) ** 1.5
        i = order[min(n - 1, int(q * (n - 1)))]
        if i not in chosen:
            chosen.append(i)
    mind = [min(sqdist(Z[i], Z[c]) for c in chosen) for i in range(n)]
    while len(chosen) < BUDGET:
        i = max(range(n), key=lambda t: mind[t])
        if mind[i] <= 0:
            break
        chosen.append(i)
        for t in range(n):
            dd = sqdist(Z[t], Z[i])
            if dd < mind[t]:
                mind[t] = dd

    labels = {}
    for i in chosen:
        if spent() >= BUDGET:
            break
        try:
            lab = label(i)
        except BudgetSpent:
            break
        o, a = to_float(lab.get("OVR+")), to_float(lab.get("Age-"))
        if o is not None and a is not None:
            labels[i] = (o, a)

    ids = list(labels)
    Zt = [Z[i] for i in ids]
    pred_o, info_o = fit_best(Zt, [labels[i][0] for i in ids])
    pred_a, info_a = fit_best(Zt, [labels[i][1] for i in ids])

    # ---- 2. star score for every player ----
    ovr = [labels[i][0] if i in labels else pred_o(Z[i]) for i in range(n)]
    age = [labels[i][1] if i in labels else pred_a(Z[i]) for i in range(n)]

    def msd(v):
        m = sum(v) / len(v)
        return m, math.sqrt(sum((t - m) ** 2 for t in v) / len(v)) or 1.0

    mo, so = msd(ovr)
    ma, sa = msd(age)
    score = [(ovr[i] - mo) / so - (age[i] - ma) / sa for i in range(n)]
    n_star = max(1, int(round(STAR_Q * n)))
    star_ids = sorted(range(n), key=lambda i: -score[i])[:n_star]
    S = 0
    for i in star_ids:
        S |= 1 << i
    n_s = popcount(S)

    # ---- 3. candidate conditions ----
    conds = []  # (col, op, thr, mask)
    seen = set()
    qs = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    for j in range(d0):
        vals = sorted(x[j] for x in Xraw)
        thrs = sorted(set(int(round(vals[min(n - 1, int(q * n))])) for q in qs))
        for t in thrs:
            for op in (">=", "<="):
                m = 0
                for i in range(n):
                    v = Xraw[i][j]
                    if (v >= t) if op == ">=" else (v <= t):
                        m |= 1 << i
                c = popcount(m)
                if c < MIN_SUPPORT or c == n:
                    continue
                key = (j, m)
                if key in seen:
                    continue
                seen.add(key)
                conds.append((j, op, t, m))

    def evaluate(mask):
        c = popcount(mask)
        if c < MIN_SUPPORT:
            return 0.0, 0.0, 0.0
        tp = popcount(mask & S)
        if tp == 0:
            return 0.0, 0.0, 0.0
        p, r = tp / c, tp / n_s
        return 2 * p * r / (p + r), p, r

    # single conditions
    singles = sorted(((evaluate(c[3])[0], (k,)) for k, c in enumerate(conds)), reverse=True)
    # pairs (on different columns); prefilter to conditions with some star coverage
    useful = [k for k, c in enumerate(conds) if popcount(c[3] & S) >= max(3, n_s // 4)]
    pairs = []
    for a_i in range(len(useful)):
        ka = useful[a_i]
        ja, ma_ = conds[ka][0], conds[ka][3]
        for kb in useful[a_i + 1:]:
            if conds[kb][0] == ja:
                continue
            f = evaluate(ma_ & conds[kb][3])[0]
            if f > 0:
                pairs.append((f, (ka, kb)))
    pairs.sort(reverse=True)
    # triples by beam extension
    triples = []
    tried = set()
    for f2, (ka, kb) in pairs[:BEAM]:
        m2 = conds[ka][3] & conds[kb][3]
        cols = {conds[ka][0], conds[kb][0]}
        for kc in useful:
            if conds[kc][0] in cols:
                continue
            key = tuple(sorted((ka, kb, kc)))
            if key in tried:
                continue
            tried.add(key)
            f = evaluate(m2 & conds[kc][3])[0]
            if f > 0:
                triples.append((f, key))
    triples.sort(reverse=True)

    best = None
    for lst in (singles[:1], pairs[:1], triples[:1]):
        for f, ks in lst:
            pen = f - COMPLEXITY_PENALTY * (len(ks) - 1)
            if best is None or pen > best[0]:
                best = (pen, f, ks)
    _, f_best, ks = best
    rule = [[feats[conds[k][0]], conds[k][1], conds[k][2]] for k in ks]
    mask = -1
    for k in ks:
        mask &= conds[k][3]
    mask &= (1 << n) - 1
    f1, prec, rec = evaluate(mask)
    cover = popcount(mask)

    # honest check on labelled players with true labels only
    lo_vals = [labels[i][0] for i in ids]
    la_vals = [labels[i][1] for i in ids]
    lmo, lso = msd(lo_vals)
    lma, lsa = msd(la_vals)
    lscore = {i: (labels[i][0] - lmo) / lso - (labels[i][1] - lma) / lsa for i in ids}
    cut = min(score[i] for i in star_ids)
    lab_star = {i for i in ids if score[i] >= cut}
    lab_hit = [i for i in ids if (mask >> i) & 1]
    lab_tp = len([i for i in lab_hit if i in lab_star])

    print(f"Labelled {spent()} players (budget {BUDGET}).")
    print(f"OVR model: kernel={info_o[0]} lambda={info_o[2]} LOO RMSE={info_o[3]:.2f}")
    print(f"Age model: kernel={info_a[0]} lambda={info_a[2]} LOO RMSE={info_a[3]:.2f}")
    print(f"'Future star' = top {int(STAR_Q * 100)}% by z(OVR) - z(Age): {n_s} players.")
    print(f"Searched {len(conds)} conditions, {len(pairs)} pairs, {len(triples)} triples.")
    print()
    print("Best rules by size (F1 vs star set):")
    for name, lst in (("1 condition ", singles), ("2 conditions", pairs), ("3 conditions", triples)):
        if lst:
            f, kk = lst[0]
            txt = " AND ".join(f"{feats[conds[k][0]]} {conds[k][1]} {conds[k][2]}" for k in kk)
            print(f"  {name}: F1={f:.3f}  {txt}")
    print()
    print("Rule of thumb: a player is a future-star prospect if ALL of:")
    for c, op, t in rule:
        print(f"  - {c} {op} {t}")
    print(f"Flags {cover} of {n} players; precision {prec:.2f}, recall {rec:.2f}, F1 {f1:.3f}.")
    if lab_hit:
        mean_o = sum(labels[i][0] for i in lab_hit) / len(lab_hit)
        mean_a = sum(labels[i][1] for i in lab_hit) / len(lab_hit)
        print(f"Among labelled players: rule flags {len(lab_hit)}, {lab_tp} are stars; "
              f"their true mean OVR {mean_o:.1f}, mean age {mean_a:.1f} "
              f"(all labelled: OVR {lmo:.1f}, age {lma:.1f}).")
        print(f"Mean true star score of flagged labelled players: "
              f"{sum(lscore[i] for i in lab_hit) / len(lab_hit):+.2f} (labelled average 0).")
    else:
        print("No labelled players match the rule.")
    sys.stdout.flush()
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
