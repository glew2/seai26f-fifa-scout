"""Step 6: "Give me a simple rule of thumb for spotting a future star".

Approach (at most 50 labels per run):
  1. Read the free columns for all 1,000 players and standardise them. Add a
     free quality proxy (best face or GK stats) as an extra model feature.
  2. Label players in three groups, so the models see both stars and
     non-stars:
       - top players by the proxy,
       - a diverse spread chosen by farthest-point sampling,
       - an active search that labels players with the best predicted
         "good AND young" utility, refitting after each batch.
  3. Fit ridge models for OVR+ and Age-. The penalty is chosen by 5-fold CV.
     Every pool player gets a value: the true label where we bought one, and
     the model prediction elsewhere.
  4. A "future star" is a player in the top 15% of the pool by
     u = z(OVR) - z(Age), who also has OVR at or above the pool median. The
     median check stops very young but weak players counting as stars.
  5. Rule search. Candidate conditions are "<free column> >= t" or "<= t",
     with integer thresholds t taken from the pool quantiles. A beam search
     builds rules of 1-3 conditions that must all hold. Rules are scored by a
     weighted F1 on the pool, where labelled players count 3x because their
     values are true. A longer rule must beat a shorter one by a clear margin.
  6. Report how the rule does on the pool and on the labelled players only.
"""
import json
import math

from oracle import label, spent, BudgetSpent
from step1 import (load, standardise, quality_proxy, ridge_fit, predict,
                   farthest_points, zstats)

BUDGET = 50
N_TOP_SEED = 10
N_DIVERSE_SEED = 15
BATCH = 5
STAR_PCT = 0.85
LAB_W = 3
BEAM = 30
MAX_COND = 3
MIN_GAIN = 0.01
QUANTS = [q / 100 for q in range(5, 100, 5)]
LAMBDAS = [1.0, 5.0, 20.0, 60.0]

labels = {}


def buy(i):
    if i in labels:
        return True
    if len(labels) >= BUDGET:
        return False
    try:
        g = label(i)
    except BudgetSpent:
        return False
    labels[i] = (float(g["OVR+"]), float(g["Age-"]))
    return True


def quantile(vals, q):
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def cv_rmse(X, y, lam, k=5):
    n = len(X)
    err = 0.0
    for f in range(k):
        tr = [i for i in range(n) if i % k != f]
        te = [i for i in range(n) if i % k == f]
        m = ridge_fit([X[i] for i in tr], [y[i] for i in tr], lam)
        for i in te:
            err += (predict(m, X[i]) - y[i]) ** 2
    return math.sqrt(err / n)


def pc(x):
    return bin(x).count("1")


def main():
    header, free_idx, raw = load()
    names = [header[i] for i in free_idx]
    n = len(raw)
    Z = standardise(raw)
    proxy = quality_proxy(raw, header, free_idx)
    pm, ps = zstats(proxy)
    X = [Z[i] + [(proxy[i] - pm) / ps] for i in range(n)]
    print(f"Loaded {n} players with {len(names)} free columns.")

    # ---- labelling
    top = sorted(range(n), key=lambda i: -proxy[i])[:N_TOP_SEED]
    for i in top:
        buy(i)
    for i in farthest_points(Z, top, N_DIVERSE_SEED, set(labels)):
        buy(i)
    print(f"Seed labels: {len(labels)}")
    while len(labels) < BUDGET:
        rows = list(labels)
        Xl = [X[i] for i in rows]
        mo = ridge_fit(Xl, [labels[i][0] for i in rows], 5.0)
        ma = ridge_fit(Xl, [labels[i][1] for i in rows], 20.0)
        om, osd = zstats([labels[i][0] for i in rows])
        am, asd = zstats([labels[i][1] for i in rows])
        sc = sorted(((predict(mo, X[i]) - om) / osd - (predict(ma, X[i]) - am) / asd, i)
                    for i in range(n) if i not in labels)
        sc.reverse()
        bought = sum(1 for _, i in sc[:BATCH] if buy(i))
        if bought == 0:
            break
    print(f"Oracle spent: {spent()} labels")

    # ---- final models (lambda by CV)
    rows = list(labels)
    Xl = [X[i] for i in rows]
    yo = [labels[i][0] for i in rows]
    ya = [labels[i][1] for i in rows]
    lo_ = min(LAMBDAS, key=lambda l: cv_rmse(Xl, yo, l))
    la_ = min(LAMBDAS, key=lambda l: cv_rmse(Xl, ya, l))
    mo = ridge_fit(Xl, yo, lo_)
    ma = ridge_fit(Xl, ya, la_)
    print(f"OVR model lambda={lo_} (CV RMSE {cv_rmse(Xl, yo, lo_):.2f}); "
          f"Age model lambda={la_} (CV RMSE {cv_rmse(Xl, ya, la_):.2f})")

    O, A = [], []
    for i in range(n):
        if i in labels:
            o, a = labels[i]
        else:
            o, a = predict(mo, X[i]), predict(ma, X[i])
        O.append(o)
        A.append(a)
    om, osd = zstats(O)
    am, asd = zstats(A)
    U = [(O[i] - om) / osd - (A[i] - am) / asd for i in range(n)]
    u_thr = quantile(U, STAR_PCT)
    o_thr = quantile(O, 0.5)
    star = [U[i] >= u_thr and O[i] >= o_thr for i in range(n)]
    print(f"Star definition: utility >= {u_thr:.2f} and OVR >= {o_thr:.1f}; "
          f"{sum(star)} stars in pool ({sum(star[i] for i in labels)} labelled).")

    # ---- bitmasks
    L = sum(1 << i for i in labels)
    ALL = (1 << n) - 1
    Un = ALL & ~L
    P = sum(1 << i for i in range(n) if star[i])
    PL, PU = P & L, P & Un
    pos_w = LAB_W * pc(PL) + pc(PU)

    def score(m):
        tp = LAB_W * pc(m & PL) + pc(m & PU)
        cov = LAB_W * pc(m & L) + pc(m & Un)
        if cov == 0 or tp == 0:
            return 0.0
        return 2 * tp / (cov + pos_w)

    conds = []
    for j, name in enumerate(names):
        col = [raw[i][j] for i in range(n)]
        ths = sorted(set(int(round(quantile(col, q))) for q in QUANTS))
        for t in ths:
            ge = sum(1 << i for i in range(n) if col[i] >= t)
            le = sum(1 << i for i in range(n) if col[i] <= t)
            if 0 < pc(ge) < n:
                conds.append((j, ">=", t, ge))
            if 0 < pc(le) < n:
                conds.append((j, "<=", t, le))

    # ---- beam search
    beam = [((), ALL)]
    best_by_len = {}
    for depth in range(1, MAX_COND + 1):
        cand = {}
        for rule, m in beam:
            used = {conds[c][0] for c in rule}
            for ci, (j, op, t, cm) in enumerate(conds):
                if j in used:
                    continue
                key = tuple(sorted(rule + (ci,)))
                if key in cand:
                    continue
                nm = m & cm
                cand[key] = (score(nm), nm)
        if not cand:
            break
        ranked = sorted(cand.items(), key=lambda kv: -kv[1][0])[:BEAM]
        beam = [(k, v[1]) for k, v in ranked]
        best_by_len[depth] = (ranked[0][1][0], ranked[0][0], ranked[0][1][1])
        print(f"  best {depth}-condition rule: F1={ranked[0][1][0]:.3f}")

    chosen = best_by_len[1]
    for d in sorted(best_by_len):
        if best_by_len[d][0] > chosen[0] + MIN_GAIN:
            chosen = best_by_len[d]
    f1, rule, m = chosen
    rule_out = [[names[conds[c][0]], conds[c][1], conds[c][2]] for c in rule]

    # ---- report
    print("\nRule of thumb (all must hold):")
    for c, op, t in rule_out:
        print(f"  {c} {op} {t}")
    hit = pc(m)
    tp = pc(m & P)
    print(f"\nPool: rule picks {hit} players; {tp} are stars "
          f"(precision {tp / max(1, hit):.2f}, recall {tp / max(1, pc(P)):.2f}, "
          f"weighted F1 {f1:.3f}). Base rate {pc(P) / n:.2f}.")
    lh, lt, lp = pc(m & L), pc(m & PL), pc(PL)
    print(f"Labelled only (true goals): rule picks {lh}; {lt} are stars "
          f"(precision {lt / max(1, lh):.2f}, recall {lt / max(1, lp):.2f}).")
    picked = [i for i in labels if (m >> i) & 1]
    if picked:
        print("\nLabelled players the rule picks:")
        print(f"{'row':>5} {'OVR':>5} {'Age':>5} {'star':>5}")
        for i in sorted(picked, key=lambda i: -U[i])[:10]:
            print(f"{i:>5} {labels[i][0]:>5.0f} {labels[i][1]:>5.0f} "
                  f"{'yes' if star[i] else 'no':>5}")
    print(json.dumps({"rule": rule_out}))


if __name__ == "__main__":
    main()
