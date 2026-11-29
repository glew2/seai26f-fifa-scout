"""Step 6: a simple rule of thumb for spotting a future star.

Approach:
  1. "Future star" uses the same goal as steps 1 and 4: a high overall
     rating (OVR+) and a young age (Age-). The score is z(OVR) - z(Age).
     A star is a player in the top STAR_RATE of the pool by this score.
  2. Spend the 50-label budget on the pool:
     - Seed round: a stratified random sample across a rough rating proxy,
       so the models see weak and strong players.
     - Active rounds: refit the models and label the players with the best
       predicted score. This sharpens the models where stars live.
  3. Fit ridge regressions for OVR+ and Age- on the labelled players.
     Choose the penalty by leave-one-out error. Predict the score for every
     pool player. Labelled players keep their true values.
     Mark the top STAR_RATE of the pool as stars.
  4. Search hand-usable rules with a beam search. A rule has at most 3
     conditions of the form "free column <= number" or "free column >=
     number". Thresholds are whole numbers taken from pool percentiles.
     Rules are scored by F-beta (beta = 0.5, which favours precision).
     A rule must also flag at least MIN_COVER of the pool.
  5. Report the rule's precision and recall on the pool, and check it
     against the true labels of the bought players.
"""
import csv
import json
import os
import random

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED_N = 26
ROUND_N = 8
STRATA = 13
STAR_RATE = 0.10
MIN_COVER = 0.04
BETA = 0.5
BEAM = 12
MAX_CONDS = 3
SEED = 6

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
    seed = []
    per = SEED_N // STRATA
    for s in range(STRATA):
        lo, hi = s * n // STRATA, (s + 1) * n // STRATA
        seed += rng.sample(order[lo:hi], min(per, hi - lo))
    for i in seed:
        buy(i)
    seed_set = [i for i in seed if i in labels]
    print(f"Seed round: labelled {len(labels)} pool players")

    m_ovr = mean([labels[i]["OVR+"] for i in seed_set])
    s_ovr = std([labels[i]["OVR+"] for i in seed_set])
    m_age = mean([labels[i]["Age-"] for i in seed_set])
    s_age = std([labels[i]["Age-"] for i in seed_set])

    def score_of(o, a):
        return (o - m_ovr) / s_ovr - (a - m_age) / s_age

    # Active rounds: label the most promising unlabelled players.
    while spent() < BUDGET:
        L = list(labels)
        Xl = [X[i] for i in L]
        wo = ridge_fit(Xl, [labels[i]["OVR+"] for i in L], 10.0)
        wa = ridge_fit(Xl, [labels[i]["Age-"] for i in L], 10.0)
        sc = [score_of(predict(wo, X[i]), predict(wa, X[i])) for i in range(n)]
        cand = sorted((i for i in range(n) if i not in labels), key=lambda i: -sc[i])
        k = min(ROUND_N, BUDGET - spent())
        got = sum(1 for i in cand[:k] if buy(i))
        print(f"Active round: labelled {got} more (total {spent()})")
        if got == 0:
            break

    # Final models.
    L = list(labels)
    Xl = [X[i] for i in L]
    yo = [labels[i]["OVR+"] for i in L]
    ya = [labels[i]["Age-"] for i in L]
    lam_o, rm_o = loo_lambda(Xl, yo)
    lam_a, rm_a = loo_lambda(Xl, ya)
    print(f"OVR model: lambda={lam_o}, LOO RMSE {rm_o:.2f}")
    print(f"Age model: lambda={lam_a}, LOO RMSE {rm_a:.2f}")
    wo = ridge_fit(Xl, yo, lam_o)
    wa = ridge_fit(Xl, ya, lam_a)
    lo_o, hi_o = min(yo) - 10, max(yo) + 10
    lo_a, hi_a = min(ya) - 5, max(ya) + 5

    score = []
    for i in range(n):
        if i in labels:
            o, a = labels[i]["OVR+"], labels[i]["Age-"]
        else:
            o = max(lo_o, min(hi_o, predict(wo, X[i])))
            a = max(lo_a, min(hi_a, predict(wa, X[i])))
        score.append(score_of(o, a))
    k_star = max(1, int(round(STAR_RATE * n)))
    star_cut = sorted(score, reverse=True)[k_star - 1]
    star = [score[i] >= star_cut for i in range(n)]
    n_star = sum(star)
    print(f"Future stars (top {STAR_RATE:.0%} by score): {n_star} pool players, "
          f"score >= {star_cut:.2f}")

    # Candidate conditions from pool percentiles.
    conds = []
    for c in free:
        vals = sorted(g(r, c) for r in rows)
        ths = sorted(set(int(round(vals[int(q * (n - 1))]))
                         for q in [k / 20 for k in range(1, 20)]))
        for t in ths:
            ge = frozenset(i for i in range(n) if g(rows[i], c) >= t)
            le = frozenset(i for i in range(n) if g(rows[i], c) <= t)
            if 0 < len(ge) < n:
                conds.append(((c, ">=", t), ge))
            if 0 < len(le) < n:
                conds.append(((c, "<=", t), le))
    star_set = frozenset(i for i in range(n) if star[i])
    min_cover = int(MIN_COVER * n)
    b2 = BETA * BETA

    def fbeta(sel):
        if len(sel) < min_cover:
            return -1.0
        tp = len(sel & star_set)
        if tp == 0:
            return 0.0
        p, r = tp / len(sel), tp / n_star
        return (1 + b2) * p * r / (b2 * p + r)

    # Beam search over rules with up to MAX_CONDS conditions.
    beam = [((), frozenset(range(n)))]
    best_rule, best_sel, best_f = None, None, -1.0
    seen = set()
    for depth in range(MAX_CONDS):
        nxt = []
        for rule, sel in beam:
            used = {c[0] for c in rule}
            for cond, cs in conds:
                if cond[0] in used:
                    continue
                key = tuple(sorted(rule + (cond,)))
                if key in seen:
                    continue
                seen.add(key)
                s2 = sel & cs
                f = fbeta(s2)
                if f < 0:
                    continue
                nxt.append((f, key, s2))
        nxt.sort(key=lambda t: -t[0])
        beam = [(k, s) for f, k, s in nxt[:BEAM]]
        if nxt and nxt[0][0] > best_f + 1e-9:
            best_f, best_rule, best_sel = nxt[0][0], nxt[0][1], nxt[0][2]
        print(f"  best with {depth + 1} condition(s): F{BETA} = "
              f"{nxt[0][0] if nxt else 0:.3f}")
        if not beam:
            break

    rule = list(best_rule)
    tp = len(best_sel & star_set)
    print()
    print("Rule of thumb for a future star (all must hold):")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    print(f"Pool: flags {len(best_sel)} players, {tp} are stars "
          f"(precision {tp / len(best_sel):.0%}, recall {tp / n_star:.0%}, "
          f"base rate {n_star / n:.0%})")

    # Check against the true labels of bought players.
    hit = [i for i in L if i in best_sel]
    miss = [i for i in L if i not in best_sel]
    if hit:
        print(f"Labelled players matching the rule: {len(hit)}; "
              f"mean OVR {mean([labels[i]['OVR+'] for i in hit]):.1f}, "
              f"mean Age {mean([labels[i]['Age-'] for i in hit]):.1f}")
    if miss:
        print(f"Labelled players not matching:      {len(miss)}; "
              f"mean OVR {mean([labels[i]['OVR+'] for i in miss]):.1f}, "
              f"mean Age {mean([labels[i]['Age-'] for i in miss]):.1f}")
    true_star = [i for i in L if score[i] >= star_cut]
    if true_star:
        caught = sum(1 for i in true_star if i in best_sel)
        print(f"Labelled true stars caught by the rule: {caught}/{len(true_star)}")
    print(f"Labels used: {spent()}/{BUDGET}")
    print(json.dumps({"rule": [[c, op, t] for c, op, t in rule]}))


if __name__ == "__main__":
    main()
