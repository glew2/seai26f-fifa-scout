"""Step 10: does our scouting method beat just picking players at random?

Approach:
  1. "Good pick" uses the same goal as steps 1, 4 and 6: a high overall
     rating (OVR+) and a young age (Age-). The score is z(OVR) - z(Age).
  2. Split the 50-label budget into two groups that do not overlap:
     - Random control (RANDOM_N labels): a plain random sample of the pool.
       Its average score estimates what random picking gets. It also gives
       fair pool estimates of the mean and spread used to scale the score.
     - Scouting method (the rest of the labels): the step-1 method.
       * Seed round: the best players by a free-column prior (a rating
         proxy plus a youth proxy), plus a few random players for variety.
       * Active rounds: fit ridge regressions for OVR+ and Age- and buy the
         unlabelled players with the best predicted score.
       The method's 10 picks are its own labelled players with the best
       true scores. Random-control players are never picked, so the two
       groups stay independent.
  3. Compare the groups on true labels:
     - mean score, mean OVR and mean age;
     - a one-sided permutation test: is the picks' mean score higher than
       the random group's?
     - a bootstrap check: how often do 10 random players (drawn from the
       random sample) score as well as the method's 10 picks on average?
  4. Verdict "yes" if the picks score higher and the permutation p < 0.05.
"""
import csv
import json
import os
import random

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
RANDOM_N = 15
SEED_TOP = 10
SEED_RAND = 5
ROUND_N = 5
N_PICKS = 10
N_PERM = 20000
N_BOOT = 20000
ALPHA = 0.05
SEED = 10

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


def ridge_fit(X, y, lam):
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
    for i in range(1, d):
        A[i][i] += lam
    return solve(A, b)


def predict(w, x):
    return sum(a * b for a, b in zip(w, x))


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
    yp = [x[-1] for x in raw]
    mr, sr, my, sy = mean(rp), std(rp), mean(yp), std(yp)
    prior = [(rp[i] - mr) / sr + 0.5 * (yp[i] - my) / sy for i in range(n)]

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

    # 1. Random control group.
    rng = random.Random(SEED)
    rand_grp = [i for i in rng.sample(range(n), RANDOM_N) if buy(i)]
    rand_set = set(rand_grp)
    print(f"Random control: labelled {len(rand_grp)} randomly chosen players")

    m_ovr = mean([labels[i]["OVR+"] for i in rand_grp])
    s_ovr = std([labels[i]["OVR+"] for i in rand_grp])
    m_age = mean([labels[i]["Age-"] for i in rand_grp])
    s_age = std([labels[i]["Age-"] for i in rand_grp])

    def score_of(o, a):
        return (o - m_ovr) / s_ovr - (a - m_age) / s_age

    def true_score(i):
        return score_of(labels[i]["OVR+"], labels[i]["Age-"])

    # 2. Scouting method on the remaining budget (never uses control rows).
    method = []

    def mbuy(i):
        if i in rand_set or i in method:
            return False
        if buy(i):
            method.append(i)
            return True
        return False

    order = [i for i in sorted(range(n), key=lambda i: -prior[i])
             if i not in rand_set]
    for i in order[:SEED_TOP]:
        mbuy(i)
    rest = order[SEED_TOP:]
    for i in random.Random(SEED + 1).sample(rest, SEED_RAND):
        mbuy(i)
    print(f"Method seed round: labelled {len(method)} players")

    while spent() < BUDGET:
        Xl = [X[i] for i in method]
        wo = ridge_fit(Xl, [labels[i]["OVR+"] for i in method], 10.0)
        wa = ridge_fit(Xl, [labels[i]["Age-"] for i in method], 10.0)
        sc = {i: score_of(predict(wo, X[i]), predict(wa, X[i]))
              for i in range(n) if i not in labels}
        cand = sorted(sc, key=lambda i: -sc[i])
        k = min(ROUND_N, BUDGET - spent())
        got = sum(1 for i in cand[:k] if mbuy(i))
        print(f"Method active round: labelled {got} more (total {spent()})")
        if got == 0:
            break

    picks = sorted(method, key=lambda i: -true_score(i))[:N_PICKS]

    # 3. Compare.
    ps = [true_score(i) for i in picks]
    rs = [true_score(i) for i in rand_grp]
    po = [labels[i]["OVR+"] for i in picks]
    pa = [labels[i]["Age-"] for i in picks]
    ro = [labels[i]["OVR+"] for i in rand_grp]
    ra = [labels[i]["Age-"] for i in rand_grp]

    print()
    print("Method's picks (true labels):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>5} {'Age':>5} {'score':>7}")
    for k, i in enumerate(picks, 1):
        print(f"{k:>4} {i:>5} {labels[i]['OVR+']:>5.0f} "
              f"{labels[i]['Age-']:>5.0f} {true_score(i):>7.2f}")

    print()
    print(f"{'group':<16} {'n':>3} {'mean OVR':>9} {'mean Age':>9} {'mean score':>11}")
    print(f"{'method picks':<16} {len(picks):>3} {mean(po):>9.1f} {mean(pa):>9.1f} "
          f"{mean(ps):>11.2f}")
    print(f"{'random players':<16} {len(rand_grp):>3} {mean(ro):>9.1f} {mean(ra):>9.1f} "
          f"{mean(rs):>11.2f}")

    obs = mean(ps) - mean(rs)
    allv = ps + rs
    npk = len(ps)
    prng = random.Random(SEED + 2)
    tot = sum(allv)
    hits = 0
    idx = list(range(len(allv)))
    for _ in range(N_PERM):
        prng.shuffle(idx)
        s1 = sum(allv[k] for k in idx[:npk])
        dd = s1 / npk - (tot - s1) / (len(allv) - npk)
        if dd >= obs - 1e-12:
            hits += 1
    p_perm = (hits + 1) / (N_PERM + 1)

    brng = random.Random(SEED + 3)
    target = mean(ps)
    bh = 0
    for _ in range(N_BOOT):
        if mean([brng.choice(rs) for _ in range(npk)]) >= target - 1e-12:
            bh += 1
    p_boot = (bh + 1) / (N_BOOT + 1)

    best_rand = max(rs)
    beat = sum(1 for s in ps if s > best_rand)
    print()
    print(f"Score gap (picks - random): {obs:+.2f} standard units")
    print(f"One-sided permutation p = {p_perm:.5f}")
    print(f"Chance that 10 random players average as well as the picks "
          f"(bootstrap): {p_boot:.5f}")
    print(f"Picks better than the best random player: {beat}/{npk}")

    yes = obs > 0 and p_perm < ALPHA
    print()
    if yes:
        print("Answer: YES - the scouting method's picks are clearly better and "
              "younger than random picks (significant at p < 0.05).")
    else:
        print("Answer: NO - the method's picks are not clearly better than random "
              "picks on this budget.")
    print(f"Labels used: {spent()}/{BUDGET} "
          f"({len(rand_grp)} random control, {len(method)} method)")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
