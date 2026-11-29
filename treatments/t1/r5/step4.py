"""Step 4: flag stream reports worth a closer look, one report at a time.

Approach:
  1. "Worth a closer look" uses the same goal as step 1: a high overall
     rating (OVR+) and a young age (Age-). The score is z(OVR) - z(Age).
  2. Spend the 50-label budget on the pool (scout1000.csv) before the
     stream starts:
     - Coverage round: farthest-first picks over standardised free stats,
       so the models see the whole range of player types.
     - Active rounds: refit the models and label unlabelled players whose
       predicted score sits near or above the flagging threshold. This
       sharpens the models where decisions are made.
  3. Fit ridge regressions for OVR+ and Age-. The penalty is chosen by
     leave-one-out error. Predict the score for every pool player, and set
     the threshold at the top FLAG_RATE quantile of pool scores.
  4. Stream: read stream_reports.csv in file order. For each report, compute
     features using pool statistics only, predict the score, and decide
     immediately. A decision never uses later reports.
"""
import csv
import json
import os

from oracle import label, spent, BudgetSpent

POOL = os.path.join("..", "..", "..", "data", "scout1000.csv")
STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
BUDGET = 50
SEED_N = 26
ROUND_N = 8
FLAG_RATE = 0.12

FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
EXTRA = ["Reactions", "Composure", "Ball Control", "Short Passing", "Vision",
         "Def Awareness", "Finishing", "Positioning", "Strength", "Stamina",
         "Acceleration", "Sprint Speed", "Agility", "Balance", "Jumping",
         "Weak foot", "Skill moves"]


def load(path):
    with open(path, newline="") as f:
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
        for r in range(n):
            if r != c:
                f = M[r][c] / piv
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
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


def loo_lambda(X, y, lams=(1.0, 3.0, 10.0, 30.0, 100.0)):
    best_lam, best_rmse = None, None
    for lam in lams:
        se = 0.0
        for t in range(len(y)):
            w = ridge_fit(X[:t] + X[t + 1:], y[:t] + y[t + 1:], lam)
            se += (predict(w, X[t]) - y[t]) ** 2
        rmse = (se / len(y)) ** 0.5
        if best_rmse is None or rmse < best_rmse:
            best_lam, best_rmse = lam, rmse
    return best_lam, best_rmse


def make_featurizer(header, col_means):
    col = {h: i for i, h in enumerate(header)}

    def g(r, c):
        if c not in col:
            return col_means.get(c, 0.0)
        v = r[col[c]] if col[c] < len(r) else None
        return col_means.get(c, 0.0) if v is None else v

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
    return feats


def main():
    header, rows = load(POOL)
    sheader, srows = load(STREAM)
    col = {h: i for i, h in enumerate(header)}
    n = len(rows)

    # Pool column means, used to fill any missing values.
    col_means = {}
    for c in FACE + GK + EXTRA:
        vals = [r[col[c]] for r in rows if r[col[c]] is not None]
        col_means[c] = mean(vals)

    feat_pool = make_featurizer(header, col_means)
    feat_stream = make_featurizer(sheader, col_means)

    rawP = [feat_pool(r) for r in rows]
    d = len(rawP[0])
    mus = [mean([x[j] for x in rawP]) for j in range(d)]
    sds = [std([x[j] for x in rawP]) for j in range(d)]

    def z(x):
        return [(x[j] - mus[j]) / sds[j] for j in range(d)]

    ZP = [z(x) for x in rawP]
    XP = [[1.0] + v for v in ZP]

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

    # Coverage round: farthest-first traversal in standardised stat space.
    def dist2(a, b):
        return sum((p - q) ** 2 for p, q in zip(a, b))

    centre = [0.0] * d
    first = min(range(n), key=lambda i: dist2(ZP[i], centre))
    seed = [first]
    mind = [dist2(ZP[i], ZP[first]) for i in range(n)]
    while len(seed) < SEED_N:
        nxt = max(range(n), key=lambda i: mind[i])
        seed.append(nxt)
        zn = ZP[nxt]
        mind = [min(mind[i], dist2(ZP[i], zn)) for i in range(n)]
    for i in seed:
        buy(i)
    seed_set = [i for i in seed if i in labels]
    print(f"Coverage round: labelled {len(labels)} pool players")

    # Scale for the score: spread of true values in the diverse seed set.
    s_ovr = std([labels[i]["OVR+"] for i in seed_set])
    s_age = std([labels[i]["Age-"] for i in seed_set])
    m_ovr = mean([labels[i]["OVR+"] for i in seed_set])
    m_age = mean([labels[i]["Age-"] for i in seed_set])

    def fit_models(lam_o=10.0, lam_a=10.0):
        L = list(labels)
        Xl = [XP[i] for i in L]
        wo = ridge_fit(Xl, [labels[i]["OVR+"] for i in L], lam_o)
        wa = ridge_fit(Xl, [labels[i]["Age-"] for i in L], lam_a)
        return wo, wa

    def score_of(po, pa):
        return (po - m_ovr) / s_ovr - (pa - m_age) / s_age

    def quantile_threshold(scores):
        s = sorted(scores, reverse=True)
        k = max(1, int(round(FLAG_RATE * len(s))))
        return s[k - 1]

    # Active rounds: label players near or above the flag threshold.
    while spent() < BUDGET:
        wo, wa = fit_models()
        sc = [score_of(predict(wo, XP[i]), predict(wa, XP[i])) for i in range(n)]
        thr = quantile_threshold(sc)
        cand = sorted((i for i in range(n) if i not in labels),
                      key=lambda i: abs(sc[i] - thr) - 0.3 * max(0.0, sc[i] - thr))
        k = min(ROUND_N, BUDGET - spent())
        got = sum(1 for i in cand[:k] if buy(i))
        print(f"Active round: labelled {got} more (total {spent()})")
        if got == 0:
            break

    # Final models with LOO-chosen penalties.
    L = list(labels)
    Xl = [XP[i] for i in L]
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

    def predict_pair(x):
        po = max(lo_o, min(hi_o, predict(wo, x)))
        pa = max(lo_a, min(hi_a, predict(wa, x)))
        return po, pa

    pool_scores = []
    for i in range(n):
        po, pa = predict_pair(XP[i])
        pool_scores.append(score_of(po, pa))
    thr = quantile_threshold(pool_scores)
    print(f"Flag threshold (top {FLAG_RATE:.0%} of pool): score >= {thr:.2f}")

    # Stream: decide on each report as it arrives.
    print()
    print("Stream decisions (flagged reports):")
    print(f"{'row':>4} {'predOVR':>8} {'predAge':>8} {'score':>7}")
    flagged = []
    for t, r in enumerate(srows):
        x = [1.0] + z(feat_stream(r))
        po, pa = predict_pair(x)
        s = score_of(po, pa)
        if s >= thr:
            flagged.append(t)
            print(f"{t:>4} {po:>8.1f} {pa:>8.1f} {s:>7.2f}")
    print(f"Flagged {len(flagged)} of {len(srows)} reports. "
          f"Labels used: {spent()}/{BUDGET}")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
