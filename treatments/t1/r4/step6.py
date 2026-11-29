"""
step6.py - "Give me a simple rule of thumb for spotting a future star"

Approach (standard library only):
  1. Read the free columns for all 1,000 scout players.
  2. Spend the 50-label budget in two phases (as in step 4):
       - 30 labels by greedy k-center over engineered features, so the
         models see every kind of player;
       - 20 labels on the unlabelled players with the best predicted
         "good AND young" score.
  3. Fit ridge models (free features -> OVR+ and Age-), lambda by LOO CV,
     and predict every player in the pool.
  4. Define a "future star" on the pool. His composite
     1.5 * z(pred OVR) - z(pred Age) is in the top 10%, and his predicted
     OVR is at least the pool median. These are pseudo-labels for all 1,000.
  5. Search hand-usable rules: up to 3 conditions "column >= t" or
     "column <= t" on raw free columns. Thresholds are whole-number deciles.
     Conditions are bitmasks, so we can try every single condition and every
     pair. A beam of the best pairs is then extended to triples. Score = F1
     against the pseudo-labels. A longer rule must beat a shorter one by a
     clear margin to be kept.
  6. Check the chosen rule on the labelled players, using their true
     OVR/Age and the same star definition.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
PHASE1 = 30
GOALS = ("OVR+", "Age-")
TOP_FRAC = 0.10
BEAM = 40
MARGIN = 0.01

POSITIONS = {
    "ST": {"Finishing": 18, "Positioning": 13, "Heading Accuracy": 10, "Shot Power": 10,
           "Reactions": 8, "Dribbling": 7, "Ball Control": 10, "Volleys": 2,
           "Long Shots": 3, "Acceleration": 4, "Sprint Speed": 5, "Strength": 5},
    "W": {"Crossing": 9, "Dribbling": 16, "Ball Control": 14, "Short Passing": 9,
          "Positioning": 7, "Vision": 6, "Acceleration": 7, "Sprint Speed": 6,
          "Agility": 3, "Reactions": 7, "Finishing": 10, "Long Shots": 4},
    "CAM": {"Short Passing": 16, "Vision": 14, "Ball Control": 15, "Dribbling": 13,
            "Agility": 3, "Reactions": 7, "Positioning": 9, "Long Shots": 5,
            "Finishing": 7, "Shot Power": 5, "Acceleration": 4},
    "CM": {"Short Passing": 17, "Long Passing": 13, "Vision": 13, "Ball Control": 14,
           "Dribbling": 7, "Reactions": 8, "Interceptions": 5, "Positioning": 6,
           "Stamina": 6, "Long Shots": 4, "Standing Tackle": 5},
    "CDM": {"Short Passing": 14, "Long Passing": 10, "Interceptions": 14,
            "Def Awareness": 14, "Standing Tackle": 12, "Sliding Tackle": 5,
            "Ball Control": 10, "Reactions": 7, "Stamina": 6, "Strength": 4,
            "Aggression": 5},
    "CB": {"Heading Accuracy": 10, "Def Awareness": 14, "Interceptions": 13,
           "Standing Tackle": 17, "Sliding Tackle": 14, "Strength": 10,
           "Aggression": 7, "Reactions": 5, "Ball Control": 4, "Short Passing": 5,
           "Jumping": 3},
    "FB": {"Acceleration": 5, "Sprint Speed": 7, "Stamina": 8, "Reactions": 8,
           "Ball Control": 7, "Crossing": 9, "Heading Accuracy": 4, "Short Passing": 7,
           "Interceptions": 12, "Def Awareness": 8, "Standing Tackle": 11,
           "Sliding Tackle": 14},
    "GK": {"GK Diving": 21, "GK Handling": 21, "GK Kicking": 5, "GK Positioning": 21,
           "GK Reflexes": 21, "Reactions": 11},
}
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


# ---------------------------------------------------------------- data
def resolve(p):
    if os.path.exists(p):
        return p
    alt = os.path.join(HERE, p)
    return alt if os.path.exists(alt) else p


def load(path):
    with open(resolve(path), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    cols, order = {}, []
    for j, h in enumerate(header):
        if h in GOALS:
            continue
        vals = []
        for r in data:
            try:
                vals.append(float(r[j]))
            except (ValueError, IndexError):
                vals.append(None)
        known = [v for v in vals if v is not None]
        m = sum(known) / len(known) if known else 0.0
        cols[h] = [m if v is None else v for v in vals]
        order.append(h)
    return len(data), cols, order


def features(n, cols):
    has = lambda k: k in cols
    out = []
    for i in range(n):
        g = lambda k: cols[k][i] if k in cols else 0.0
        pos = []
        for _, w in POSITIONS.items():
            ws = [(k, v) for k, v in w.items() if has(k)]
            tot = sum(v for _, v in ws) or 1.0
            pos.append(sum(g(k) * v for k, v in ws) / tot)
        row = pos + [max(pos), max(pos[:-1])]
        six = sorted((g(c) for c in FACE if has(c)), reverse=True)
        row += (six + [0.0] * 3)[:3]
        for k in ("Reactions", "Composure", "Skill moves", "Weak foot",
                  "Acceleration", "Sprint Speed", "Agility", "Stamina", "Strength"):
            row.append(g(k))
        pace = (g("Acceleration") + g("Sprint Speed")) / 2
        exp_ = (g("Reactions") + g("Composure")) / 2
        row.append(pace - exp_)
        row.append(max(pos) - exp_)
        out.append(row)
    d = len(out[0])
    mu = [sum(r[j] for r in out) / n for j in range(d)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in out) / n) or 1.0 for j in range(d)]
    return [[(r[j] - mu[j]) / sd[j] for j in range(d)] for r in out]


# ---------------------------------------------------------------- ridge
def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] or 1e-12
        for r in range(n):
            if r != c:
                f = M[r][c] / piv
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / (M[i][i] or 1e-12) for i in range(n)]


def ridge_fit(X, y, lam):
    d, n = len(X[0]), len(X)
    xm = [sum(x[j] for x in X) / n for j in range(d)]
    ym = sum(y) / n
    Xc = [[x[j] - xm[j] for j in range(d)] for x in X]
    A = [[sum(x[i] * x[j] for x in Xc) + (lam if i == j else 0.0) for j in range(d)]
         for i in range(d)]
    b = [sum(x[i] * (yy - ym) for x, yy in zip(Xc, y)) for i in range(d)]
    w = solve(A, b)
    return lambda x: ym + sum(wi * (xi - mj) for wi, xi, mj in zip(w, x, xm))


def loo_rmse(X, y, lam):
    err = 0.0
    for k in range(len(X)):
        f = ridge_fit(X[:k] + X[k + 1:], y[:k] + y[k + 1:], lam)
        err += (f(X[k]) - y[k]) ** 2
    return math.sqrt(err / len(X))


def fit_best(X, y, name=None):
    best = (None, float("inf"))
    for lam in (0.3, 1.0, 3.0, 10.0, 30.0):
        e = loo_rmse(X, y, lam)
        if e < best[1]:
            best = (lam, e)
    if name:
        print(f"  {name}: lambda={best[0]}, LOO RMSE={best[1]:.2f}")
    return ridge_fit(X, y, best[0])


def zstats(v):
    m = sum(v) / len(v)
    s = math.sqrt(sum((a - m) ** 2 for a in v) / len(v)) or 1.0
    return m, s


def quantile(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def kcenter(X, k, start):
    n = len(X)
    dist = lambda a, b: sum((p - q) ** 2 for p, q in zip(a, b))
    chosen = [start]
    best = [dist(X[i], X[start]) for i in range(n)]
    while len(chosen) < k:
        nxt = max(range(n), key=lambda i: best[i])
        chosen.append(nxt)
        for i in range(n):
            d = dist(X[i], X[nxt])
            if d < best[i]:
                best[i] = d
    return chosen


def get_label(i, labels):
    if i in labels:
        return True
    if spent() >= BUDGET:
        return False
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


# ---------------------------------------------------------------- rule search
def popcount(x):
    return bin(x).count("1")


def f1(mask, target, tcount):
    tp = popcount(mask & target)
    if tp == 0:
        return 0.0
    prec = tp / popcount(mask)
    rec = tp / tcount
    return 2 * prec * rec / (prec + rec)


def applies(rule, cols, i):
    for c, op, t in rule:
        v = cols[c][i]
        if op == ">=" and not v >= t:
            return False
        if op == "<=" and not v <= t:
            return False
    return True


# ---------------------------------------------------------------- main
def main():
    n, cols, order = load(DATA)
    X = features(n, cols)
    d = len(X[0])
    print(f"Loaded {n} players, {len(order)} free columns.")

    labels = {}
    centre = [sum(x[j] for x in X) / n for j in range(d)]
    start = min(range(n), key=lambda i: sum((a - b) ** 2 for a, b in zip(X[i], centre)))
    for i in kcenter(X, PHASE1, start):
        if not get_label(i, labels):
            break

    def models(verbose=False):
        L = sorted(labels)
        Xl = [X[i] for i in L]
        fo = fit_best(Xl, [float(labels[i]["OVR+"]) for i in L], "OVR+" if verbose else None)
        fa = fit_best(Xl, [float(labels[i]["Age-"]) for i in L], "Age-" if verbose else None)
        return fo, fa

    fo, fa = models()
    po = [fo(x) for x in X]
    pa = [fa(x) for x in X]
    mo, so = zstats(po)
    ma, sa = zstats(pa)
    comp = [1.5 * (po[i] - mo) / so - (pa[i] - ma) / sa for i in range(n)]
    for i in sorted((i for i in range(n) if i not in labels), key=lambda i: -comp[i]):
        if len(labels) >= BUDGET or not get_label(i, labels):
            break
    print(f"Labelled {len(labels)} players (spent={spent()}).")

    print("Final models:")
    fo, fa = models(verbose=True)
    po = [fo(x) for x in X]
    pa = [fa(x) for x in X]
    mo, so = zstats(po)
    ma, sa = zstats(pa)
    score = lambda o, a: 1.5 * (o - mo) / so - (a - ma) / sa
    comp = [score(po[i], pa[i]) for i in range(n)]
    comp_cut = quantile(comp, 1 - TOP_FRAC)
    ovr_floor = quantile(po, 0.5)
    star = [comp[i] >= comp_cut and po[i] >= ovr_floor for i in range(n)]
    target = 0
    for i in range(n):
        if star[i]:
            target |= 1 << i
    tcount = popcount(target)
    print(f"Future star (pool, predicted): composite >= {comp_cut:.2f} and "
          f"pred OVR >= {ovr_floor:.1f} -> {tcount} players.")

    # candidate conditions
    conds = []
    seen = set()
    for c in order:
        vals = cols[c]
        for q in [k / 20 for k in range(1, 20)]:
            t = int(round(quantile(vals, q)))
            for op in (">=", "<="):
                key = (c, op, t)
                if key in seen:
                    continue
                seen.add(key)
                m = 0
                for i in range(n):
                    v = vals[i]
                    if (v >= t) if op == ">=" else (v <= t):
                        m |= 1 << i
                if 0 < popcount(m) < n:
                    conds.append((key, m))
    print(f"Searching rules over {len(conds)} candidate conditions...")

    # singles
    singles = sorted(((f1(m, target, tcount), [k], m) for k, m in conds),
                     key=lambda r: -r[0])
    best1 = singles[0]
    # pairs (from top singles to keep it fast)
    top = [(k, m) for _, ks, m in singles[:300] for k in ks]
    pairs = []
    for a in range(len(top)):
        ka, ma_ = top[a]
        for b in range(a + 1, len(top)):
            kb, mb = top[b]
            if ka[0] == kb[0]:
                continue
            mm = ma_ & mb
            pairs.append((f1(mm, target, tcount), [ka, kb], mm))
    pairs.sort(key=lambda r: -r[0])
    best2 = pairs[0] if pairs else best1
    # triples from beam
    triples = []
    for s, ks, m in pairs[:BEAM]:
        used = {k[0] for k in ks}
        for k, mc in conds:
            if k[0] in used:
                continue
            mm = m & mc
            triples.append((f1(mm, target, tcount), ks + [k], mm))
    triples.sort(key=lambda r: -r[0])
    best3 = triples[0] if triples else best2

    chosen = best1
    for cand in (best2, best3):
        if cand[0] > chosen[0] + MARGIN:
            chosen = cand
    print(f"Best F1 with 1 / 2 / 3 conditions: {best1[0]:.3f} / {best2[0]:.3f} / {best3[0]:.3f}")

    rule = [[c, op, t] for c, op, t in chosen[1]]
    m = chosen[2]
    tp = popcount(m & target)
    print("\nRule of thumb - a future star if ALL hold:")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    print(f"On the pool (vs predicted stars): flags {popcount(m)} players, "
          f"precision {tp / max(1, popcount(m)):.2f}, recall {tp / max(1, tcount):.2f}, "
          f"F1 {chosen[0]:.2f}")

    # check on labelled players with true labels
    L = sorted(labels)
    tstar = {i: score(float(labels[i]["OVR+"]), float(labels[i]["Age-"])) >= comp_cut
             and float(labels[i]["OVR+"]) >= ovr_floor for i in L}
    flag = {i: applies(rule, cols, i) for i in L}
    ttp = sum(1 for i in L if flag[i] and tstar[i])
    nf = sum(flag.values())
    ns = sum(tstar.values())
    print(f"On {len(L)} labelled players (true OVR/Age): {ns} true stars, rule flags {nf}, "
          f"{ttp} correct (precision {ttp / max(1, nf):.2f}, recall {ttp / max(1, ns):.2f}).")
    fl = [i for i in L if flag[i]]
    if fl:
        print(f"{'row':>5} {'OVR':>5} {'Age':>5} {'star':>5}")
        for i in fl[:10]:
            print(f"{i:>5} {float(labels[i]['OVR+']):>5.0f} {float(labels[i]['Age-']):>5.0f} "
                  f"{'yes' if tstar[i] else 'no':>5}")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
