"""
step4.py - "As new scouting reports come in one at a time, tell me right away
            if each player is worth a closer look"

Approach (standard library only):
  1. Read the free columns of the 1,000 scout players. Build features: rough
     position ratings (best position is what drives OVR), top face stats, and
     a pace-vs-experience signal (young players tend to be quick but less
     composed).
  2. Spend the 50-label budget on scout players only, in two phases:
       - 30 labels by greedy k-center (farthest point), so both models see
         every kind of player;
       - 20 labels on the unlabelled players with the best predicted
         "good AND young" score, which sharpens the models where the
         decisions are made.
  3. Fit ridge models (free features -> OVR+ and -> Age-). Lambda is chosen
     by leave-one-out CV.
  4. Fix the decision rule before the stream starts. It uses only scout1000
     predictions and the labels:
       composite = 1.5 * z(pred OVR) - z(pred Age), with the z-scores taken
       over the scout pool.
     A report is "worth a closer look" when both of these hold:
       - its composite is in the top 10% of the scout pool;
       - its predicted OVR is at least the pool median, so young but weak
         players are not flagged.
     A player whose predicted OVR is in the top 3% of the pool is also
     flagged, whatever his age.
  5. Read stream_reports.csv one row at a time, in file order. Decide on each
     row at once. No later report is used for an earlier decision.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
BUDGET = 50
PHASE1 = 30
GOALS = ("OVR+", "Age-")
TOP_FRAC = 0.10
STAR_FRAC = 0.03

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


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def load_pool(path):
    with open(resolve(path), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    free = [h for h in header if h not in GOALS]
    cols = {}
    means = {}
    for h in free:
        j = header.index(h)
        vals = [to_float(r[j]) if j < len(r) else None for r in data]
        known = [v for v in vals if v is not None]
        m = sum(known) / len(known) if known else 0.0
        means[h] = m
        cols[h] = [m if v is None else v for v in vals]
    return len(data), cols, means


def stream_rows(path, means):
    """Yield (row_number, {column: value}) one report at a time, in file order."""
    with open(resolve(path), newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        i = 0
        for r in reader:
            if not any(c.strip() for c in r):
                continue
            rec = {}
            for j, h in enumerate(header):
                if h in GOALS:
                    continue
                v = to_float(r[j]) if j < len(r) else None
                rec[h] = means.get(h, 0.0) if v is None else v
            for h, m in means.items():
                rec.setdefault(h, m)
            yield i, rec
            i += 1


def feature_row(g, has):
    row = []
    pos = []
    for _, w in POSITIONS.items():
        ws = [(k, v) for k, v in w.items() if has(k)]
        tot = sum(v for _, v in ws) or 1.0
        pos.append(sum(g(k) * v for k, v in ws) / tot)
    row += pos
    row.append(max(pos))
    row.append(max(pos[:-1]))
    six = sorted((g(c) for c in FACE if has(c)), reverse=True)
    row += (six + [0.0] * 3)[:3]
    for k in ("Reactions", "Composure", "Skill moves", "Weak foot",
              "Acceleration", "Sprint Speed", "Agility", "Stamina", "Strength"):
        row.append(g(k))
    pace = (g("Acceleration") + g("Sprint Speed")) / 2
    exp_ = (g("Reactions") + g("Composure")) / 2
    row.append(pace - exp_)
    row.append(max(pos) - exp_)
    return row


def pool_features(n, cols):
    has = lambda k: k in cols
    out = []
    for i in range(n):
        g = lambda k, i=i: cols[k][i] if k in cols else 0.0
        out.append(feature_row(g, has))
    return out


def rec_features(rec):
    return feature_row(lambda k: rec.get(k, 0.0), lambda k: k in rec)


def make_scaler(rows):
    d, n = len(rows[0]), len(rows)
    mu = [sum(r[j] for r in rows) / n for j in range(d)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in rows) / n) or 1.0 for j in range(d)]
    return lambda r: [(r[j] - mu[j]) / sd[j] for j in range(d)]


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


def fit_best(X, y, name, verbose=True):
    best = (None, float("inf"))
    for lam in (0.3, 1.0, 3.0, 10.0, 30.0):
        e = loo_rmse(X, y, lam)
        if e < best[1]:
            best = (lam, e)
    if verbose:
        print(f"  {name}: lambda={best[0]}, LOO RMSE={best[1]:.2f}")
    return ridge_fit(X, y, best[0]), best[1]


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


# ---------------------------------------------------------------- main
def main():
    n, cols, means = load_pool(DATA)
    R = pool_features(n, cols)
    scale = make_scaler(R)
    X = [scale(r) for r in R]
    d = len(X[0])
    print(f"Loaded {n} scout players; {d} features.")

    # ---- phase 1: spread-out labels
    labels = {}
    centre = [sum(x[j] for x in X) / n for j in range(d)]
    start = min(range(n), key=lambda i: sum((a - b) ** 2 for a, b in zip(X[i], centre)))
    for i in kcenter(X, PHASE1, start):
        if not get_label(i, labels):
            break
    print(f"Phase 1: labelled {len(labels)} spread-out players.")

    def models(verbose=False):
        L = sorted(labels)
        Xl = [X[i] for i in L]
        fo, eo = fit_best(Xl, [float(labels[i]["OVR+"]) for i in L], "OVR+", verbose)
        fa, ea = fit_best(Xl, [float(labels[i]["Age-"]) for i in L], "Age-", verbose)
        return fo, fa, eo, ea

    # ---- phase 2: focus labels on the promising region
    fo, fa, _, _ = models()
    po = [fo(x) for x in X]
    pa = [fa(x) for x in X]
    mo, so = zstats(po)
    ma, sa = zstats(pa)
    comp = [1.5 * (po[i] - mo) / so - (pa[i] - ma) / sa for i in range(n)]
    for i in sorted((i for i in range(n) if i not in labels), key=lambda i: -comp[i]):
        if len(labels) >= BUDGET or not get_label(i, labels):
            break
    print(f"Phase 2: labelled {len(labels)} players in total (spent={spent()}).")

    # ---- final models and fixed decision rule (scout pool only)
    print("Final models:")
    fo, fa, eo, ea = models(verbose=True)
    po = [fo(x) for x in X]
    pa = [fa(x) for x in X]
    mo, so = zstats(po)
    ma, sa = zstats(pa)
    score = lambda o, a: 1.5 * (o - mo) / so - (a - ma) / sa
    comp = [score(po[i], pa[i]) for i in range(n)]
    comp_cut = quantile(comp, 1 - TOP_FRAC)
    ovr_floor = quantile(po, 0.5)
    star_cut = quantile(po, 1 - STAR_FRAC)
    print(f"Rule: flag if composite >= {comp_cut:.2f} and pred OVR >= {ovr_floor:.1f}, "
          f"or pred OVR >= {star_cut:.1f}.")

    # ---- stream: decide on each report as it arrives
    flagged = []
    seen = 0
    print(f"\n{'row':>4} {'predOVR':>8} {'predAge':>8} {'score':>6}  decision")
    for r, rec in stream_rows(STREAM, means):
        seen += 1
        x = scale(rec_features(rec))
        o, a = fo(x), fa(x)
        s = score(o, a)
        why = None
        if s >= comp_cut and o >= ovr_floor:
            why = "good & young"
        elif o >= star_cut:
            why = "top rating"
        if why:
            flagged.append(r)
            print(f"{r:>4} {o:>8.1f} {a:>8.1f} {s:>6.2f}  FLAG ({why})")
    print(f"\nProcessed {seen} reports one at a time; flagged {len(flagged)}.")
    print(f"Model errors (LOO RMSE): OVR {eo:.2f}, Age {ea:.2f}.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
