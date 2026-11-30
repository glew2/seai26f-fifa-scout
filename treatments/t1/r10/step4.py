"""Step 4: "As new scouting reports come in one at a time, tell me right away
if each player is worth a closer look".

Approach (at most 50 labels per run; stream players cannot be labelled):
  1. Read the free columns of the 1,000 pool players. Standardise all features
     using pool statistics only, so no future stream report is used.
  2. Up-front labelling (35 labels). Label a few top players by a free quality
     proxy. Then use farthest-point sampling in a compact stat space, so the
     models for OVR+ and Age- see the whole range of players.
  3. Model selection by k-fold CV. Ridge for OVR+ on step-2 style features.
     Ridge for Age- on those features, or on all free columns.
  4. Define "worth a closer look" as the population picture of "good AND
     young". Use utility u = z(OVR) - z(Age), z-scored with the label stats.
     The flag threshold is the 85th percentile of u over the pool, using true
     labels where we have them and predictions elsewhere. A flagged player must
     also have a predicted OVR at least at the pool median. This stops us
     flagging bad but very young players.
  5. Stream: read the reports one at a time, in file order. A report may lie
     far from every labelled player in stat space, and labels may remain
     (15 kept in reserve). In that case, label the nearest pool look-alike,
     refit, and refresh the threshold. Then decide on the report at once.
     A decision is never revised.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent
from step1 import ridge_fit, predict
from step2 import features, SUBSETS

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
BUDGET = 50
UPFRONT = 35
N_TOP_SEED = 5
FLAG_PCT = 0.85
FAR_PCT = 0.90
CV_FOLDS = 10


# ---------------------------------------------------------------- data
def read(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], [r for r in rows[1:] if r]
    keys = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    out = []
    for r in body:
        d = {}
        for i, h in enumerate(header):
            if h.endswith("+") or h.endswith("-"):
                continue
            try:
                d[h] = float(r[i])
            except (ValueError, IndexError):
                d[h] = None
        out.append(d)
    return keys, out


class Featuriser:
    """All statistics come from the pool only."""

    def __init__(self, keys, pool):
        self.keys = keys
        self.means = {}
        for k in keys:
            vals = [r[k] for r in pool if r.get(k) is not None]
            self.means[k] = sum(vals) / len(vals) if vals else 0.0
        F = [self.raw_vec(r) for r in pool]
        n, d = len(F), len(F[0])
        self.mu = [sum(f[j] for f in F) / n for j in range(d)]
        self.sd = []
        for j in range(d):
            v = sum((f[j] - self.mu[j]) ** 2 for f in F) / n
            self.sd.append(math.sqrt(v) if v > 1e-12 else 1.0)
        self.off = len(keys)

    def raw_vec(self, r):
        r2 = {k: (r.get(k) if r.get(k) is not None else self.means[k]) for k in self.keys}
        return [r2[k] for k in self.keys] + features(r2)

    def z(self, r):
        f = self.raw_vec(r)
        return [(f[j] - self.mu[j]) / self.sd[j] for j in range(len(f))]


# ---------------------------------------------------------------- oracle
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


# ---------------------------------------------------------------- helpers
def dist2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def zstats(vals):
    m = sum(vals) / len(vals)
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)) or 1.0
    return m, s


def quantile(vals, q):
    s = sorted(vals)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def cv_rmse(X, y, lam, k=CV_FOLDS):
    n = len(X)
    k = min(k, n)
    err = 0.0
    for f in range(k):
        tr = [i for i in range(n) if i % k != f]
        te = [i for i in range(n) if i % k == f]
        m = ridge_fit([X[i] for i in tr], [y[i] for i in tr], lam)
        for i in te:
            err += (predict(m, X[i]) - y[i]) ** 2
    return math.sqrt(err / n)


def select(Zp, rows, y, cands, lambdas, name):
    best = None
    for cname, cols in cands.items():
        X = [[Zp[i][j] for j in cols] for i in rows]
        for lam in lambdas:
            e = cv_rmse(X, y, lam)
            print(f"  {name:>4} {cname:>8} lambda={lam:>5.1f} CV RMSE={e:6.3f}")
            if best is None or e < best[0]:
                best = (e, cname, lam)
    print(f"  -> {name}: {best[1]}, lambda={best[2]}, CV RMSE={best[0]:.3f}")
    return cands[best[1]], best[2]


class Scorer:
    def __init__(self, Zp, ovr_spec, age_spec):
        self.Zp = Zp
        self.ovr_cols, self.ovr_lam = ovr_spec
        self.age_cols, self.age_lam = age_spec
        self.refit()

    def refit(self):
        rows = list(labels)
        yo = [labels[i][0] for i in rows]
        ya = [labels[i][1] for i in rows]
        self.m_o = ridge_fit([[self.Zp[i][j] for j in self.ovr_cols] for i in rows],
                             yo, self.ovr_lam)
        self.m_a = ridge_fit([[self.Zp[i][j] for j in self.age_cols] for i in rows],
                             ya, self.age_lam)
        self.om, self.osd = zstats(yo)
        self.am, self.asd = zstats(ya)
        # Threshold from the pool: true labels where known, else predictions.
        us, os_ = [], []
        for i, z in enumerate(self.Zp):
            if i in labels:
                o, a = labels[i]
            else:
                o, a = self.pred(z)
            us.append(self.util(o, a))
            os_.append(o)
        self.u_thr = quantile(us, FLAG_PCT)
        self.o_thr = quantile(os_, 0.5)

    def pred(self, z):
        o = predict(self.m_o, [z[j] for j in self.ovr_cols])
        a = predict(self.m_a, [z[j] for j in self.age_cols])
        return o, a

    def util(self, o, a):
        return (o - self.om) / self.osd - (a - self.am) / self.asd


# ---------------------------------------------------------------- main
def main():
    keys, pool = read(DATA)
    fz = Featuriser(keys, pool)
    Zp = [fz.z(r) for r in pool]
    n = len(pool)
    off = fz.off
    compact = [off + j for j in SUBSETS["compact"]]
    feat15 = [off + j for j in range(15)]
    full = list(range(len(Zp[0])))
    Sp = [[z[j] for j in compact] for z in Zp]
    print(f"Loaded {n} pool players with {len(keys)} free columns.")

    # Up-front labels: top by proxy plus farthest-point coverage.
    proxy_col = off + 6
    for i in sorted(range(n), key=lambda i: -Zp[i][proxy_col])[:N_TOP_SEED]:
        buy(i)
    near = [min(dist2(Sp[i], Sp[j]) for j in labels) for i in range(n)]
    while len(labels) < UPFRONT:
        cand = [i for i in range(n) if i not in labels]
        if not cand:
            break
        p = max(cand, key=lambda i: near[i])
        if not buy(p):
            break
        for i in range(n):
            d = dist2(Sp[i], Sp[p])
            if d < near[i]:
                near[i] = d
    print(f"Up-front labels: {len(labels)}")

    # Model selection.
    rows = list(labels)
    print("\nModel selection:")
    ovr_spec = select(Zp, rows, [labels[i][0] for i in rows],
                      {"compact": compact, "feat15": feat15}, [0.3, 3.0, 10.0], "OVR")
    age_spec = select(Zp, rows, [labels[i][1] for i in rows],
                      {"feat15": feat15, "full": full}, [3.0, 10.0, 30.0], "Age")
    scorer = Scorer(Zp, ovr_spec, age_spec)

    # Distance from a pool player to the labelled set, used to call a report "far".
    near = [0.0 if i in labels else min(dist2(Sp[i], Sp[j]) for j in labels)
            for i in range(n)]
    far_thr = quantile(near, FAR_PCT)
    print(f"\nFlag threshold: utility >= {scorer.u_thr:.2f} and OVR >= {scorer.o_thr:.1f}")

    # Stream.
    _, stream = read(STREAM)
    flagged = []
    print(f"\n{'row':>4} {'predOVR':>8} {'predAge':>8} {'util':>6} {'thr':>6}  decision")
    for t, r in enumerate(stream):
        z = fz.z(r)
        s = [z[j] for j in compact]
        dmin = min(dist2(s, Sp[j]) for j in labels)
        if dmin > far_thr and len(labels) < BUDGET:
            cand = [i for i in range(n) if i not in labels]
            p = min(cand, key=lambda i: dist2(Sp[i], s))
            if buy(p):
                scorer.refit()
                print(f"     (report {t} is unusual: labelled pool row {p}, refit; "
                      f"labels={len(labels)})")
        o, a = scorer.pred(z)
        u = scorer.util(o, a)
        flag = u >= scorer.u_thr and o >= scorer.o_thr
        if flag:
            flagged.append(t)
        print(f"{t:>4} {o:>8.1f} {a:>8.1f} {u:>6.2f} {scorer.u_thr:>6.2f}  "
              f"{'LOOK CLOSER' if flag else '-'}")

    print(f"\nOracle spent: {spent()} labels")
    print(f"Flagged {len(flagged)} of {len(stream)} reports: {flagged}")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
