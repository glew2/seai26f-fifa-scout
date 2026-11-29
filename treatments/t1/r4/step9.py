"""
step9.py - "Spot a player whose stats look like a data entry error"

Approach (standard library only, no labels needed):
  1. Read the free columns of the 1,000 scout players. They are the reference
     for what consistent stats look like. Then read the 100 suspect reports.
  2. Goalkeepers and outfield players follow different patterns. For keepers,
     the face stats are GK stats. So we build one reference model per group.
     A keeper is spotted with the free-column rule from step 5.
  3. In each group, every column is predicted from all the other columns with
     ridge regression. The fit is cheap because we build one Gram matrix per
     group and reuse it. Each residual is scaled by a robust sigma, which is
     1.4826 * MAD of that column's residuals over the reference pool.
     A typo in one column breaks its link with the rest. For example, a
     PAC that does not match Acceleration and Sprint Speed, or a Finishing
     of 7 instead of 77. That column's robust z-score then becomes very large.
  4. Each report is scored against both group models. Its score is the smaller
     of its two worst |z| values, so a real keeper is not blamed for being a
     keeper. Hard checks add to the score:
       - missing or non-numeric values;
       - values outside the valid range (1-99, or 1-5 for Weak foot and
         Skill moves);
       - fractions in columns that are always whole numbers in the pool.
  5. A report is suspect when its score is above a cutoff set on the pool:
     the larger of 6 and 1.2 x the pool's 99.5th percentile score. We report
     up to 10 suspects, most suspicious first, with the column to blame.
     No oracle labels are spent: the goals are not needed to check the stats.
"""
import csv
import json
import math
import os

from oracle import spent

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
GOALS = ("OVR+", "Age-")
GKCOLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
SMALL = ("Weak foot", "Skill moves")
LAM_FRAC = 0.01
MAX_OUT = 10


# ---------------------------------------------------------------- data
def resolve(p):
    if os.path.exists(p):
        return p
    alt = os.path.join(HERE, p)
    return alt if os.path.exists(alt) else p


def to_float(s):
    try:
        v = float(s)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except (ValueError, TypeError):
        return None


def load_raw(path):
    with open(resolve(path), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    out = []
    for r in data:
        rec = {}
        for j, h in enumerate(header):
            if h in GOALS:
                continue
            rec[h] = to_float(r[j]) if j < len(r) else None
        out.append(rec)
    free = [h for h in header if h not in GOALS]
    return free, out


# ---------------------------------------------------------------- linear algebra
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


def median(v):
    s = sorted(v)
    m = len(s)
    if m == 0:
        return 0.0
    return s[m // 2] if m % 2 else (s[m // 2 - 1] + s[m // 2]) / 2


def quantile(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# ---------------------------------------------------------------- group model
class GroupModel:
    """Predict every column from all the others (ridge on standardized columns)."""

    def __init__(self, name, rows, cols):
        self.name = name
        self.cols = cols
        n, d = len(rows), len(cols)
        self.mu = [sum(r[j] for r in rows) / n for j in range(d)]
        sd = []
        for j in range(d):
            s = math.sqrt(sum((r[j] - self.mu[j]) ** 2 for r in rows) / n)
            sd.append(s if s > 1e-9 else 1.0)
        self.sd = sd
        Z = [[(r[j] - self.mu[j]) / sd[j] for j in range(d)] for r in rows]
        G = [[0.0] * d for _ in range(d)]
        for z in Z:
            for a in range(d):
                za = z[a]
                if za == 0.0:
                    continue
                Ga = G[a]
                for b in range(a, d):
                    Ga[b] += za * z[b]
        for a in range(d):
            for b in range(a):
                G[a][b] = G[b][a]
        lam = LAM_FRAC * n
        self.W = []
        for c in range(d):
            others = [j for j in range(d) if j != c]
            A = [[G[i][j] + (lam if i == j else 0.0) for j in others] for i in others]
            bvec = [G[i][c] for i in others]
            w = solve(A, bvec)
            self.W.append((others, w))
        # robust residual scale per column, from the pool
        self.sigma = []
        for c in range(d):
            res = [r[c] - self.predict_col(z, c) for r, z in zip(rows, Z)]
            med = median(res)
            mad = median([abs(x - med) for x in res]) * 1.4826
            self.sigma.append(max(mad, 0.05 * sd[c], 0.5))
        self.pool_scores = [self.score_z(z, r)[0] for r, z in zip(rows, Z)]

    def zrow(self, raw):
        return [(raw[j] - self.mu[j]) / self.sd[j] for j in range(len(self.cols))]

    def predict_col(self, z, c):
        others, w = self.W[c]
        return self.mu[c] + self.sd[c] * sum(wi * z[j] for wi, j in zip(w, others))

    def score_z(self, z, raw):
        best, col, pred = 0.0, None, None
        for c in range(len(self.cols)):
            p = self.predict_col(z, c)
            zz = abs(raw[c] - p) / self.sigma[c]
            if zz > best:
                best, col, pred = zz, c, p
        return best, col, pred

    def score(self, raw):
        z = self.zrow(raw)
        s, c, p = self.score_z(z, raw)
        return s, (self.cols[c] if c is not None else None), p


# ---------------------------------------------------------------- main
def main():
    free, pool_raw = load_raw(DATA)
    sfree, sus_raw = load_raw(SUSPECT)
    cols = [c for c in free if c in set(sfree)]
    print(f"Loaded {len(pool_raw)} reference players and {len(sus_raw)} suspect reports; "
          f"{len(cols)} shared free columns.")

    # pool: fill missing with column mean
    means = {}
    for c in cols:
        known = [r[c] for r in pool_raw if r[c] is not None]
        means[c] = sum(known) / len(known) if known else 0.0
    pool = [[r[c] if r[c] is not None else means[c] for c in cols] for r in pool_raw]
    integer_cols = {c for k, c in enumerate(cols)
                    if all(abs(row[k] - round(row[k])) < 1e-9 for row in pool)}
    lo_pool = {c: min(row[k] for row in pool) for k, c in enumerate(cols)}
    hi_pool = {c: max(row[k] for row in pool) for k, c in enumerate(cols)}

    idx = {c: k for k, c in enumerate(cols)}
    gk_cols = [c for c in GKCOLS if c in idx]

    def is_gk(row):
        if not gk_cols:
            return False
        g = sum(row[idx[c]] for c in gk_cols) / len(gk_cols)
        de = row[idx["Def Awareness"]] if "Def Awareness" in idx else 50.0
        st = row[idx["Standing Tackle"]] if "Standing Tackle" in idx else 50.0
        return g >= 55 and max(de, st) <= 30

    gk_rows = [r for r in pool if is_gk(r)]
    of_rows = [r for r in pool if not is_gk(r)]
    print(f"Reference pool: {len(of_rows)} outfield players, {len(gk_rows)} goalkeepers.")

    models = []
    if len(of_rows) > len(cols) + 5:
        models.append(GroupModel("outfield", of_rows, cols))
    if len(gk_rows) > 10:
        models.append(GroupModel("GK", gk_rows, cols))
    if not models:
        models.append(GroupModel("all", pool, cols))

    # pool score distribution -> cutoff
    pool_scores = []
    for k, row in enumerate(pool):
        pool_scores.append(min(m.score(row)[0] for m in models))
    q995 = quantile(pool_scores, 0.995)
    cutoff = max(6.0, 1.2 * q995)
    print(f"Pool consistency scores: median {median(pool_scores):.2f}, "
          f"99.5th pct {q995:.2f} -> suspect cutoff {cutoff:.2f}")

    # score suspect reports
    results = []
    for r, rec in enumerate(sus_raw):
        reasons = []
        hard = 0.0
        row = []
        for c in cols:
            v = rec.get(c)
            if v is None:
                hard = max(hard, 100.0)
                reasons.append(f"{c} missing/non-numeric")
                row.append(means[c])
                continue
            lo, hi = (1.0, 5.0) if c in SMALL else (1.0, 99.0)
            if v < lo or v > hi:
                hard = max(hard, 80.0 + min(abs(v - (lo if v < lo else hi)), 100.0) / 10)
                reasons.append(f"{c}={v:g} outside {lo:g}-{hi:g}")
            elif c in integer_cols and abs(v - round(v)) > 1e-9:
                hard = max(hard, 40.0)
                reasons.append(f"{c}={v:g} not a whole number")
            elif v < lo_pool[c] - 10 or v > hi_pool[c] + 10:
                hard = max(hard, 20.0)
                reasons.append(f"{c}={v:g} far outside pool range")
            row.append(v)
        best = None
        for m in models:
            s, c, p = m.score(row)
            if best is None or s < best[0]:
                best = (s, c, p, m.name)
        s, c, p, gname = best
        if c is not None and s >= cutoff:
            reasons.append(f"{c}={row[idx[c]]:g} but rest of profile implies ~{p:.0f} "
                           f"({gname} model, z={s:.1f})")
        total = max(s, hard) + 0.01 * min(s, hard)
        results.append((total, r, s, gname, reasons))

    results.sort(key=lambda t: -t[0])
    print(f"\n{'row':>4} {'score':>7} {'model z':>8} {'group':>9}  reasons")
    for total, r, s, gname, reasons in results[:15]:
        mark = "*" if total >= cutoff else " "
        print(f"{r:>4} {total:>7.2f} {s:>8.2f} {gname:>9} {mark} "
              f"{'; '.join(reasons) if reasons else '-'}")

    suspects = [r for total, r, _, _, _ in results if total >= cutoff][:MAX_OUT]
    print(f"\n{len([t for t in results if t[0] >= cutoff])} reports above the cutoff; "
          f"reporting {len(suspects)} (most suspicious first).")
    print("Read it as: each flagged report has a stat that is impossible, or that "
          "does not fit the rest of the player's profile far beyond normal variation.")
    print(f"Labels used: {spent()} (none needed)")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
