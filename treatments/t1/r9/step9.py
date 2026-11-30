"""step9.py - Spot scouting reports whose stats look like a data entry error.

Background: the free stats of a real player hang together. The face stats
(PAC..PHY) are built from the detailed attributes, related attributes move
together, and every stat stays in its valid range. A typo usually breaks one
value: a dropped or extra digit, swapped digits, a stray sign, or a value
typed into the wrong column. That value then disagrees with the rest of the row.

Approach (standard library only, no labels needed, so the oracle is not used):
1. Read the free columns of the 1,000-player pool (the reference) and of the
   100 suspect reports.
2. Hard checks on each report:
   - a missing or non-numeric value;
   - a stat outside 0..99;
   - Weak foot or Skill moves not a whole number from 1 to 5;
   - a value far outside the range seen in the pool.
3. Consistency check. Fit a shrunken Gaussian model of the stats on the pool,
   separately for outfield players and goalkeepers. Each column is predicted
   from all the others using the regularised inverse correlation matrix:
   resid_j = (P z)_j / P_jj. Each residual is scaled by the robust (MAD)
   residual spread of that column in the pool. A two-pass fit drops odd pool
   rows so they do not distort the model. A report's score is its largest
   scaled residual. The model fits each report under both player types and
   keeps the better fit, so an unusual but genuine player type is not flagged.
4. Flag reports whose score beats the 99.5th percentile of pool scores, or
   that fail a hard check. Rank them by score (hard failures first), show the
   offending column and the value the other stats suggest, and return up to 10.
"""
import csv
import json
import math
import os

POOL_PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
SUSP_PATH = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
SMALL_INT = {"Weak foot", "Skill moves"}
POOL_Q = 0.995
MAX_OUT = 10
DROP_Z = 6.0


# ---------------------------------------------------------------- utils
def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    return header, rows


def quantile(v, q):
    s = sorted(v)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def median(v):
    return quantile(v, 0.5)


def invert(A):
    n = len(A)
    M = [A[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            continue
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        Mc = M[c]
        for k in range(2 * n):
            Mc[k] /= piv
        for r in range(n):
            if r != c and M[r][c] != 0.0:
                f = M[r][c]
                Mr = M[r]
                for k in range(2 * n):
                    Mr[k] -= f * Mc[k]
    return [M[i][n:] for i in range(n)]


# ---------------------------------------------------------------- model
class GroupModel:
    """Shrunken Gaussian model: predicts each column from all the others."""

    def __init__(self, rows, name):
        self.name = name
        self.fit(rows)
        # second pass: drop pool rows that look like errors themselves
        keep = [r for r in rows if max(abs(z) for z in self.zres(r)) < DROP_Z]
        if len(keep) >= max(20, len(rows) // 2) and len(keep) < len(rows):
            self.fit(keep)
        self.n = len(keep)
        self.pool_scores = [max(abs(z) for z in self.zres(r)) for r in keep]

    def fit(self, rows):
        n, d = len(rows), len(rows[0])
        self.d = d
        self.mu = [sum(r[j] for r in rows) / n for j in range(d)]
        sd = []
        for j in range(d):
            v = sum((r[j] - self.mu[j]) ** 2 for r in rows) / max(n - 1, 1)
            sd.append(math.sqrt(v) if v > 1e-9 else 1.0)
        self.sd = sd
        Zs = [[(r[j] - self.mu[j]) / sd[j] for j in range(d)] for r in rows]
        R = [[0.0] * d for _ in range(d)]
        for z in Zs:
            for i in range(d):
                zi = z[i]
                if zi == 0.0:
                    continue
                Ri = R[i]
                for j in range(i, d):
                    Ri[j] += zi * z[j]
        for i in range(d):
            for j in range(i, d):
                R[i][j] /= max(n - 1, 1)
                R[j][i] = R[i][j]
        lam = 0.02 + 5.0 / n
        for i in range(d):
            R[i][i] += lam
        self.P = invert(R)
        # robust residual scale per column (in sd units); floor = rounding noise
        res = [self.resid(r) for r in rows]
        self.scale = []
        for j in range(d):
            mad = 1.4826 * median([abs(x[j]) for x in res])
            self.scale.append(max(mad, 0.5 / sd[j], 1e-3))

    def resid(self, r):
        z = [(r[j] - self.mu[j]) / self.sd[j] for j in range(self.d)]
        out = []
        for j in range(self.d):
            Pj = self.P[j]
            out.append(sum(a * b for a, b in zip(Pj, z)) / Pj[j])
        return out

    def zres(self, r):
        return [e / s for e, s in zip(self.resid(r), self.scale)]

    def explain(self, r):
        res = self.resid(r)
        zs = [e / s for e, s in zip(res, self.scale)]
        j = max(range(self.d), key=lambda k: abs(zs[k]))
        expected = r[j] - res[j] * self.sd[j]
        return max(abs(z) for z in zs), j, expected, zs[j]


# ---------------------------------------------------------------- main
def main():
    ph, prow = read_csv(POOL_PATH)
    sh, srow = read_csv(SUSP_PATH)
    goals = [h for h in ph if h.endswith("+") or h.endswith("-")]
    free = [h for h in ph if h not in goals]
    d = len(free)
    col = {h: j for j, h in enumerate(free)}
    pidx = {h: k for k, h in enumerate(ph)}
    sidx = {h: k for k, h in enumerate(sh)}

    pool = [[to_float(r[pidx[h]]) if pidx[h] < len(r) else None for h in free]
            for r in prow]
    means = []
    for j in range(d):
        vals = [x[j] for x in pool if x[j] is not None]
        means.append(sum(vals) / len(vals) if vals else 0.0)
    for x in pool:
        for j in range(d):
            if x[j] is None:
                x[j] = means[j]
    n = len(pool)
    pmin = [min(x[j] for x in pool) for j in range(d)]
    pmax = [max(x[j] for x in pool) for j in range(d)]
    print(f"Pool: {n} players, {d} free columns. Suspect reports: {len(srow)}.")

    face = [c for c in FACE if c in col]
    gkc = [c for c in free if c.startswith("GK ")]

    def is_gk(r):
        out = sum(r[col[c]] for c in face) / len(face) if face else 0.0
        gk = sum(r[col[c]] for c in gkc) / len(gkc) if gkc else 0.0
        return gk > out

    groups = {"outfield": [x for x in pool if not is_gk(x)],
              "GK": [x for x in pool if is_gk(x)]}
    models = {}
    for name, rows in groups.items():
        if len(rows) >= 30:
            models[name] = GroupModel(rows, name)
    if not models:
        models["all"] = GroupModel(pool, "all")
    for name, m in models.items():
        print(f"  {name} model: {m.n} clean pool rows, "
              f"pool {POOL_Q * 100:.1f}th pct score {quantile(m.pool_scores, POOL_Q):.2f}")
    all_pool_scores = [s for m in models.values() for s in m.pool_scores]
    thr = quantile(all_pool_scores, POOL_Q)
    print(f"Flag line (max scaled residual): {thr:.2f}")

    # ---- score suspect reports
    results = []
    for row, r in enumerate(srow):
        x, hard = [], []
        for j, h in enumerate(free):
            txt = r[sidx[h]].strip() if h in sidx and sidx[h] < len(r) else ""
            v = to_float(txt)
            if v is None:
                hard.append((100.0, f"{h} missing/non-numeric ('{txt}')"))
                v = means[j]
            elif h in SMALL_INT:
                if v < 1 or v > 5 or abs(v - round(v)) > 1e-9:
                    hard.append((60.0 + abs(v - 3), f"{h} = {txt} (valid 1-5)"))
            else:
                if v < 0 or v > 99:
                    hard.append((60.0 + min(abs(v), 1000) / 10, f"{h} = {txt} (valid 0-99)"))
                else:
                    span = pmax[j] - pmin[j]
                    gap = max(pmin[j] - v, v - pmax[j])
                    if gap > max(10.0, 0.25 * span):
                        hard.append((40.0 + gap / 10, f"{h} = {txt} far outside pool "
                                                       f"range {pmin[j]:.0f}-{pmax[j]:.0f}"))
            x.append(v)
        best = None
        for name, m in models.items():
            s, j, exp, zj = m.explain(x)
            if best is None or s < best[0]:
                best = (s, j, exp, zj, name)
        s, j, exp, zj, name = best
        hard_score = max((h[0] for h in hard), default=0.0)
        score = max(s, hard_score)
        results.append({"row": row, "score": score, "fit": s, "col": free[j],
                        "value": x[j], "expected": exp, "z": zj, "group": name,
                        "hard": [h[1] for h in hard]})

    results.sort(key=lambda t: -t["score"])
    flagged = [t for t in results if t["score"] > thr or t["hard"]]
    if not flagged:
        flagged = results[:1]
    flagged = flagged[:MAX_OUT]

    print(f"\n{'row':>4} {'score':>7} {'type':>8} {'column':>20} {'value':>7} "
          f"{'expected':>8}  notes")
    for t in results[:15]:
        mark = "*" if t in flagged else " "
        note = "; ".join(t["hard"]) if t["hard"] else f"residual {t['z']:+.1f}"
        print(f"{t['row']:>3}{mark} {t['score']:>7.2f} {t['group']:>8} {t['col']:>20} "
              f"{t['value']:>7.1f} {t['expected']:>8.1f}  {note}")

    print(f"\n{len(flagged)} report(s) look like data entry errors (* above).")
    if flagged:
        t = flagged[0]
        print(f"Most suspicious: row {t['row']} - {t['col']} is {t['value']:.0f}, but "
              f"the rest of the row suggests about {t['expected']:.0f}.")
    print(json.dumps({"suspects": [t["row"] for t in flagged]}))


if __name__ == "__main__":
    main()
