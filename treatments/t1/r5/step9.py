"""Step 9: spot scouting reports whose stats look like a data entry error.

Approach:
  1. No labels are needed. Data entry errors show up in the free columns,
     so the oracle budget is not touched.
  2. Hard checks on every suspect report (suspect_reports.csv):
       - missing or unreadable values;
       - stats outside 0..99, Weak foot / Skill moves outside 1..5;
       - fractional values in columns that are whole numbers in the pool.
  3. Soft check: the stats of a real player hang together. For example,
     PAC follows Acceleration and Sprint Speed, and keeper stats move
     together. For every free column, fit a ridge regression on the pool
     (scout1000.csv) that predicts it from all the other free columns.
     The pool is fitted twice: the second fit drops pool rows that look
     broken themselves. The residual of each report is scaled by a robust
     (MAD) residual spread from the pool. This gives a z-score per cell.
  4. A report's suspicion score is its largest cell z-score, plus a large
     bonus for each hard-check failure. Reports with score >= Z_FLAG are
     suspects, most suspicious first, at most 10. The likely bad cell is
     the one with the largest z-score.
"""
import csv
import json
import os

POOL = os.path.join("..", "..", "..", "data", "scout1000.csv")
SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
LAM = 1.0
Z_FLAG = 6.0
TRIM_Z = 8.0
MAX_OUT = 10
HARD_BONUS = 100.0
STAR_COLS = {"Weak foot", "Skill moves"}

BAD = object()  # marker for an unreadable cell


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
                if v in ("?", ""):
                    vals.append(None)
                    continue
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(BAD)
            rows.append(vals)
    return header, rows


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def std(xs):
    if len(xs) < 2:
        return 1.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 or 1.0


def median(xs):
    s = sorted(xs)
    k = len(s)
    if k == 0:
        return 0.0
    return s[k // 2] if k % 2 else 0.5 * (s[k // 2 - 1] + s[k // 2])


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


def main():
    header, rows = load(POOL)
    sheader, srows = load(SUSPECT)
    col = {h: i for i, h in enumerate(header)}
    scol = {h: i for i, h in enumerate(sheader)}
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]
    d = len(free)
    n = len(rows)

    def num(v):
        return isinstance(v, float)

    # Pool column facts (means, integer-ness), used for imputation and checks.
    col_means, is_int = {}, {}
    for c in free:
        vals = [r[col[c]] for r in rows if col[c] < len(r) and num(r[col[c]])]
        col_means[c] = mean(vals)
        is_int[c] = all(abs(v - round(v)) < 1e-9 for v in vals)

    def get(r, cmap, c):
        if c not in cmap or cmap[c] >= len(r):
            return None
        return r[cmap[c]]

    def filled(r, cmap):
        out = []
        for c in free:
            v = get(r, cmap, c)
            out.append(v if num(v) else col_means[c])
        return out

    P = [filled(r, col) for r in rows]
    S = [filled(r, scol) for r in srows]

    def fit(keep):
        mus = [mean([P[i][j] for i in keep]) for j in range(d)]
        sds = [std([P[i][j] for i in keep]) for j in range(d)]
        Z = [[(P[i][j] - mus[j]) / sds[j] for j in range(d)] for i in keep]
        G = [[0.0] * d for _ in range(d)]
        for z in Z:
            for a in range(d):
                za = z[a]
                Ga = G[a]
                for b in range(d):
                    Ga[b] += za * z[b]
        W = []
        for c in range(d):
            oth = [j for j in range(d) if j != c]
            A = [[G[a][b] + (LAM if a == b else 0.0) for b in oth] for a in oth]
            bb = [G[a][c] for a in oth]
            w = solve(A, bb)
            W.append((oth, w))
        # robust residual spread per column on the kept pool rows
        rsd = []
        for c in range(d):
            oth, w = W[c]
            res = [z[c] - sum(wk * z[j] for wk, j in zip(w, oth)) for z in Z]
            med = median(res)
            mad = median([abs(x - med) for x in res]) * 1.4826
            rsd.append(max(mad, 0.05, 0.5 * std(res)))
        return mus, sds, W, rsd

    def cell_z(x, model):
        mus, sds, W, rsd = model
        z = [(x[j] - mus[j]) / sds[j] for j in range(d)]
        out = []
        for c in range(d):
            oth, w = W[c]
            pred = sum(wk * z[j] for wk, j in zip(w, oth))
            out.append(((z[c] - pred) / rsd[c], mus[c] + pred * sds[c]))
        return out

    model = fit(list(range(n)))
    keep = [i for i in range(n)
            if max(abs(zz) for zz, _ in cell_z(P[i], model)) <= TRIM_Z]
    print(f"Pool consistency model: {len(free)} free columns, "
          f"{n - len(keep)} odd-looking pool rows left out of the refit")
    model = fit(keep)

    results = []
    for t, r in enumerate(srows):
        problems = []
        for c in free:
            v = get(r, scol, c)
            if v is None:
                problems.append(f"{c} missing")
            elif v is BAD:
                problems.append(f"{c} unreadable")
            elif c in STAR_COLS:
                if v < 1 or v > 5 or abs(v - round(v)) > 1e-9:
                    problems.append(f"{c}={v:g} not 1-5")
            else:
                if v < 0 or v > 99:
                    problems.append(f"{c}={v:g} out of 0-99")
                elif is_int[c] and abs(v - round(v)) > 1e-9:
                    problems.append(f"{c}={v:g} not whole")
        cz = cell_z(S[t], model)
        j = max(range(d), key=lambda k: abs(cz[k][0]))
        zmax, expect = cz[j]
        score = abs(zmax) + HARD_BONUS * len(problems)
        results.append((score, t, free[j], S[t][j], expect, zmax, problems))

    results.sort(key=lambda x: -x[0])
    suspects = [x for x in results if x[0] >= Z_FLAG][:MAX_OUT]
    if not suspects:
        suspects = results[:1]

    print(f"Checked {len(srows)} suspect reports; {sum(1 for x in results if x[0] >= Z_FLAG)} "
          f"score >= {Z_FLAG:g}")
    print()
    print("Reports that look like data entry errors (most suspicious first):")
    print(f"{'row':>4} {'score':>7}  {'odd column':<20} {'value':>7} {'expected':>9} {'z':>7}  hard checks")
    for score, t, c, v, e, zz, probs in suspects:
        print(f"{t:>4} {score:>7.1f}  {c:<20} {v:>7.1f} {e:>9.1f} {zz:>+7.1f}  "
              f"{'; '.join(probs) if probs else '-'}")
    print()
    print("Least suspicious reports for comparison: max |z| "
          + ", ".join(f"row {t} {s:.1f}" for s, t, *_ in results[-3:]))
    print("Labels used: 0 (only free columns are needed)")
    print(json.dumps({"suspects": [x[1] for x in suspects]}))


if __name__ == "__main__":
    main()
