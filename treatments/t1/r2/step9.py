"""Step 9: spot scouting reports whose stats look like a data entry error.

The scout wants to know which new reports in suspect_reports.csv probably
contain a typo, a wrong column, or another data entry mistake.

How it works:
  1. Hard checks. A value is a hard error if it is:
       - missing or not a number,
       - outside its allowed range:
           * Age- must be 14-45.
           * Weak foot and Skill moves must be whole numbers from 1 to 5.
           * Every other stat must be from 1 to 99.
     Out-of-range values are then treated as unknown, so they do not distort
     the soft check below.
  2. Soft check (consistency). FIFA stats depend on each other. For example,
     PAC follows Acceleration and Sprint Speed, and keepers have high GK
     stats but low tackling. For every column, a linear ridge model is
     learned on fifa1000.csv. It predicts that column from all the other
     columns.
       - The model's typical error on the 1,000 known players is measured
         robustly, as 1.4826 x the median absolute residual.
       - For each report, every column gets a z-score: (actual - predicted)
         divided by that typical error.
       - A single wrong value stands out as the column with the largest |z|.
  3. Score = the largest |z| in the row. Hard errors rank above everything
     else. The threshold for "suspicious" is set from the 1,000 known
     players: the larger of SOFT_MIN and the 99.5% quantile of their
     scores. Real reports should rarely go past it.
  4. Up to 10 rows that pass the threshold are reported, most suspicious
     first. For each one the script shows the column that is most likely
     wrong, its value, and the value the other stats suggest.
"""
import csv
import json
import os

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
SUSPECT_PATH = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
AGE = "Age-"
STAR_COLS = {"Weak foot", "Skill moves"}
LAMBDA = 1.0
SOFT_MIN = 6.0
TRAIN_Q = 0.995
TOP_N = 10
HARD_BASE = 1000.0


def to_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows, raws = [], []
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            r = r + [""] * (len(header) - len(r))
            rows.append({h: to_float(r[j]) for j, h in enumerate(header)})
            raws.append({h: r[j].strip() for j, h in enumerate(header)})
    return header, rows, raws


def allowed(c, v):
    if c == AGE:
        return 14 <= v <= 45
    if c in STAR_COLS:
        return 1 <= v <= 5 and float(v).is_integer()
    return 1 <= v <= 99


def range_text(c):
    if c == AGE:
        return "14-45"
    if c in STAR_COLS:
        return "whole number 1-5"
    return "1-99"


def solve(a, b):
    """Solve a linear system with Gaussian elimination and partial pivoting."""
    n = len(b)
    m = [a[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        if abs(m[c][c]) < 1e-12:
            m[c][c] = 1e-12
        rowc = m[c]
        piv = rowc[c]
        for r in range(c + 1, n):
            f = m[r][c] / piv
            if f:
                rowr = m[r]
                for k in range(c, n + 1):
                    rowr[k] -= f * rowc[k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = m[i][n] - sum(m[i][k] * x[k] for k in range(i + 1, n))
        x[i] = s / m[i][i]
    return x


def median(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return 0.0
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def main():
    header, train, _ = load(DATA_PATH)
    _, sus, sus_raw = load(SUSPECT_PATH)
    cols = header
    p = len(cols)

    # Standardization from the known players.
    mean, sd = {}, {}
    for c in cols:
        vals = [r[c] for r in train if r.get(c) is not None]
        mu = sum(vals) / len(vals) if vals else 0.0
        var = sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1)
        mean[c], sd[c] = mu, (var ** 0.5) or 1.0

    def zvec(r):
        out = [1.0]
        for c in cols:
            v = r.get(c)
            if v is None:
                v = mean[c]
            out.append((v - mean[c]) / sd[c])
        return out

    Zt = [zvec(r) for r in train]

    # Full Gram matrix once; each column's model uses a sub-block of it.
    q = p + 1
    G = [[0.0] * q for _ in range(q)]
    for x in Zt:
        for a in range(q):
            xa = x[a]
            Ga = G[a]
            for b in range(a, q):
                Ga[b] += xa * x[b]
    for a in range(q):
        for b in range(a):
            G[a][b] = G[b][a]

    models = {}
    for t in range(1, q):
        idx = [k for k in range(q) if k != t]
        A = [[G[a][b] for b in idx] for a in idx]
        for j in range(1, len(idx)):
            A[j][j] += LAMBDA
        bvec = [G[a][t] for a in idx]
        w = solve(A, bvec)
        res = [x[t] - sum(wi * x[k] for wi, k in zip(w, idx)) for x in Zt]
        mad = median([abs(e - median(res)) for e in res])
        scale = max(1.4826 * mad, 0.02)
        models[t] = (idx, w, scale)

    def soft_scores(x):
        out = []
        for t in range(1, q):
            idx, w, scale = models[t]
            pred = sum(wi * x[k] for wi, k in zip(w, idx))
            out.append(((x[t] - pred) / scale, t, pred))
        return out

    # Threshold from the known players.
    train_scores = sorted(max(abs(z) for z, _, _ in soft_scores(x)) for x in Zt)
    k = min(int(TRAIN_Q * (len(train_scores) - 1)), len(train_scores) - 1)
    thresh = max(SOFT_MIN, train_scores[k])

    print(f"Loaded {len(train)} known players from {DATA_PATH}")
    print(f"Checking {len(sus)} reports from {SUSPECT_PATH}")
    print(f"Consistency models: each of {p} columns predicted from the others "
          f"(ridge, lambda={LAMBDA:g})")
    print(f"Suspicious if a hard error is found or the max |z| >= {thresh:.2f} "
          f"(known players' {TRAIN_Q:.1%} quantile = {train_scores[k]:.2f})\n")

    results = []
    for i, r in enumerate(sus):
        hard = []
        clean = dict(r)
        for c in cols:
            v = r.get(c)
            if v is None:
                hard.append(f"{c} missing/non-numeric ({sus_raw[i].get(c, '')!r})")
            elif not allowed(c, v):
                hard.append(f"{c}={v:g} outside {range_text(c)}")
                clean[c] = None
        x = zvec(clean)
        soft = soft_scores(x)
        # Ignore columns already known to be bad.
        soft = [s for s in soft if clean.get(cols[s[1] - 1]) is not None]
        soft.sort(key=lambda s: -abs(s[0]))
        top_z = abs(soft[0][0]) if soft else 0.0
        score = (HARD_BASE + len(hard) + top_z) if hard else top_z
        details = []
        for z, t, pred in soft[:3]:
            c = cols[t - 1]
            details.append((c, clean[c], pred * sd[c] + mean[c], z))
        results.append((score, i, hard, details, top_z))

    ranked = sorted(results, key=lambda t: (-t[0], t[1]))
    suspects = [t for t in ranked if t[2] or t[4] >= thresh][:TOP_N]

    print(f"{'rank':>4} {'row':>4} {'score':>8}  most likely wrong")
    for n_, (score, i, hard, details, top_z) in enumerate(suspects, 1):
        if hard:
            why = "; ".join(hard)
        else:
            c, v, pred, z = details[0]
            why = (f"{c}={v:g} but the other stats suggest ~{pred:.0f} "
                   f"(z={z:+.1f})")
        s_txt = "HARD" if hard else f"{score:.1f}"
        print(f"{n_:>4} {i:>4} {s_txt:>8}  {why}")
        if not hard and len(details) > 1:
            more = ", ".join(f"{c} z={z:+.1f}" for c, _, _, z in details[1:])
            print(f"{'':>19}next: {more}")

    print(f"\n{len(suspects)} suspicious report(s) out of {len(sus)}.")
    print("Most consistent reports (lowest scores) for comparison: " +
          ", ".join(f"row {t[1]} ({t[0]:.1f})" for t in ranked[-3:]))
    print("(A flag means 'double-check this entry', not proof of an error.)")
    print(json.dumps({"suspects": [t[1] for t in suspects]}))


if __name__ == "__main__":
    main()
