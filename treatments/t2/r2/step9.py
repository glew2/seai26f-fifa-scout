"""Step 9: spot reports whose stats look like data entry errors.

Plan:
1. Load the 1,000 pool players and the 100 suspect reports (step1.load_rows).
   No labels are needed: errors show up in the free stats themselves.
2. Range check: ratings must be in 0..99, and Weak foot / Skill moves in 1..5.
3. Consistency check: stats move together (PAC with Acceleration and Sprint
   Speed, DEF with tackles, and so on). For every column, fit a ridge model
   on the pool that predicts it from all the other standardized columns
   (step2.solve on one shared Gram matrix). Scale each column's residual by
   a robust spread (1.4826 x MAD) of the pool residuals.
4. A report's suspicion is its largest scaled residual, plus a big penalty
   for any out-of-range value. Reports above the cutoff are suspects, most
   suspicious first, at most 10.
"""
import json
import os
import statistics

from oracle import spent
from step1 import load_rows
from step2 import solve

SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
SMALL = {"Weak foot": (1, 5), "Skill moves": (1, 5)}
LAM, CUTOFF, TOP = 10.0, 5.0, 10


def main():
    rows = load_rows()
    reports = load_rows(SUSPECT)
    cols = list(rows[0])
    mu = {c: statistics.mean(r[c] for r in rows) for c in cols}
    sd = {c: statistics.pstdev(r[c] for r in rows) or 1.0 for c in cols}
    Z = [[(r[c] - mu[c]) / sd[c] for c in cols] for r in rows]
    d = len(cols)
    G = [[sum(z[i] * z[j] for z in Z) for j in range(d)] for i in range(d)]

    models = {}
    for k in range(d):
        oth = [j for j in range(d) if j != k]
        a = [[G[i][j] + (LAM if i == j else 0.0) for j in oth] for i in oth]
        w = solve(a, [G[i][k] for i in oth])
        res = [z[k] - sum(wi * z[j] for wi, j in zip(w, oth)) for z in Z]
        med = statistics.median(res)
        mad = 1.4826 * statistics.median(abs(e - med) for e in res) or 1.0
        models[k] = (oth, w, med, mad)

    scores, why = [], []
    for r in reports:
        z = [(r[c] - mu[c]) / sd[c] for c in cols]
        best, col = 0.0, None
        for k, (oth, w, med, mad) in models.items():
            e = abs(z[k] - sum(wi * z[j] for wi, j in zip(w, oth)) - med) / mad
            if e > best:
                best, col = e, cols[k]
        for c in cols:
            lo, hi = SMALL.get(c, (0, 99))
            if not lo <= r[c] <= hi:
                best, col = best + 100.0, c
        scores.append(best)
        why.append(col)

    order = sorted(range(len(reports)), key=lambda i: -scores[i])
    suspects = [i for i in order if scores[i] > CUTOFF][:TOP] or order[:1]
    print(f"Players: {len(rows)}, labelled: {spent()}, reports checked: {len(reports)}")
    print(" Row  Score  Odd stat              value")
    for i in order[:15]:
        mark = "  <- suspect" if i in suspects else ""
        print(f"{i:>4}  {scores[i]:>5.1f}  {why[i]:<20} {reports[i][why[i]]:>6.1f}{mark}")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
