"""Step 9: Spot players whose stats look like a data entry error.

Approach: on fifa1000.csv, learn how every column can be predicted from all the
others. This is step2's ridge regression on standardized stats, solved with
step2's solver, using one shared correlation matrix so it stays fast. For each
new report, a stat that is far from what the player's other stats imply is
suspicious. We measure that distance as a residual in standard deviations of the
reference residuals. A player's suspicion score is his worst stat. Reports with
a score >= Z_FLAG are flagged, most suspicious first, at most 10.
Missing values ('?') are treated as average and never blamed.
"""
import json
import math
import os

from step1 import load_rows
from step2 import load_guess_rows, solve, LAMBDA

SUSPECT_PATH = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
Z_FLAG = 4.5  # far beyond normal scatter, even across 44 stats x 100 reports
MAX_SUSPECTS = 10


def main():
    base = load_rows()
    cols = list(base[0])
    n, d = len(base), len(cols)
    mu = [sum(r[c] for r in base) / n for c in cols]
    sd = [math.sqrt(sum((r[c] - m) ** 2 for r in base) / n) or 1.0 for c, m in zip(cols, mu)]

    def std(r):
        return [0.0 if r.get(c) is None else (r[c] - m) / s
                for c, m, s in zip(cols, mu, sd)]

    Z = [std(r) for r in base]
    C = [[0.0] * d for _ in range(d)]
    for a in range(d):
        for b in range(a, d):
            C[a][b] = C[b][a] = sum(z[a] * z[b] for z in Z)

    models = []  # per column: (other indices, weights, residual sd)
    for j in range(d):
        oth = [k for k in range(d) if k != j]
        w = solve([[C[a][b] + (LAMBDA if a == b else 0.0) for b in oth] for a in oth],
                  [C[a][j] for a in oth])
        res = [z[j] - sum(wi * z[k] for wi, k in zip(w, oth)) for z in Z]
        models.append((oth, w, math.sqrt(sum(e * e for e in res) / n) or 1.0))

    reports = load_guess_rows(SUSPECT_PATH)
    scored = []
    for i, r in enumerate(reports):
        z = std(r)
        best = (0.0, cols[0], 0.0)
        for j, (oth, w, rsd) in enumerate(models):
            if r.get(cols[j]) is None:
                continue
            pred = sum(wi * z[k] for wi, k in zip(w, oth))
            e = abs(z[j] - pred) / rsd
            if e > best[0]:
                best = (e, cols[j], mu[j] + pred * sd[j])
        scored.append((i, *best))
    scored.sort(key=lambda t: (-t[1], t[0]))
    suspects = [t for t in scored if t[1] >= Z_FLAG][:MAX_SUSPECTS]

    print(f"Learned how each of {d} stats relates to the others from {n} players.")
    print(f"Checked {len(reports)} reports; flagged {len(suspects)} "
          f"(worst stat >= {Z_FLAG} SD off what the other stats imply).")
    print(f"{'row':>5} {'stat':>20} {'value':>8} {'expected':>9} {'score':>7}")
    for i, s, c, exp in suspects:
        print(f"{i:>5} {c:>20} {reports[i][c]:>8.1f} {exp:>9.1f} {s:>7.1f}")
    print("Most unusual reports overall (for reference):")
    for i, s, c, exp in scored[:5]:
        print(f"{i:>5} {c:>20} {reports[i][c]:>8.1f} {exp:>9.1f} {s:>7.1f}")
    print(json.dumps({"suspects": [t[0] for t in suspects]}))


if __name__ == "__main__":
    main()
