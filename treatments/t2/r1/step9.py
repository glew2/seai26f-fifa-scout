"""Step 9: spot players whose stats look like a data entry error.

No labels are needed, so no oracle budget is spent. Reuses step1's loader,
step2's linear solver and step5's goal list.

The stats in a real player card hang together. For example, PAC follows
Acceleration and Sprint Speed, and the GK face stats follow each other.
For every free column we fit a ridge model that predicts it from all the
other free columns on the 1,000 scout players. The 44 regressions share one
Gram matrix, so this is fast.

A suspect report is then scored by its worst standardised residual. Any value
that is missing or outside the 0-99 range automatically counts as an error.
"""
import json
import os

from step1 import load
from step2 import solve
from step5 import GOALS

SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
LAM, TOP = 1.0, 10


def main():
    rows, sus = load(), load(SUSPECT)
    cols = [c for c in rows[0] if c not in GOALS]
    n, d = len(rows), len(cols)
    mean = {c: sum(r[c] for r in rows) / n for c in cols}
    sd = {c: (sum((r[c] - mean[c]) ** 2 for r in rows) / n) ** 0.5 or 1.0 for c in cols}
    z = lambda r: [1.0] + [(r[c] - mean[c]) / sd[c] for c in cols]
    Z = [z(r) for r in rows]
    G = [[sum(x[a] * x[b] for x in Z) for b in range(d + 1)] for a in range(d + 1)]

    models = []
    for k in range(d):
        idx = [0] + [j + 1 for j in range(d) if j != k]
        A = [[G[a][b] + (LAM if a == b and a else 0.0) for b in idx] for a in idx]
        w = solve(A, [G[a][k + 1] for a in idx])
        res = [x[k + 1] - sum(wi * x[a] for wi, a in zip(w, idx)) for x in Z]
        rsd = (sum(e * e for e in res) / n) ** 0.5 or 1.0
        models.append((idx, w, rsd))

    scores = []
    for i, r in enumerate(sus):
        bad = [c for c in cols if r[c] is None or not 0 <= r[c] <= 99]
        if bad:
            scores.append((1e6, i, bad[0], "missing/out of range"))
            continue
        x = z(r)
        worst = (0.0, cols[0], 0.0)
        for k, (idx, w, rsd) in enumerate(models):
            e = (x[k + 1] - sum(wi * x[a] for wi, a in zip(w, idx))) / rsd
            if abs(e) > abs(worst[0]):
                exp = mean[cols[k]] + (x[k + 1] - e * rsd) * sd[cols[k]]
                worst = (e, cols[k], exp)
        scores.append((abs(worst[0]), i, worst[1],
                       f"value {r[worst[1]]:.0f}, expected ~{worst[2]:.0f}"))

    scores.sort(reverse=True)
    picks = [s for s in scores if s[0] > 4.0][:TOP] or scores[:1]
    print(f"Checked {len(sus)} reports against stat patterns of {n} scout players")
    print(f"{'row':>4} {'score':>9} {'column':>20}  detail")
    for s, i, c, msg in picks:
        print(f"{i:>4} {s:>9.1f} {c:>20}  {msg}")
    print(json.dumps({"suspects": [i for _, i, _, _ in picks]}))


if __name__ == "__main__":
    main()
