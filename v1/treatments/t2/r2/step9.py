"""Step 9: spot scouting reports whose stats look like a data entry error.

Reuses step2's ridge model, one column at a time: every column is predicted
from all the other columns, trained on known players in fifa1000.csv. A real
player's stats hang together, so each column is close to its prediction.
A typo (for example 17 for 71, 700 for 70, or a wrong age) breaks that pattern.
Its error is how many typical errors (residual sd on fifa1000.csv) the value
is from its prediction. A report's suspicion score is its worst column.
"""
import json
import statistics

import step2
from step1 import load

SUSPECT = "../../../data/suspect_reports.csv"
TRAIN_N = 300  # training rows per column model (keeps runtime well under 60 s)


def column_models(rows):
    """For each column c: (predict c from the other columns, residual sd)."""
    cols = list(rows[0])
    models = {}
    old = step2.TARGET
    try:
        for c in cols:
            step2.TARGET = c  # step2.fit reads its module-level TARGET
            predict = step2.fit(rows[:TRAIN_N], [k for k in cols if k != c])
            sd = statistics.pstdev([r[c] - predict(r) for r in rows]) or 1.0
            models[c] = (predict, sd)
    finally:
        step2.TARGET = old
    return models


def main():
    known = load()
    models = column_models(known)
    reports = load(SUSPECT)

    scored = []
    for i, r in enumerate(reports):
        worst = max((abs(r[c] - p(r)) / sd, c, p(r)) for c, (p, sd) in models.items())
        scored.append((worst[0], i, worst[1], r[worst[1]], worst[2]))
    scored.sort(reverse=True)

    print("Most suspicious reports (worst column vs value expected from other stats):")
    print(f"{'rank':>4} {'row':>5} {'column':>20} {'value':>8} {'expected':>9} {'score':>7}")
    for n, (z, i, c, v, e) in enumerate(scored[:10], 1):
        print(f"{n:>4} {i:>5} {c:>20} {v:>8.1f} {e:>9.1f} {z:>7.1f}")
    print("(score = distance from expected value, in typical model errors; "
          "real players rarely exceed ~4)")
    print(json.dumps({"suspects": [i for _, i, *_ in scored[:10]]}))


if __name__ == "__main__":
    main()
