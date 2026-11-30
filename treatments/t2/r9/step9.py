"""Step 9: spot scouting reports whose free stats look like data entry errors (no labels needed)."""
import json
import os
import statistics

from step1 import load
from step2 import fit
from step5 import GOALS

SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
FIT_ROWS = 400  # pool rows used to learn how each stat relates to the others (keeps it fast)
CUT = 4.0       # flag reports with a stat this many residual SDs away from what the rest predict


def main():
    rows = load()
    cols = [c for c in rows[0] if c not in GOALS]
    mean = {c: statistics.mean(r[c] for r in rows if r[c] is not None) for c in cols}
    lo = {c: min(r[c] for r in rows if r[c] is not None) for c in cols}
    hi = {c: max(r[c] for r in rows if r[c] is not None) for c in cols}
    vec = lambda r, skip: [mean[k] if r[k] is None else r[k] for k in cols if k != skip]

    # For each stat, learn to predict it from all the other stats on the clean pool.
    train = [r for r in rows if all(r[c] is not None for c in cols)][:FIT_ROWS]
    models, sd = {}, {}
    for c in cols:
        m = fit([vec(r, c) for r in train], [r[c] for r in train])
        models[c] = m
        sd[c] = statistics.pstdev(m(vec(r, c)) - r[c] for r in train) or 1

    new = load(SUSPECT)
    score, why = {}, {}
    for i, r in enumerate(new):
        z = {}
        for c in cols:
            if r[c] is None:
                z[c] = float("inf")
                continue
            z[c] = abs(r[c] - models[c](vec(r, c))) / sd[c]
            span = hi[c] - lo[c] or 1
            if r[c] < lo[c] or r[c] > hi[c]:  # outside anything seen in the pool
                z[c] += 10 * (max(lo[c] - r[c], r[c] - hi[c]) / span + 1)
        c = max(z, key=z.get)
        score[i], why[i] = z[c], c

    order = sorted(score, key=score.get, reverse=True)
    suspects = [i for i in order if score[i] >= CUT][:10] or order[:1]
    print(f"Learned stat-consistency models on {len(train)} pool players; checked {len(new)} reports.")
    print(f"{'row':>5} {'score':>8} {'odd stat':>20} {'value':>8} {'expected':>9}")
    for i in order[:15]:
        c, r = why[i], new[i]
        v = "missing" if r[c] is None else f"{r[c]:.1f}"
        e = models[c](vec(r, c))
        flag = "  SUSPECT" if i in suspects else ""
        print(f"{i:>5} {score[i]:>8.2f} {c:>20} {v:>8} {e:>9.1f}{flag}")
    print(f"{len(suspects)} report(s) look like data entry errors.")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
