"""Step 4: as each new report arrives, say whether the player is worth a closer look."""
import csv
import json

import step1
import step2
from oracle import spent

STREAM = "../../../data/stream_reports.csv"
TOP = 0.10  # a closer look: as promising as the best 10% of scout1000
GOALS = ("OVR+", "Age-")


def best_model(A, y):
    """Fit step 2's model with the setting that has the lowest leave-one-out error."""
    def error(s):
        return sum(abs(step2.fit(A[:i] + A[i+1:], y[:i] + y[i+1:], *s)(A[i]) - y[i])
                   for i in range(len(y))) / len(y)
    err, setting = min((error((w, r)), (w, r))
                       for w in (1, 2, 4, 8) for r in (0.001, 0.01, 0.1))
    return step2.fit(A, y, *setting), err


def main():
    rows, X = step1.load()
    known = step1.search(X)
    A = [X[i] for i in known]
    models, errors = {}, {}
    for g in GOALS:
        models[g], errors[g] = best_model(A, [known[i][g] for i in known])
    score = step1.scorer(known.values())

    def guess(x):
        return {g: models[g](x) for g in GOALS}

    # The bar is fixed before the first report arrives, from scout1000 only.
    bar = sorted((score(guess(x)) for x in X), reverse=True)[int(TOP * len(X)) - 1]
    names = [n for n in rows[0] if n[-1] not in "+-"]
    ranges = [(min(float(r[n]) for r in rows), max(float(r[n]) for r in rows)) for n in names]

    print(f"Labelled {spent()} players to learn from.")
    print(f"Typical error (leave-one-out): {errors['OVR+']:.2f} OVR points, "
          f"{errors['Age-']:.2f} years of age.")
    print(f"A report is flagged if its score is at least {bar:.3f} "
          f"(top {TOP:.0%} of scout1000).\n")
    print("report  guessed OVR  guessed age  score  decision")

    flagged = []
    with open(STREAM, newline="", encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f)):  # one report at a time
            v = guess([(float(r[n]) - lo) / (hi - lo or 1)
                       for n, (lo, hi) in zip(names, ranges)])
            s = score(v)
            if s >= bar:
                flagged.append(i)
            print(f"{i:6} {v['OVR+']:12.1f} {v['Age-']:12.1f} {s:6.3f}  "
                  f"{'LOOK CLOSER' if s >= bar else 'pass'}", flush=True)

    print(f"\n{len(flagged)} reports flagged. These are estimates, not bought labels.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
