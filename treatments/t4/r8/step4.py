import contextlib
import csv
import io
import json

import numpy as np

# Importing step1 runs its search for good young players. That spends this run's
# 50 labels, so no more are bought here. Its own printout is hidden.
with contextlib.redirect_stdout(io.StringIO()):
    import step1

ids = list(step1.known)
forest = step1.forest.fit(
    step1.X[ids],
    [[step1.known[i]["OVR+"], step1.known[i]["Age-"]] for i in ids],
)


def assess(x):
    """Average predicted OVR, age and step1 score for each row of x."""
    trees = np.array([t.predict(x) for t in forest.estimators_])
    ovr, age = trees[:, :, 0], trees[:, :, 1]
    return ovr.mean(0), age.mean(0), step1.score(ovr, age).mean(0)


# The bar is set before any report arrives: the top 10% of the scouting database.
bar = np.quantile(assess(step1.X)[2], 0.9)

print("Worth a closer look = predicted young-star score in the top 10% of scout1000.")
print(f"Score needed: {bar:.3f}. Ratings and ages below are estimates, not facts.")
print(" row  est. OVR  est. age  score  decision")

flagged = []
with open("../../../data/stream_reports.csv", newline="") as f:
    for number, report in enumerate(csv.DictReader(f)):
        x = np.array([[float(report[c]) for c in step1.cols]])
        ovr, age, score = (v[0] for v in assess(x))
        worth = bool(score >= bar)
        if worth:
            flagged.append(number)
        print(f"{number:4d}  {ovr:8.1f}  {age:8.1f}  {score:.3f}  "
              f"{'LOOK CLOSER' if worth else 'pass'}", flush=True)

print(f"Flagged {len(flagged)} reports for a closer look.")
print(json.dumps({"flagged": flagged}))
