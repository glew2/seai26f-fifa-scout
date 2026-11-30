import csv
import json
import random

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from oracle import label, spent

# The earlier steps are not imported: they run their whole search on import and spend
# the label budget. step1 also chases one compromise between rating and youth, while
# this question needs the whole range of trade-offs.

with open("../../../data/scout1000.csv", newline="") as f:
    rows = list(csv.DictReader(f))
cols = [c for c in rows[0] if not c.endswith(("+", "-"))]
X = np.array([[float(r[c]) for c in cols] for r in rows])

known = {i: label(i) for i in random.Random(1).sample(range(len(rows)), 15)}
grid = np.arange(14, 46)  # possible ages

# Buy the player expected to push the trade-off curve out the most.
while len(known) < 50:
    ids = list(known)
    y = np.array([[known[i]["OVR+"], known[i]["Age-"]] for i in ids])
    forest = RandomForestRegressor(n_estimators=60, random_state=1).fit(X[ids], y)
    trees = np.array([t.predict(X) for t in forest.estimators_])
    # Best rating bought so far at each age or younger (40 where there is none).
    best = np.array([max(y[y[:, 1] <= a, 0], default=40) for a in grid])
    gain = np.maximum(trees[:, :, 0, None] - best, 0) * (grid >= trees[:, :, 1, None] - 0.5)
    expected = gain.sum(2).mean(0)
    expected[ids] = -1
    pick = int(expected.argmax())
    known[pick] = label(pick)


def dominated(i):
    """True if another bought player is no worse on both goals and better on one."""
    ovr, age = known[i]["OVR+"], known[i]["Age-"]
    return any(v["OVR+"] >= ovr and v["Age-"] <= age
               and (v["OVR+"] > ovr or v["Age-"] < age) for v in known.values())


front = sorted((i for i in known if not dominated(i)),
               key=lambda i: (known[i]["Age-"], i))

print(f"Labelled {spent()} players. Best trade-offs found between rating and youth:")
print(" row  age  OVR")
for i in front:
    print(f"{i:4d}  {known[i]['Age-']:3.0f}  {known[i]['OVR+']:3.0f}")
print("No other labelled player is both at least as young and at least as highly rated")
print("(and better on one of the two) as any player listed. Going down the list, you")
print("give up youth to gain rating.")
print(f"Caution: only {spent()} of {len(rows)} players were checked, so better ones may exist.")
print(json.dumps({"front": front}))
