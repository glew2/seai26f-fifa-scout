import csv
import json
import random

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from oracle import label

with open("../../../data/scout1000.csv", newline="") as f:
    rows = list(csv.DictReader(f))
cols = [c for c in rows[0] if not c.endswith(("+", "-"))]
X = np.array([[float(r[c]) for c in cols] for r in rows])

known = {i: label(i) for i in random.Random(1).sample(range(len(rows)), 20)}


def score(ovr, age):
    """Higher is better: closeness to the ideal of top rating and lowest age."""
    seen = np.array([[v["OVR+"], v["Age-"]] for v in known.values()])
    lo, hi = seen.min(0), seen.max(0)
    span = np.where(hi > lo, hi - lo, 1)
    good = (ovr - lo[0]) / span[0]
    old = (age - lo[1]) / span[1]
    return 1 - np.sqrt(((1 - good) ** 2 + old ** 2) / 2)


# Active learning: repeatedly buy the most promising (or most uncertain) player.
while len(known) < 50:
    ids = list(known)
    y = [[known[i]["OVR+"], known[i]["Age-"]] for i in ids]
    forest = RandomForestRegressor(n_estimators=60, random_state=1).fit(X[ids], y)
    trees = np.array([t.predict(X) for t in forest.estimators_])
    s = score(trees[:, :, 0], trees[:, :, 1])
    acquire = s.mean(0) + s.std(0)
    acquire[ids] = -np.inf
    best = int(acquire.argmax())
    known[best] = label(best)

picks = sorted(known, key=lambda i: score(known[i]["OVR+"], known[i]["Age-"]), reverse=True)[:10]

# "Unusually good": compare each rating with the typical rating at that age.
ages = [v["Age-"] for v in known.values()]
ovrs = [v["OVR+"] for v in known.values()]
trend = np.polyfit(ages, ovrs, 1)

print(f"Labelled {len(known)} players. Best young players found:")
print(" row  OVR  age  vs. sampled players' age trend")
for i in picks:
    ovr, age = known[i]["OVR+"], known[i]["Age-"]
    print(f"{i:4d}  {ovr:3.0f}  {age:3.0f}  {ovr - np.polyval(trend, age):+.1f}")
print(json.dumps({"picks": picks}))
