import csv
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from oracle import label, spent

DATA = "../../../data/scout1000.csv"
BUDGET, START, BATCH, YOUNG = 50, 20, 5, 23

with open(DATA, newline="") as f:
    rows = list(csv.DictReader(f))
features = [c for c in rows[0] if not c.endswith(("+", "-"))]
X = np.array([[float(r[c]) for c in features] for r in rows])

rng = np.random.default_rng(1)
known = {int(i): label(int(i)) for i in rng.choice(len(rows), START, replace=False)}

# Typical rating at each age, fitted on the random sample only (later picks are biased).
ages = np.array([v["Age-"] for v in known.values()])
ovrs = np.array([v["OVR+"] for v in known.values()])
curve = np.polyfit(ages, ovrs, 2)
lo, hi = ages.min(), ages.max()


def surprise(ovr, age):
    """Rating points above what is typical for this age."""
    return ovr - np.polyval(curve, np.clip(age, lo, hi))


while len(known) < BUDGET:
    ids = list(known)
    preds = {}
    for goal in ("OVR+", "Age-"):
        model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=1)
        model.fit(X[ids], [known[i][goal] for i in ids])
        preds[goal] = np.array([tree.predict(X) for tree in model.estimators_])
    age = preds["Age-"].mean(0)
    ovr = preds["OVR+"].mean(0)
    # Favour high surprise (with some optimism) and penalise players likely too old.
    score = surprise(ovr, age) + preds["OVR+"].std(0) - 3 * np.maximum(age - YOUNG, 0)
    score[ids] = -np.inf
    for i in np.argsort(score)[::-1][:min(BATCH, BUDGET - len(known))]:
        known[int(i)] = label(int(i))


def rank(i):
    age, ovr = known[i]["Age-"], known[i]["OVR+"]
    # Young players come first; any shortfall is filled by the youngest of the rest.
    return (max(age - YOUNG, 0), -surprise(ovr, age))


picks = sorted(known, key=rank)[:10]

print(f"Labelled {spent()} players. 'Young' means age <= {YOUNG};")
print("'above typical' is OVR minus the usual OVR at that age (estimated from a small random sample).")
print(f"{'row':>5} {'age':>4} {'OVR':>4} {'above typical':>14}")
for i in picks:
    age, ovr = known[i]["Age-"], known[i]["OVR+"]
    print(f"{i:>5} {age:>4.0f} {ovr:>4.0f} {surprise(ovr, age):>+14.1f}")
print(json.dumps({"picks": picks}))
