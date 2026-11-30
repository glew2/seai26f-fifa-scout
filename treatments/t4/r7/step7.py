# Step 7: the best trade-offs between rating (higher) and age (younger).
# Importing any earlier step would spend the 50 labels on players chosen for another purpose,
# so this file runs its own search, aimed at the whole trade-off list.
import csv
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from oracle import label, spent

with open("../../../data/scout1000.csv", newline="") as f:
    rows = list(csv.DictReader(f))
features = [c for c in rows[0] if not c.endswith(("+", "-"))]
X = np.array([[float(r[c]) for c in features] for r in rows])

rng = np.random.default_rng(1)
known = {int(i): label(int(i)) for i in rng.choice(len(rows), 20, replace=False)}
grid = np.arange(15, 46)  # ages over which trade-off lists are compared

while len(known) < 50:
    ids = list(known)
    hopeful = []
    # Optimistic guesses: rating on the high side, age on the young side.
    for goal, sign in (("OVR+", 1), ("Age-", -1)):
        model = RandomForestRegressor(n_estimators=100, random_state=1)
        model.fit(X[ids], [known[i][goal] for i in ids])
        trees = np.array([t.predict(X) for t in model.estimators_])
        hopeful.append(trees.mean(0) + sign * trees.std(0))
    ovr, age = hopeful
    # Best rating found so far at each age or younger.
    best = np.array([max([v["OVR+"] for v in known.values() if v["Age-"] <= a], default=40)
                     for a in grid])
    # Pick the player who could push that line up the most; near misses break ties.
    margin = ovr[:, None] - best
    reachable = grid >= np.floor(age)[:, None]
    score = (np.maximum(margin, 0) * reachable).sum(1)
    score += 0.001 * np.where(reachable, margin, -100).max(1)
    score[ids] = -np.inf
    i = int(np.argmax(score))
    known[i] = label(i)


def beats(a, b):
    """True if a is at least as good as b on both goals and better on one."""
    return a["OVR+"] >= b["OVR+"] and a["Age-"] <= b["Age-"] and a != b


front = sorted((i for i in known if not any(beats(v, known[i]) for v in known.values())),
               key=lambda i: (known[i]["Age-"], i))

print(f"Labelled {spent()} of {len(rows)} players.")
print("Best trade-offs found: no other labelled player is both at least as young and at least")
print("as highly rated (while being better on one of the two).")
print(f"{'row':>5} {'age':>4} {'OVR':>4}")
for i in front:
    print(f"{i:>5} {known[i]['Age-']:>4.0f} {known[i]['OVR+']:>4.0f}")
print("Going down the list, each step up in age buys a higher rating.")
print("Caution: players who were not labelled could beat some of these.")
print(json.dumps({"front": front}))
