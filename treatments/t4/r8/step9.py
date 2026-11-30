import csv
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

# No earlier step is imported: their loading code only comes with a full search that
# buys 50 labels, and spotting odd stats needs no labels at all. This spends none.


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


rows = load("../../../data/scout1000.csv")
new = load("../../../data/suspect_reports.csv")
cols = [c for c in rows[0] if not c.endswith(("+", "-"))]
X = np.array([[float(r[c]) for c in cols] for r in rows])
X_new = np.array([[float(r[c]) for c in cols] for r in new])

gk = np.array([c.startswith("GK ") for c in cols])


def keepers(x):
    """Keepers have whole-number GK stats (step3's rule, tolerating one or two typos)."""
    return (x[:, gk] == np.round(x[:, gk])).sum(1) >= 3


# For every stat, learn what to expect from the player's other stats, using players
# of the same kind. A surprise is measured in typical misses for that stat.
z = np.zeros(X_new.shape)
z_data = np.zeros(X.shape)
expected = X_new.copy()
for is_keeper in (False, True):
    old_ids = keepers(X) == is_keeper
    new_ids = keepers(X_new) == is_keeper
    if not new_ids.any():
        continue
    for j, col in enumerate(cols):
        if gk[j] and not is_keeper:
            continue  # outfield GK values are only filler
        others = np.arange(len(cols)) != j
        model = ExtraTreesRegressor(
            n_estimators=60, max_features=0.5, bootstrap=True, oob_score=True,
            random_state=1,
        ).fit(X[old_ids][:, others], X[old_ids, j])
        miss = X[old_ids, j] - model.oob_prediction_
        scale = max(np.sqrt(np.mean(miss ** 2)), 0.5 if col in ("Weak foot", "Skill moves") else 2)
        expected[new_ids, j] = model.predict(X_new[new_ids][:, others])
        z[new_ids, j] = np.abs(X_new[new_ids, j] - expected[new_ids, j]) / scale
        z_data[old_ids, j] = np.abs(miss) / scale

# Values outside the possible scale are certain errors.
top = np.array([5 if c in ("Weak foot", "Skill moves") else 99 for c in cols])
impossible = (X_new < 1) | (X_new > top)
z[impossible] += 1000

score = z.max(1)
# Suspicious = stranger than 99% of the players already in the database.
bar = np.quantile(z_data.max(1), 0.99)
order = [int(i) for i in np.argsort(-score)]
suspects = [i for i in order if score[i] > bar][:10] or order[:1]

print(f"Checked {len(new)} reports. Most suspicious first:")
print(" row  stat                  entered  expected  surprise")
for i in suspects:
    j = int(z[i].argmax())
    note = "impossible value" if impossible[i, j] else f"{z[i, j]:.1f}x typical miss"
    print(f"{i:4d}  {cols[j]:20s}  {X_new[i, j]:7.1f}  {expected[i, j]:8.1f}  {note}")
print("These are stats that clash with the rest of the player's profile. Some may be")
print("real but unusual players, so check the original report before changing anything.")
print(json.dumps({"suspects": suspects}))
