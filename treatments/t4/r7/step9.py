# Step 9: spot reports whose stats look like data entry errors.
# No earlier step is imported: none has a side-effect-free function, and importing any of them
# would buy 50 expensive labels. Typos show up in the free columns, so no labels are needed.
import csv
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

DATA = "../../../data/scout1000.csv"
SUSPECT = "../../../data/suspect_reports.csv"


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return np.nan


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


rows, new_rows = read(DATA), read(SUSPECT)
features = [c for c in rows[0] if not c.endswith(("+", "-"))]
X, S = (np.array([[number(r[c]) for c in features] for r in data]) for data in (rows, new_rows))
typical = np.nanmedian(X, axis=0)
X = np.where(np.isfinite(X), X, typical)

# Values that cannot be right: missing, not a number, or off the scale.
top = np.array([5 if c in ("Weak foot", "Skill moves") else 99 for c in features])
impossible = ~np.isfinite(S) | (S < 1) | (S > top)
filled = np.where(impossible, typical, S)


def keepers(A):
    """Goalkeepers' headline columns copy their GK stats (allowing for one or two typos)."""
    pairs = [("PAC", "GK Diving"), ("SHO", "GK Handling"), ("PAS", "GK Kicking"),
             ("DRI", "GK Reflexes"), ("PHY", "GK Positioning")]
    return sum(A[:, features.index(a)] == A[:, features.index(b)] for a, b in pairs) >= 3


keeper, new_keeper = keepers(X), keepers(filled)

# Guess every column from all the others, and see how far each reported value is from the guess.
expected = np.zeros_like(S)
surprise = np.zeros_like(S)
usual = np.zeros_like(X)
for j in range(len(features)):
    model = ExtraTreesRegressor(n_estimators=100, bootstrap=True, oob_score=True,
                                random_state=1, n_jobs=-1)
    model.fit(np.delete(X, j, axis=1), X[:, j])
    miss = X[:, j] - model.oob_prediction_
    expected[:, j] = model.predict(np.delete(filled, j, axis=1))
    # Keepers and outfield players have very different normal spreads.
    for group, new_group in ((keeper, new_keeper), (~keeper, ~new_keeper)):
        spread = max(np.sqrt(np.mean(miss[group] ** 2)), 0.5) if group.any() else miss.std()
        usual[group, j] = np.abs(miss[group]) / spread
        surprise[new_group, j] = np.abs(filled[new_group, j] - expected[new_group, j]) / spread

surprise[impossible] = 1000
score = surprise.max(1)
# The bar: stranger than all but 1 in 100 rows of the original file.
bar = np.quantile(usual.max(1), 0.99)
order = np.argsort(score)[::-1]
suspects = [int(i) for i in order[:10] if score[i] >= bar] or [int(order[0])]

print(f"Checked {len(S)} new reports against {len(X)} players. No labels bought.")
print(f"Strangeness = distance from the expected value, in usual misses. Bar: {bar:.1f}.")
print(f"{'row':>4} {'column':<20} {'reported':>9} {'expected':>9} {'strangeness':>12}")
for i in suspects:
    j = int(np.argmax(surprise[i]))
    strange = "impossible" if impossible[i, j] else f"{score[i]:.1f}"
    print(f"{i:>4} {features[j]:<20} {new_rows[i][features[j]]:>9} {expected[i, j]:>9.0f} {strange:>12}")
print(f"Most suspicious: row {suspects[0]}.")
print("Caution: these are reports to double-check, not proven errors. Unusual players can be flagged,")
print("small typos can slip through, and the named column may not be the wrong one.")
print(json.dumps({"suspects": suspects}))
