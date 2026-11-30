import contextlib
import csv
import io
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

# Importing step1 runs its search, which buys the 50 labels. Its own report is hidden here.
with contextlib.redirect_stdout(io.StringIO()):
    import step1

STREAM = "../../../data/stream_reports.csv"
SHARE = 0.10  # a report must match the best tenth of the original file

ids = list(step1.known)
models = [
    RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=1).fit(
        step1.X[ids], [step1.known[i][goal] for i in ids])
    for goal in ("OVR+", "Age-")
]


def estimate(X):
    """Guessed rating, age, points above typical for that age, and score."""
    ovr, age = (m.predict(X) for m in models)
    above = step1.surprise(ovr, age)
    return ovr, age, above, above - 3 * np.maximum(age - step1.YOUNG, 0)


# The bar is fixed before the first report arrives, from players not used for training.
bar = np.quantile(estimate(np.delete(step1.X, ids, axis=0))[3], 1 - SHARE)

print(f"Learned from {step1.spent()} labelled players. A report is flagged if its score reaches {bar:+.1f}.")
print("Score = guessed rating above typical for the age, minus 3 per year over "
      f"{step1.YOUNG}. All values are estimates.")

flagged = []
with open(STREAM, newline="") as f:
    for n, row in enumerate(csv.DictReader(f)):
        x = np.array([[float(row[c]) for c in step1.features]])
        ovr, age, above, score = (v[0] for v in estimate(x))
        look = bool(score >= bar)
        if look:
            flagged.append(n)
        print(f"report {n:>3}: {'LOOK' if look else 'pass'}  "
              f"(age about {age:.0f}, OVR about {ovr:.0f}, {above:+.1f} vs typical)", flush=True)

print(f"Flagged {len(flagged)} reports for a closer look.")
print(json.dumps({"flagged": flagged}))
