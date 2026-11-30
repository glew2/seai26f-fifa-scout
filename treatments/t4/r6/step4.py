"""Step 4: as scouting reports arrive one at a time, say whether each player is worth a closer look."""
import csv
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from oracle import spent
from step1 import load, score, search

STREAM = "../../../data/stream_reports.csv"
TOP = 0.10  # a closer look means: predicted to rank among the best 10% of the 1,000 known players


def main():
    names, X = load()
    known = search(X)  # step 1 spends the labels on diverse and promising players
    ids = list(known)
    models = [ExtraTreesRegressor(n_estimators=200, random_state=1).fit(X[ids], [known[i][g] for i in ids])
              for g in ("OVR+", "Age-")]

    def appraise(rows):
        ovr, age = (m.predict(rows) for m in models)
        return ovr, age, score(ovr, age, known)

    # The bar is fixed before the first report, so no decision depends on later reports.
    bar = float(np.quantile(appraise(X)[2], 1 - TOP))
    print(f"Labelled {spent()} players. A report is flagged if its score is at least {bar:.2f}.")

    flagged, total = [], 0
    with open(STREAM, newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            ovr, age, s = (float(v[0]) for v in appraise(np.array([[float(row[c]) for c in names]])))
            total += 1
            if s >= bar:
                flagged.append(i)
            verdict = "CLOSER LOOK" if s >= bar else "pass"
            print(f"report {i:3}: guessed OVR {ovr:4.1f}, age {age:4.1f}, score {s:.2f} -> {verdict}", flush=True)

    print(f"Flagged {len(flagged)} of {total} reports. These are estimates from free stats, not confirmed ratings.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
