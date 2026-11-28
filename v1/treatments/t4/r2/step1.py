"""Step 1: find unusually good young players.

Approach: model the expected overall rating (OVR+) for each age, then
rank young players by how far their actual rating beats that expectation.
"""
import csv
import json
import os

import numpy as np

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
YOUNG_MAX_AGE = 23


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], np.array(rows[1:], dtype=float)


def unusually_good_young(header, X, max_age=YOUNG_MAX_AGE, k=10):
    ovr = X[:, header.index("OVR+")]
    age = X[:, header.index("Age-")]

    # Expected OVR for a given age (quadratic fit), so players are judged against peers.
    expected = np.polyval(np.polyfit(age, ovr, 2), age)
    resid = ovr - expected
    z = resid / resid.std()

    young = np.where(age <= max_age)[0]
    # Rank by surprise vs age; break ties by raw OVR, then by younger age.
    order = sorted(young, key=lambda i: (-z[i], -ovr[i], age[i]))[:k]
    return order, ovr, age, expected, z


def main():
    header, X = load()
    picks, ovr, age, expected, z = unusually_good_young(header, X)
    print(f"Unusually good young players (age <= {YOUNG_MAX_AGE}), "
          f"ranked by OVR above age-expected OVR:")
    print(f"{'rank':>4} {'row':>5} {'age':>4} {'OVR':>4} {'expected':>8} {'z':>6}")
    for r, i in enumerate(picks, 1):
        print(f"{r:>4} {i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f} "
              f"{expected[i]:>8.1f} {z[i]:>6.2f}")
    print(json.dumps({"picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
