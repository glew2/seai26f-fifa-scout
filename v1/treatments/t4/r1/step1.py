"""Step 1: find unusually good young players.

Idea: model how good a player "normally" is at each age (a smooth OVR-vs-age
trend), then pick young players whose overall rating beats that expectation
by the most. These are players who are unusually good for their age.
"""
import csv
import json
import os

import numpy as np

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")


def load(path=DATA):
    """Load the CSV and return (header list, float matrix)."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    X = np.array([[float(v) for v in r] for r in rows[1:]])
    return header, X


def unusually_good_young(header, X, max_age=None, k=10, degree=2):
    """Rank young players by how far OVR exceeds the expected OVR for their age.

    Returns (picks, residual z-scores, ages, ovr).
    """
    ovr = X[:, header.index("OVR+")]
    age = X[:, header.index("Age-")]

    # Expected OVR at each age: a quadratic trend fitted on all players.
    coef = np.polyfit(age, ovr, degree)
    resid = ovr - np.polyval(coef, age)
    z = (resid - resid.mean()) / resid.std()

    # "Young" defaults to the youngest quarter of the dataset.
    if max_age is None:
        max_age = np.percentile(age, 25)
    young = np.where(age <= max_age)[0]

    # Best first: largest positive surprise; ties go to younger, then higher OVR.
    order = sorted(young, key=lambda i: (-z[i], age[i], -ovr[i]))
    return [int(i) for i in order[:k]], z, age, ovr, max_age


def main():
    header, X = load()
    picks, z, age, ovr, max_age = unusually_good_young(header, X)
    print(f"Players: {len(X)}; 'young' means age <= {max_age:.0f}")
    print("Score = how many std devs OVR beats the typical OVR for that age\n")
    print(f"{'rank':>4} {'row':>5} {'age':>4} {'OVR':>4} {'score':>6}")
    for r, i in enumerate(picks, 1):
        print(f"{r:>4} {i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f} {z[i]:>6.2f}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
