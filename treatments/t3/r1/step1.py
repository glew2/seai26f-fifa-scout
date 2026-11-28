"""Step 1: Find unusually good young players.

Approach:
  1. Load the 1,000 players.
  2. Model what overall rating (OVR) is "normal" for each age with a
     smooth quadratic fit of OVR on age.
  3. A player's "surprise" is how far their OVR sits above that expected
     value, measured in standard deviations of the residuals.
  4. Keep only young players (age <= 23) and rank them by surprise.
     Ties are broken by higher OVR, then by younger age.
"""
import csv
import json
import os

import numpy as np

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
YOUNG_MAX_AGE = 23
TOP_N = 10


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[float(x) for x in r] for r in reader if r]
    return header, np.array(rows)


def main():
    header, X = load(DATA)
    col = {h: i for i, h in enumerate(header)}
    ovr = X[:, col["OVR+"]]
    age = X[:, col["Age-"]]

    # Expected OVR for a given age: quadratic fit captures rise-then-decline.
    coefs = np.polyfit(age, ovr, deg=2)
    expected = np.polyval(coefs, age)
    resid = ovr - expected
    sd = resid.std() or 1.0
    surprise = resid / sd

    young = np.where(age <= YOUNG_MAX_AGE)[0]
    # Sort: highest surprise, then highest OVR, then youngest, then row number.
    order = sorted(young, key=lambda i: (-surprise[i], -ovr[i], age[i], i))
    picks = [int(i) for i in order[:TOP_N]]

    print(f"Loaded {X.shape[0]} players from {DATA}")
    print(f"Expected OVR by age: {coefs[0]:.4f}*age^2 + {coefs[1]:.3f}*age + {coefs[2]:.2f}")
    print(f"Young players considered (age <= {YOUNG_MAX_AGE}): {len(young)}")
    print()
    print(f"Top {TOP_N} unusually good young players (best first):")
    print(f"{'rank':>4} {'row':>5} {'age':>4} {'OVR':>4} {'expected':>8} {'above':>6} {'z':>6}")
    for rank, i in enumerate(picks, 1):
        print(f"{rank:>4} {i:>5} {int(age[i]):>4} {int(ovr[i]):>4} "
              f"{expected[i]:>8.1f} {resid[i]:>+6.1f} {surprise[i]:>6.2f}")
    print()
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
