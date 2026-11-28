"""Step 1: find unusually good young players.

Approach: a player is "unusually good for their age" if their overall rating
(OVR+) is far above what is typical for players of the same age.
1. Fit expected OVR as a smooth (quadratic) function of age across all players.
2. Score each player by residual = actual OVR - expected OVR, in std units.
3. Keep only young players (age <= YOUNG_MAX_AGE) and rank by that score.
"""
import csv
import json
import os

import numpy as np

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
YOUNG_MAX_AGE = 23
TOP_N = 10


def load_data(path=DATA_PATH):
    """Return (header list, float numpy array of rows)."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [[float(v) for v in r] for r in reader if r]
    return header, np.array(rows)


def age_adjusted_scores(ovr, age, degree=2):
    """Standardized residual of OVR versus an age-based expectation."""
    coefs = np.polyfit(age, ovr, degree)
    expected = np.polyval(coefs, age)
    resid = ovr - expected
    return resid / (resid.std() or 1.0), expected


def find_unusually_good_young(header, data, max_age=YOUNG_MAX_AGE, top_n=TOP_N):
    """Return list of (row, age, ovr, expected_ovr, score), best first."""
    ovr = data[:, header.index("OVR+")]
    age = data[:, header.index("Age-")]
    score, expected = age_adjusted_scores(ovr, age)
    young = np.where(age <= max_age)[0]
    # Sort by score desc, tie-break by higher OVR then younger age.
    order = sorted(young, key=lambda i: (-score[i], -ovr[i], age[i]))
    return [(int(i), int(age[i]), int(ovr[i]), float(expected[i]), float(score[i]))
            for i in order[:top_n]]


def main():
    header, data = load_data()
    picks = find_unusually_good_young(header, data)
    print(f"Loaded {len(data)} players. Young = age <= {YOUNG_MAX_AGE}.")
    print("Ranked by how far OVR exceeds the typical OVR for their age:\n")
    print(f"{'Rank':>4} {'Row':>5} {'Age':>4} {'OVR':>4} {'Expected':>9} {'Score(sd)':>10}")
    for rank, (row, age, ovr, exp, sc) in enumerate(picks, 1):
        print(f"{rank:>4} {row:>5} {age:>4} {ovr:>4} {exp:>9.1f} {sc:>10.2f}")
    print(json.dumps({"picks": [p[0] for p in picks]}))


if __name__ == "__main__":
    main()
