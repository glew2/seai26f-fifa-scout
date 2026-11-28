"""Step 1: "Find me unusually good young players".

Reading of the ask:
  * "young": the player is in the youngest part of the pool. That means age <= 23,
    or the youngest 25% of players if that cut-off is stricter.
  * "unusually good": the overall rating (OVR+) is well above what is typical
    for a player of that age.
    - A smooth age curve is fitted on all 1,000 players:
      OVR ~ quadratic(Age), using least squares.
    - Each player's "surprise" is a z-score: (actual OVR - expected OVR) / residual std.
  * Young players are ranked by that z-score, best first.
    Ties are broken by higher OVR, then by younger age.
"""
import csv
import json
import os

import numpy as np

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TOP_N = 10
YOUNG_MAX_AGE = 23


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [[float(v) for v in r] for r in reader if r]
    return header, np.array(rows, dtype=float)


def main():
    header, X = load(DATA_PATH)
    col = {name: i for i, name in enumerate(header)}
    ovr = X[:, col["OVR+"]]
    age = X[:, col["Age-"]]

    # Expected OVR for a given age: quadratic least-squares fit on the whole pool.
    coefs = np.polyfit(age, ovr, deg=2)
    expected = np.polyval(coefs, age)
    resid = ovr - expected
    sd = resid.std(ddof=1) or 1.0
    z = resid / sd

    # Definition of "young".
    age_cut = min(YOUNG_MAX_AGE, np.percentile(age, 25))
    young_idx = np.where(age <= age_cut)[0]
    if len(young_idx) < TOP_N:
        # Fallback: take the youngest TOP_N players.
        young_idx = np.argsort(age, kind="stable")[:max(TOP_N, len(young_idx))]

    # Sort: highest z first, then higher OVR, then younger age.
    order = sorted(young_idx, key=lambda i: (-z[i], -ovr[i], age[i], i))
    picks = [int(i) for i in order[:TOP_N]]

    print(f"Loaded {X.shape[0]} players, {X.shape[1]} columns from {DATA_PATH}")
    print(f"Age curve: expected OVR = {coefs[0]:.4f}*age^2 + {coefs[1]:.3f}*age + {coefs[2]:.2f}"
          f"  (residual sd = {sd:.2f})")
    print(f"'Young' = age <= {age_cut:g}  ->  {len(young_idx)} candidates")
    print()
    print(f"{'rank':>4} {'row':>5} {'age':>4} {'OVR':>4} {'expOVR':>7} {'+over':>6} {'z':>6}"
          f" {'PAC':>4} {'SHO':>4} {'PAS':>4} {'DRI':>4} {'DEF':>4} {'PHY':>4}")
    for r, i in enumerate(picks, 1):
        print(f"{r:>4} {i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f} {expected[i]:>7.1f} {resid[i]:>+6.1f}"
              f" {z[i]:>6.2f}"
              + "".join(f" {X[i, col[c]]:>4.0f}" for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]))
    print()
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
