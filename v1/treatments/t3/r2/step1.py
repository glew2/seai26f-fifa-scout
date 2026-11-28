"""Step 1: Find unusually good young players.

Approach
--------
"Unusually good young" means a player whose overall rating (OVR+) is much
higher than is typical for players of the same age (Age-).

1. Model the typical OVR at each age with a quadratic regression of OVR on
   age. This captures the usual rise of rating with age.
2. For each player, compute the residual: actual OVR minus expected OVR.
   Divide it by the residual spread to get a z-score ("how unusual").
3. Keep only young players, meaning age at or below a cutoff (23, or the
   lower quartile of ages if that is higher).
4. Rank by z-score, highest first. Break ties with higher OVR, then
   younger age.

The script also reports Pareto-optimal players (no other player is both at
least as good and at least as young), which gives a second view of the same
question.
"""

import csv
import json
import os

import numpy as np

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TOP_K = 10


def load_data(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r:
                continue
            rows.append([float(x) if x.strip() != "" else np.nan for x in r])
    return header, np.array(rows, dtype=float)


def expected_ovr_by_age(age, ovr):
    """Quadratic fit of OVR on age; returns predictions and residual std."""
    mask = ~(np.isnan(age) | np.isnan(ovr))
    coefs = np.polyfit(age[mask], ovr[mask], deg=2)
    pred = np.polyval(coefs, age)
    resid = ovr - pred
    # Robust spread estimate (MAD), with plain std as a fallback.
    r = resid[mask]
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    sd = mad if mad > 1e-9 else (np.std(r) if np.std(r) > 1e-9 else 1.0)
    return pred, resid, sd, coefs


def pareto_front(ovr, age):
    """Indices not dominated on (higher OVR, lower age)."""
    order = np.lexsort((-ovr, age))  # by age asc, then OVR desc
    front, best = [], -np.inf
    for i in order:
        if ovr[i] > best:
            front.append(int(i))
            best = ovr[i]
    return front


def main():
    header, X = load_data(DATA_PATH)
    col = {h: i for i, h in enumerate(header)}
    ovr = X[:, col["OVR+"]]
    age = X[:, col["Age-"]]
    n = len(ovr)
    print(f"Loaded {n} players with {len(header)} columns.")

    pred, resid, sd, coefs = expected_ovr_by_age(age, ovr)
    z = resid / sd
    print(f"Expected OVR(age) = {coefs[0]:.4f}*age^2 + {coefs[1]:.3f}*age + {coefs[2]:.2f}")
    print(f"Residual spread (robust sd): {sd:.2f}")

    valid_age = age[~np.isnan(age)]
    young_cut = max(23.0, float(np.percentile(valid_age, 25)))
    young = (~np.isnan(age)) & (~np.isnan(ovr)) & (age <= young_cut)
    print(f"Young cutoff: age <= {young_cut:g}  ({int(young.sum())} players)")

    idx = np.where(young)[0]
    # Sort by z desc, then OVR desc, then age asc, then row number.
    idx = sorted(idx, key=lambda i: (-z[i], -ovr[i], age[i], i))
    picks = [int(i) for i in idx[:TOP_K]]

    # Fallback in case there are too few young players.
    if len(picks) < TOP_K:
        rest = [i for i in np.argsort(-z) if int(i) not in picks]
        picks += [int(i) for i in rest[: TOP_K - len(picks)]]

    print("\nTop unusually good young players (best first):")
    print(f"{'rank':>4} {'row':>5} {'age':>4} {'OVR':>4} {'expOVR':>7} {'+over':>6} {'z':>6}")
    for rank, i in enumerate(picks, 1):
        print(f"{rank:>4} {i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f} {pred[i]:>7.1f} "
              f"{resid[i]:>+6.1f} {z[i]:>6.2f}")

    front = pareto_front(ovr, age)
    print("\nPareto front (no one both better and younger), by age:")
    print("  " + ", ".join(f"row {i} (age {age[i]:.0f}, OVR {ovr[i]:.0f})" for i in front))

    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
