"""Step 1: Find unusually good young players.

Approach: fit a simple linear model OVR ~ Age over all players, then score each
player by how far their OVR is above what is expected for their age (residual,
in standard deviations). Only "young" players (age <= YOUNG_MAX_AGE) are eligible.
Ties are broken by higher OVR, then younger age.
"""
import csv
import json
import math
import os

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
YOUNG_MAX_AGE = 23


def load_rows(path=DATA_PATH):
    """Return list of dicts (column -> float) for every data row."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [{k.strip(): float(v) for k, v in r.items()} for r in reader]


def fit_line(xs, ys):
    """Least-squares fit y = a + b*x; returns (a, b)."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx if sxx else 0.0
    return my - b * mx, b


def age_adjusted_scores(rows, ovr="OVR+", age="Age-"):
    """Return list of (row_index, z_residual) of OVR relative to age."""
    xs = [r[age] for r in rows]
    ys = [r[ovr] for r in rows]
    a, b = fit_line(xs, ys)
    res = [y - (a + b * x) for x, y in zip(xs, ys)]
    sd = math.sqrt(sum(e * e for e in res) / len(res)) or 1.0
    return [(i, e / sd) for i, e in enumerate(res)], (a, b)


def young_gems(rows, k=10, max_age=YOUNG_MAX_AGE):
    """Top-k young players by age-adjusted OVR, best first."""
    scores, model = age_adjusted_scores(rows)
    cands = [(i, z) for i, z in scores if rows[i]["Age-"] <= max_age]
    cands.sort(key=lambda t: (-t[1], -rows[t[0]]["OVR+"], rows[t[0]]["Age-"], t[0]))
    return cands[:k], model


def main():
    rows = load_rows()
    picks, (a, b) = young_gems(rows)
    print(f"Loaded {len(rows)} players.")
    print(f"Expected OVR by age: OVR = {a:.2f} + {b:.3f} * Age")
    print(f"Unusually good young players (age <= {YOUNG_MAX_AGE}), best first:")
    print(f"{'rank':>4} {'row':>5} {'age':>4} {'OVR':>4} {'expected':>8} {'z':>6}")
    for rank, (i, z) in enumerate(picks, 1):
        r = rows[i]
        exp = a + b * r["Age-"]
        print(f"{rank:>4} {i:>5} {int(r['Age-']):>4} {int(r['OVR+']):>4} {exp:>8.1f} {z:>6.2f}")
    print(json.dumps({"picks": [i for i, _ in picks]}))


if __name__ == "__main__":
    main()
