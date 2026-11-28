"""Step 1: find unusually good young players.

Idea: a player is "unusually good" when his overall rating (OVR+) is well above
what is typical for his age. We fit a simple linear trend OVR ~ Age over all
players, score each player by his residual (actual - expected OVR), keep only
young players, and rank them by that surplus.
"""
import csv
import json
import os

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
OVR, AGE = "OVR+", "Age-"


def load(path=DATA):
    """Return list of dicts (float values); list index = row number."""
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def fit_line(xs, ys):
    """Least-squares fit y = a + b*x; returns (a, b)."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return my - b * mx, b


def age_surplus(rows, x=AGE, y=OVR):
    """Per row: how many OVR points above the age-expected rating."""
    a, b = fit_line([r[x] for r in rows], [r[y] for r in rows])
    return [r[y] - (a + b * r[x]) for r in rows]


def young_gems(rows, max_age=23, k=10):
    """Top-k row numbers of players aged <= max_age, by OVR surplus over age trend.
    Ties broken by higher OVR, then younger age."""
    surplus = age_surplus(rows)
    young = [i for i, r in enumerate(rows) if r[AGE] <= max_age]
    if len(young) < k:  # fallback: widen to everyone
        young = list(range(len(rows)))
    young.sort(key=lambda i: (-surplus[i], -rows[i][OVR], rows[i][AGE]))
    return young[:k], surplus


if __name__ == "__main__":
    rows = load()
    picks, surplus = young_gems(rows)
    a, b = fit_line([r[AGE] for r in rows], [r[OVR] for r in rows])
    print(f"Loaded {len(rows)} players. Age trend: OVR = {a:.1f} + {b:.2f} * Age")
    print("Unusually good young players (age <= 23), ranked by OVR above age-expected:")
    print(f"{'rank':>4} {'row':>5} {'age':>4} {'OVR':>4} {'expected':>8} {'surplus':>8}")
    for n, i in enumerate(picks, 1):
        r = rows[i]
        print(f"{n:>4} {i:>5} {int(r[AGE]):>4} {int(r[OVR]):>4} "
              f"{r[OVR] - surplus[i]:>8.1f} {surplus[i]:>+8.1f}")
    print(json.dumps({"picks": picks}))
