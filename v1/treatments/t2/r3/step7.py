"""Step 7: best trade-offs between rating (OVR+) and youth (Age-).

Idea: the Pareto front. A player is on the front when no other player is at
least as good (OVR+ >=) and at least as young (Age- <=) while being strictly
better on one of the two. Players with identical (OVR, Age) are all kept.
Reuses step1.load and step1.age_surplus (shown for context).
"""
import json

from step1 import load, age_surplus, OVR, AGE


def dominated(a, b):
    """True if player b dominates player a."""
    return (b[OVR] >= a[OVR] and b[AGE] <= a[AGE]
            and (b[OVR] > a[OVR] or b[AGE] < a[AGE]))


def pareto_front(rows):
    """Row numbers on the OVR-max / Age-min front, youngest first."""
    front = [i for i, r in enumerate(rows) if not any(dominated(r, o) for o in rows)]
    return sorted(front, key=lambda i: (rows[i][AGE], -rows[i][OVR], i))


if __name__ == "__main__":
    rows = load()
    front = pareto_front(rows)
    surplus = age_surplus(rows)
    print(f"Loaded {len(rows)} players.")
    print("Best trade-offs (no one is both better-rated and younger):")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'surplus':>8}")
    for i in front:
        r = rows[i]
        print(f"{i:>5} {int(r[AGE]):>4} {int(r[OVR]):>4} {surplus[i]:>+8.1f}")
    print(f"{len(front)} players on the trade-off front: to get a higher rating "
          "you must accept an older player.")
    print(json.dumps({"front": front}))
