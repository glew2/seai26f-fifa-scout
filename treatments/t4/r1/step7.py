"""Step 7: the best trade-offs between rating (OVR+) and youth (Age-): the Pareto front.

Step 1's active search spends at most 50 oracle labels on players likely to be good
and young. Among the labelled players, step 1's non-dominated sorting keeps those
that no other player beats on both goals: nobody is both better-rated and younger.
"""
import json

from oracle import spent
from step1 import BUDGET, active_search, load, rank_labelled


def main():
    _, _, X = load()
    labels = active_search(X)
    front = sorted((r for r in rank_labelled(labels) if r[3] == 0), key=lambda r: (r[2], -r[1]))
    print(f"Labelled {spent()} players (budget {BUDGET}). "
          f"Best trade-offs: {len(front)} players where nobody is both better and younger.")
    print(f"{'row':>5} {'OVR':>5} {'Age':>5}")
    for row, o, a, _, _ in front:
        print(f"{row:>5} {o:>5.0f} {a:>5.0f}")
    print(json.dumps({"front": [r[0] for r in front]}))


if __name__ == "__main__":
    main()
