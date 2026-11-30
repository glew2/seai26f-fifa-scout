"""Step 7: the best trade-offs between rating (OVR+, higher) and youth (Age-, lower)."""
import json

from oracle import spent
from step1 import find_young_stars, BUDGET


def tradeoff_front():
    # Reuse step 1: spend the budget on likely good/young players, then Pareto-rank them
    picks = find_young_stars(k=BUDGET)
    front = [p for p in picks if p[3] == 0]
    front.sort(key=lambda p: (p[2], -p[1]))  # youngest first; OVR rises with age along the front
    return front


if __name__ == "__main__":
    front = tradeoff_front()
    print(f"Labelled {spent()} players (targeted at good young players, as in step 1).")
    print("Best trade-offs (Pareto front: no labelled player is both better and younger):")
    print(f"{'row':>5} {'OVR':>5} {'Age':>5}")
    for row, ovr, age, _ in front:
        print(f"{row:>5} {ovr:>5.0f} {age:>5.0f}")
    print(json.dumps({"front": [p[0] for p in front]}))
