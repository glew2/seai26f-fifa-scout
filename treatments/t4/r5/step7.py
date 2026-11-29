"""Step 7: the best trade-offs between rating (OVR+, higher better) and youth (Age-, lower better).

Reuses step 1's labelling strategy, then returns the Pareto front of the labelled players:
no other labelled player is both at least as good and at least as young, and strictly better in one.
"""
import json

from oracle import spent
from step1 import find_young_stars


def pareto_front():
    _, lab = find_young_stars()  # spends at most 50 labels on promising young stars
    pts = lab.y  # row -> (OVR+, Age-)
    front = [i for i, (o, a) in pts.items()
             if not any(o2 >= o and a2 <= a and (o2 > o or a2 < a) for o2, a2 in pts.values())]
    front.sort(key=lambda i: (-pts[i][0], pts[i][1]))  # best rated (oldest) -> youngest (lower rated)
    return front, lab


if __name__ == "__main__":
    front, lab = pareto_front()
    print(f"Labelled {spent()} players (chosen by the step-1 young-star search).")
    print("Best trade-offs (no one labelled is both better and younger):")
    print("  row  |  OVR+ | Age-")
    for r in front:
        o, a = lab.y[r]
        print(f"  {r:4d} | {o:5.1f} | {a:4.1f}")
    print(json.dumps({"front": [int(r) for r in front]}))
