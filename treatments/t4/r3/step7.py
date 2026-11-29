"""Step 7: the best trade-offs between rating (OVR+) and youth (Age-).

Reuses step1: its active-learning search labels up to 50 players, steering
the budget towards promising good-and-young players. Among the labelled
players we keep the Pareto front: players that no other labelled player
beats on both goals at once (at least as high OVR+ and at least as young,
and strictly better on one). The front is listed from youngest to oldest,
so each step along it trades some youth for more rating.
"""
import json

from oracle import spent
from step1 import find_young_stars


def pareto_front(seed=0):
    """Return (front rows sorted youngest first, all labels bought)."""
    _, labels, _ = find_young_stars(seed=seed)
    pts = {i: (labels[i]["OVR+"], labels[i]["Age-"]) for i in labels}

    def dominated(i):
        o, a = pts[i]
        return any(o2 >= o and a2 <= a and (o2 > o or a2 < a)
                   for j, (o2, a2) in pts.items() if j != i)

    front = [i for i in pts if not dominated(i)]
    front.sort(key=lambda i: (pts[i][1], -pts[i][0]))
    return front, labels


if __name__ == "__main__":
    front, labels = pareto_front()
    print(f"Labelled {spent()} players; {len(front)} are on the best "
          f"trade-off front (no one is both better and younger):")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5}")
    for i in front:
        print(f"{i:>5} {labels[i]['OVR+']:>6.1f} {labels[i]['Age-']:>5.1f}")
    print(json.dumps({"front": [int(i) for i in front]}))
