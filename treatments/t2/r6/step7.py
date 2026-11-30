"""Step 7: show the best trade-offs between rating (high OVR+) and youth (low Age-)."""
import json
import math
from statistics import pstdev

from oracle import label, spent
from step2 import features, representatives
from step4 import fit

BUDGET = 50
WEIGHTS = (0.5, 0.8, 0.2, 0.95, 0.05, 0.65, 0.35)  # importance of rating against youth


def front(known):
    """Players that no other labelled player beats on both rating and age."""
    def beats(a, b):
        return (a["OVR+"] >= b["OVR+"] and a["Age-"] <= b["Age-"]
                and (a["OVR+"], a["Age-"]) != (b["OVR+"], b["Age-"]))
    return sorted((i for i, v in known.items()
                   if not any(beats(other, v) for other in known.values())),
                  key=lambda i: (known[i]["Age-"], known[i]["OVR+"], i))


def search(X):
    """Label a varied start, then chase one kind of trade-off after another."""
    known = {i: label(i) for i in representatives(X, k=20)}
    turn = 0
    while len(known) < BUDGET:
        guess = fit(X, known)
        w = WEIGHTS[turn % len(WEIGHTS)]
        sd = {g: pstdev(v[g] for v in known.values()) or 1.0
              for g in ("OVR+", "Age-")}

        def promise(i):
            v = guess(X[i])
            novelty = min(math.dist(X[i], X[j]) for j in known)
            return (w * v["OVR+"] / sd["OVR+"] - (1 - w) * v["Age-"] / sd["Age-"]
                    + 0.03 * novelty)

        best = max((i for i in range(len(X)) if i not in known), key=promise)
        known[best] = label(best)
        turn += 1
    return known


def main():
    known = search(features()[0])
    best = front(known)
    print(f"Labelled {spent()} players. Best trade-offs found, youngest first:")
    print(" row  age  OVR  compared with the line above")
    previous = None
    for i in best:
        v = known[i]
        note = ""
        if previous:
            older = v["Age-"] - previous["Age-"]
            better = v["OVR+"] - previous["OVR+"]
            note = (f"{older:.0f} years older, {better:.0f} OVR points better"
                    if older or better else "same age and rating")
        print(f"{i:>4} {v['Age-']:>4.0f} {v['OVR+']:>4.0f}  {note}")
        previous = v
    print("No labelled player is both at least as young and at least as highly rated "
          "as one on this list (and better on one of the two).")
    print("Only the labelled players were compared, so unlabelled players "
          "may offer better trade-offs.")
    print(json.dumps({"front": best}))


if __name__ == "__main__":
    main()
