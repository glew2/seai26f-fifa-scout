import json
from statistics import pstdev

from oracle import label, spent
from step1 import GOALS, load, features, ridge, search

BUDGET = 50


def front(known):
    """Labelled players that no other labelled player beats on both rating and age."""
    def beats(a, b):
        better_or_equal = a["OVR+"] >= b["OVR+"] and a["Age-"] <= b["Age-"]
        return better_or_equal and any(a[g] != b[g] for g in GOALS)

    return sorted((i for i in known if not any(beats(v, known[i]) for v in known.values())),
                  key=lambda i: (known[i]["Age-"], known[i]["OVR+"]))


def main():
    X = features(load())
    # Start with step 1's search, then spend the other labels along the whole trade-off.
    known, _ = search(X, budget=30)

    while len(known) < BUDGET:
        models = {g: ridge([X[i] for i in known], [known[i][g] for i in known]) for g in GOALS}
        scale = {g: pstdev(v[g] for v in known.values()) or 1 for g in GOALS}
        best = front(known)

        def gain(i):
            """How far the predicted player pushes beyond the current best list."""
            ovr, age = (models[g](X[i]) for g in GOALS)
            return min(max((ovr - known[j]["OVR+"]) / scale["OVR+"],
                           (known[j]["Age-"] - age) / scale["Age-"]) for j in best)

        pick = max((i for i in range(len(X)) if i not in known), key=gain)
        known[pick] = label(pick)

    best = front(known)
    print("Best trade-offs between rating and youth (youngest first)")
    print("No labelled player is both at least as good and at least as young as one listed,")
    print("while being strictly better on one of the two.")
    for i in best:
        print(f"  row {i:4d}  age {known[i]['Age-']:.0f}  OVR {known[i]['OVR+']:.0f}")
    print(f"Based on {spent()} labelled players out of {len(X)}; unlabelled players")
    print("could still improve on this list, so treat it as the best found, not proven best.")
    print(json.dumps({"front": best}))


if __name__ == "__main__":
    main()
