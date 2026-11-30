"""Step 7: show the best trade-offs between how good a player is and how young he is."""
import json
import math

import step1
import step4
from oracle import label, spent

START, BATCH, TOTAL = 20, 5, 50
GOALS = ("OVR+", "Age-")


def dominates(a, b):
    """a is at least as good and as young as b, and not identical on both."""
    return (a["OVR+"] >= b["OVR+"] and a["Age-"] <= b["Age-"]
            and any(a[g] != b[g] for g in GOALS))


def front(values):
    """Keys of the players that no other player dominates."""
    return [i for i, v in values.items()
            if not any(dominates(w, v) for w in values.values())]


def search(X):
    """Start spread out, then keep labelling whoever may most extend the front."""
    step1.START = step1.BUDGET = START
    known = step1.search(X)
    while len(known) < TOTAL:
        A = [X[i] for i in known]
        models = {g: step4.best_model(A, [known[i][g] for i in known]) for g in GOALS}
        guesses = {i: {g: models[g][0](x) for g in GOALS}
                   for i, x in enumerate(X) if i not in known}
        near = {i: min(math.dist(X[i], a) for a in A) for i in guesses}
        usual = sorted(near.values())[len(near) // 2] or 1
        best = [known[i] for i in front(known)]
        chosen = []

        def hope(i):
            """How far an optimistic guess reaches beyond the front, in typical errors."""
            u = min([near[i]] + [math.dist(X[i], X[j]) for j in chosen]) / usual
            return min(max((guesses[i]["OVR+"] - f["OVR+"]) / (models["OVR+"][1] or 1),
                           (f["Age-"] - guesses[i]["Age-"]) / (models["Age-"][1] or 1))
                       for f in best) + u

        for _ in range(min(BATCH, TOTAL - len(known))):
            i = max((i for i in guesses if i not in chosen), key=hope)
            chosen.append(i)
            best.append(guesses[i])  # so the next choice looks elsewhere
        for i in chosen:
            known[i] = label(i)
    return known


def main():
    _, X = step1.load()
    known = search(X)
    picks = sorted(front(known), key=lambda i: (known[i]["Age-"], known[i]["OVR+"], i))
    print(f"Labelled {spent()} of {len(X)} players.")
    print("Best trade-offs found: no other labelled player is both at least as good "
          "and at least as young (and better in one).\n")
    print(" row  age  OVR")
    for i in picks:
        print(f"{i:4} {known[i]['Age-']:4.0f} {known[i]['OVR+']:4.0f}")
    print("\nReading down the list, each step accepts an older player for a higher rating.")
    print("Only labelled players are compared, so an unlabelled player could still beat these.")
    print(json.dumps({"front": picks}))


if __name__ == "__main__":
    main()
