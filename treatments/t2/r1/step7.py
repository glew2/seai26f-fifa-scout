"""Step 7: the best trade-offs between rating (OVR+) and youth (Age-).

The answer is the Pareto front of labelled players. No labelled player is
both better rated and younger than a player on the front.

It reuses earlier steps:
  * step2 spends 25 labels spread over the quality proxy and fits the ridge
    OVR model.
  * step4 supplies the features used to fit the age model.
  * The remaining labels go to players in the best predicted Pareto layers.
    These are the likeliest members of the true front, including the
    youngest players even when their rating is modest.
  * step1's rank() orders the labelled players.
"""
import json

from oracle import label, spent, BudgetSpent
from step1 import load, rank, BUDGET
from step2 import features, fit, spread_labels
from step4 import age_features

SEED = 25


def layers(pred):
    """Return rows ordered by predicted Pareto layer (2-D sweep per layer)."""
    left, order = set(pred), []
    while left:
        best_age, front = float("inf"), []
        for i in sorted(left, key=lambda i: (-pred[i][0], pred[i][1])):
            if pred[i][1] < best_age:
                front.append(i)
                best_age = pred[i][1]
        order += sorted(front, key=lambda i: -(pred[i][0] - pred[i][1]))
        left -= set(front)
    return order


def main():
    rows = load()
    ids = list(spread_labels(rows, budget=SEED))
    labs = {i: label(i) for i in ids}                 # re-asking is free
    w_ovr = fit([features(rows[i]) for i in ids], [labs[i]["OVR+"] for i in ids])
    w_age = fit([age_features(rows[i]) for i in ids], [labs[i]["Age-"] for i in ids])
    dot = lambda w, x: sum(a * b for a, b in zip(w, x))
    pred = {i: (dot(w_ovr, features(r)), dot(w_age, age_features(r)))
            for i, r in enumerate(rows)}

    for i in layers(pred):
        if spent() >= BUDGET:
            break
        try:
            labs[i] = label(i)
        except BudgetSpent:
            break

    def dominated(a):
        A = labs[a]
        return any(B["OVR+"] >= A["OVR+"] and B["Age-"] <= A["Age-"]
                   and (B["OVR+"] > A["OVR+"] or B["Age-"] < A["Age-"])
                   for b, B in labs.items() if b != a)

    front = [i for i in rank(labs) if not dominated(i)]
    front.sort(key=lambda i: (-labs[i]["OVR+"], labs[i]["Age-"]))

    print(f"Labelled {spent()} players; best OVR/age trade-offs "
          f"(Pareto front, {len(front)} players):")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5}")
    for i in front:
        print(f"{i:>5} {labs[i]['OVR+']:>6.1f} {labs[i]['Age-']:>5.1f}")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
