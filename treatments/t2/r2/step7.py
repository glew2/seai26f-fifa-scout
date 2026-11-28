"""Step 7: the best trade-offs between quality (OVR+) and youth (Age-).

Plan:
1. Load the players (step1.load_rows). Spend half the label budget on a
   spread sample along the quality ranking (step2.label_spread).
2. Fit the OVR and Age ridge models from steps 2 and 4 on those labels.
   Predict both goals for every player in the pool.
3. Peel the predicted Pareto layers: high predicted OVR and low predicted
   Age, with neither beaten by another player. Spend the remaining labels on
   the players in the first layers.
4. Among all labelled players, keep those that no other labelled player
   beats on both goals (at least as good on both, better on one). Those
   players are the best trade-off list.
"""
import json

from oracle import label, spent, BudgetSpent
from step1 import load_rows, BUDGET
from step2 import label_spread, fit_ridge, features, predict
from step4 import age_features, dot


def front(points):
    """Ids not dominated in points {id: (ovr, age)}: maximize ovr, minimize age."""
    return [i for i, (o, a) in points.items()
            if not any(o2 >= o and a2 <= a and (o2 > o or a2 < a)
                       for j, (o2, a2) in points.items() if j != i)]


def main():
    rows = load_rows()
    labels = label_spread(rows, budget=BUDGET // 2)
    ids = list(labels)
    w_ovr = fit_ridge([features(rows[i]) for i in ids], [labels[i]["OVR+"] for i in ids])
    w_age = fit_ridge([age_features(rows[i]) for i in ids], [labels[i]["Age-"] for i in ids])

    # Label players layer by layer along the predicted front.
    pred = {i: (predict(w_ovr, r), dot(w_age, age_features(r)))
            for i, r in enumerate(rows) if i not in labels}
    done = False
    while pred and not done:
        layer = sorted(front(pred), key=lambda i: -pred[i][0])
        for i in layer:
            if spent() >= BUDGET:
                done = True
                break
            try:
                labels[i] = label(i)
            except BudgetSpent:
                done = True
                break
            del pred[i]
        for i in layer:
            pred.pop(i, None)

    pts = {i: (lab["OVR+"], lab["Age-"]) for i, lab in labels.items()}
    best = sorted(front(pts), key=lambda i: (-pts[i][0], pts[i][1]))
    print(f"Players: {len(rows)}, labelled: {spent()}, on trade-off front: {len(best)}")
    print(" Row   OVR  Age")
    for i in best:
        print(f"{i:>4}  {pts[i][0]:>4.0f} {pts[i][1]:>4.0f}")
    print(json.dumps({"front": best}))


if __name__ == "__main__":
    main()
