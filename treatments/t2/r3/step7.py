"""Step 7: the best trade-offs between quality (OVR+) and youth (Age-).

Strategy:
  1. Spend half the budget on step2's label_spread (a representative sample) and
     fit step2's ridge models for OVR+ and Age-.
  2. Spend the rest on players whose *predicted* (OVR, age) lies on the predicted
     Pareto front, peeling layer after layer until the budget is used.
  3. Report the true Pareto front among all labelled players: nobody else labelled
     is both at least as good and at least as young (and strictly better in one).
"""
import json

from oracle import label, spent, BudgetSpent
from step1 import load, BUDGET
from step2 import label_spread, features, fit, predict


def pareto(points):
    """Rows not dominated: higher OVR is better, lower age is better."""
    return [i for i, (o, a) in points.items()
            if not any(o2 >= o and a2 <= a and (o2 > o or a2 < a)
                       for j, (o2, a2) in points.items() if j != i)]


def main():
    rows = load()
    labels = label_spread(rows, BUDGET // 2)
    idx = list(labels)
    X = [features(rows[i]) for i in idx]
    w_ovr = fit(X, [labels[i]["OVR+"] for i in idx])
    w_age = fit(X, [labels[i]["Age-"] for i in idx])

    pred = {i: (predict(w_ovr, r), predict(w_age, r))
            for i, r in enumerate(rows) if i not in labels}
    try:
        while pred and spent() < BUDGET:
            layer = sorted(pareto(pred), key=lambda i: -pred[i][0])
            for i in layer:
                if spent() >= BUDGET:
                    break
                labels[i] = label(i)
                del pred[i]
            for i in layer:
                pred.pop(i, None)
    except BudgetSpent:
        pass

    truth = {i: (l["OVR+"], l["Age-"]) for i, l in labels.items()}
    front = sorted(pareto(truth), key=lambda i: (-truth[i][0], truth[i][1]))
    print(f"Labelled {spent()} players; Pareto front has {len(front)} players")
    print(" Row   OVR   Age")
    for i in front:
        print(f"{i:>4}  {truth[i][0]:>4.0f}  {truth[i][1]:>4.0f}")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
