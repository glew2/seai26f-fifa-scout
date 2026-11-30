"""Step 7: the best trade-offs between how good a player is and how young.

A player is on the "best trade-off list" if no other player is at least as good
AND at least as young, while being strictly better on one of the two.

1. Buy labels for 20 random players to learn from.
2. Fit one model for OVR (from step2) and one for age (from step4).
3. Spend the other 30 labels one at a time on the player expected to push the
   trade-off list furthest, allowing for the models' error.
4. Report the list using only true, bought OVR and age.
"""
import json
import math
import random

from oracle import label, spent, BudgetSpent
from step2 import TRAIN, load, features as ovr_features, fit, predict
from step4 import make_scaler, fit_age

BUDGET = 50
N_RANDOM = 20
OVR_PENALTY = 10.0
AGE_PENALTY = 20.0
DRAWS = 60
REFRESH = 10
SEED = 7


def buy(i, labels):
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


def front_of(labels):
    """Rows that no other labelled row beats, youngest first."""
    points = {i: (v["OVR+"], v["Age-"]) for i, v in labels.items()}

    def beaten(i):
        o, a = points[i]
        return any(po >= o and pa <= a and (po > o or pa < a)
                   for po, pa in points.values())

    return sorted((i for i in points if not beaten(i)),
                  key=lambda i: (points[i][1], points[i][0], i))


def train_ovr(X, y):
    w = fit(X, y, OVR_PENALTY)
    return lambda x: predict(w, x)


def train_age(X, y):
    return fit_age(X, y, AGE_PENALTY)


def typical_error(X, y, trainer):
    """Leave-one-out root mean squared error."""
    total = 0.0
    for i in range(len(y)):
        model = trainer(X[:i] + X[i + 1:], y[:i] + y[i + 1:])
        total += (model(X[i]) - y[i]) ** 2
    return math.sqrt(total / len(y))


def gain(ovr, age, steps, ref_ovr, ref_age):
    """New area a player would add beyond the current trade-off list.

    steps is the list as (age, OVR) pairs, youngest first.
    """
    if ovr <= ref_ovr or age >= ref_age:
        return 0.0
    area, left, covered = 0.0, age, ref_ovr
    for step_age, step_ovr in steps:
        if step_age > left:
            if covered >= ovr:
                return area
            area += (ovr - covered) * (step_age - left)
            left = step_age
        covered = max(covered, step_ovr)
    if covered < ovr:
        area += (ovr - covered) * (ref_age - left)
    return area


def main():
    pool = load(TRAIN)
    n = len(pool)
    scale = make_scaler(pool, list(pool[0]))
    X_ovr = [ovr_features(p) for p in pool]
    X_age = [scale(p) for p in pool]
    rng = random.Random(SEED)

    labels = {}
    for i in rng.sample(range(n), min(N_RANDOM, n)):
        if not buy(i, labels):
            break
    if len(labels) < 8:
        raise SystemExit("Not enough labels available.")

    noise = [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(DRAWS)]
    ovr_sd = age_sd = None
    since = REFRESH
    while len(labels) < min(BUDGET, n):
        ids = list(labels)
        xo = [X_ovr[i] for i in ids]
        xa = [X_age[i] for i in ids]
        yo = [labels[i]["OVR+"] for i in ids]
        ya = [labels[i]["Age-"] for i in ids]
        if since >= REFRESH:
            ovr_sd = typical_error(xo, yo, train_ovr)
            age_sd = typical_error(xa, ya, train_age)
            since = 0
        ovr_model = train_ovr(xo, yo)
        age_model = train_age(xa, ya)

        steps = [(labels[i]["Age-"], labels[i]["OVR+"])
                 for i in front_of(labels)]
        ref_ovr = min(yo) - 1.0
        ref_age = max(ya) + 1.0
        youngest = min(15.0, min(ya))

        def expected_gain(i):
            ovr = min(99.0, max(40.0, ovr_model(X_ovr[i])))
            age = min(45.0, max(16.0, age_model(X_age[i])))
            return sum(gain(min(99.0, ovr + a * ovr_sd),
                            max(youngest, age + b * age_sd),
                            steps, ref_ovr, ref_age) for a, b in noise)

        best = max((i for i in range(n) if i not in labels), key=expected_gain)
        if not buy(best, labels):
            break
        since += 1

    ids = list(labels)
    ovr_sd = typical_error([X_ovr[i] for i in ids],
                           [labels[i]["OVR+"] for i in ids], train_ovr)
    age_sd = typical_error([X_age[i] for i in ids],
                           [labels[i]["Age-"] for i in ids], train_age)
    front = front_of(labels)

    print(f"Labelled {spent()} of {n} players.")
    print("Best trade-offs: nobody else labelled is both at least as good and "
          "at least as young (and better on one).")
    print(f"{'row':>4} {'age':>4} {'OVR':>4}  compared with the line above")
    previous = None
    for i in front:
        age, ovr = labels[i]["Age-"], labels[i]["OVR+"]
        if previous is None:
            note = "youngest end of the list"
        elif (age, ovr) == previous:
            note = "same age and rating"
        else:
            note = (f"{age - previous[0]:+.0f} years of age buys "
                    f"{ovr - previous[1]:+.0f} OVR")
        print(f"{i:>4} {age:>4.0f} {ovr:>4.0f}  {note}")
        previous = (age, ovr)
    print()
    print("How to read it: pick the age you can accept; the last line at or "
          "below that age is the best-rated choice found.")
    print(f"Caution: this is the list among the {len(labels)} players "
          f"labelled, not a proven list for the whole file. Unlabelled players "
          f"could improve on it.")
    print(f"The models that chose whom to label typically miss by about "
          f"{ovr_sd:.1f} OVR points and {age_sd:.1f} years; the ages and "
          f"ratings listed above are bought, true values.")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
