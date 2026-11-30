"""Step 7: "Show me the best trade-offs between how good a player is and how young he is".

The answer is a Pareto front: players for whom nobody else checked is both
at least as highly rated and at least as young (and strictly better in one).
No weighting between rating and age is assumed; the scout makes that choice.

Rating (OVR+) and age (Age-) must be bought, at most 50 players per run.
1. Buy labels for typical players of different types.
2. Fit several ridge models on resampled labels, to see how unsure they are.
3. Buy the players expected to push the trade-off front out the furthest.
4. Report the front of the players actually bought (verified values only).
"""
import json
import math
import random

from oracle import label, BudgetSpent
from step2 import read, fill, describe, choose, fit, predict

DATA = "../../../data/scout1000.csv"
BUDGET = 50
START = 24
BATCH = 2
MEMBERS = 20


def buy(i, known):
    try:
        values = label(i)
    except BudgetSpent:
        return False
    known[i] = (float(values["OVR+"]), float(values["Age-"]))
    return True


def front(points):
    """Keys of {key: (rating, age)} that no other point dominates."""
    out = []
    for i, (o, a) in points.items():
        if not any(p >= o and q <= a and (p > o or q < a)
                   for p, q in points.values()):
            out.append(i)
    return out


def staircase(points, ref):
    """Front as (rating gain, youth gain) pairs, by increasing rating gain."""
    gains = [(o - ref[0], ref[1] - a) for o, a in points]
    steps = []
    best = 0.0
    for h, g in sorted(gains, reverse=True):
        if h > 0 and g > best:
            steps.append((h, g))
            best = g
    return steps[::-1]


def improvement(point, steps, ref):
    """New area a (rating, age) point would add beyond the current front."""
    h, g = point[0] - ref[0], ref[1] - point[1]
    if h <= 0 or g <= 0:
        return 0.0
    covered, previous = 0.0, 0.0
    for step_h, step_g in steps:
        right = min(step_h, h)
        covered += (right - previous) * min(step_g, g)
        previous = right
        if step_h >= h:
            break
    return h * g - covered


def ensemble(X, y, penalty, rng):
    """Bootstrap ridge models and their typical error on left-out players."""
    n = len(y)
    models, errors = [], []
    for _ in range(MEMBERS):
        picks = [rng.randrange(n) for _ in range(n)]
        w = fit([X[i] for i in picks], [y[i] for i in picks], penalty)
        models.append(w)
        used = set(picks)
        errors += [(predict(w, X[i]) - y[i]) ** 2 for i in range(n) if i not in used]
    noise = math.sqrt(sum(errors) / len(errors)) if errors else 1.0
    return models, noise


def propose(known, roles, ages_x, count, rng):
    """Pick the unbought players with the largest expected front improvement."""
    ids = list(known)
    ovr = [known[i][0] for i in ids]
    age = [known[i][1] for i in ids]
    ovr_models, ovr_noise = ensemble([roles[i] for i in ids], ovr, 1.0, rng)
    age_models, age_noise = ensemble([ages_x[i] for i in ids], age, 10.0, rng)
    youngest = min(16.0, min(age))
    ref = (min(ovr) - 1.0, max(age) + 1.0)

    # Plausible (rating, age) outcomes for each unbought player. Model spread
    # is already in the ensemble, so only part of the error is added as noise.
    draws, means = {}, {}
    for i in range(len(roles)):
        if i in known:
            continue
        samples = []
        for w_o, w_a in zip(ovr_models, age_models):
            o = predict(w_o, roles[i]) + rng.gauss(0, 0.6 * ovr_noise)
            a = predict(w_a, ages_x[i]) + rng.gauss(0, 0.6 * age_noise)
            samples.append((min(99.0, max(1.0, o)), min(45.0, max(youngest, a))))
        draws[i] = samples
        means[i] = (sum(s[0] for s in samples) / MEMBERS,
                    sum(s[1] for s in samples) / MEMBERS)

    points = list(known.values())
    chosen = []
    while draws and len(chosen) < count:
        steps = staircase(points, ref)
        best = max(draws, key=lambda i: sum(improvement(s, steps, ref)
                                            for s in draws[i]))
        chosen.append(best)
        del draws[best]
        # Assume it turns out as expected, so the next pick looks elsewhere.
        points.append(means[best])
    return chosen


def search(roles, ages_x):
    rng = random.Random(7)
    known = {}
    for i in choose(roles, [], START):
        if not buy(i, known):
            return known
    while 3 <= len(known) < min(BUDGET, len(roles)):
        count = min(BATCH, BUDGET - len(known))
        for i in propose(known, roles, ages_x, count, rng):
            if not buy(i, known):
                return known
    return known


def main():
    old = read(DATA)
    names = sorted({k for r in old for k in r})
    means, sds = {}, {}
    for k in names:
        values = [r[k] for r in old if k in r]
        means[k] = sum(values) / len(values)
        sds[k] = math.sqrt(sum((v - means[k]) ** 2 for v in values) / len(values)) or 1.0
    filled = fill(old, means)
    roles = [describe(r) for r in filled]
    ages_x = [x + [(r[k] - means[k]) / sds[k] for k in names]
              for r, x in zip(filled, roles)]

    known = search(roles, ages_x)
    if not known:
        raise SystemExit("No labels available: the label budget is already spent.")
    best = sorted(front(known), key=lambda i: (known[i][1], known[i][0], i))

    print("Best trade-offs between player quality and youth")
    print(f"Labelled {len(known)} of {len(old)} players; values below are verified.")
    print("No listed player is beaten on both rating and age by any player checked.")
    print("Unchecked players might still beat some of them.\n")
    print(f"{'row':>5} {'age':>5} {'OVR':>5}   compared with the next younger step")
    previous = None
    for i in best:
        o, a = known[i]
        if previous is None:
            note = "youngest option on the list"
        elif (o, a) == previous:
            note = "same rating and age as the line above"
        else:
            note = (f"+{o - previous[0]:.0f} rating for "
                    f"+{a - previous[1]:.0f} years of age")
        print(f"{i:>5} {a:>5.0f} {o:>5.0f}   {note}")
        previous = (o, a)

    print("\nHow to use it: start at the top for the youngest player, and move down")
    print("only if the extra rating is worth the extra years to you.")
    print(json.dumps({"front": best}))


if __name__ == "__main__":
    main()
