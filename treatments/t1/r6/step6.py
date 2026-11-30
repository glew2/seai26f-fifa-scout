"""Step 6: a simple rule of thumb for spotting a future star.

"Future star" means a player whose rating AND youth together put him in about
the best 10% of the scouting file (high OVR+, low Age-).

1. Buy 50 labels: 30 random players, then 20 of the most promising ones.
2. Guess OVR and age for everyone else (models from step2 and step4), and turn
   each guess into a chance of being a star, allowing for the model's error.
3. Search for at most 3 hand-checkable conditions that best pick out the likely
   stars (balancing how many picks are stars against how many stars are found).
"""
import bisect
import json
import math
import random

from oracle import label, spent, BudgetSpent
from step2 import TRAIN, load, features as ovr_features, fit, predict
from step4 import make_scaler, fit_age, build_model

BUDGET = 50
N_RANDOM = 30
BATCH = 5
STAR_SHARE = 0.10
PENALTIES = [3.0, 10.0, 30.0, 100.0]
DRAWS = 200
BEAM = 40
MAX_CONDITIONS = 3
MIN_MATCHED = 25
MIN_GAIN = 0.01
SEED = 6


def buy(i, labels):
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


def collect(pool, scale):
    labels = {}
    for i in random.Random(SEED).sample(range(len(pool)), N_RANDOM):
        if not buy(i, labels):
            break
    base = list(labels)
    if len(base) < 8:
        raise SystemExit("Not enough labels available.")
    open_budget = True
    while open_budget and len(labels) < BUDGET:
        guess = build_model(pool, labels, scale, 10.0, 30.0)
        ranked = sorted((i for i in range(len(pool)) if i not in labels),
                        key=lambda i: guess(pool[i])[2], reverse=True)
        for i in ranked[:min(BATCH, BUDGET - len(labels))]:
            if not buy(i, labels):
                open_budget = False
                break
    return labels, base


def best_model(X, y, trainer):
    """Pick the penalty by leave-one-out; return (predictions function, rmse)."""
    def rmse(penalty):
        total = 0.0
        for i in range(len(y)):
            model = trainer(X[:i] + X[i + 1:], y[:i] + y[i + 1:], penalty)
            total += (model(X[i]) - y[i]) ** 2
        return math.sqrt(total / len(y))

    errors = {p: rmse(p) for p in PENALTIES}
    penalty = min(errors, key=errors.get)
    return trainer(X, y, penalty), errors[penalty]


def train_ovr(X, y, penalty):
    w = fit(X, y, penalty)
    return lambda x: predict(w, x)


def star_chances(pool, labels, scale):
    ids = list(labels)
    ovrs = [labels[i]["OVR+"] for i in ids]
    ages = [labels[i]["Age-"] for i in ids]
    ovr_model, ovr_sd = best_model(
        [ovr_features(pool[i]) for i in ids], ovrs, train_ovr)
    age_model, age_sd = best_model(
        [scale(pool[i]) for i in ids], ages, fit_age)

    best_ovr, ovr_span = max(ovrs), (max(ovrs) - min(ovrs)) or 1.0
    young, age_span = min(ages), (max(ages) - min(ages)) or 1.0

    def merit(ovr, age):
        short = max(0.0, (best_ovr - ovr) / ovr_span)
        old = max(0.0, (age - young) / age_span)
        return 1.0 - math.sqrt((short ** 2 + old ** 2) / 2)

    rng = random.Random(SEED + 1)
    noise = [(rng.gauss(0, ovr_sd), rng.gauss(0, age_sd)) for _ in range(DRAWS)]
    merits = []
    for i, player in enumerate(pool):
        if i in labels:
            merits.append([merit(labels[i]["OVR+"], labels[i]["Age-"])] * DRAWS)
        else:
            ovr = predict_clip(ovr_model(ovr_features(player)), 40.0, 99.0)
            age = predict_clip(age_model(scale(player)), 16.0, 45.0)
            merits.append([merit(ovr + a, max(young, age + b))
                           for a, b in noise])
    everything = sorted((m for row in merits for m in row), reverse=True)
    cutoff = everything[int(STAR_SHARE * len(everything)) - 1]
    chances = [sum(m >= cutoff for m in row) / DRAWS for row in merits]
    stars = {i for i in ids
             if merit(labels[i]["OVR+"], labels[i]["Age-"]) >= cutoff}
    return chances, stars, ovr_sd, age_sd


def predict_clip(value, low, high):
    return min(high, max(low, value))


def search(pool, chances):
    """Beam search for the conditions with the best F1 against star chances."""
    names = list(pool[0])
    n = len(pool)
    columns = []
    for name in names:
        values = [p[name] for p in pool]
        ordered = sorted(values)
        cuts = sorted({int(round(ordered[int(q * (n - 1) / 40)]))
                       for q in range(1, 40)})
        columns.append((name, cuts,
                        [bisect.bisect_right(cuts, v) for v in values],
                        [bisect.bisect_left(cuts, v) for v in values]))

    total = sum(chances)
    beam = [(0.0, (), list(range(n)))]
    best_by_size = []
    for _ in range(MAX_CONDITIONS):
        found = {}
        for _, rule, selected in beam:
            for name, cuts, at_least, at_most in columns:
                for op, bins in ((">=", at_least), ("<=", at_most)):
                    count = [0] * (len(cuts) + 1)
                    weight = [0.0] * (len(cuts) + 1)
                    for i in selected:
                        count[bins[i]] += 1
                        weight[bins[i]] += chances[i]
                    order = range(len(cuts))
                    if op == ">=":
                        order = reversed(order)
                    matched, hits = 0, 0.0
                    for j in order:
                        k = j + 1 if op == ">=" else j
                        matched += count[k]
                        hits += weight[k]
                        if matched < MIN_MATCHED or matched == len(selected):
                            continue
                        score = 2 * hits / (matched + total)
                        new = tuple(sorted(rule + ((name, op, cuts[j]),)))
                        found[new] = score
        top = sorted(found, key=lambda r: (-found[r], r))[:BEAM]
        if not top:
            break
        beam = [(found[r], r, [i for i in range(n)
                               if all(holds(pool[i], c) for c in r)])
                for r in top]
        best_by_size.append(beam[0])

    if not best_by_size:
        raise SystemExit("No usable rule found.")
    choice = best_by_size[0]
    for candidate in best_by_size[1:]:
        if candidate[0] > choice[0] + MIN_GAIN:
            choice = candidate
    return choice


def holds(player, condition):
    name, op, value = condition
    return player[name] >= value if op == ">=" else player[name] <= value


def average(labels, ids, key):
    return sum(labels[i][key] for i in ids) / len(ids)


def main():
    pool = load(TRAIN)
    scale = make_scaler(pool, list(pool[0]))
    labels, base = collect(pool, scale)
    chances, stars, ovr_sd, age_sd = star_chances(pool, labels, scale)
    _, rule, matched = search(pool, chances)

    print(f"Learned from {spent()} labelled players.")
    print(f"Future star = rating and youth together in about the top "
          f"{STAR_SHARE:.0%} of the scouting file.")
    print()
    print("Rule of thumb: take a closer look if ALL of these hold:")
    for name, op, value in rule:
        word = "at least" if op == ">=" else "at most"
        print(f"  - {name} is {word} {value}")
    print()

    share = sum(chances[i] for i in matched) / len(matched)
    found = sum(chances[i] for i in matched) / (sum(chances) or 1.0)
    print(f"In the scouting file {len(matched)} of {len(pool)} players pass.")
    print(f"Estimated stars among those who pass: {share:.0%} "
          f"(any player: {sum(chances) / len(pool):.0%}).")
    print(f"Estimated share of all stars that the rule catches: {found:.0%}.")

    checked = [i for i in matched if i in labels]
    if checked:
        hits = sum(i in stars for i in checked)
        print(f"Bought labels among passers: {hits} of {len(checked)} are "
              f"stars; average OVR {average(labels, checked, 'OVR+'):.1f}, "
              f"age {average(labels, checked, 'Age-'):.1f}.")
    print(f"Random players for comparison: average OVR "
          f"{average(labels, base, 'OVR+'):.1f}, "
          f"age {average(labels, base, 'Age-'):.1f}.")
    print()
    print(f"Caution: most figures are model estimates (typical error about "
          f"{ovr_sd:.1f} OVR points and {age_sd:.1f} years). The rule was "
          f"tuned on this data, so expect it to do worse on new players. "
          f"It finds leads to check, not guaranteed stars.")
    print(json.dumps({"rule": [list(c) for c in rule]}))


if __name__ == "__main__":
    main()
