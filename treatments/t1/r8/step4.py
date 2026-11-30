"""Step 4: "Tell me right away if each new player is worth a closer look".

"Worth a closer look" follows step 1: unusually good AND young, meaning a high
rating and a low age with equal weight.

Before any report arrives:
1. Buy at most 50 labels for typical players in scout1000.csv.
2. Fit ridge regressions that estimate rating and age from the free columns.
3. Set the bar so that the top 10% of the 1,000 known players (by estimated
   score) would pass it.

Then read the new reports one at a time and decide each one immediately.
The bar never moves, so a decision cannot depend on later reports.
"""
import csv
import json
import math

from oracle import label, BudgetSpent
from step1 import scorer
from step2 import read, fill, describe, choose, fit, predict, loo_error

DATA = "../../../data/scout1000.csv"
STREAM = "../../../data/stream_reports.csv"
BUDGET = 50
SHARE = 0.10


def stream(path):
    """Yield one report at a time, keeping only the free numeric columns."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            clean = {}
            for key, value in row.items():
                name = key.strip()
                if name.endswith(("+", "-")):
                    continue
                try:
                    clean[name] = float(value)
                except (TypeError, ValueError):
                    pass
            yield clean


def buy(ids):
    known = {}
    for i in ids:
        try:
            known[i] = label(i)
        except BudgetSpent:
            break
    return known


def train(X, y, penalties):
    """Choose the ridge strength by leave-one-out error, then fit on all labels."""
    errors = {p: loo_error(X, y, p) for p in penalties}
    best = min(errors, key=errors.get)
    return fit(X, y, best), errors[best]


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

    def age_features(r, role_part):
        return role_part + [(r[k] - means[k]) / sds[k] for k in names]

    ages_x = [age_features(r, x) for r, x in zip(filled, roles)]

    # Label choice uses only the known file, never the incoming reports.
    known = buy(choose(roles, [], BUDGET))
    if len(known) < 3:
        raise SystemExit("Too few labels available to fit a model.")
    ids = list(known)
    ovr = [float(known[i]["OVR+"]) for i in ids]
    age = [float(known[i]["Age-"]) for i in ids]
    w_ovr, err_ovr = train([roles[i] for i in ids], ovr, (0.1, 0.3, 1.0, 3.0, 10.0))
    w_age, err_age = train([ages_x[i] for i in ids], age, (3.0, 10.0, 30.0, 100.0))
    score = scorer(known)

    def assess(x_role, x_age):
        # Keep estimates inside the range of verified values.
        o = min(max(ovr), max(min(ovr), predict(w_ovr, x_role)))
        a = min(max(age), max(min(age), predict(w_age, x_age)))
        return o, a, score(o, a)

    reference = sorted((assess(x, z)[2] for x, z in zip(roles, ages_x)), reverse=True)
    bar = reference[max(0, int(SHARE * len(reference)) - 1)]

    print("Which new players are worth a closer look? (high rating and young)")
    print(f"Bought {len(known)} labels from the 1,000-player file.")
    print(f"Typical estimation error (leave-one-out): rating {err_ovr:.1f} points, "
          f"age {err_age:.1f} years.")
    print(f"Bar: score {bar:.3f}, the top {SHARE:.0%} of known players by estimate.")
    print("Values below are estimates, not verified. Age is the harder guess.\n")
    print(f"{'report':>6} {'est OVR':>8} {'est age':>8} {'score':>6}  decision")

    flagged = []
    total = 0
    for number, report in enumerate(stream(STREAM)):
        r = fill([report], means)[0]
        x = describe(r)
        o, a, s = assess(x, age_features(r, x))
        look = s >= bar
        if look:
            flagged.append(number)
        total += 1
        print(f"{number:>6} {o:>8.1f} {a:>8.1f} {s:>6.3f}  "
              f"{'CLOSER LOOK' if look else 'pass'}", flush=True)

    print(f"\nFlagged {len(flagged)} of {total} reports for a closer look.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
