"""Step 6: "Give me a simple rule of thumb for spotting a future star".

A "future star" follows steps 1 and 4: unusually good AND young, meaning a high
rating and a low age with equal weight.

1. Buy at most 50 labels: first typical players, then the most promising ones.
2. Estimate rating and age for everyone else from the free columns.
3. Call the top 10% by score "stars" (verified values where bought).
4. Search for at most 3 simple conditions that pick out those stars well,
   favouring precision, so that a flagged player is likely to be worth it.

Ridge models and data handling are reused from earlier steps.
"""
import json
import math

from oracle import label, BudgetSpent
from step1 import scorer
from step2 import read, fill, describe, choose, fit, predict
from step4 import train

DATA = "../../../data/scout1000.csv"
BUDGET = 50
TYPICAL = 30
BATCH = 5
STAR_SHARE = 0.10
MIN_MATCHES = 20
BEAM = 150
BETA = 0.6          # below 1 means precision counts more than coverage
EXTRA_COST = 0.005  # a longer rule must earn each additional condition


def buy(i, known):
    try:
        known[i] = label(i)
        return True
    except BudgetSpent:
        return False


def estimates(known, roles, ages_x, w_ovr, w_age):
    """(rating, age) for every player: verified if bought, else estimated."""
    ovr = [float(v["OVR+"]) for v in known.values()]
    age = [float(v["Age-"]) for v in known.values()]
    out = []
    for i, (x, z) in enumerate(zip(roles, ages_x)):
        if i in known:
            out.append((float(known[i]["OVR+"]), float(known[i]["Age-"])))
        else:
            out.append((min(max(ovr), max(min(ovr), predict(w_ovr, x))),
                        min(max(age), max(min(age), predict(w_age, z)))))
    return out


def collect(roles, ages_x):
    """Spend the budget: a typical sample first, then likely stars."""
    known = {}
    for i in choose(roles, [], TYPICAL):
        if not buy(i, known):
            return known
    while 3 <= len(known) < min(BUDGET, len(roles)):
        ids = list(known)
        w_ovr = fit([roles[i] for i in ids],
                    [float(known[i]["OVR+"]) for i in ids], 1.0)
        w_age = fit([ages_x[i] for i in ids],
                    [float(known[i]["Age-"]) for i in ids], 10.0)
        score = scorer(known)
        values = estimates(known, roles, ages_x, w_ovr, w_age)
        pool = sorted((i for i in range(len(roles)) if i not in known),
                      key=lambda i: score(*values[i]), reverse=True)
        for i in pool[:min(BATCH, BUDGET - len(known))]:
            if not buy(i, known):
                return known
    return known


def count(mask):
    return bin(mask).count("1")


def conditions(rows, names):
    """All candidate conditions with a bit mask of the players meeting each."""
    out = []
    for name in names:
        values = [r.get(name) for r in rows]
        ordered = sorted(v for v in values if v is not None)
        cuts = sorted({round(ordered[int(q / 40 * (len(ordered) - 1))])
                       for q in range(1, 40)})
        for op in (">=", "<="):
            for cut in cuts:
                mask = 0
                for i, v in enumerate(values):
                    if v is not None and (v >= cut if op == ">=" else v <= cut):
                        mask |= 1 << i
                if 0 < count(mask) < len(rows):
                    out.append(((name, op, cut), mask))
    return out


def search(candidates, stars, everyone):
    """Beam search for the rule with the best F-score on the star set."""
    n_stars = count(stars)

    def quality(mask, length):
        n = count(mask)
        hit = count(mask & stars)
        if n < MIN_MATCHES or hit == 0:
            return -1.0
        f = (1 + BETA ** 2) * hit / (BETA ** 2 * n_stars + n)
        return f - EXTRA_COST * (length - 1)

    beam = [(0.0, (), everyone)]
    best = (-1.0, (), everyone)
    for length in (1, 2, 3):
        found = {}
        for _, rule, mask in beam:
            used = {(c[0], c[1]) for c in rule}
            for cond, m in candidates:
                if (cond[0], cond[1]) in used:
                    continue
                both = mask & m
                if both == mask:
                    continue
                q = quality(both, length)
                if q >= 0 and (both not in found or q > found[both][0]):
                    found[both] = (q, rule + (cond,), both)
        if not found:
            break
        beam = sorted(found.values(), key=lambda t: t[0], reverse=True)[:BEAM]
        if beam[0][0] > best[0]:
            best = beam[0]
    return best


def average(values):
    return sum(values) / len(values)


def main():
    old = read(DATA)
    names = list(dict.fromkeys(k for r in old for k in r))
    means, sds = {}, {}
    for k in names:
        values = [r[k] for r in old if k in r]
        means[k] = average(values)
        sds[k] = math.sqrt(average([(v - means[k]) ** 2 for v in values])) or 1.0
    filled = fill(old, means)
    roles = [describe(r) for r in filled]
    ages_x = [x + [(r[k] - means[k]) / sds[k] for k in sorted(names)]
              for r, x in zip(filled, roles)]

    known = collect(roles, ages_x)
    if len(known) < 3:
        raise SystemExit("Too few labels available to find a rule.")
    ids = list(known)
    w_ovr, err_ovr = train([roles[i] for i in ids],
                           [float(known[i]["OVR+"]) for i in ids],
                           (0.3, 1.0, 3.0, 10.0))
    w_age, err_age = train([ages_x[i] for i in ids],
                           [float(known[i]["Age-"]) for i in ids],
                           (3.0, 10.0, 30.0, 100.0))
    values = estimates(known, roles, ages_x, w_ovr, w_age)
    score = scorer(known)
    n = len(values)
    order = sorted(range(n), key=lambda i: score(*values[i]), reverse=True)
    stars = 0
    for i in order[:max(1, int(STAR_SHARE * n))]:
        stars |= 1 << i

    quality, rule, mask = search(conditions(old, names), stars, (1 << n) - 1)
    if not rule:
        raise SystemExit("No rule matched enough players.")
    matched = [i for i in range(n) if mask >> i & 1]
    hits = count(mask & stars)

    print("Rule of thumb for spotting a future star (good AND young)")
    print(f"Bought {len(known)} of {n} labels; the rest are estimated.")
    print(f"Typical estimation error: rating {err_ovr:.1f} points, "
          f"age {err_age:.1f} years.\n")
    print("Take a closer look when ALL of these hold:")
    for name, op, cut in rule:
        print(f"  {name} {op} {cut}")

    print(f"\nOn the {n} players (stars = top {STAR_SHARE:.0%} by score):")
    print(f"  players matching the rule: {len(matched)}")
    print(f"  of those, stars: {hits} ({hits / len(matched):.0%}, against "
          f"{STAR_SHARE:.0%} for a random pick)")
    print(f"  stars caught: {hits / count(stars):.0%}")
    print(f"\n{'group':<18} {'players':>8} {'mean OVR':>9} {'mean age':>9}")
    for title, group in (("rule matches", matched), ("everyone", range(n))):
        group = list(group)
        print(f"{title + ' (est.)':<18} {len(group):>8} "
              f"{average([values[i][0] for i in group]):>9.1f} "
              f"{average([values[i][1] for i in group]):>9.1f}")
    checked = [i for i in matched if i in known]
    if checked:
        print(f"{'matches, verified':<18} {len(checked):>8} "
              f"{average([values[i][0] for i in checked]):>9.1f} "
              f"{average([values[i][1] for i in checked]):>9.1f}")

    print("\nThese figures are optimistic: the rule was tuned on the same players,")
    print("mostly on estimates, and the bought players were not a random sample.")
    print("'Future star' means young and already rated well; the data does not")
    print("show how anyone develops. Use the rule to shortlist, not to decide.")
    print(json.dumps({"rule": [list(c) for c in rule]}))


if __name__ == "__main__":
    main()
