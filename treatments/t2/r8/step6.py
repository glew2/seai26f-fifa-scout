"""Step 6: a rule of thumb, checkable by hand, for spotting a future star."""
import json
import random
import statistics

import step1
import step4
from oracle import label, spent

TOP = 0.10     # "future star": top 10% on the young-and-good score (estimated)
CHECK = 10     # labels held back to test the finished rule
BEAM = 30      # partial rules kept at each length
GOALS = ("OVR+", "Age-")


def conditions(rows):
    """Every one-column test at the 5%, 10%, ... 95% points, with the rows passing it."""
    found = {}
    for name in rows[0]:
        if name[-1] not in "+-":
            xs = [float(r[name]) for r in rows]
            ordered = sorted(xs)
            for t in sorted({round(ordered[len(xs) * q // 20]) for q in range(1, 20)}):
                found[name, ">=", t] = frozenset(i for i, x in enumerate(xs) if x >= t)
                found[name, "<=", t] = frozenset(i for i, x in enumerate(xs) if x <= t)
    return found


def find_rule(tests, stars):
    """Beam search for at most 3 conditions with the best F1 at picking out the stars."""
    def f1(ids):
        return 2 * len(ids & stars) / (len(ids) + len(stars))

    beam = [((), frozenset(range(10 ** 4)))]
    best = (0, (), frozenset())
    for _ in range(3):
        grown = {}
        for rule, ids in beam:
            for c, passed in tests.items():
                new = tuple(sorted(set(rule) | {c}))
                if len(new) > len(rule) and new not in grown:
                    grown[new] = ids & passed
        beam = sorted(grown.items(), key=lambda g: f1(g[1]), reverse=True)[:BEAM]
        # A longer rule must be clearly better to be worth remembering.
        if f1(beam[0][1]) > best[0] + 0.01:
            best = (f1(beam[0][1]), *beam[0])
    return best[1], best[2]


def main():
    rows, X = step1.load()
    step1.BUDGET -= CHECK
    known = step1.search(X)
    A = [X[i] for i in known]
    models = {g: step4.best_model(A, [known[i][g] for i in known])[0] for g in GOALS}
    score = step1.scorer(known.values())

    # Estimate every player (bought labels replace guesses), then mark the stars.
    values = [known.get(i) or {g: models[g](x) for g in GOALS} for i, x in enumerate(X)]
    ranked = sorted(range(len(X)), key=lambda i: score(values[i]), reverse=True)
    stars = frozenset(ranked[:int(TOP * len(X))])
    rule, matched = find_rule(conditions(rows), stars)
    hits = len(matched & stars)

    print("Rule of thumb: look for a player where ALL of these hold:")
    for name, op, t in rule:
        print(f"  {name} {op} {t}")
    print(f"\nA 'future star' here means the top {TOP:.0%} for being both highly rated "
          "and young, mostly estimated from the labelled players.")
    print(f"The rule matches {len(matched)} of {len(X)} players; {hits} of them are stars "
          f"({hits / (len(matched) or 1):.0%}), covering {hits / len(stars):.0%} of all stars.")

    # Test on matching players whose labels played no part in building the rule.
    fresh = sorted(matched - set(known))
    fresh = random.Random(1).sample(fresh, min(CHECK, len(fresh)))
    if fresh:
        truth = [label(i) for i in fresh]
        print(f"\nCheck on {len(fresh)} newly labelled players who match the rule:")
        for g, title in zip(GOALS, ("OVR", "age")):
            print(f"  mean {title}: {statistics.mean(v[g] for v in truth):.1f} "
                  f"(estimated average of all players: "
                  f"{statistics.mean(v[g] for v in values):.1f})")
    print(f"\nLabelled {spent()} players in total. The rule is a first filter, "
          "not a guarantee; age is not part of it, so check it separately.")
    print(json.dumps({"rule": [list(c) for c in rule]}))


if __name__ == "__main__":
    main()
