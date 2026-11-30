"""Step 6: a simple rule of thumb for spotting a future star.

A "future star" keeps the meaning used in steps 1 and 4: unusually good and
young, scored as OVR - AGE_WEIGHT x Age, and in the top 10% of players.

1. Buy 38 labels (step 4's method) and estimate every player's score.
2. Search for the rule (at most 3 conditions on free columns) that best picks
   out the estimated top 10%.
3. Spend the remaining 12 labels on random players who pass the rule and were
   not used to build it, as a fresh test of how often it is right.
"""
import json
import random
import statistics

import step4
from oracle import label, spent, BudgetSpent
from step1 import AGE_WEIGHT, value
from step2 import POOL, GK_COLS, read, number, describe

TRAIN = 38          # labels used to build the rule
VARIED = 28         # of those, spread over all kinds of player
TEST = 12           # labels kept back to test the rule
STAR_SHARE = 0.10
BEAM = 150          # partial rules kept at each search level
MIN_GAIN = 0.02     # an extra condition must improve the match by this much


def count(mask):
    return bin(mask).count("1")


def conditions(rows, names):
    """All simple tests, each with a bit mask of the players who pass it."""
    out = []
    for name in names:
        values = [number(r[name]) for r in rows]
        known = sorted(v for v in values if v is not None)
        if not known:
            continue
        cuts = sorted({int(round(known[len(known) * k // 20])) for k in range(1, 20)})
        for cut in cuts:
            for op in (">=", "<="):
                mask = 0
                for i, v in enumerate(values):
                    if v is not None and (v >= cut if op == ">=" else v <= cut):
                        mask |= 1 << i
                if mask:
                    out.append((name, op, cut, mask))
    return out


def search(tests, stars, everyone):
    """Beam search for the rule with the best F1 match to the estimated stars."""
    total = count(stars)

    def f1(mask):
        return 2 * count(mask & stars) / (count(mask) + total)

    beam = [(0.0, (), everyone)]
    best = None
    for _ in range(3):
        found = {}
        for _, rule, mask in beam:
            used = {tests[j][0] for j in rule}
            for j, (name, _, _, passes) in enumerate(tests):
                if name in used:
                    continue
                key = tuple(sorted(rule + (j,)))
                if key not in found:
                    joined = mask & passes
                    found[key] = (f1(joined), key, joined)
        if not found:
            break
        beam = sorted(found.values(), key=lambda t: (-t[0], t[1]))[:BEAM]
        if best is None or beam[0][0] >= best[0] + MIN_GAIN:
            best = beam[0]
    return best


def main():
    rows = read(POOL)
    names = [n for n in rows[0] if not n.endswith(("+", "-"))]
    stat_names = [n for n in names if n not in GK_COLS]
    means, sds = {}, {}
    for n in stat_names + GK_COLS:
        values = [v for v in (number(r[n]) for r in rows) if v is not None]
        means[n] = statistics.fmean(values)
        sds[n] = statistics.pstdev(values) or 1.0
    items = describe(rows, stat_names, means, sds)

    # Use step 4's label picker with a smaller budget (its file is unchanged).
    step4.BUDGET, step4.VARIED = TRAIN, VARIED
    known = step4.collect_labels(items)
    if len(known) < 5:
        print("Too few labels could be bought to suggest a rule.")
        print(json.dumps({"rule": []}))
        return

    ovr_models, age_models = step4.train_both(items, known)
    guesses = []
    for item in items:
        ovr = min(99.0, max(40.0, step4.predict(ovr_models, item)[0]))
        age = min(45.0, max(15.0, step4.predict(age_models, item)[0]))
        guesses.append(ovr - AGE_WEIGHT * age)

    top_n = max(1, int(STAR_SHARE * len(rows)))
    bar = sorted(guesses, reverse=True)[top_n - 1]
    scores = [value(known[i]) if i in known else g for i, g in enumerate(guesses)]
    stars = 0
    for i, s in enumerate(scores):
        if s >= bar:
            stars |= 1 << i

    tests = conditions(rows, names)
    _, chosen, mask = search(tests, stars, (1 << len(rows)) - 1)
    rule = [[tests[j][0], tests[j][1], tests[j][2]] for j in chosen]
    passers = [i for i in range(len(rows)) if mask >> i & 1]
    hits = count(mask & stars)

    # Fresh test: random rule-passers whose labels played no part in the rule.
    unseen = [i for i in passers if i not in known]
    tested = []
    for i in random.Random(6).sample(unseen, min(TEST, len(unseen))):
        try:
            tested.append((i, label(i)))
        except BudgetSpent:
            break

    print("Ask: a simple rule of thumb for spotting a future star.\n")
    print(f"Future star = top {STAR_SHARE:.0%} on OVR - {AGE_WEIGHT} x Age "
          f"(score of at least {bar:.1f}).\n")
    print("RULE OF THUMB: take a closer look if ALL of these hold")
    for name, op, cut in rule:
        word = "at least" if op == ">=" else "at most"
        print(f"  - {name} is {word} {cut}")

    print(f"\nOn the {len(rows)} known players (mostly ESTIMATED scores):")
    print(f"  {len(passers)} pass the rule; about {hits} of them are stars "
          f"({hits / max(1, len(passers)):.0%}).")
    print(f"  It catches about {hits} of {count(stars)} stars "
          f"({hits / max(1, count(stars)):.0%}).")

    if tested:
        good = sum(value(g) >= bar for _, g in tested)
        print(f"\nFresh test on {len(tested)} random players who pass (real labels):")
        print(f"{'row':>5} {'OVR':>5} {'Age':>4} {'score':>6}  star?")
        for i, g in tested:
            print(f"{i:>5} {g['OVR+']:>5.0f} {g['Age-']:>4.0f} {value(g):>6.1f}  "
                  f"{'yes' if value(g) >= bar else 'no'}")
        print(f"{good} of {len(tested)} really are stars ({good / len(tested):.0%}); "
              f"their average score is "
              f"{statistics.fmean(value(g) for _, g in tested):.1f},")
        print(f"against an estimated {statistics.fmean(guesses):.1f} for all players.")
    else:
        print("\nNo unseen players could be tested, so the rule is unchecked.")

    print(f"\nLabels bought: {spent()}.")
    print("Use it to decide whom to watch, not whom to sign: it will pass some")
    print("non-stars and miss some stars. 'Star' means good for his age today,")
    print("as this data cannot show how a player develops later.")
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
