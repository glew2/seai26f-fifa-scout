import json
import random
from statistics import mean

from oracle import label, spent
from step1 import GOALS, load, features, ridge, search

SHARE = 0.10  # "future star" = top 10% for high rating at a low age, as in step 4
CHECK = 10    # labels kept back to test the finished rule


def count(mask):
    return bin(mask).count("1")


def main():
    rows = load()
    X = features(rows)
    known, score = search(X, budget=50 - CHECK)
    models = {g: ridge([X[i] for i in known], [known[i][g] for i in known]) for g in GOALS}
    promise = [score({g: models[g](x) for g in GOALS}) for x in X]
    bar = sorted(promise, reverse=True)[round(SHARE * len(X)) - 1]
    stars = sum(1 << i for i, p in enumerate(promise) if p >= bar)

    # Every possible condition, stored with a bit mask of the players who meet it.
    conditions = []
    for name in rows[0]:
        if name not in GOALS:
            values = [float(r[name]) for r in rows]
            ordered = sorted(values)
            for cut in sorted({round(ordered[len(rows) * q // 20]) for q in range(1, 20)}):
                for op in (">=", "<="):
                    mask = sum(1 << i for i, v in enumerate(values)
                               if (v >= cut if op == ">=" else v <= cut))
                    conditions.append(([name, op, cut], mask))

    def quality(item):
        """F1: balances catching the stars against false alarms."""
        mask = item[1]
        return 2 * count(mask & stars) / (count(mask) + count(stars))

    # Beam search: extend the 30 best rules by one condition, up to 3 conditions.
    beam = best = [([], (1 << len(rows)) - 1)]
    found = []
    for _ in range(3):
        grown = {}
        for rule, mask in beam:
            for condition, other in conditions:
                grown.setdefault(mask & other, (rule + [condition], mask & other))
        beam = sorted(grown.values(), key=quality, reverse=True)[:30]
        found.append(beam[0])
    rule, mask = max(found, key=quality)

    matches = [i for i in range(len(rows)) if mask >> i & 1]
    hits = count(mask & stars)

    print("Rule of thumb for spotting a future star (all conditions must hold):")
    for name, op, cut in rule:
        print(f"  {name} {op} {cut}")
    print("'Star' here means: top 10% of the pool for high rating at a low age, as PREDICTED")
    print("by a model from free columns. It does not show how a player will actually develop.")
    print(f"The rule matches {len(matches)} of {len(rows)} players; "
          f"{hits / len(matches):.0%} of them are predicted stars,")
    print(f"and it catches {hits / count(stars):.0%} of all predicted stars.")

    # Test with real labels: random matches against the random players search started with.
    sample = random.Random(2).sample(matches, min(CHECK, len(matches)))
    base = list(known.values())[:20]
    checked = [label(i) for i in sample]
    typical = {g: mean(v[g] for v in base) for g in GOALS}
    print("Check with real labels:")
    for title, group in (("random matches of the rule", checked), ("random players", base)):
        both = mean(v["OVR+"] > typical["OVR+"] and v["Age-"] < typical["Age-"] for v in group)
        print(f"  {len(group):2d} {title:27s} mean OVR {mean(v['OVR+'] for v in group):.1f}, "
              f"mean age {mean(v['Age-'] for v in group):.1f}, "
              f"both better than typical: {both:.0%}")
    print(f"Labels used: {spent()}. The check is small, so treat its figures as rough.")
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
