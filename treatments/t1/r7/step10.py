"""Step 10: does our scouting method beat just picking players at random?

The method is step 1's (models decide whom to label next, then the 10 best
labelled players are picked), scored the same way: OVR - AGE_WEIGHT x Age.

Both sides get the same number of labels, within 50 different players in all:
  random: 32 players drawn at random, keep the best 10.
  method: the first 14 of those random players to get started, then 18 players
          chosen by the models, keep the best 10.
A shuffle test then asks whether luck alone could explain how much better the
model-chosen players are than random ones.
"""
import json
import random
import statistics

from oracle import spent
from step1 import (AGE_WEIGHT, BATCH, MODELS, EXPLORE, load_features, fit_ridge,
                   value, buy)

PER_SIDE = 32        # labels each side may use
SHARED = 14          # random labels that start the method off
PICKS = 10
SHUFFLES = 20000
DRAWS = 20000
SIGNIFICANT = 0.05


def method_search(features, known, rng):
    """Step 1's search, continued from the starting labels up to PER_SIDE."""
    chosen = []
    while known and len(known) < min(PER_SIDE, len(features)):
        ids = list(known)
        models = []
        for _ in range(MODELS):
            boot = [rng.choice(ids) for _ in ids]
            models.append(fit_ridge([features[i] for i in boot],
                                    [value(known[i]) for i in boot]))
        scores = {}
        for i, x in enumerate(features):
            if i not in known:
                preds = [model(x) for model in models]
                scores[i] = statistics.fmean(preds) + EXPLORE * statistics.pstdev(preds)
        room = min(BATCH, PER_SIDE - len(known))
        for i in sorted(scores, key=scores.get, reverse=True)[:room]:
            if not buy(i, known):
                return chosen
            chosen.append(i)
    return chosen


def best(known):
    return sorted(known, key=lambda i: (-value(known[i]), known[i]["Age-"], i))[:PICKS]


def shuffle_test(first, second, rng):
    """Chance of a gap in means at least this large if the group did not matter."""
    gap = statistics.fmean(first) - statistics.fmean(second)
    pooled = first + second
    n, m = len(first), len(second)
    total = sum(pooled)
    hits = 0
    for _ in range(SHUFFLES):
        part = sum(rng.sample(pooled, n))
        if part / n - (total - part) / m >= gap - 1e-9:
            hits += 1
    return (hits + 1) / (SHUFFLES + 1)


def describe_group(name, ids, known):
    ovr = statistics.fmean(known[i]["OVR+"] for i in ids)
    age = statistics.fmean(known[i]["Age-"] for i in ids)
    score = statistics.fmean(value(known[i]) for i in ids)
    print(f"{name:<34} {ovr:>6.1f} {age:>6.1f} {score:>7.1f}")


def main():
    features = load_features()
    rng = random.Random(10)
    sample = rng.sample(range(len(features)), min(PER_SIDE, len(features)))

    by_chance = {}
    for i in sample:
        if not buy(i, by_chance):
            break
    method = {i: by_chance[i] for i in sample[:SHARED] if i in by_chance}
    chosen = method_search(features, method, rng)

    if not chosen or len(by_chance) < PICKS:
        print("Too few labels to compare, so there is no evidence the method is better.")
        print(json.dumps({"verdict": "no", "picks": best(method)}))
        return

    picks, lucky = best(method), best(by_chance)
    pick_mean = statistics.fmean(value(method[i]) for i in picks)
    lucky_mean = statistics.fmean(value(by_chance[i]) for i in lucky)
    random_scores = [value(g) for g in by_chance.values()]
    chosen_scores = [value(method[i]) for i in chosen]
    p = shuffle_test(chosen_scores, random_scores, rng)

    # Blind picking: how often do 10 random players do as well as our 10?
    as_good = sum(statistics.fmean(rng.sample(random_scores, PICKS)) >= pick_mean
                  for _ in range(DRAWS)) / DRAWS
    top_quarter = sorted(random_scores, reverse=True)[max(0, len(random_scores) // 4 - 1)]
    share = sum(s > top_quarter for s in chosen_scores) / len(chosen_scores)

    verdict = "yes" if pick_mean > lucky_mean and p < SIGNIFICANT else "no"

    print("Question: does our scouting method beat just picking players at random?\n")
    print(f"Score = OVR - {AGE_WEIGHT} x Age. Labels bought: {spent()}.")
    print(f"Each side used {len(method)} (method) and {len(by_chance)} (random) labels; "
          f"{SHARED} are shared.\n")
    print(f"{'group (averages)':<34} {'OVR':>6} {'Age':>6} {'score':>7}")
    describe_group("Method's 10 picks", picks, method)
    describe_group("Best 10 of the random players", lucky, by_chance)
    describe_group("Any random player", list(by_chance), by_chance)
    describe_group("Players the models chose to label", chosen, method)

    print(f"\nMethod's picks against the best random picks: "
          f"{pick_mean - lucky_mean:+.1f} score points.")
    print(f"{share:.0%} of model-chosen players beat the score that only about the top")
    print("quarter of random players exceed.")
    print(f"Shuffle test, model-chosen against random players: p = {p:.4f}.")
    print(f"10 players drawn blind from the random sample matched our picks in "
          f"{as_good:.1%} of {DRAWS} draws.")

    print(f"\n{'rank':>4} {'row':>4} {'OVR':>5} {'Age':>4} {'score':>6}")
    for rank, i in enumerate(picks, 1):
        g = method[i]
        print(f"{rank:>4} {i:>4} {g['OVR+']:>5.0f} {g['Age-']:>4.0f} {value(g):>6.1f}")

    if verdict == "yes":
        print("\nAnswer: yes. With equal labels the method found a better 10 than random")
        print("picking, and the players it chose are better than luck would readily explain.")
    else:
        print("\nAnswer: no. This comparison does not show clearly that the method beats")
        print("random picking.")
    print("Caution: this is one trial with one random draw, using fewer labels per side")
    print("than step 1's 50. It says nothing about how players develop later.")
    print(json.dumps({"verdict": verdict, "picks": picks}))


if __name__ == "__main__":
    main()
