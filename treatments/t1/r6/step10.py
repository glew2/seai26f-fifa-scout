"""Step 10: does our scouting method beat just picking players at random?

The 50 labels are split into two equal halves, so the contest is fair:
  * Our method (as in steps 4 and 6): 10 random players to learn from, then
    15 chosen by models that guess OVR and age from the free columns.
  * Random scouting: 25 players chosen blindly.
Each side keeps its best 10. A player scores higher the closer he is to the
ideal of top rating and youngest age. A shuffle test asks how often luck alone
would give a gap this large. Say "yes" only if that happens under 5% of times.
"""
import json
import math
import random

from oracle import label, spent
from step2 import TRAIN, load
from step4 import make_scaler, build_model, buy

PER_SIDE = 25
N_START = 10
BATCH = 5
TOP = 10
SHUFFLES = 10000
ALPHA = 0.05
SEED = 10


def method_labels(pool, scale, rng):
    """Spend PER_SIDE labels the way our scouting method does."""
    labels = {}
    for i in rng.sample(range(len(pool)), N_START):
        if not buy(i, labels):
            break
    if len(labels) < 2:
        raise SystemExit("Not enough labels available.")
    open_budget = True
    while open_budget and len(labels) < PER_SIDE:
        guess = build_model(pool, labels, scale, 10.0, 30.0)
        ranked = sorted((i for i in range(len(pool)) if i not in labels),
                        key=lambda i: guess(pool[i])[2], reverse=True)
        for i in ranked[:min(BATCH, PER_SIDE - len(labels))]:
            if not buy(i, labels):
                open_budget = False
                break
    return labels


def make_score(values):
    """Score from 0 to 1: closeness to the best OVR and youngest age seen."""
    ovrs = [v["OVR+"] for v in values]
    ages = [v["Age-"] for v in values]
    best, young = max(ovrs), min(ages)
    ovr_span = (best - min(ovrs)) or 1.0
    age_span = (max(ages) - young) or 1.0

    def score(v):
        short = (best - v["OVR+"]) / ovr_span
        old = (v["Age-"] - young) / age_span
        return 1.0 - math.sqrt((short ** 2 + old ** 2) / 2)

    return score


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def top_mean(scores):
    return mean(sorted(scores, reverse=True)[:TOP])


def shuffle_test(ours, theirs, rng):
    """Share of random relabellings with a gap at least as large as seen."""
    observed = top_mean(ours) - top_mean(theirs)
    mixed = ours + theirs
    count = 0
    for _ in range(SHUFFLES):
        rng.shuffle(mixed)
        gap = top_mean(mixed[:len(ours)]) - top_mean(mixed[len(ours):])
        count += gap >= observed - 1e-12
    return observed, (count + 1) / (SHUFFLES + 1)


def main():
    pool = load(TRAIN)
    scale = make_scaler(pool, list(pool[0]))
    rng = random.Random(SEED)

    ours = method_labels(pool, scale, rng)

    theirs = {}
    blind_rng = random.Random(SEED + 1)
    for i in blind_rng.sample(range(len(pool)), PER_SIDE):
        if not buy(i, theirs):
            break
    if len(ours) < TOP or len(theirs) < TOP:
        raise SystemExit("Not enough labels for a comparison.")

    score = make_score(list(ours.values()) + list(theirs.values()))

    def best_of(labels):
        return sorted(labels, key=lambda i: (-score(labels[i]), i))[:TOP]

    picks = best_of(ours)
    rivals = best_of(theirs)
    gap, p = shuffle_test([score(v) for v in ours.values()],
                          [score(v) for v in theirs.values()],
                          random.Random(SEED + 2))
    verdict = "yes" if gap > 0 and p < ALPHA else "no"

    print(f"Labelled {spent()} players: {len(ours)} for our method, "
          f"{len(theirs)} for random scouting.")
    print()
    print(f"{'group':<34} {'mean OVR':>9} {'mean age':>9} {'score':>6}")
    groups = [
        (f"Our method: best {TOP}", [ours[i] for i in picks]),
        (f"Random scouting: best {TOP} of {len(theirs)}",
         [theirs[i] for i in rivals]),
        ("Blind pick, no ratings bought", list(theirs.values())),
    ]
    for title, values in groups:
        print(f"{title:<34} {mean(v['OVR+'] for v in values):>9.1f} "
              f"{mean(v['Age-'] for v in values):>9.1f} "
              f"{mean(score(v) for v in values):>6.2f}")
    print("(Score: 1 is the best rating and youngest age seen; higher is "
          "better. The blind row is the average of all random players.)")
    print()
    print(f"{'rank':>4} {'row':>4} {'OVR':>4} {'age':>4} {'score':>6}  "
          f"our picks")
    for rank, i in enumerate(picks, 1):
        print(f"{rank:>4} {i:>4} {ours[i]['OVR+']:>4.0f} "
              f"{ours[i]['Age-']:>4.0f} {score(ours[i]):>6.2f}")
    print()
    print(f"Score gap, our best {TOP} minus random's best {TOP}: {gap:+.3f}. "
          f"Chance of a gap this large by luck: about {p:.1%}.")
    if verdict == "yes":
        print("Answer: yes, with the same number of ratings bought, our method "
              "found better young players than random scouting.")
    else:
        print("Answer: no, this test does not show that our method beats "
              "random scouting.")
    print("Caution: this is one head-to-head run on one file, with half the "
          "usual budget per side. It tests this rating-and-youth goal only, "
          "not the other questions from earlier steps.")
    print(json.dumps({"verdict": verdict, "picks": picks}))


if __name__ == "__main__":
    main()
