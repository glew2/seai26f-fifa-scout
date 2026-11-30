"""Step 10: does our scouting method beat just picking players at random?"""
import json
import random
import statistics

import step1
from oracle import label, spent

EACH = 25  # both ways get the same number of labels (50 in total)
TRIALS = 10000


def main():
    _, X = step1.load()
    step1.START, step1.BUDGET = 10, EACH
    ours = step1.search(X)
    # A different seed from the search, so the two choices are unrelated.
    chance = {i: label(i) for i in random.Random(10).sample(range(len(X)), EACH)}

    # One common yardstick for both groups.
    score = step1.scorer(list(ours.values()) + list(chance.values()))

    def best(values):
        return sorted(values, key=score, reverse=True)[:step1.PICKS]

    def quality(values):
        return statistics.mean(score(v) for v in best(values))

    a, b = list(ours.values()), list(chance.values())
    gap = quality(a) - quality(b)

    # How often would a random split of all these players give a gap this large?
    rng = random.Random(1)
    pooled = a + b
    hits = 0
    for _ in range(TRIALS):
        rng.shuffle(pooled)
        hits += quality(pooled[:EACH]) - quality(pooled[EACH:]) >= gap
    p = (hits + 1) / (TRIALS + 1)
    verdict = "yes" if gap > 0 and p < 0.05 else "no"
    picks = sorted(ours, key=lambda i: score(ours[i]), reverse=True)[:step1.PICKS]

    print(f"Labelled {spent()} players: {EACH} chosen by our method, {EACH} at random "
          "(any overlap is paid for once).")
    print(f"Best {step1.PICKS} from each group (score: 1 is ideal):")
    print("group       mean score  mean OVR  mean age")
    for title, values in (("our method", a), ("random", b)):
        top = best(values)
        print(f"{title:11} {quality(values):10.3f} "
              f"{statistics.mean(v['OVR+'] for v in top):9.1f} "
              f"{statistics.mean(v['Age-'] for v in top):9.1f}")
    print(f"\nDifference in mean score: {gap:+.3f} (one-sided permutation p = {p:.4f}).")
    if verdict == "yes":
        print("Yes: our method found clearly better young players than random picking.")
    else:
        print("No: this test gives no clear evidence that our method beats random picking.")
    print(f"This is a single trial with {EACH} labels each; it does not measure "
          "how the result varies between runs or with a 50-label search.")
    print(json.dumps({"verdict": verdict, "picks": picks}))


if __name__ == "__main__":
    main()
