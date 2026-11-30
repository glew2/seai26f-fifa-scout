"""Step 10: does our scouting method beat picking players at random? Split the budget and compare."""
import json
import random
import statistics

from step1 import load, choose, buy, rank, BUDGET

HALF = BUDGET // 2


def main():
    rows = load()
    ours = choose(rows, HALF)  # step 1's free-proxy scouting method
    rnd = random.Random(0).sample(range(len(rows)), HALF)  # fair random baseline from the whole pool
    labels = buy(ours + [i for i in rnd if i not in ours])
    ours = [i for i in ours if i in labels]
    rnd = [i for i in rnd if i in labels]

    # One shared yardstick: step 1's good-and-young z-score over everyone labelled.
    order, score = rank(labels)
    a = [score[i] for i in ours]
    b = [score[i] for i in rnd]
    diff = statistics.mean(a) - statistics.mean(b)

    print(f"Labelled {len(labels)} players: {len(ours)} chosen by our method, {len(rnd)} at random.")
    print(f"{'group':>8} {'n':>3} {'mean OVR':>9} {'mean Age':>9} {'mean score':>11}")
    for name, g in (("method", ours), ("random", rnd)):
        print(f"{name:>8} {len(g):>3} {statistics.mean(labels[i]['OVR+'] for i in g):>9.1f} "
              f"{statistics.mean(labels[i]['Age-'] for i in g):>9.1f} "
              f"{statistics.mean(score[i] for i in g):>11.2f}")
    top = order[:10]
    print(f"Of the 10 best labelled players, {sum(i in ours for i in top)} came from our method, "
          f"{sum(i in rnd for i in top)} from random picks.")

    # One-sided permutation test on the group difference in mean score.
    pooled = a + b
    rng = random.Random(1)
    hits, trials = 0, 5000
    for _ in range(trials):
        rng.shuffle(pooled)
        if statistics.mean(pooled[:len(a)]) - statistics.mean(pooled[len(a):]) >= diff:
            hits += 1
    p = (hits + 1) / (trials + 1)
    print(f"Method minus random mean score: {diff:+.2f}, one-sided permutation p = {p:.4f}")

    yes = diff > 0 and p < 0.05
    print("Our scouting method clearly beats random picking." if yes
          else "No clear evidence our method beats random picking.")
    picks = sorted(ours, key=score.get, reverse=True)[:10]
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
