"""Step 10: does our scouting method beat just picking players at random?

Plan:
1. Load the players (step1.load_rows). Spend 30 labels the step-1 way
   (step1.label_top) and let step1.rank_young_stars pick its 10 players.
2. Spend the other 20 labels on a random sample of the pool (seeded).
   This shows what picking at random would get us.
3. Score every labelled player on one shared scale: z(OVR) - z(Age)
   (step1.rank_young_stars over all labels).
4. Null test: draw 5,000 random teams of 10 from the random sample.
   p = share of those teams whose mean score is at least the method's.
   Verdict "yes" if the method's mean is higher and p < 0.05.
"""
import json
import random
import statistics

from oracle import label, spent, BudgetSpent
from step1 import load_rows, label_top, rank_young_stars, BUDGET

METHOD_BUDGET, PICKS, TRIALS = 30, 10, 5000


def main():
    rows = load_rows()
    method_labels = label_top(rows, budget=METHOD_BUDGET)
    picks, _ = rank_young_stars(method_labels, k=PICKS)

    rng = random.Random(0)
    labels = dict(method_labels)
    rand_ids = []
    for i in rng.sample(range(len(rows)), BUDGET - METHOD_BUDGET):
        try:
            labels[i] = label(i)
        except BudgetSpent:
            break
        rand_ids.append(i)

    _, score = rank_young_stars(labels, k=len(labels))
    m_mean = statistics.mean(score[i] for i in picks)
    r_mean = statistics.mean(score[i] for i in rand_ids)
    k = min(PICKS, len(rand_ids))
    hits = sum(1 for _ in range(TRIALS)
               if statistics.mean(score[i] for i in rng.sample(rand_ids, k)) >= m_mean)
    p = (hits + 1) / (TRIALS + 1)

    print(f"Players: {len(rows)}, labelled: {spent()} "
          f"({len(method_labels)} by method, {len(rand_ids)} at random)")
    print(" Row   OVR  Age  Score   (method picks)")
    for i in picks:
        print(f"{i:>4}  {labels[i]['OVR+']:>4.0f} {labels[i]['Age-']:>4.0f}  {score[i]:+.2f}")
    print(f"Method picks mean score: {m_mean:+.2f}")
    print(f"Random players mean score: {r_mean:+.2f}")
    print(f"Random teams of {k} that match or beat the method: p = {p:.4f}")

    verdict = "yes" if m_mean > r_mean and p < 0.05 else "no"
    print(json.dumps({"verdict": verdict, "picks": picks}))


if __name__ == "__main__":
    main()
