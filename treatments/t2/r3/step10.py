"""Step 10: does our scouting method beat just picking players at random?

Strategy:
  1. Split the label budget in half. Spend 25 labels on step1's method
     (label_top: the players with the highest free proxy quality). Spend the
     other 25 on a seeded uniform random sample of all 1,000 players.
  2. Score every labelled player with step1's rank_young_stars. This is the
     balanced score: normalised OVR plus normalised youth, over the union.
  3. The method's picks are the 10 best-scoring players it labelled.
     The random baseline is the mean score of 10 players drawn at random from
     the random sample. We repeat that draw many times to get a distribution.
  4. Verdict "yes" if the method's mean score beats 95% of the random draws.
"""
import json
import random

from oracle import label, spent, BudgetSpent
from step1 import load, label_top, rank_young_stars, BUDGET

SEED = 10
N_PICKS = 10
DRAWS = 5000


def main():
    rows = load()
    method = label_top(rows, BUDGET // 2)

    rng = random.Random(SEED)
    rand = {}
    for i in rng.sample(range(len(rows)), len(rows)):
        if len(rand) >= BUDGET - BUDGET // 2:
            break
        if i in method:
            rand[i] = method[i]
            continue
        if spent() >= BUDGET:
            break
        try:
            rand[i] = label(i)
        except BudgetSpent:
            break

    labels = {**method, **rand}
    ranked, score = rank_young_stars(labels)
    picks = [i for i in ranked if i in method][:N_PICKS]
    m_mean = sum(score[i] for i in picks) / len(picks)

    pool = list(rand)
    k = min(N_PICKS, len(pool))
    draws = sorted(sum(score[i] for i in rng.sample(pool, k)) / k for _ in range(DRAWS))
    r_mean = sum(draws) / len(draws)
    p95 = draws[int(0.95 * (len(draws) - 1))]
    beat = sum(1 for d in draws if d < m_mean) / len(draws)

    def avg(ids, key):
        return sum(labels[i][key] for i in ids) / len(ids)

    print(f"Labelled {spent()} players: {len(method)} by method, {len(rand)} at random")
    print(f"Method picks:  mean score {m_mean:.3f}, mean OVR {avg(picks, 'OVR+'):.1f}, "
          f"mean age {avg(picks, 'Age-'):.1f}")
    print(f"Random sample: mean OVR {avg(pool, 'OVR+'):.1f}, mean age {avg(pool, 'Age-'):.1f}")
    print(f"Random 10-pick score: mean {r_mean:.3f}, 95th percentile {p95:.3f}")
    print(f"Method beats {beat:.1%} of {DRAWS} random 10-player picks")
    print("Rank  Row   OVR   Age  Score")
    for n, i in enumerate(picks, 1):
        print(f"{n:>4}  {i:>4}  {labels[i]['OVR+']:>4.0f}  {labels[i]['Age-']:>4.0f}  {score[i]:.3f}")
    print(json.dumps({"verdict": "yes" if m_mean > p95 else "no", "picks": picks}))


if __name__ == "__main__":
    main()
