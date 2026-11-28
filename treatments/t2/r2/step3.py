"""Step 3: do players with more skill moves really have higher ratings?

Plan:
1. Load the players with step1.load_rows.
2. Spend the 50 labels on an evenly spaced sample along the Skill moves
   ranking, so every skill-move level is represented.
3. Compare mean OVR per skill-move level. Compute the correlation between
   Skill moves and OVR, and a permutation test p-value.
4. Verdict "yes" if the correlation is positive and significant (p < 0.05).
"""
import json
import random
import statistics

from oracle import label, spent, BudgetSpent
from step1 import load_rows, BUDGET, zscores

COL = "Skill moves"


def label_by_skill(rows, budget=BUDGET):
    """Systematic sample: evenly spaced rows along the Skill moves ranking."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i][COL], i))
    n = len(order)
    picks = sorted({order[round(k * (n - 1) / (budget - 1))] for k in range(budget)})
    labels = {}
    for i in picks:
        try:
            labels[i] = label(i)
        except BudgetSpent:
            break
    return labels


def corr(x, y):
    return statistics.mean(a * b for a, b in zip(zscores(x), zscores(y)))


def main():
    rows = load_rows()
    labels = label_by_skill(rows)
    ids = list(labels)
    sm = [rows[i][COL] for i in ids]
    ovr = [labels[i]["OVR+"] for i in ids]
    print(f"Players: {len(rows)}, labelled: {spent()}")

    print("Skill moves   n   mean OVR")
    for lvl in sorted(set(sm)):
        vals = [o for s, o in zip(sm, ovr) if s == lvl]
        print(f"{lvl:>11.0f}  {len(vals):>2}   {statistics.mean(vals):>6.1f}")

    r = corr(sm, ovr)
    rng = random.Random(0)
    perm = ovr[:]
    hits, trials = 0, 5000
    for _ in range(trials):
        rng.shuffle(perm)
        if corr(sm, perm) >= r:
            hits += 1
    p = (hits + 1) / (trials + 1)
    print(f"Correlation(Skill moves, OVR) = {r:+.3f}, one-sided permutation p = {p:.4f}")

    verdict = "yes" if r > 0 and p < 0.05 else "no"
    print(json.dumps({"verdict": verdict}))


if __name__ == "__main__":
    main()
