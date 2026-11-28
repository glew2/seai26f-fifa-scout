"""Step 10: Does our scouting method beat picking players at random?

Approach: our method is step1's young_gems (top 10 young players by
age-adjusted OVR). We compare its 10 picks with many random sets of 10
players drawn from all players, on the scout's two goals: average OVR+
(higher is better) and average Age- (younger is better). Using step7's
dominates(), our picks beat a random set if they are at least as good on
both goals and better on one. Verdict is "yes" if our picks beat at least
WIN_RATE of the random sets (like a one-sided test at 5%).
"""
import json
import random

from step1 import load_rows, young_gems
from step7 import dominates

TRIALS = 10000
WIN_RATE = 0.95
SEED = 0


def summary(rows, idx):
    """Average OVR+ and Age- of a set of players, as a player-like dict."""
    return {k: sum(rows[i][k] for i in idx) / len(idx) for k in ("OVR+", "Age-")}


def main():
    rows = load_rows()
    picks = [i for i, _ in young_gems(rows)[0]]
    ours = summary(rows, picks)

    rng = random.Random(SEED)
    sets = [summary(rows, rng.sample(range(len(rows)), len(picks))) for _ in range(TRIALS)]
    wins = sum(dominates(ours, s) for s in sets) / TRIALS
    ovr_better = sum(ours["OVR+"] > s["OVR+"] for s in sets) / TRIALS
    age_better = sum(ours["Age-"] < s["Age-"] for s in sets) / TRIALS
    rnd = {k: sum(s[k] for s in sets) / TRIALS for k in ("OVR+", "Age-")}

    print(f"Loaded {len(rows)} players; compared our 10 picks with {TRIALS} random sets of 10.")
    print(f"{'':>14} {'avg OVR':>8} {'avg age':>8}")
    print(f"{'our picks':>14} {ours['OVR+']:>8.2f} {ours['Age-']:>8.2f}")
    print(f"{'random (mean)':>14} {rnd['OVR+']:>8.2f} {rnd['Age-']:>8.2f}")
    print(f"Our picks have higher average OVR than {ovr_better:.1%} of random sets.")
    print(f"Our picks are younger on average than {age_better:.1%} of random sets.")
    print(f"Our picks are better on both counts than {wins:.1%} of random sets.")
    yes = wins >= WIN_RATE
    print("Answer: " + ("Yes, our method clearly beats picking at random."
                        if yes else "No, our method does not clearly beat picking at random."))
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
