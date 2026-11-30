"""Step 3: do players with more skill moves really have higher ratings?

1. Leave out goalkeepers: their skill moves are almost always the minimum and
   they are rated on different skills, so they would distort the comparison.
2. Buy up to 50 OVR labels, shared evenly across the skill-move levels, so that
   rare levels are represented too.
3. Weight each level by its true size and estimate how much OVR changes per
   extra skill move. A bootstrap within levels shows how uncertain that is.
4. Say "yes" only if the whole 95% interval is above zero.

This describes an association. It does not show that learning tricks raises a
player's rating.
"""
import json
import random

from oracle import label, spent, BudgetSpent
from step2 import TRAIN, load, profile

BUDGET = 50
BOOTSTRAPS = 4000
SEED = 3


def allocate(strata):
    """Share the budget round-robin across levels, limited by each level's size."""
    counts = {level: 0 for level in strata}
    left = min(BUDGET, sum(len(ids) for ids in strata.values()))
    while left:
        for level in sorted(strata):
            if left and counts[level] < len(strata[level]):
                counts[level] += 1
                left -= 1
    return counts


def mean(values):
    return sum(values) / len(values)


def weighted_slope(samples, sizes):
    """OVR change per extra skill move, with levels weighted by true size."""
    total = sum(sizes[level] for level in samples)
    mx = sum(sizes[s] * s for s in samples) / total
    my = sum(sizes[s] * mean(v) for s, v in samples.items()) / total
    var = sum(sizes[s] * (s - mx) ** 2 for s in samples)
    cov = sum(sizes[s] * (s - mx) * (mean(v) - my) for s, v in samples.items())
    return cov / var if var else 0.0


def main():
    players = load(TRAIN)
    strata = {}
    for i, p in enumerate(players):
        if profile(p)[0] != "keeper":
            strata.setdefault(int(p["Skill moves"]), []).append(i)
    sizes = {level: len(ids) for level, ids in strata.items()}
    outfield = sum(sizes.values())

    rng = random.Random(SEED)
    counts = allocate(strata)
    chosen = {s: rng.sample(strata[s], counts[s]) for s in sorted(strata)}

    # Buy one player per level in turn, so an early stop stays balanced.
    samples = {}
    try:
        for k in range(max(counts.values())):
            for s in sorted(chosen):
                if k < len(chosen[s]):
                    value = label(chosen[s][k])["OVR+"]
                    samples.setdefault(s, []).append(value)
    except BudgetSpent:
        print("Label budget ran out early; using what was bought.")
    if len(samples) < 2:
        raise SystemExit("Not enough labels to compare skill-move levels.")

    slope = weighted_slope(samples, sizes)
    draws = sorted(
        weighted_slope({s: rng.choices(v, k=len(v)) for s, v in samples.items()},
                       sizes)
        for _ in range(BOOTSTRAPS))
    low = draws[int(0.025 * BOOTSTRAPS)]
    high = draws[int(0.975 * BOOTSTRAPS) - 1]
    verdict = "yes" if low > 0 else "no"

    print(f"Labelled {spent()} players. Compared {outfield} outfield players; "
          f"{len(players) - outfield} goalkeepers left out.")
    print(f"{'skill moves':>11} {'players':>8} {'labelled':>9} {'mean OVR':>9} "
          f"{'range':>8}")
    for s in sorted(samples):
        v = samples[s]
        print(f"{s:>11} {sizes[s]:>8} {len(v):>9} {mean(v):>9.1f} "
              f"{min(v):>4.0f}-{max(v):<3.0f}")
    print(f"Each extra skill move goes with {slope:+.1f} OVR points "
          f"(95% bootstrap interval {low:+.1f} to {high:+.1f}).")
    if verdict == "yes":
        print("Answer: yes, on average outfield players with more skill moves "
              "are rated higher.")
    else:
        print("Answer: no, these labels do not show that outfield players with "
              "more skill moves are rated higher.")
    print("Levels overlap, so skill moves alone are a poor way to judge one "
          "player. This is a link, not proof that tricks cause higher ratings.")
    print("Levels with very few labels have uncertain averages.")
    print(json.dumps({"verdict": verdict}))


if __name__ == "__main__":
    main()
