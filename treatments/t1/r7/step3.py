"""Step 3: do players with more skill moves really have higher ratings?

Goalkeepers are set apart first: they have very few skill moves because of their
position, so mixing them in compares positions rather than players. Labels are
spread over the skill-move levels (so rare levels are seen), then each labelled
player is weighted by how many players he stands for.
"""
import json
import random
import statistics

from oracle import label, BudgetSpent
from step2 import POOL, read, number, is_keeper

BUDGET = 50
KEEPER_LABELS = 5   # only used to show what mixing in keepers would do
RESAMPLES = 4000


def buy(i):
    try:
        return label(i)
    except BudgetSpent:
        return None


def allocate(strata, total):
    """Share labels equally between levels, as far as each level's size allows."""
    counts = {level: 0 for level in strata}
    while total > 0:
        open_levels = [s for s in sorted(strata) if counts[s] < len(strata[s])]
        if not open_levels:
            break
        for level in sorted(open_levels, key=lambda s: counts[s]):
            if total == 0:
                break
            counts[level] += 1
            total -= 1
    return counts


def weighted_mean(values, weights):
    return sum(v * w for v, w in zip(values, weights)) / sum(weights)


def slope(xs, ys, ws):
    """Weighted least-squares slope of ys on xs (None if xs do not vary)."""
    mx, my = weighted_mean(xs, ws), weighted_mean(ys, ws)
    spread = sum(w * (x - mx) ** 2 for x, w in zip(xs, ws))
    if spread < 1e-9:
        return None
    return sum(w * (x - mx) * (y - my) for x, y, w in zip(xs, ys, ws)) / spread


def residuals(xs, ys, ws):
    b = slope(xs, ys, ws) or 0.0
    mx, my = weighted_mean(xs, ws), weighted_mean(ys, ws)
    return [y - my - b * (x - mx) for x, y in zip(xs, ys)]


def interval(groups, rng):
    """95% range for the slope, resampling players within each level."""
    found = []
    for _ in range(RESAMPLES):
        sample = [rng.choice(g) for g in groups for _ in g]
        b = slope([s[0] for s in sample], [s[1] for s in sample],
                  [s[2] for s in sample])
        if b is not None:
            found.append(b)
    if not found:
        return None
    found.sort()
    return found[int(0.025 * len(found))], found[int(0.975 * (len(found) - 1))]


def main():
    rng = random.Random(3)
    strata, keepers = {}, []
    for i, row in enumerate(read(POOL)):
        moves = number(row["Skill moves"])
        if is_keeper(row):
            keepers.append(i)
        elif moves is not None:
            strata.setdefault(int(moves), []).append(i)

    keeper_n = min(KEEPER_LABELS, len(keepers))
    counts = allocate(strata, BUDGET - keeper_n)

    data = {}   # level -> list of (skill moves, OVR, weight, age)
    for level in sorted(strata):
        got = [g for g in (buy(i) for i in rng.sample(strata[level], counts[level])) if g]
        if got:
            weight = len(strata[level]) / len(got)
            data[level] = [(level, g["OVR+"], weight, g["Age-"]) for g in got]
    keeper_ovr = [g["OVR+"] for g in (buy(i) for i in rng.sample(keepers, keeper_n)) if g]

    print("Question: do players with more skill moves have higher ratings?\n")
    print("Outfield players (goalkeepers excluded):")
    print(f"{'skill moves':>11} {'players':>8} {'labelled':>9} {'mean OVR':>9} {'range':>9}")
    for level, group in data.items():
        ovrs = [g[1] for g in group]
        span = f"{min(ovrs):.0f}-{max(ovrs):.0f}"
        print(f"{level:>11} {len(strata[level]):>8} {len(group):>9} "
              f"{statistics.fmean(ovrs):>9.1f} {span:>9}")

    flat = [g for group in data.values() for g in group]
    xs = [g[0] for g in flat]
    ys = [g[1] for g in flat]
    ws = [g[2] for g in flat]
    ages = [g[3] for g in flat]
    b = slope(xs, ys, ws) if flat else None
    bounds = interval(list(data.values()), rng) if b is not None else None

    if bounds is None:
        print("\nNot enough labels to compare levels; 'no' means no evidence was found.")
        print(json.dumps({"verdict": "no"}))
        return

    low, high = bounds
    verdict = "yes" if low > 0 else "no"
    print(f"\nEach extra skill move goes with {b:+.1f} OVR points "
          f"(95% range {low:+.1f} to {high:+.1f}).")
    same_age = slope(residuals(ages, xs, ws), residuals(ages, ys, ws), ws)
    if same_age is not None:
        print(f"Comparing players of similar age: {same_age:+.1f} points per skill move.")
    if keeper_ovr:
        print(f"Goalkeepers, kept out of the figures above: {len(keepers)} players, "
              f"{len(keeper_ovr)} labelled, mean OVR {statistics.fmean(keeper_ovr):.1f}.")

    if verdict == "yes":
        print("\nAnswer: yes. Among outfield players, those with more skill moves tend")
        print("to be rated higher, by more than sampling luck would readily explain.")
    else:
        print("\nAnswer: no. Among outfield players, these labels do not show clearly")
        print("that more skill moves go with a higher rating.")
    print("This is a link across players, not proof that learning tricks raises a")
    print("rating, and individual players vary widely at every level.")
    print(json.dumps({"verdict": verdict}))


if __name__ == "__main__":
    main()
