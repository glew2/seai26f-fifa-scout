"""Step 3: "Do players with more skill moves really have higher ratings?"

Ratings (OVR+) must be bought, at most 50 players per run.
1. Group players by the free columns: goalkeeper or outfield, and skill moves.
2. Buy ratings for randomly chosen players in every group. Rare skill levels
   get more labels than their share, so they can be compared.
3. Weight each label by how many players it stands for, to undo that imbalance.
4. Estimate rating points per extra skill move, with a bootstrap 95% interval.

The verdict uses outfield players only. Goalkeepers have their own kind of
skills, so mixing them in would compare positions rather than tricks.
"Yes" means the whole 95% interval is above zero.
"""
import csv
import json
import random

from oracle import label, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
KEEPER_LABELS = 6
DRAWS = 4000


def is_keeper(row):
    """A keeper's face stats repeat his goalkeeping stats."""
    pairs = (("PAC", "GK Diving"), ("SHO", "GK Handling"), ("PAS", "GK Kicking"))
    return all(abs(float(row[a]) - float(row[b])) < 0.01 for a, b in pairs)


def load(path):
    """Return {(keeper, skill moves): [row numbers]}."""
    groups = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.DictReader(f)):
            try:
                key = (is_keeper(row), int(float(row["Skill moves"])))
            except (TypeError, ValueError):
                continue  # cannot place a player with missing values
            groups.setdefault(key, []).append(i)
    return groups


def allocate(sizes, total):
    """Share labels evenly between groups, never exceeding a group's size."""
    counts = {k: 0 for k in sizes}
    left = min(total, sum(sizes.values()))
    while left > 0:
        for k in sorted(sizes):
            if left > 0 and counts[k] < sizes[k]:
                counts[k] += 1
                left -= 1
    return counts


def buy_sample(groups, rng):
    keepers = {k: len(v) for k, v in groups.items() if k[0]}
    outfield = {k: len(v) for k, v in groups.items() if not k[0]}
    plan = allocate(keepers, KEEPER_LABELS)
    plan.update(allocate(outfield, BUDGET - sum(plan.values())))
    queues = {k: rng.sample(groups[k], plan[k]) for k in sorted(groups)}
    sample = {k: [] for k in queues}
    # Buy one per group in turn, so a short budget still covers every group.
    while any(queues.values()):
        for k, queue in queues.items():
            if queue:
                try:
                    sample[k].append(float(label(queue.pop())["OVR+"]))
                except BudgetSpent:
                    return {g: v for g, v in sample.items() if v}
    return {g: v for g, v in sample.items() if v}


def slope(sample, sizes):
    """Population-weighted rating points per extra skill move."""
    total = sum(sizes[k] for k in sample)
    mean_x = sum(sizes[k] * k[1] for k in sample) / total
    mean_y = sum(sizes[k] * sum(v) / len(v) for k, v in sample.items()) / total
    var = sum(sizes[k] * (k[1] - mean_x) ** 2 for k in sample) / total
    cov = sum(sizes[k] * (k[1] - mean_x) * (sum(v) / len(v) - mean_y)
              for k, v in sample.items()) / total
    return cov / var if var > 0 else 0.0


def interval(sample, sizes, rng):
    """95% bootstrap interval, resampling within each group."""
    draws = sorted(
        slope({k: rng.choices(v, k=len(v)) for k, v in sample.items()}, sizes)
        for _ in range(DRAWS))
    return draws[int(0.025 * DRAWS)], draws[int(0.975 * DRAWS) - 1]


def main():
    rng = random.Random(3)
    groups = load(DATA)
    sizes = {k: len(v) for k, v in groups.items()}
    sample = buy_sample(groups, rng)
    outfield = {k: v for k, v in sample.items() if not k[0]}
    if len(outfield) < 2:
        raise SystemExit("Too few labels to compare skill levels; no verdict.")

    print("Do players with more skill moves have higher ratings?")
    print(f"Bought {sum(len(v) for v in sample.values())} ratings, "
          "chosen at random within each group.\n")
    print(f"{'group':<10} {'skill':>5} {'players':>8} {'labelled':>9} "
          f"{'mean OVR':>9} {'min':>4} {'max':>4}")
    for k in sorted(sample):
        v = sample[k]
        name = "keeper" if k[0] else "outfield"
        print(f"{name:<10} {k[1]:>5} {sizes[k]:>8} {len(v):>9} "
              f"{sum(v) / len(v):>9.1f} {min(v):>4.0f} {max(v):>4.0f}")

    est = slope(outfield, sizes)
    low, high = interval(outfield, sizes, rng)
    everyone = slope(sample, sizes)
    all_low, all_high = interval(sample, sizes, rng)
    print("\nRating points per extra skill move (95% interval):")
    print(f"  outfield players:  {est:+.2f}  ({low:+.2f} to {high:+.2f})")
    print(f"  including keepers: {everyone:+.2f}  ({all_low:+.2f} to {all_high:+.2f})")

    verdict = "yes" if low > 0 else "no"
    if verdict == "yes":
        print("\nAnswer: yes. Among outfield players, those with more skill moves")
        print("tend to be rated higher on average.")
    elif high < 0:
        print("\nAnswer: no. Among outfield players, more skill moves goes with")
        print("a lower average rating.")
    else:
        print("\nAnswer: no, not on this evidence. The interval includes zero, so")
        print("a clear link is not shown (this does not prove there is none).")
    print("This is a trend, not a rule for individual players, and it does not")
    print("show that learning tricks raises a rating. Small groups are uncertain.")
    print(json.dumps({"verdict": verdict}))


if __name__ == "__main__":
    main()
