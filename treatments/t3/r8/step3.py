"""Step 3: do players with more skill moves really have higher ratings?

Compares outfield players only: goalkeepers almost never have tricks and are
rated on different skills, so mixing them in could distort the comparison.
Labels a random sample from every skill-move level, then reweights each level
to its true share of the players. "Yes" means the average rise in OVR per
extra skill move is clearly above zero (95% bootstrap interval).
"""
import json

import numpy as np

from oracle import label, spent, BudgetSpent
from step2 import DATA, read

BUDGET = 50
SEED = 1
BOOT = 5000


def allocate(sizes, budget):
    """Share the labels as evenly as possible across the levels."""
    take = {k: 0 for k in sizes}
    left = budget
    while left > 0 and any(take[k] < sizes[k] for k in sizes):
        for k in sorted(sizes):
            if left > 0 and take[k] < sizes[k]:
                take[k] += 1
                left -= 1
    return take


def slope(columns, y, w):
    """Weighted least squares: coefficient of the first column."""
    A = np.column_stack([np.ones(len(y))] + columns)
    root = np.sqrt(w)
    return np.linalg.lstsq(A * root[:, None], y * root, rcond=None)[0][1]


def main():
    names, X = read(DATA)
    col = {n: X[:, j] for j, n in enumerate(names)}
    skill = col["Skill moves"]
    reactions = np.where(np.isnan(col["Reactions"]),
                         np.nanmedian(col["Reactions"]), col["Reactions"])
    keeper = ((col["Dribbling"] < 35) & (col["Standing Tackle"] < 35)
              & (col["Finishing"] < 35))
    usable = ~keeper & ~np.isnan(skill)

    groups = {int(k): np.flatnonzero(usable & (skill == k))
              for k in np.unique(skill[usable])}
    sizes = {k: len(v) for k, v in groups.items()}
    rng = np.random.default_rng(SEED)

    sample = {}
    for k, n in allocate(sizes, BUDGET).items():
        sample[k] = []
        for i in rng.choice(groups[k], n, replace=False):
            try:
                sample[k].append((int(i), float(label(int(i))["OVR+"])))
            except BudgetSpent:
                break
    sample = {k: v for k, v in sample.items() if v}

    ids = np.array([i for v in sample.values() for i, _ in v])
    y = np.array([o for v in sample.values() for _, o in v])
    w = np.array([sizes[k] / len(v) for k, v in sample.items() for _ in v])
    x, r = skill[ids], reactions[ids]

    # resample within each level, matching how the sample was drawn
    blocks, start = [], 0
    for v in sample.values():
        blocks.append(np.arange(start, start + len(v)))
        start += len(v)
    raw, adjusted = [], []
    for _ in range(BOOT):
        b = np.concatenate([rng.choice(block, len(block)) for block in blocks])
        raw.append(slope([x[b]], y[b], w[b]))
        adjusted.append(slope([x[b], r[b]], y[b], w[b]))

    est = slope([x], y, w)
    low, high = np.percentile(raw, [2.5, 97.5])
    adj = slope([x, r], y, w)
    adj_low, adj_high = np.percentile(adjusted, [2.5, 97.5])
    verdict = "yes" if low > 0 else "no"

    print(f"Labelled {spent()} players. Goalkeepers left out: {int(keeper.sum())}.\n")
    print("skill moves  players  checked  average OVR  range seen")
    for k, v in sample.items():
        ovr = [o for _, o in v]
        print(f"{k:11d} {sizes[k]:8d} {len(v):8d} {np.mean(ovr):12.1f}"
              f"  {min(ovr):.0f}-{max(ovr):.0f}")

    print(f"\nOVR change per extra skill move: {est:+.1f} "
          f"(95% interval {low:+.1f} to {high:+.1f})")
    print(f"Same, comparing players with equal Reactions: {adj:+.1f} "
          f"(95% interval {adj_low:+.1f} to {adj_high:+.1f})")

    if verdict == "yes":
        print("\nAnswer: yes, outfield players with more skill moves are rated "
              "higher on average.")
    elif high < 0:
        print("\nAnswer: no, in this sample more skill moves went with lower ratings.")
    else:
        print("\nAnswer: no clear evidence. The sample cannot rule out zero "
              "difference, which does not prove there is none.")
    if adj_low <= 0:
        print("Once Reactions is matched, no clear extra benefit from skill moves "
              "is visible.")
    else:
        print("The link remains after matching on Reactions.")
    print("This is an association, not proof that learning tricks raises a rating.")
    print("Ranges can overlap, so do not judge one player by his skill moves.")
    print("Levels with very few players or checks are especially uncertain.")
    print(json.dumps({"verdict": verdict}))


if __name__ == "__main__":
    main()
