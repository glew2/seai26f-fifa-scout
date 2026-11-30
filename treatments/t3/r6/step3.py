"""Step 3: do players with more skill moves really have higher ratings (OVR+)?

Uses at most 50 labels: a random sample from each skill-move level, with goalkeepers
kept apart (they almost never have tricks, which would distort the comparison).
"""
import csv
import json

import numpy as np

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
KEEPER_LABELS = 6
BOOT = 4000
SEED = 1

ABILITY = ["Reactions", "Composure", "Ball Control", "Short Passing"]


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header = [name.strip() for name in rows[0]]
    body = [row for row in rows[1:] if row]

    def column(name):
        j = header.index(name)
        values = np.array([float(r[j]) if r[j].strip() not in ("", "?") else np.nan
                           for r in body])
        return np.where(np.isnan(values), np.nanmedian(values), values)

    return column


def draw_sample(level, keeper, rng):
    """Random players per group: a few keepers, the rest shared evenly over levels."""
    groups = {("outfield", int(s)): rng.permutation(np.where(~keeper & (level == s))[0])
              for s in np.unique(level[~keeper])}
    keepers = rng.permutation(np.where(keeper)[0])
    quota = {key: 0 for key in groups}
    left = BUDGET - min(KEEPER_LABELS, len(keepers))
    while left > 0 and any(quota[k] < len(groups[k]) for k in groups):
        for key in groups:
            if left > 0 and quota[key] < len(groups[key]):
                quota[key] += 1
                left -= 1
    plan = {key: (len(rows), rows[:quota[key]]) for key, rows in groups.items()}
    if len(keepers):
        plan[("keeper", 0)] = (len(keepers), keepers[:KEEPER_LABELS])

    # Buy in turns, so that an early stop still leaves every group represented.
    bought = {key: [] for key in plan}
    for turn in range(BUDGET):
        for key, (_, rows) in plan.items():
            if turn < len(rows):
                try:
                    bought[key].append((int(rows[turn]), label(int(rows[turn]))["OVR+"]))
                except BudgetSpent:
                    return plan, bought
    return plan, bought


def weighted_fit(columns, y, w):
    A = np.column_stack([np.ones(len(y))] + columns)
    root = np.sqrt(w)
    return np.linalg.lstsq(A * root[:, None], y * root, rcond=None)[0]


def estimate(plan, bought, level, ability, picks):
    """Slopes (rating points per extra skill star), weighted back to all players."""
    rows, y, w, outfield = [], [], [], []
    for key, chosen in picks.items():
        for k in chosen:
            i, ovr = bought[key][k]
            rows.append(i)
            y.append(ovr)
            w.append(plan[key][0] / len(chosen))
            outfield.append(key[0] == "outfield")
    rows, y, w, out = map(np.array, (rows, y, w, outfield))
    s = level[rows]
    plain = weighted_fit([s[out]], y[out], w[out])[1]
    everyone = weighted_fit([s], y, w)[1]
    similar = weighted_fit([s[out], ability[rows][out]], y[out], w[out])[1]
    return np.array([plain, everyone, similar])


def main():
    column = load(DATA)
    level = np.rint(column("Skill moves"))
    keeper = ((column("Finishing") < 35) & (column("Standing Tackle") < 35)
              & (column("Dribbling") < 40))
    ability = np.mean([column(n) for n in ABILITY], axis=0)
    rng = np.random.default_rng(SEED)

    plan, bought = draw_sample(level, keeper, rng)
    plan = {k: v for k, v in plan.items() if bought[k]}
    outfield_levels = [k for k in plan if k[0] == "outfield"]
    if len(outfield_levels) < 2:
        raise SystemExit("Not enough labels to compare skill-move levels.")

    print(f"Labelled players used: {sum(len(bought[k]) for k in plan)} "
          f"(oracle count: {spent()}).")
    print("\nRating by skill moves (random sample within each group):")
    print(f"{'group':<12} {'stars':>5} {'players':>8} {'labelled':>9} "
          f"{'mean OVR':>9} {'min':>4} {'max':>4}")
    for key in sorted(plan):
        values = [v for _, v in bought[key]]
        stars = "any" if key[0] == "keeper" else str(key[1])
        print(f"{key[0]:<12} {stars:>5} {plan[key][0]:>8} {len(values):>9} "
              f"{np.mean(values):>9.1f} {min(values):>4.0f} {max(values):>4.0f}")

    full = {k: np.arange(len(bought[k])) for k in plan}
    point = estimate(plan, bought, level, ability, full)
    boot = np.array([
        estimate(plan, bought, level, ability,
                 {k: rng.integers(0, len(bought[k]), len(bought[k])) for k in plan})
        for _ in range(BOOT)])
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)

    print("\nRating points per extra skill-move star (approximate 95% range):")
    names = ["outfield players (decides the answer)",
             "all players, keepers included",
             "outfield, similar core ability"]
    for name, p, lo, hi in zip(names, point, low, high):
        print(f"  {name:<40} {p:+5.1f}  ({lo:+.1f} to {hi:+.1f})")

    yes = bool(low[0] > 0)
    print()
    if yes:
        print("Answer: YES. Among outfield players, those with more skill moves tend to "
              "be rated higher.")
    elif high[0] < 0:
        print("Answer: NO. Among outfield players, more skill moves goes with lower ratings.")
    else:
        print("Answer: NO, not shown. The sample does not show a clear rise in rating "
              "with more skill moves.")
    if low[2] > 0:
        print("A link remains when comparing players of similar core ability.")
    else:
        print("At similar core ability there is no clear extra rating for more tricks, "
              "so do not read the tricks themselves as the reason.")
    print("This is a tendency, not a rule for each player, and it does not prove cause.")
    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
