"""Step 3: do players with more skill moves really have higher ratings? At most 50 labels.

Goalkeepers are left out: they hardly ever do tricks and are rated on other abilities,
so mixing them in could create a link that says nothing about outfield players.
The 50 labels are spread over the skill-move levels, and each labelled player is then
weighted by how common his level is, so the results describe all outfield players.
"""
import csv
import json

import numpy as np

from oracle import label, spent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
SEED = 1
N_BOOT = 5000
GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def to_float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def is_keeper(r):
    # Keepers have whole-number GK stats; outfield players have blanks or filled-in fractions.
    gk = [to_float(r.get(c)) for c in GK_COLS]
    return (all(v > 0 and v == int(v) for v in gk)
            and to_float(r.get("Finishing")) < 40
            and to_float(r.get("Standing Tackle")) < 40)


def allocate(sizes, budget):
    """Share the labels as evenly as possible over the levels, never exceeding a level's size."""
    take = {level: 0 for level in sizes}
    while sum(take.values()) < min(budget, sum(sizes.values())):
        open_levels = [k for k in sizes if take[k] < sizes[k]]
        level = min(open_levels, key=lambda k: (take[k], -sizes[k]))
        take[level] += 1
    return take


def slope(x, y, w, control=None):
    """Weighted least-squares change in y per one extra skill move."""
    cols = [np.ones(len(x)), x]
    if control is not None:
        cols.append(control)
    A = np.column_stack(cols)
    root = np.sqrt(w)
    return np.linalg.lstsq(A * root[:, None], y * root, rcond=None)[0][1]


def main():
    with open(DATA, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    outfield = [i for i, r in enumerate(rows) if not is_keeper(r)]
    skill = {i: int(to_float(rows[i]["Skill moves"])) for i in outfield}
    groups = {k: [i for i in outfield if skill[i] == k] for k in sorted(set(skill.values()))}
    sizes = {k: len(v) for k, v in groups.items()}
    take = allocate(sizes, BUDGET)

    rng = np.random.default_rng(SEED)
    idx, x, y, w, control, strata = [], [], [], [], [], []
    for k, members in groups.items():
        if take[k] == 0:
            continue
        start = len(idx)
        for i in rng.choice(members, size=take[k], replace=False):
            i = int(i)
            idx.append(i)
            x.append(k)
            y.append(label(i)["OVR+"])
            w.append(sizes[k] / take[k])
            control.append(to_float(rows[i]["Reactions"]))
        strata.append(np.arange(start, len(idx)))
    x, y, w, control = (np.array(v, dtype=float) for v in (x, y, w, control))

    # Bootstrap within each level to see how uncertain the slopes are.
    plain, adjusted = [], []
    for _ in range(N_BOOT):
        b = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        plain.append(slope(x[b], y[b], w[b]))
        adjusted.append(slope(x[b], y[b], w[b], control[b]))
    est = slope(x, y, w)
    low, high = np.percentile(plain, [2.5, 97.5])
    adj = slope(x, y, w, control)
    adj_low, adj_high = np.percentile(adjusted, [2.5, 97.5])

    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    corr = (np.average((x - mx) * (y - my), weights=w)
            / np.sqrt(np.average((x - mx) ** 2, weights=w)
                      * np.average((y - my) ** 2, weights=w)))
    verdict = "yes" if low > 0 else "no"

    print(f"Labels bought: {spent()}. Outfield players: {len(outfield)} "
          f"({len(rows) - len(outfield)} goalkeepers left out).")
    print(f"{'skill moves':>11} {'players':>8} {'labelled':>9} {'mean OVR':>9} "
          f"{'median':>7} {'range':>9}")
    for k in groups:
        got = y[x == k]
        if len(got) == 0:
            continue
        print(f"{k:>11} {sizes[k]:>8} {len(got):>9} {got.mean():>9.1f} "
              f"{np.median(got):>7.1f} {got.min():>4.0f}-{got.max():<4.0f}")
    print(f"Each extra skill move goes with {est:+.1f} OVR points "
          f"(95% interval {low:+.1f} to {high:+.1f}); correlation {corr:+.2f}.")
    print(f"Comparing players with similar Reactions: {adj:+.1f} OVR points "
          f"(95% interval {adj_low:+.1f} to {adj_high:+.1f}).")
    if verdict == "yes":
        print("Answer: yes, outfield players with more skill moves tend to be rated higher.")
    else:
        print("Answer: no, these labels do not show that more skill moves means a higher rating.")
        if high > 0:
            print("A small positive link cannot be ruled out with this few labels.")
    print("This is an association, not proof that learning tricks raises a rating. "
          "Individual players vary widely, so do not judge a player by skill moves alone.")
    print(json.dumps({"verdict": verdict}))


if __name__ == "__main__":
    main()
