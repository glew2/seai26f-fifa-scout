"""Step 5: why are the low-rated players low-rated?

A stat is to blame when BOTH of these hold:
  1. low-rated players are short of it, compared with others in the same role,
  2. it goes with a higher rating (learned from at most 50 bought OVR labels).
Blame = rating weight of the stat x the low-rated players' shortfall in it,
which is roughly the number of OVR points that shortfall costs them.

Goalkeepers are left out (their stats mean something else), and so are the six
summary columns (PAC, SHO, ...), so that the answer names specific skills.
"""
import json
import random
import statistics

from oracle import label, BudgetSpent
from step2 import (POOL, GK_COLS, FACE_COLS, POSITIONS, read, number,
                   is_keeper, composite)

BUDGET = 50
LOW_SHARE = 0.25    # the lowest quarter counts as "low-rated"
RIDGE = 8.0
RESAMPLES = 200
SWEEPS = 60
NOT_SKILLS = {"Weak foot", "Skill moves"}  # star grades, not 0-99 stats


def prepare():
    """Outfield players, their roles, and each stat compared with their role."""
    rows = read(POOL)
    names = [n for n in rows[0]
             if not n.endswith(("+", "-")) and n not in GK_COLS
             and n not in FACE_COLS and n not in NOT_SKILLS]
    outfield = [i for i, row in enumerate(rows) if not is_keeper(row)]
    means = {}
    for n in names:
        values = [v for v in (number(rows[i][n]) for i in outfield) if v is not None]
        means[n] = statistics.fmean(values)

    role = {}
    for i in outfield:
        role[i] = max(POSITIONS,
                      key=lambda p: composite(rows[i], POSITIONS[p], means))

    role_means = {}
    for p in set(role.values()):
        members = [i for i in outfield if role[i] == p]
        for n in names:
            values = [v for v in (number(rows[i][n]) for i in members) if v is not None]
            role_means[p, n] = statistics.fmean(values) if values else means[n]

    gaps = {}   # stat minus the role's average; a missing stat counts as average
    for i in outfield:
        gaps[i] = []
        for n in names:
            v = number(rows[i][n])
            gaps[i].append(0.0 if v is None else v - role_means[role[i], n])
    scales = [statistics.pstdev(col) or 1.0 for col in zip(*gaps.values())]
    xs = {i: [v / s for v, s in zip(gaps[i], scales)] for i in outfield}
    return rows, names, outfield, role, gaps, xs, scales


def buy_labels(outfield, role, xs):
    """Evenly spaced picks through players sorted by role and general level."""
    rng = random.Random(5)
    order = sorted(outfield, key=lambda i: (role[i], sum(xs[i])))
    k = min(BUDGET, len(order))
    step = len(order) / k
    start = rng.random() * step
    known = {}
    for j in range(k):
        i = order[int(start + j * step)]
        try:
            known[i] = label(i)["OVR+"]
        except BudgetSpent:
            break
    return known


def fit(ids, known, role, xs):
    """Ridge regression with weights >= 0: more of a skill never lowers a rating.

    Ratings and stats are both compared within role. Returns the weights.
    """
    groups = {}
    for i in ids:
        groups.setdefault(role[i], []).append(i)
    data, target = [], []
    for members in groups.values():
        y_mean = statistics.fmean(known[i] for i in members)
        x_mean = [statistics.fmean(col) for col in zip(*(xs[i] for i in members))]
        for i in members:
            data.append([v - m for v, m in zip(xs[i], x_mean)])
            target.append(known[i] - y_mean)
    cols = list(zip(*data))
    d = len(cols)
    gram = [[sum(p * q for p, q in zip(a, b)) for b in cols] for a in cols]
    xy = [sum(p * y for p, y in zip(c, target)) for c in cols]
    w = [0.0] * d
    fitted = [0.0] * d      # gram times w, kept up to date
    for _ in range(SWEEPS):
        for j in range(d):
            new = max(0.0, (xy[j] - fitted[j] + gram[j][j] * w[j])
                      / (gram[j][j] + RIDGE))
            change = new - w[j]
            if change:
                fitted = [f + change * g for f, g in zip(fitted, gram[j])]
                w[j] = new
    return w


def main():
    rows, names, outfield, role, gaps, xs, scales = prepare()
    known = buy_labels(outfield, role, xs)
    if len(known) < 10:
        print("Too few labels could be bought to say why players are rated low.")
        print(json.dumps({"stats": []}))
        return

    rng = random.Random(55)
    ids = list(known)
    runs = [fit([rng.choice(ids) for _ in ids], known, role, xs)
            for _ in range(RESAMPLES)]
    weights = [statistics.fmean(col) for col in zip(*runs)]

    # Find the low-rated among ALL outfield players using estimated ratings.
    base = {}
    overall = statistics.fmean(known.values())
    for p in set(role.values()):
        got = [known[i] - sum(w * x for w, x in zip(weights, xs[i]))
               for i in ids if role[i] == p]
        # Roles with few labels are pulled towards the overall average.
        base[p] = (sum(got) + 3 * overall) / (len(got) + 3)
    guess = {i: base[role[i]] + sum(w * x for w, x in zip(weights, xs[i]))
             for i in outfield}
    low = sorted(outfield, key=guess.get)[:max(1, int(LOW_SHARE * len(outfield)))]

    short = [-statistics.fmean(gaps[i][j] for i in low) for j in range(len(names))]
    short_z = [s / sc for s, sc in zip(short, scales)]

    def blame_of(w):
        return [wj * s for wj, s in zip(w, short_z)]

    blame = blame_of(weights)
    ranked = sorted(range(len(names)), key=lambda j: -blame[j])
    top = ranked[:3]

    in_top = [0] * len(names)
    for w in runs:
        b = blame_of(w)
        for j in sorted(range(len(names)), key=lambda j: -b[j])[:3]:
            in_top[j] += 1

    # A direct check on bought labels only, with no model involved.
    by_rating = sorted(ids, key=known.get)
    cut = max(1, int(LOW_SHARE * len(ids)))
    bottom, rest = by_rating[:cut], by_rating[cut:]

    print("Question: why are the low-rated players low-rated?\n")
    print(f"Bought {len(ids)} OVR labels from {len(outfield)} outfield players "
          f"({len(rows) - len(outfield)} goalkeepers left out).")
    print(f"Low-rated = the {len(low)} outfield players with the lowest estimated "
          f"rating (bottom {LOW_SHARE:.0%}).")
    print(f"Bought labels: lowest {len(bottom)} average "
          f"{statistics.fmean(known[i] for i in bottom):.1f} OVR, the other "
          f"{len(rest)} average {statistics.fmean(known[i] for i in rest):.1f}.\n")
    print("short by  = stat points below the average of players in the same role")
    print("cost      = estimated OVR points lost through that shortfall")
    print("top-3     = how often the stat is in the top 3 when labels are resampled")
    print("check     = gap between the other and lowest labelled players (no model)\n")
    print(f"{'stat':<20} {'short by':>8} {'cost':>5} {'top-3':>6} {'check':>6}")
    for j in ranked[:8]:
        check = (statistics.fmean(gaps[i][j] for i in rest)
                 - statistics.fmean(gaps[i][j] for i in bottom))
        print(f"{names[j]:<20} {short[j]:>8.1f} {blame[j]:>5.2f} "
              f"{in_top[j] / len(runs):>6.0%} {check:>6.1f}")

    answer = [names[j] for j in top]
    print(f"\nAnswer: the biggest culprits are {answer[0]}, then {answer[1]}, "
          f"then {answer[2]}.")
    shaky = [names[j] for j in top if in_top[j] < 0.5 * len(runs)]
    if shaky:
        print(f"Less certain: {', '.join(shaky)} made the top 3 in under half of the")
        print("resamples; related skills could easily take that place.")
    print("Low-rated players are usually weaker in many related skills at once, so")
    print("these are the strongest signals, not proof that training one of them")
    print("alone would raise a rating.")
    print(json.dumps({"stats": answer}))


if __name__ == "__main__":
    main()
