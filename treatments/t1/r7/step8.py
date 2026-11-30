"""Step 8: which one stat should each youngster work on to raise his rating most?

A rating depends on different stats in different positions, so each youngster is
judged by the position his stats suit best (or as a goalkeeper).

1. Buy the youngsters' own labels, then labels on varied players in the same
   positions (at most 50 in all).
2. For each position, learn how many OVR points one point of each stat is worth.
   With so few labels, the fit starts from step 2's hand-set position weights and
   moves away from them only as far as the labels support (weights never < 0).
3. Advise the stat with the largest estimated gain from STEP more points,
   allowing for the limit of 99.
"""
import json
import random
import statistics

from oracle import label, spent, BudgetSpent
from step2 import (POOL, GK_COLS, FACE_COLS, POSITIONS, KEEPER, read, number,
                   is_keeper, composite, choose)

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
BUDGET = 50
STEP = 5                 # size of the improvement being compared
TOP_STAT = 99
SWEEPS = 40
RESAMPLES = 200
STRENGTHS = [300.0, 1000.0, 3000.0, 10000.0]  # pull towards the starting weights
NOT_SKILLS = {"Weak foot", "Skill moves"}      # star grades, not 0-99 stats
GOALKEEPER = "goalkeeper"


def buy(i, known):
    try:
        known[i] = label(i)
        return True
    except BudgetSpent:
        return False


def role_of(row, means):
    if is_keeper(row):
        return GOALKEEPER
    return max(POSITIONS, key=lambda p: composite(row, POSITIONS[p], means))


def share_out(wanted, available, total):
    """Give out labels in proportion to the youngsters in each position."""
    counts = {r: 0 for r in wanted}
    for _ in range(total):
        open_roles = [r for r in sorted(wanted) if counts[r] < available[r]]
        if not open_roles:
            break
        counts[max(open_roles, key=lambda r: wanted[r] / (counts[r] + 0.5))] += 1
    return counts


def solve(data, ratings, prior, strength):
    """Ridge regression pulled towards the prior weights, with weights >= 0.

    Returns (weights, intercept).
    """
    if not ratings:
        return prior[:], None
    x_mean = [statistics.fmean(col) for col in zip(*data)]
    y_mean = statistics.fmean(ratings)
    cols = [[v - m for v in col] for col, m in zip(zip(*data), x_mean)]
    target = [y - y_mean for y in ratings]
    gram = [[sum(p * q for p, q in zip(a, b)) for b in cols] for a in cols]
    xy = [sum(p * y for p, y in zip(c, target)) for c in cols]
    w = prior[:]
    fitted = [sum(g * v for g, v in zip(line, w)) for line in gram]
    for _ in range(SWEEPS):
        for j in range(len(w)):
            new = max(0.0, (xy[j] - fitted[j] + gram[j][j] * w[j]
                            + strength * prior[j]) / (gram[j][j] + strength))
            change = new - w[j]
            if abs(change) > 1e-7:
                fitted = [f + change * g for f, g in zip(fitted, gram[j])]
                w[j] = new
    return w, y_mean - sum(a * b for a, b in zip(w, x_mean))


def gains(weights, values):
    return [w * min(STEP, max(0.0, TOP_STAT - v)) for w, v in zip(weights, values)]


def main():
    rows = read(POOL)
    columns = [n for n in rows[0] if not n.endswith(("+", "-"))]
    means = {}
    for n in columns:
        values = [v for v in (number(r[n]) for r in rows) if v is not None]
        means[n] = statistics.fmean(values)
    roles = [role_of(row, means) for row in rows]

    outfield_stats = [n for n in columns
                      if n not in GK_COLS and n not in FACE_COLS and n not in NOT_SKILLS]
    keeper_stats = GK_COLS + ["Reactions", "Composure", "Jumping", "Strength"]

    wanted = {}
    for i in YOUNGSTERS:
        wanted[roles[i]] = wanted.get(roles[i], 0) + 1

    stats, priors, members, table = {}, {}, {}, {}
    for r in wanted:
        stats[r] = keeper_stats if r == GOALKEEPER else outfield_stats
        base = KEEPER if r == GOALKEEPER else POSITIONS[r]
        total = sum(base.values())
        priors[r] = [base.get(n, 0) / total for n in stats[r]]
        members[r] = [i for i in range(len(rows)) if roles[i] == r]
        typical = {}
        for n in stats[r]:
            values = [v for v in (number(rows[i][n]) for i in members[r]) if v is not None]
            typical[n] = statistics.fmean(values) if values else means[n]
        for i in members[r]:
            table[i] = [typical[n] if number(rows[i][n]) is None else number(rows[i][n])
                        for n in stats[r]]

    # Buy labels: the youngsters first, then varied players in their positions.
    known = {}
    for i in YOUNGSTERS:
        if not buy(i, known):
            break
    others = {r: [i for i in members[r] if i not in YOUNGSTERS] for r in wanted}
    counts = share_out(wanted, {r: len(v) for r, v in others.items()},
                       BUDGET - len(YOUNGSTERS))
    for r in sorted(counts):
        if counts[r]:
            points = [[v / 10.0 for v in table[i]] for i in others[r]]
            for k in choose(points, counts[r]):
                if not buy(others[r][k], known):
                    break

    labelled = {r: [i for i in members[r] if i in known] for r in wanted}

    def fit(r, ids, strength):
        return solve([table[i] for i in ids], [known[i]["OVR+"] for i in ids],
                     priors[r], strength)

    # Choose how strongly to trust the starting weights by leave-one-out error.
    def loo_error(strength):
        errors = []
        for r in wanted:
            if len(labelled[r]) < 3:
                continue
            for out in labelled[r]:
                w, base = fit(r, [i for i in labelled[r] if i != out], strength)
                guess = base + sum(a * b for a, b in zip(w, table[out]))
                errors.append(abs(known[out]["OVR+"] - guess))
        return statistics.fmean(errors) if errors else None

    tried = [(loo_error(s), s) for s in STRENGTHS]
    usable = [t for t in tried if t[0] is not None]
    error, strength = min(usable) if usable else (None, 1000.0)

    rng = random.Random(8)
    weights, resampled = {}, {}
    for r in wanted:
        weights[r] = fit(r, labelled[r], strength)[0]
        ids = labelled[r]
        resampled[r] = [fit(r, [rng.choice(ids) for _ in ids], strength)[0] if ids
                        else priors[r] for _ in range(RESAMPLES)]

    print("Ask: which one stat should each youngster work on to raise his rating most?\n")
    print(f"Labels bought: {spent()}.")
    if error is not None:
        print(f"Typical error when guessing a left-out player's rating: {error:.1f} OVR.")
    print(f"gain = estimated OVR points from {STEP} more points in that stat alone.")
    print("sure = how often the same stat wins when the labels are resampled.\n")
    print(f"{'row':>4} {'position':<12} {'OVR':>4} {'Age':>4}  {'work on':<18} "
          f"{'now':>4} {'gain':>5} {'sure':>5}  next best (gain)")

    advice = {}
    for i in YOUNGSTERS:
        r = roles[i]
        names = stats[r]
        gain = gains(weights[r], table[i])
        # A stat missing from the file cannot be advised: its level is unknown.
        allowed = [j for j, n in enumerate(names) if number(rows[i][n]) is not None]
        order = sorted(allowed, key=lambda j: (-gain[j], table[i][j]))
        first, second = order[0], order[1]
        wins = 0
        for w in resampled[r]:
            g = gains(w, table[i])
            wins += max(allowed, key=g.__getitem__) == first
        advice[str(i)] = names[first]
        ovr = f"{known[i]['OVR+']:.0f}" if i in known else "?"
        age = f"{known[i]['Age-']:.0f}" if i in known else "?"
        print(f"{i:>4} {r:<12} {ovr:>4} {age:>4}  {names[first]:<18} "
              f"{table[i][first]:>4.0f} {gain[first]:>+5.2f} {wins / RESAMPLES:>5.0%}  "
              f"{names[second]} ({gain[second]:+.2f})")

    print("\nLabelled players used per position: "
          + ", ".join(f"{r} {len(labelled[r])}" for r in sorted(wanted)) + ".")
    print("Caution: these are estimates from links across players and from assumed")
    print("position weights, not from watching anyone train. Positions are guessed")
    print("from stats. Where 'sure' is low or the next best is close, either will do.")
    print("The advice does not consider how hard each stat is to improve.")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
