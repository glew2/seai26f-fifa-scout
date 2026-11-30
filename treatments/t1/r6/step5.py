"""Step 5: why are the low-rated players low-rated?

"Low-rated" means an OVR in the bottom quarter of a random sample of outfield
players. A stat is to blame when low-rated players are short of it AND being
short of it goes with a lower OVR once the other stats are taken into account.

1. Leave out goalkeepers, who are rated on different skills.
2. Buy 50 OVR labels for randomly chosen outfield players.
3. Fit a ridge model of OVR on the detailed stats. The six summary columns
   (PAC, SHO, PAS, DRI, DEF, PHY) are left out because they repeat them.
4. For each stat, blame = model weight x how far low-rated players fall short
   of the average. This is the number of OVR points tied to that shortfall.
5. Average over bootstrap resamples, because similar stats can swap places.

This describes associations. It does not prove that training a stat would
raise a player's rating.
"""
import json
import math
import random

from oracle import label, spent, BudgetSpent
from step1 import solve
from step2 import TRAIN, load, profile

BUDGET = 50
LOW_SHARE = 0.25
PENALTIES = [3.0, 10.0, 30.0, 100.0]
BOOTSTRAPS = 300
SEED = 5
SUMMARIES = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}


def mean(values):
    return sum(values) / len(values)


def ridge_weights(X, y, penalty):
    """Return (weights, feature means, target mean)."""
    d = len(X[0])
    x_mean = [mean(col) for col in zip(*X)]
    y_mean = mean(y)
    cols = [[v - m for v in col] for col, m in zip(zip(*X), x_mean)]
    target = [v - y_mean for v in y]
    A = [[0.0] * d for _ in range(d)]
    for j in range(d):
        for k in range(j, d):
            A[j][k] = A[k][j] = sum(a * b for a, b in zip(cols[j], cols[k]))
        A[j][j] += penalty
    b = [sum(a * t for a, t in zip(cols[j], target)) for j in range(d)]
    return solve(A, b), x_mean, y_mean


def loo_error(X, y, penalty):
    errors = []
    for i in range(len(y)):
        w, xm, ym = ridge_weights(X[:i] + X[i + 1:], y[:i] + y[i + 1:], penalty)
        guess = ym + sum(a * (v - m) for a, v, m in zip(w, X[i], xm))
        errors.append(abs(guess - y[i]))
    return mean(errors)


def blame(X, y, penalty):
    """OVR points tied to each stat's shortfall among the low-rated."""
    cut = sorted(y)[max(0, int(LOW_SHARE * len(y)) - 1)]
    low = [x for x, v in zip(X, y) if v <= cut]
    w, x_mean, _ = ridge_weights(X, y, penalty)
    return [wj * (m - mean(col)) for wj, m, col in zip(w, x_mean, zip(*low))]


def main():
    players = load(TRAIN)
    outfield = [i for i, p in enumerate(players) if profile(p)[0] != "keeper"]
    names = [n for n in players[0]
             if n not in SUMMARIES and not n.startswith("GK ")]

    scaled = []
    for n in names:
        col = [players[i][n] for i in outfield]
        m = mean(col)
        sd = math.sqrt(mean([(v - m) ** 2 for v in col])) or 1.0
        scaled.append([(v - m) / sd for v in col])
    table = {i: list(row) for i, row in zip(outfield, zip(*scaled))}

    rng = random.Random(SEED)
    ids, y = [], []
    for i in rng.sample(outfield, min(BUDGET, len(outfield))):
        try:
            y.append(label(i)["OVR+"])
            ids.append(i)
        except BudgetSpent:
            print("Label budget ran out early; using what was bought.")
            break
    if len(ids) < 8:
        raise SystemExit("Not enough labels to explain low ratings.")
    X = [table[i] for i in ids]

    errors = {p: loo_error(X, y, p) for p in PENALTIES}
    penalty = min(errors, key=errors.get)

    totals = [0.0] * len(names)
    top3 = [0] * len(names)
    for _ in range(BOOTSTRAPS):
        draw = rng.choices(range(len(y)), k=len(y))
        points = blame([X[k] for k in draw], [y[k] for k in draw], penalty)
        totals = [t + p for t, p in zip(totals, points)]
        for j in sorted(range(len(names)), key=points.__getitem__,
                        reverse=True)[:3]:
            top3[j] += 1
    average = [t / BOOTSTRAPS for t in totals]
    order = sorted(range(len(names)), key=average.__getitem__, reverse=True)

    cut = sorted(y)[max(0, int(LOW_SHARE * len(y)) - 1)]
    low_ids = [i for i, v in zip(ids, y) if v <= cut]
    low_ovr = mean([v for v in y if v <= cut])

    print(f"Labelled {spent()} random outfield players "
          f"(goalkeepers left out).")
    print(f"Low-rated = OVR {cut:.0f} or less: {len(low_ids)} players, "
          f"average OVR {low_ovr:.1f} against {mean(y):.1f} for the sample.")
    print(f"Model's typical miss (leave-one-out): {errors[penalty]:.1f} OVR "
          f"points.")
    print()
    print("Stats most to blame:")
    print(f"{'stat':<20} {'low-rated':>9} {'sample':>7} {'OVR points':>11} "
          f"{'in top 3':>9}")
    for j in order[:8]:
        n = names[j]
        print(f"{n:<20} {mean([players[i][n] for i in low_ids]):>9.1f} "
              f"{mean([players[i][n] for i in ids]):>7.1f} "
              f"{average[j]:>11.2f} {top3[j] / BOOTSTRAPS:>9.0%}")

    worst = [names[j] for j in order[:3]]
    print()
    print(f"Answer: low-rated players are held back most by {worst[0]}, then "
          f"{worst[1]}, then {worst[2]}.")
    print("'OVR points' is the part of the gap the model ties to that stat; "
          "'in top 3' shows how stable the ranking is across resamples.")
    print("Many stats move together, so a low 'in top 3' share means the exact "
          "order is uncertain. These are links, not proven causes.")
    print(json.dumps({"stats": worst}))


if __name__ == "__main__":
    main()
