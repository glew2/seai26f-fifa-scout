"""Step 8: which one stat should each youngster work on to raise his OVR most?

A rating depends on position: finishing matters for a striker, tackling for a
defender. So for each youngster's position:

1. Start from approximate position weights (step2, domain knowledge).
2. Buy 50 OVR labels of other players in the same positions, near the
   youngsters' level, and use them to adjust those weights. Weights cannot be
   negative, because improving a skill should not lower a rating.
3. For each stat, estimate the OVR gained by adding 10 points (capped at 99).
4. Advise the stat with the largest gain, and use resampling to show how sure
   that choice is.

The weights are estimates from players' differences, not a training experiment.
"""
import json
import random

from oracle import label, spent, BudgetSpent
from step2 import TRAIN, POSITIONS, KEEPER, load, profile, mix

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
BUDGET = 50
STEP = 10.0
CEILING = 99.0
PENALTIES = [100.0, 300.0, 1000.0, 3000.0, 10000.0]
SWEEPS = 100
BOOTSTRAPS = 200
SEED = 8


def weights_for(group):
    return KEEPER if group == "keeper" else POSITIONS[group]


def prior(group):
    weights = weights_for(group)
    total = sum(weights.values())
    return [w / total for w in weights.values()]


def allocate(need, sizes):
    """Share labels over positions in proportion to the youngsters in each."""
    counts = {g: 0 for g in need}
    for _ in range(BUDGET):
        open_groups = [g for g in need if counts[g] < sizes[g]]
        if not open_groups:
            break
        best = max(open_groups, key=lambda g: need[g] / (counts[g] + 0.5))
        counts[best] += 1
    return counts


def choose(players, candidates, levels, count):
    """Players spread across the levels closest to this position's youngsters."""
    near = sorted(candidates, key=lambda i: (
        min(abs(mix_level - profile(players[i])[1]) for mix_level in levels), i))
    pool = sorted(near[:count * 4], key=lambda i: (profile(players[i])[1], i))
    count = min(count, len(pool))
    return [pool[int((k + 0.5) * len(pool) / count)] for k in range(count)]


def fit(X, y, start, penalty):
    """Non-negative ridge that shrinks toward the position weights.

    Returns (intercept, weights).
    """
    d = len(start)
    if not y:
        return 0.0, list(start)
    x_mean = [sum(col) / len(X) for col in zip(*X)]
    y_mean = sum(y) / len(y)
    cols = [[v - m for v in col] for col, m in zip(zip(*X), x_mean)]
    target = [v - y_mean for v in y]
    A = [[sum(a * b for a, b in zip(cols[j], cols[k])) for k in range(d)]
         for j in range(d)]
    b = [sum(a * t for a, t in zip(cols[j], target)) for j in range(d)]
    w = list(start)
    for _ in range(SWEEPS):
        change = 0.0
        for j in range(d):
            rest = sum(a * v for a, v in zip(A[j], w)) - A[j][j] * w[j]
            new = max(0.0, (b[j] - rest + penalty * start[j])
                      / (A[j][j] + penalty))
            change = max(change, abs(new - w[j]))
            w[j] = new
        if change < 1e-6:
            break
    return y_mean - sum(a * m for a, m in zip(w, x_mean)), w


def loo_error(data, penalty):
    errors = []
    for group, (X, y) in data.items():
        if len(y) < 2:
            continue
        for i in range(len(y)):
            base, w = fit(X[:i] + X[i + 1:], y[:i] + y[i + 1:],
                          prior(group), penalty)
            errors.append(abs(base + sum(a * v for a, v in zip(w, X[i])) - y[i]))
    return sum(errors) / len(errors) if errors else float("nan")


def gains(player, group, w):
    """OVR points gained by adding STEP to each stat, best first."""
    result = [(wj * max(0.0, min(STEP, CEILING - player[n])), n)
              for n, wj in zip(weights_for(group), w)]
    return sorted(result, key=lambda item: (-item[0], item[1]))


def main():
    players = load(TRAIN)
    groups = [profile(p)[0] for p in players]

    need = {}
    for i in YOUNGSTERS:
        need[groups[i]] = need.get(groups[i], 0) + 1
    candidates = {g: [i for i in range(len(players))
                      if groups[i] == g and i not in YOUNGSTERS] for g in need}
    counts = allocate(need, {g: len(v) for g, v in candidates.items()})
    chosen = {}
    for g in need:
        levels = [profile(players[i])[1] for i in YOUNGSTERS if groups[i] == g]
        chosen[g] = choose(players, candidates[g], levels, counts[g])

    data = {g: ([], []) for g in need}
    # One label per position in turn, so an early stop stays balanced.
    try:
        for k in range(max(len(v) for v in chosen.values())):
            for g in chosen:
                if k < len(chosen[g]):
                    i = chosen[g][k]
                    value = label(i)["OVR+"]
                    data[g][0].append([players[i][n] for n in weights_for(g)])
                    data[g][1].append(value)
    except BudgetSpent:
        print("Label budget ran out early; using what was bought.")

    errors = {p: loo_error(data, p) for p in PENALTIES}
    penalty = min(errors, key=errors.get)
    models = {g: fit(X, y, prior(g), penalty)[1] for g, (X, y) in data.items()}

    rng = random.Random(SEED)
    resampled = {}
    for g, (X, y) in data.items():
        resampled[g] = []
        for _ in range(BOOTSTRAPS):
            draw = rng.choices(range(len(y)), k=len(y)) if y else []
            resampled[g].append(fit([X[k] for k in draw], [y[k] for k in draw],
                                    prior(g), penalty)[1])

    print(f"Labelled {spent()} players in the youngsters' positions.")
    print(f"Model's typical miss (leave-one-out): {errors[penalty]:.1f} OVR "
          f"points.")
    print(f"Gain = estimated OVR points from adding {STEP:.0f} to that one stat.")
    print(f"{'row':>4} {'position':<12} {'work on':<18} {'now':>4} {'gain':>5} "
          f"{'sure':>5}  next best (gain)")
    advice = {}
    for i in YOUNGSTERS:
        player, group = players[i], groups[i]
        ranked = gains(player, group, models[group])
        gain, stat = ranked[0]
        second_gain, second = ranked[1]
        agree = sum(gains(player, group, w)[0][1] == stat
                    for w in resampled[group]) / BOOTSTRAPS
        advice[str(i)] = stat
        print(f"{i:>4} {group:<12} {stat:<18} {player[stat]:>4.0f} "
              f"{gain:>+5.1f} {agree:>5.0%}  {second} ({second_gain:+.1f})")
    print()
    print("'sure' is the share of resamples that pick the same stat; it does "
          "not cover errors in the starting position weights.")
    print("A low share or a close next best means either stat is a reasonable "
          "choice. These are estimates, not proof of what training will do, "
          "and they ignore how hard each stat is to improve.")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
