"""Step 8: "Which one stat should this youngster work on to raise his rating the most?"

Rating (OVR+) must be bought, at most 50 players per run.
1. Buy the ten youngsters' own ratings, then typical players of different types.
2. Fit the step 2 rating model: best role fit plus small correction terms.
3. Learn from the free columns how each summary column (PAC, SHO, ...) is
   built from the detailed stats, so a better detailed stat also lifts its summary.
4. For each youngster, add the same number of points to one detailed stat at a
   time (capped at 99) and see which change raises the estimated rating most.
5. Refit on resampled labels to see how often that stat stays the best choice.

Only detailed stats are candidates. Summary columns are built from them, and
weak foot and skill moves use a 1-5 scale. The answer is what the model links
to rating. It is not proof that training that stat will raise the rating.
"""
import json
import random

from oracle import label, BudgetSpent
from step2 import read, fill, describe, choose, fit, predict, loo_error, solve
from step3 import is_keeper

DATA = "../../../data/scout1000.csv"
BUDGET = 50
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 5.0
DRAWS = 100
SUMMARY = {
    "PAC": ["Acceleration", "Sprint Speed"],
    "SHO": ["Positioning", "Finishing", "Shot Power", "Long Shots", "Volleys",
            "Penalties"],
    "PAS": ["Vision", "Crossing", "Free Kick Accuracy", "Short Passing",
            "Long Passing", "Curve"],
    "DRI": ["Dribbling", "Agility", "Balance", "Reactions", "Ball Control",
            "Composure"],
    "DEF": ["Interceptions", "Heading Accuracy", "Def Awareness",
            "Standing Tackle", "Sliding Tackle"],
    "PHY": ["Jumping", "Stamina", "Strength", "Aggression"],
}
NOT_TRAINABLE = set(SUMMARY) | {"Weak foot", "Skill moves"}


def buy(ids, known):
    for i in ids:
        if i in known:
            continue
        try:
            known[i] = float(label(i)["OVR+"])
        except BudgetSpent:
            return False
    return True


def summary_weights(rows, names):
    """Least-squares weights of each summary column on its detailed stats."""
    out = {}
    outfield = [r for r in rows if not is_keeper(r)]
    for summ, parts in SUMMARY.items():
        parts = [p for p in parts if p in names]
        if summ not in names or not parts or len(outfield) <= len(parts) + 1:
            continue
        Z = [[1.0] + [r[p] for p in parts] for r in outfield]
        y = [r[summ] for r in outfield]
        cols = list(zip(*Z))
        width = len(cols)
        A = [[sum(a * b for a, b in zip(cols[j], cols[k])) + (1e-6 if j == k else 0.0)
              for k in range(width)] for j in range(width)]
        b = [sum(a * v for a, v in zip(cols[j], y)) for j in range(width)]
        w = solve(A, b)
        fitted = [sum(c * z for c, z in zip(w, zr)) for zr in Z]
        my = sum(y) / len(y)
        tot = sum((v - my) ** 2 for v in y) or 1.0
        r2 = 1 - sum((v - f) ** 2 for v, f in zip(y, fitted)) / tot
        out[summ] = ({p: w[j + 1] for j, p in enumerate(parts)}, r2)
    return out


def improved(row, stat, links):
    """Copy of the player with one stat raised, summaries following it."""
    r = dict(row)
    delta = min(99.0, r[stat] + STEP) - r[stat]
    r[stat] += delta
    if not is_keeper(row):
        for summ, (weights, _) in links.items():
            if stat in weights:
                r[summ] = min(99.0, r[summ] + weights[stat] * delta)
    return r


def gains(w, row, candidates, links):
    base = predict(w, describe(row))
    return {s: predict(w, describe(improved(row, s, links))) - base
            for s in candidates}


def best_of(g):
    return max(sorted(g), key=lambda s: g[s])


def main():
    old = read(DATA)
    names = list(dict.fromkeys(k for r in old for k in r))
    means = {k: sum(r[k] for r in old if k in r) / sum(1 for r in old if k in r)
             for k in names}
    rows = fill(old, means)
    features = [describe(r) for r in rows]
    youngsters = [i for i in YOUNGSTERS if 0 <= i < len(rows)]

    known = {}
    if buy(youngsters, known):
        buy(choose(features, [], max(0, BUDGET - len(known))), known)
    if len(known) < 3:
        raise SystemExit("Too few labels available to fit a model.")
    ids = list(known)
    X = [features[i] for i in ids]
    y = [known[i] for i in ids]
    errors = {p: loo_error(X, y, p) for p in (0.1, 0.3, 1.0, 3.0, 10.0)}
    penalty = min(errors, key=errors.get)
    w = fit(X, y, penalty)
    links = summary_weights(rows, names)

    detail = [k for k in names if k not in NOT_TRAINABLE]
    plans = {}
    for i in youngsters:
        r = rows[i]
        cands = detail if is_keeper(r) else [k for k in detail
                                            if not k.startswith("GK ")]
        g = gains(w, r, cands, links)
        plans[i] = (cands, g, best_of(g))

    rng = random.Random(8)
    hits = {i: 0 for i in youngsters}
    for _ in range(DRAWS):
        picks = [rng.randrange(len(ids)) for _ in ids]
        wb = fit([X[k] for k in picks], [y[k] for k in picks], penalty)
        for i in youngsters:
            cands, _, best = plans[i]
            hits[i] += best_of(gains(wb, rows[i], cands, links)) == best

    print("Which one stat should each youngster work on to raise his rating most?")
    print(f"Bought {len(known)} ratings (the youngsters plus typical players); "
          f"model error about {errors[penalty]:.1f} points (leave-one-out).")
    print(f"Each stat was raised by {STEP:.0f} points (capped at 99); summary "
          "columns follow their detailed stats.")
    fits = ", ".join(f"{s} R2 {v[1]:.2f}" for s, v in links.items())
    print(f"Summary columns rebuilt from detailed stats: {fits}\n")
    print(f"{'row':>5} {'OVR':>4} {'type':<8} {'work on':<20} {'gain':>5} "
          f"{'next best':<20} {'gain':>5} {'stable':>7}")
    advice = {}
    for i in youngsters:
        cands, g, best = plans[i]
        order = sorted(cands, key=lambda s: (-g[s], s))
        second = order[1] if len(order) > 1 else "-"
        kind = "keeper" if is_keeper(rows[i]) else "outfield"
        ovr = f"{known[i]:.0f}" if i in known else "?"
        print(f"{i:>5} {ovr:>4} {kind:<8} {best:<20} {g[best]:>+5.1f} "
              f"{second:<20} {g.get(second, 0.0):>+5.1f} {hits[i] / DRAWS:>7.0%}")
        advice[str(i)] = best

    print("\n'gain' is the estimated rating rise from that stat alone; 'stable' is")
    print("how often it stays the best choice when the model is refitted on")
    print("resampled labels. Gains are model estimates of an association, not a")
    print("promise; stats already near 99 have little room left to grow.")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
