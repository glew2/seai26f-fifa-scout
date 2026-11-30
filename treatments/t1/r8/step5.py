"""Step 5: "Why are the low-rated players low-rated?"

Ratings (OVR+) must be bought, at most 50 players per run.
1. Buy ratings for typical players of different types.
2. Fit the step 2 rating model and estimate everyone else's rating.
3. Call the bottom quarter of outfield players "low-rated".
4. For every detailed stat, measure how far the low-rated group trails the
   other outfield players, in standard deviations so stats are comparable.
5. Resample the players to see how often each stat stays in the top three.

Goalkeepers are looked at separately, because their outfield stats are low by
design. The six summary columns (PAC, SHO, ...) are left out of the ranking,
because they are built from the detailed stats. The gaps show what goes with a
low rating; they do not prove what causes it.
"""
import json
import random

from oracle import label, BudgetSpent
from step2 import read, fill, describe, choose, fit, predict, loo_error
from step3 import is_keeper

DATA = "../../../data/scout1000.csv"
BUDGET = 50
LOW_SHARE = 0.25
DRAWS = 500
SUMMARY = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}


def mean(values):
    return sum(values) / len(values)


def spread(values):
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5


def buy(ids):
    known = {}
    for i in ids:
        try:
            known[i] = float(label(i)["OVR+"])
        except BudgetSpent:
            break
    return known


def split(ids, rating):
    """Return (low-rated, the rest); players tied at the cut count as low."""
    ordered = sorted(ids, key=lambda i: rating[i])
    cut = rating[ordered[max(0, int(LOW_SHARE * len(ordered)) - 1)]]
    return ([i for i in ids if rating[i] <= cut],
            [i for i in ids if rating[i] > cut])


def shortfalls(rows, low, rest, names):
    """Return {stat: (low mean, other mean, gap in standard deviations)}."""
    out = {}
    for name in names:
        a = [rows[i][name] for i in low]
        b = [rows[i][name] for i in rest]
        sd = spread(a + b)
        if sd > 0:
            out[name] = (mean(a), mean(b), (mean(b) - mean(a)) / sd)
    return out


def worst(gaps, n):
    return sorted(gaps, key=lambda k: gaps[k][2], reverse=True)[:n]


def table(gaps, n):
    print(f"{'stat':<20} {'low-rated':>9} {'others':>7} {'points':>7} {'gap (sd)':>9}")
    for name in worst(gaps, n):
        low, other, gap = gaps[name]
        print(f"{name:<20} {low:>9.1f} {other:>7.1f} {other - low:>7.1f} {gap:>9.2f}")


def main():
    old = read(DATA)
    names = list(dict.fromkeys(k for r in old for k in r))
    means = {k: mean([r[k] for r in old if k in r]) for k in names}
    rows = fill(old, means)
    features = [describe(r) for r in rows]

    known = buy(choose(features, [], BUDGET))
    if len(known) < 3:
        raise SystemExit("Too few labels available to fit a model.")
    X = [features[i] for i in known]
    y = list(known.values())
    errors = {p: loo_error(X, y, p) for p in (0.1, 0.3, 1.0, 3.0, 10.0)}
    penalty = min(errors, key=errors.get)
    w = fit(X, y, penalty)
    # Verified ratings where bought, estimates elsewhere.
    rating = [known.get(i, predict(w, x)) for i, x in enumerate(features)]

    keepers = [i for i, r in enumerate(rows) if is_keeper(r)]
    keeper_set = set(keepers)
    outfield = [i for i in range(len(rows)) if i not in keeper_set]
    detail = [k for k in names if k not in SUMMARY]
    skills = [k for k in detail if not k.startswith("GK ")]

    low, rest = split(outfield, rating)
    gaps = shortfalls(rows, low, rest, skills)
    top = worst(gaps, 3)

    # Resampling players shows ranking stability, not rating-model error.
    rng = random.Random(5)
    hits = {k: 0 for k in top}
    for _ in range(DRAWS):
        again = worst(shortfalls(rows, rng.choices(low, k=len(low)),
                                 rng.choices(rest, k=len(rest)), skills), 3)
        for k in top:
            hits[k] += k in again

    print("Why are the low-rated players low-rated?")
    print(f"Bought {len(known)} of {len(rows)} ratings; the rest are estimated "
          f"(typical error {errors[penalty]:.1f} points).")
    print(f"Low-rated = bottom {LOW_SHARE:.0%} of outfield players: {len(low)} players, "
          f"mean rating {mean([rating[i] for i in low]):.1f} against "
          f"{mean([rating[i] for i in rest]):.1f} for the others.\n")
    print("Biggest shortfalls of low-rated outfield players:")
    table(gaps, 10)

    bought = [i for i in known if i not in keeper_set]
    if len(bought) >= 8:
        b_low, b_rest = split(bought, rating)
        if b_low and b_rest:
            check = shortfalls(rows, b_low, b_rest, skills)
            print(f"\nCheck using verified ratings only ({len(bought)} outfield players):")
            for k in top:
                if k in check:
                    print(f"  {k}: {check[k][1] - check[k][0]:+.1f} points behind "
                          f"({check[k][2]:.2f} sd)")

    if len(keepers) >= 8:
        k_low, k_rest = split(keepers, rating)
        if k_low and k_rest:
            keeper_stats = [k for k in detail if k.startswith("GK ") or k == "Reactions"]
            print(f"\nGoalkeepers, judged separately ({len(keepers)} players, "
                  "less certain):")
            table(shortfalls(rows, k_low, k_rest, keeper_stats), 3)

    print(f"\nAnswer: low-rated outfield players trail most in {', '.join(top)}.")
    print("How often each stays in the top three when players are resampled:")
    for k in top:
        print(f"  {k}: {hits[k] / DRAWS:.0%}")
    print("These are associations, not proof that training one stat raises a rating.")
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
