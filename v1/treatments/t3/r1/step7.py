"""Step 7: The best trade-offs between how good a player is and how young he is.

Approach:
  1. Load the 1,000 players. Rows missing OVR+ or Age- cannot be compared
     and are left out.
  2. The two goals pull against each other: higher OVR+ is better, lower
     Age- is better.
  3. A player is "dominated" if some other player is at least as good on
     both goals and strictly better on at least one. Such a player is never
     the best choice: the other player is as good and as young or younger.
  4. The best trade-off list (the Pareto front) is every player who is not
     dominated. Players tied on both OVR and age are all kept, because
     neither one beats the other.
  5. The front is printed from youngest to oldest. Along it, each step up in
     age buys a higher rating. The table also shows how many rating points
     each extra year buys. For context, the next few "layers" are listed
     (the front found after removing the layers above).
"""
import csv
import json
import os

import numpy as np

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
EXTRA_LAYERS = 3


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        v = float(x)
    except ValueError:
        return np.nan
    return v if np.isfinite(v) else np.nan


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if r and any(c.strip() for c in r):
                vals = [to_float(x) for x in r] + [np.nan] * max(0, len(header) - len(r))
                rows.append(vals[:len(header)])
    return header, np.array(rows, dtype=float)


def pareto_mask(ovr, age):
    """True for players no one else dominates (max OVR, min age)."""
    n = len(ovr)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        better_eq = (ovr >= ovr[i]) & (age <= age[i])
        strict = (ovr > ovr[i]) | (age < age[i])
        if np.any(better_eq & strict):
            keep[i] = False
    return keep


def main():
    header, D = load(DATA)
    col = {h: i for i, h in enumerate(header)}
    ovr_all = D[:, col[TARGET]]
    age_all = D[:, col[AGE]]
    valid = ~np.isnan(ovr_all) & ~np.isnan(age_all)
    rows = np.where(valid)[0]
    ovr, age = ovr_all[valid], age_all[valid]

    print(f"Loaded {D.shape[0]} players from {DATA} ({len(rows)} with both OVR and age)")
    print(f"Ages {age.min():.0f}-{age.max():.0f}, OVR {ovr.min():.0f}-{ovr.max():.0f}")
    print()

    front_local = np.where(pareto_mask(ovr, age))[0]
    order = sorted(front_local, key=lambda i: (age[i], -ovr[i], rows[i]))
    front = [int(rows[i]) for i in order]

    print("Best trade-offs between rating and youth (no other player is both "
          "at least as good and at least as young):")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'+OVR vs previous':>17} {'pts per extra year':>19}")
    prev = None
    for i in order:
        if prev is None or age[i] == age[prev]:
            gain, rate = "", ""
        else:
            g = ovr[i] - ovr[prev]
            gain = f"{g:+.0f}"
            rate = f"{g / (age[i] - age[prev]):.2f}"
        print(f"{int(rows[i]):>5} {int(age[i]):>4} {int(ovr[i]):>4} {gain:>17} {rate:>19}")
        prev = i
    print()
    print(f"{len(front)} players are on the best trade-off list out of {len(rows)}.")
    youngest, best = order[0], order[-1]
    print(f"Youngest end: row {int(rows[youngest])}, age {int(age[youngest])}, OVR {int(ovr[youngest])}. "
          f"Best-rated end: row {int(rows[best])}, age {int(age[best])}, OVR {int(ovr[best])}.")
    print()

    # Context: next layers (fronts found after peeling off the earlier ones).
    remaining = np.ones(len(rows), dtype=bool)
    remaining[front_local] = False
    print(f"Next {EXTRA_LAYERS} layers (near-misses, for a wider shortlist):")
    for layer in range(2, 2 + EXTRA_LAYERS):
        idx = np.where(remaining)[0]
        if idx.size == 0:
            break
        m = pareto_mask(ovr[idx], age[idx])
        lay = sorted(idx[m], key=lambda i: (age[i], -ovr[i], rows[i]))
        desc = ", ".join(f"row {int(rows[i])} ({int(age[i])}y, {int(ovr[i])})" for i in lay)
        print(f"  layer {layer}: {desc}")
        remaining[idx[m]] = False
    print()

    print("Answer: these players offer the best balance of rating and youth; "
          "to get a better rating you must accept an older player, and vice versa.")
    print()
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
