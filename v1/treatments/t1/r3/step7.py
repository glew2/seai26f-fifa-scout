"""Step 7: The best trade-offs between how good a player is and how young he is.

Approach:
  1. Load fifa1000.csv. Row numbers count data rows from 0.
  2. Two goals: high overall rating (OVR+) and low age (Age-).
  3. A player is on the "best trade-off list" (the Pareto front) when no
     other player beats him on one goal without being worse on the other.
     Player B beats player A when B's OVR >= A's OVR, B's age <= A's age,
     and B is strictly better on at least one of the two.
  4. Players who tie exactly on both age and OVR do not beat each other.
     So all of them are kept on the list.
  5. Fast sweep: go from youngest to oldest. At each age, keep the players
     with the top OVR for that age. Keep them only if that OVR is higher than
     every younger player's OVR.
  6. Print the front from youngest to oldest, along with the extra OVR each
     extra year of age buys you.
"""
import csv
import json
import os

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
SHOW = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            row = {}
            for k, v in r.items():
                if k is None or v is None:
                    continue
                try:
                    row[k.strip()] = float(v.strip())
                except ValueError:
                    pass
            rows.append(row)
    return rows


def pareto_front(idx, ages, ovrs):
    """Return the indices that no other player dominates (max OVR, min age)."""
    by_age = {}
    for i in idx:
        by_age.setdefault(ages[i], []).append(i)
    front = []
    best_younger = float("-inf")
    for a in sorted(by_age):
        group = by_age[a]
        top = max(ovrs[i] for i in group)
        if top > best_younger:
            front.extend(sorted(i for i in group if ovrs[i] == top))
            best_younger = top
    return front


def dominated_check(front, idx, ages, ovrs):
    """Brute-force check that nobody dominates a front member."""
    for i in front:
        for j in idx:
            if (ovrs[j] >= ovrs[i] and ages[j] <= ages[i]
                    and (ovrs[j] > ovrs[i] or ages[j] < ages[i])):
                return False
    return True


def main():
    rows = load(DATA)
    n = len(rows)
    idx = [i for i in range(n)
           if rows[i].get(TARGET) is not None and rows[i].get(AGE) is not None]
    ages = {i: rows[i][AGE] for i in idx}
    ovrs = {i: rows[i][TARGET] for i in idx}
    print(f"Loaded {n} players from {DATA} ({len(idx)} with age and OVR)")

    front = pareto_front(idx, ages, ovrs)
    ok = dominated_check(front, idx, ages, ovrs)

    print("\nBest trade-offs between rating and youth (youngest first):")
    print("Nobody in the data is both at least as young and at least as good as")
    print("these players while being strictly better on one of the two.\n")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'+OVR vs prev':>13} "
          + " ".join(f"{c:>4}" for c in SHOW))
    prev = None
    for i in front:
        gain = ""
        if prev is not None and ovrs[i] != ovrs[prev]:
            yrs = ages[i] - ages[prev]
            gain = f"+{ovrs[i] - ovrs[prev]:.0f} / {yrs:.0f}y"
        print(f"{i:>5} {int(ages[i]):>4} {int(ovrs[i]):>4} {gain:>13} "
              + " ".join(f"{int(rows[i].get(c, 0)):>4}" for c in SHOW))
        prev = i

    print(f"\nPlayers on the trade-off list: {len(front)} of {len(idx)}")
    if front:
        y, o = front[0], front[-1]
        print(f"Youngest end: age {int(ages[y])} with OVR {int(ovrs[y])}; "
              f"best-rated end: OVR {int(ovrs[o])} at age {int(ages[o])}.")
    print(f"Check (no front player is beaten by anyone): {'passed' if ok else 'FAILED'}")
    print("'+OVR vs prev' = extra rating gained by accepting an older player.")

    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
