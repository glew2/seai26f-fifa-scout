"""Step 7: the best trade-offs between how good a player is and how young he is.

The scout wants the players for whom nobody else is both better and younger.

How it works:
  1. Load all players from fifa1000.csv. Rows with a missing or non-numeric
     OVR+ or Age- are skipped, because they cannot be compared.
  2. Two goals: OVR+ as high as possible, Age- as low as possible.
  3. A player is on the Pareto front (a "best trade-off") if no other player
     has OVR >= his and age <= his, with at least one of the two strictly
     better. This is the same test as in steps 1 and 4.
       - Players with exactly the same (OVR, age) do not dominate each other,
         so all of them are kept.
  4. The front is found with a sweep. Players are sorted by age (youngest
     first), then by OVR (best first). A player is on the front if his OVR is
     higher than the best OVR of every strictly younger player, and he has
     the top OVR within his own age. A brute-force check confirms the result.
  5. The front is printed from youngest to oldest. Each step along the list
     shows the extra OVR points gained per extra year of age.
"""
import csv
import json
import os

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"


def to_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


def load(path):
    """Return (row_number, row_dict) pairs; row numbers count data rows from 0."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        idx = 0
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            r = r + [""] * (len(header) - len(r))
            rows.append((idx, {h: to_float(r[j]) for j, h in enumerate(header)}))
            idx += 1
    return rows


def pareto_sweep(players):
    """players: list of (row, ovr, age). Return rows on the front."""
    order = sorted(players, key=lambda p: (p[2], -p[1], p[0]))
    front = []
    best_younger = float("-inf")  # best OVR among strictly younger players
    i = 0
    while i < len(order):
        j = i
        age = order[i][2]
        while j < len(order) and order[j][2] == age:
            j += 1
        group = order[i:j]
        top = group[0][1]
        if top > best_younger:
            front.extend(p for p in group if p[1] == top)
        best_younger = max(best_younger, top)
        i = j
    return front


def pareto_brute(players):
    out = set()
    for row, o, a in players:
        if not any(o2 >= o and a2 <= a and (o2 > o or a2 < a)
                   for _, o2, a2 in players):
            out.add(row)
    return out


def main():
    data = load(DATA_PATH)
    players = [(i, r[TARGET], r[AGE]) for i, r in data
               if r.get(TARGET) is not None and r.get(AGE) is not None]
    skipped = len(data) - len(players)

    print(f"Loaded {len(data)} players from {DATA_PATH}"
          + (f" ({skipped} skipped: missing OVR or age)" if skipped else ""))
    ages = [p[2] for p in players]
    ovrs = [p[1] for p in players]
    print(f"Age range {min(ages):.0f}-{max(ages):.0f}, "
          f"OVR range {min(ovrs):.0f}-{max(ovrs):.0f}\n")

    front = pareto_sweep(players)
    check = pareto_brute(players)
    assert {p[0] for p in front} == check, "Pareto sweep disagrees with brute force"

    print("Best trade-offs between rating and youth (Pareto front):")
    print("No other player is both at least as good and at least as young.\n")
    print(f"{'#':>3} {'row':>5} {'age':>4} {'OVR':>4}  trade-off vs previous step")
    prev = None
    for k, (row, o, a) in enumerate(front, 1):
        note = ""
        if prev is not None and a > prev[2]:
            gain = o - prev[1]
            years = a - prev[2]
            note = f"+{gain:.0f} OVR for +{years:.0f} yr ({gain / years:.1f}/yr)"
        elif prev is not None and a == prev[2] and o == prev[1]:
            note = "tie (same age and OVR)"
        print(f"{k:>3} {row:>5} {a:>4.0f} {o:>4.0f}  {note}")
        prev = (row, o, a)

    print(f"\n{len(front)} of {len(players)} players are on the front.")
    if front:
        y, b = front[0], front[-1]
        print(f"Youngest end: row {y[0]} (age {y[2]:.0f}, OVR {y[1]:.0f}). "
              f"Best end: row {b[0]} (age {b[2]:.0f}, OVR {b[1]:.0f}).")
    print("(Everyone else is beaten on both counts by someone on this list.)")

    print(json.dumps({"front": [p[0] for p in front]}))


if __name__ == "__main__":
    main()
