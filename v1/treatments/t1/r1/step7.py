"""Step 7: the best trade-offs between how good a player is and how young he is.

Method (standard library only, same Pareto idea as steps 1 and 4):
  * Two goals: OVR+ (higher is better) and Age- (younger is better).
  * A player is on the trade-off list (the Pareto front) when no other player
    is both at least as young and at least as good, and strictly better in
    at least one of the two. Players with identical age and OVR are both kept.
  * Each front player is the best available OVR for his age, and to get a
    higher OVR the scout must accept an older player. The table shows how
    many OVR points each extra year of age buys.
  * Rows with a missing OVR+ or Age- cannot be judged and are left out.
    Row numbers count data rows from 0, as in the earlier steps.
"""
import csv
import json
import math
import os

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"


def to_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            vals = [to_float(c.strip()) for c in r]
            vals += [None] * (len(header) - len(vals))
            rows.append(vals[:len(header)])
    return header, rows


def pareto_front(players):
    """players: list of (row, age, ovr). Returns the front, youngest first."""
    by_age = {}
    for row, a, o in players:
        by_age.setdefault(a, []).append((row, a, o))
    front = []
    best_younger = None  # highest OVR among strictly younger players
    for a in sorted(by_age):
        group = by_age[a]
        top = max(o for _, _, o in group)
        if best_younger is None or top > best_younger:
            front.extend(sorted((p for p in group if p[2] == top),
                                key=lambda p: p[0]))
            best_younger = top
    return front


def is_dominated(a, o, players):
    for _, b, q in players:
        if b <= a and q >= o and (b < a or q > o):
            return True
    return False


def main():
    header, rows = load(DATA)
    idx = {h: j for j, h in enumerate(header)}
    io, ia = idx[TARGET], idx[AGE]
    players = [(i, r[ia], r[io]) for i, r in enumerate(rows)
               if r[io] is not None and r[ia] is not None]

    print(f"Loaded {len(rows)} players from {DATA} "
          f"({len(players)} with both OVR and age)")
    print("Best trade-off list: no other player is both at least as young and "
          "at least as good (one of them strictly).\n")

    front = pareto_front(players)

    # Safety check with the direct definition.
    for _, a, o in front:
        assert not is_dominated(a, o, players)

    print(f"{'#':>3} {'row':>5} {'age':>5} {'OVR':>5} {'+OVR':>6} {'+years':>7}"
          f" {'OVR/year':>9}")
    prev = None
    for k, (i, a, o) in enumerate(front, 1):
        if prev is None or prev[2] == o:
            gain = yrs = rate = ""
        else:
            g = o - prev[2]
            y = a - prev[1]
            gain = f"{g:+.0f}"
            yrs = f"{y:+.0f}"
            rate = f"{g / y:.1f}" if y else ""
        print(f"{k:>3} {i:>5} {a:>5.0f} {o:>5.0f} {gain:>6} {yrs:>7} {rate:>9}")
        prev = (i, a, o)

    if front:
        y0, yN = front[0], front[-1]
        print(f"\n{len(front)} players on the front, from the youngest "
              f"(age {y0[1]:.0f}, OVR {y0[2]:.0f}) to the best "
              f"(age {yN[1]:.0f}, OVR {yN[2]:.0f}).")
        print("Every other player is beaten by someone on this list who is "
              "at least as young and at least as good.")
    print()
    print(json.dumps({"front": [p[0] for p in front]}))


if __name__ == "__main__":
    main()
