"""Step 1: find unusually good young players.

Each player is compared with others of a similar age (within one year).
  z = (OVR - mean OVR of that age group) / std of that age group
"Young" means age <= 23. Players are ranked by z, then by OVR, then by lower age.
Players on the OVR-vs-age Pareto front (no one is both younger and better)
are flagged for reference.
"""
import csv
import json
import math
import os

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
YOUNG_MAX_AGE = 23
TOP_N = 10


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r:
                continue
            rows.append([float(x) for x in r])
    return header, rows


def age_baseline(ages, ovrs, window=1.0):
    """For each player, find the mean and std of OVR among players of similar age."""
    out = []
    for a in ages:
        peers = [o for b, o in zip(ages, ovrs) if abs(b - a) <= window]
        w = window
        while len(peers) < 15 and w < 10:  # widen the window for sparse ages
            w += 1
            peers = [o for b, o in zip(ages, ovrs) if abs(b - a) <= w]
        m = sum(peers) / len(peers)
        var = sum((p - m) ** 2 for p in peers) / max(1, len(peers) - 1)
        out.append((m, math.sqrt(var) or 1.0))
    return out


def pareto_front(ages, ovrs):
    front = set()
    n = len(ages)
    for i in range(n):
        dominated = False
        for j in range(n):
            if j != i and ages[j] <= ages[i] and ovrs[j] >= ovrs[i] and (
                ages[j] < ages[i] or ovrs[j] > ovrs[i]
            ):
                dominated = True
                break
        if not dominated:
            front.add(i)
    return front


def main():
    header, rows = load(DATA)
    io = header.index("OVR+")
    ia = header.index("Age-")
    ovrs = [r[io] for r in rows]
    ages = [r[ia] for r in rows]

    base = age_baseline(ages, ovrs)
    z = [(o - m) / s for o, (m, s) in zip(ovrs, base)]
    front = pareto_front(ages, ovrs)

    limit = YOUNG_MAX_AGE
    young = [i for i in range(len(rows)) if ages[i] <= limit]
    while len(young) < TOP_N and limit < 100:
        limit += 1
        young = [i for i in range(len(rows)) if ages[i] <= limit]

    ranked = sorted(young, key=lambda i: (-z[i], -ovrs[i], ages[i], i))
    picks = ranked[:TOP_N]

    print(f"Loaded {len(rows)} players from {DATA}")
    print(f"Young = age <= {limit}: {len(young)} players")
    print("Score = how many std devs above the mean OVR for players of the same age\n")
    print(f"{'rank':>4} {'row':>5} {'age':>5} {'OVR':>5} {'age-avg':>8} {'z':>6}  pareto")
    for k, i in enumerate(picks, 1):
        print(f"{k:>4} {i:>5} {ages[i]:>5.0f} {ovrs[i]:>5.0f} {base[i][0]:>8.1f} "
              f"{z[i]:>6.2f}  {'yes' if i in front else ''}")
    print()
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
