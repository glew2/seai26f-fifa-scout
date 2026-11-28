"""Step 1: find unusually good young players.

Labels (OVR+, Age-) are hidden behind a 50-player oracle budget, so we:
  1. estimate overall quality from the free columns (outfield or keeper stats),
     with a small bonus for pace, since young players tend to be quick,
  2. label the 50 most promising players,
  3. rank them by Pareto dominance on (OVR+ high, Age- low), breaking ties
     within a front by OVR - Age.
"""
import csv
import json
import os

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v)
            except (TypeError, ValueError):
                d[k] = None
        out.append(d)
    return out


def proxy(r):
    """Cheap estimate of how good (and likely young) a player is."""
    field = sorted(r[c] for c in MAIN)[-4:]          # best 4 of the 6 face stats
    est = max(sum(field) / 4, sum(r[c] for c in GK) / len(GK))
    pace = (r["Acceleration"] + r["Sprint Speed"]) / 2
    return est + 0.15 * pace + 0.5 * r["Reactions"] / 10


def label_candidates(rows, budget=BUDGET):
    order = sorted(range(len(rows)), key=lambda i: -proxy(rows[i]))
    labelled = {}
    for i in order:
        if spent() >= budget:
            break
        try:
            labelled[i] = label(i)
        except BudgetSpent:
            break
    return labelled


def rank(labelled):
    ids = list(labelled)

    def dominated_by(a, b):
        A, B = labelled[a], labelled[b]
        return (B["OVR+"] >= A["OVR+"] and B["Age-"] <= A["Age-"]
                and (B["OVR+"] > A["OVR+"] or B["Age-"] < A["Age-"]))

    fronts, left = [], set(ids)
    while left:
        front = [a for a in left if not any(dominated_by(a, b) for b in left if b != a)]
        fronts.append(front)
        left -= set(front)
    result = []
    for front in fronts:
        result += sorted(front, key=lambda i: -(labelled[i]["OVR+"] - labelled[i]["Age-"]))
    return result


def main():
    rows = load()
    labelled = label_candidates(rows)
    ranked = rank(labelled)
    picks = ranked[:10]
    print(f"Labelled {spent()} players; top 10 unusually good young players:")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5}")
    for n, i in enumerate(picks, 1):
        print(f"{n:>4} {i:>5} {labelled[i]['OVR+']:>6.1f} {labelled[i]['Age-']:>5.1f}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
