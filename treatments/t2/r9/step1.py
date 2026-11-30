"""Step 1: find unusually good young players while labelling at most 50 rows."""
import csv
import json
import os
import statistics

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                r[k] = None
    return rows


def ovr_proxy(r):
    """Cheap OVR guess from free columns: best of outfield or goalkeeper skill."""
    face = sorted((r[c] for c in FACE), reverse=True)
    outfield = statistics.mean(face[:4])
    keeper = statistics.mean(r[c] for c in GK)
    return max(outfield, keeper)


def youth_hint(r):
    """Young players tend to be quick but less composed; a weak free age hint."""
    return (r["Acceleration"] + r["Sprint Speed"]) / 2 - r["Composure"] / 2


def choose(rows, budget=BUDGET):
    score = lambda i: ovr_proxy(rows[i]) + 0.15 * youth_hint(rows[i])
    return sorted(range(len(rows)), key=score, reverse=True)[:budget]


def buy(ids):
    got = {}
    for i in ids:
        if spent() >= BUDGET and i not in got:
            break
        try:
            got[i] = label(i)
        except BudgetSpent:
            break
    return got


def rank(labels):
    """Unusually good AND young: z(OVR) minus z(Age) among labelled players."""
    ovr = [v["OVR+"] for v in labels.values()]
    age = [v["Age-"] for v in labels.values()]
    mo, so = statistics.mean(ovr), statistics.pstdev(ovr) or 1
    ma, sa = statistics.mean(age), statistics.pstdev(age) or 1
    score = {i: (v["OVR+"] - mo) / so - (v["Age-"] - ma) / sa
             for i, v in labels.items()}
    return sorted(score, key=score.get, reverse=True), score


def main():
    rows = load()
    labels = buy(choose(rows))
    order, score = rank(labels)
    print(f"Loaded {len(rows)} players; labelled {spent()} candidates.")
    print("Top unusually good young players:")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}")
    for i in order[:10]:
        v = labels[i]
        print(f"{i:>5} {v['OVR+']:>6.1f} {v['Age-']:>5.1f} {score[i]:>7.2f}")
    print(json.dumps({"picks": order[:10]}))


if __name__ == "__main__":
    main()
