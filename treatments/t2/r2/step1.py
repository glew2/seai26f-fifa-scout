"""Step 1: find unusually good young players.

Plan:
1. Rank all 1,000 players by a free proxy for quality: the mean of the six
   face stats (PAC..PHY), which also hold GK stats for keepers, plus Reactions.
2. Buy labels (OVR+, Age-) for the top 50 by that proxy.
3. Among the labelled players, score = z(OVR) - z(Age), so a player scores
   high for being both very good and young. Return the 10 best.
"""
import csv
import json
import os
import statistics

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


def load_rows(path=DATA):
    """Return the free (non-goal) columns of every player, as floats."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if k.endswith("+") or k.endswith("-"):
                continue
            try:
                d[k] = float(v)
            except (TypeError, ValueError):
                d[k] = 0.0
        out.append(d)
    return out


def proxy(row):
    """Free estimate of quality: face-stat mean blended with Reactions."""
    face = statistics.mean(row[c] for c in FACE)
    return 0.7 * face + 0.3 * row.get("Reactions", face)


def label_top(rows, budget=BUDGET):
    """Label the most promising players by proxy. Returns {row: labels}."""
    order = sorted(range(len(rows)), key=lambda i: -proxy(rows[i]))
    labels = {}
    for i in order:
        if len(labels) >= budget:
            break
        try:
            labels[i] = label(i)
        except BudgetSpent:
            break
    return labels


def zscores(vals):
    mu = statistics.mean(vals)
    sd = statistics.pstdev(vals) or 1.0
    return [(v - mu) / sd for v in vals]


def rank_young_stars(labels, k=10):
    """Rank labelled players: high OVR and low Age."""
    ids = list(labels)
    zo = zscores([labels[i]["OVR+"] for i in ids])
    za = zscores([labels[i]["Age-"] for i in ids])
    score = {i: zo[n] - za[n] for n, i in enumerate(ids)}
    return sorted(ids, key=lambda i: -score[i])[:k], score


def main():
    rows = load_rows()
    labels = label_top(rows)
    picks, score = rank_young_stars(labels)
    print(f"Players: {len(rows)}, labelled: {spent()}")
    print("Rank  Row   OVR  Age  Score")
    for n, i in enumerate(picks, 1):
        lab = labels[i]
        print(f"{n:>4}  {i:>4}  {lab['OVR+']:>4.0f} {lab['Age-']:>4.0f}  {score[i]:+.2f}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
