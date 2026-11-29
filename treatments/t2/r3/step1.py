"""Step 1: find unusually good young players.

Strategy:
  1. Estimate each player's quality from the free columns (no oracle cost).
     Outfield players use the mean of the six face stats, PAC to PHY.
     Goalkeepers use the mean of the five GK stats.
     Each player keeps whichever of the two is higher.
  2. Spend the label budget (at most 50) on the players with the highest estimate.
  3. Rank the labelled players by a balanced score: normalised OVR plus normalised youth.
"""
import csv
import json

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean(row, cols):
    vals = [v for v in (num(row.get(c)) for c in cols) if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def load(path=DATA):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def proxy_quality(row):
    """Free estimate of overall rating: best of outfield or keeper profile."""
    return max(mean(row, FACE), mean(row, GK))


def label_top(rows, budget=BUDGET):
    """Label the players with the highest proxy quality; return {row: labels}."""
    order = sorted(range(len(rows)), key=lambda i: -proxy_quality(rows[i]))
    labels = {}
    for i in order:
        if len(labels) >= budget:
            break
        try:
            labels[i] = label(i)
        except BudgetSpent:
            break
    return labels


def rank_young_stars(labels, w_ovr=1.0, w_youth=1.0):
    """Score = normalised OVR + normalised youth (min-max over the labelled set)."""
    ovr = {i: l["OVR+"] for i, l in labels.items()}
    age = {i: l["Age-"] for i, l in labels.items()}
    lo_o, hi_o = min(ovr.values()), max(ovr.values())
    lo_a, hi_a = min(age.values()), max(age.values())

    def norm(v, lo, hi):
        return (v - lo) / (hi - lo) if hi > lo else 0.5

    score = {
        i: w_ovr * norm(ovr[i], lo_o, hi_o) + w_youth * (1 - norm(age[i], lo_a, hi_a))
        for i in labels
    }
    return sorted(labels, key=lambda i: (-score[i], -ovr[i], age[i])), score


def main():
    rows = load()
    labels = label_top(rows)
    ranked, score = rank_young_stars(labels)
    print(f"Players: {len(rows)}, labelled: {spent()}")
    print("Rank  Row   OVR   Age   Proxy  Score")
    for k, i in enumerate(ranked[:10], 1):
        l = labels[i]
        print(f"{k:>4}  {i:>4}  {l['OVR+']:>4.0f}  {l['Age-']:>4.0f}  "
              f"{proxy_quality(rows[i]):>5.1f}  {score[i]:.3f}")
    print(json.dumps({"picks": ranked[:10]}))


if __name__ == "__main__":
    main()
