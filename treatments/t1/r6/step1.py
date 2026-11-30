"""Step 1: find unusually good young players.

"Unusually good" means an OVR well above what is typical for the player's age.
"Young" means age <= YOUNG_AGE.

1. Label a random sample to learn the typical OVR at each age.
2. Fit ridge models that predict OVR and age from the free columns, and spend
   the remaining labels on the most promising players.
3. Rank only players whose true OVR and age were bought.
"""
import csv
import json
import math
import random

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
N_RANDOM = 22
BATCH = 4
YOUNG_AGE = 23
SEED = 1


def number(text):
    try:
        return float(text)
    except ValueError:
        return 0.0


def load():
    with open(DATA, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    names = [n for n in rows[0] if not n.endswith(("+", "-"))]
    return names, [{n: number(r[n]) for n in names} for r in rows]


def features(names, players):
    """Standardized free columns plus a few summaries of overall skill."""
    raw = []
    for p in players:
        values = [p[n] for n in names]
        skills = sorted((p[n] for n in names
                         if n not in ("Weak foot", "Skill moves")), reverse=True)
        gk = [p[n] for n in names if n.startswith("GK ")]
        extra = [sum(skills[:5]) / 5, sum(skills[:12]) / 12,
                 sum(skills) / len(skills), sum(gk) / max(1, len(gk))]
        raw.append(values + extra)
    cols = []
    for col in zip(*raw):
        mean = sum(col) / len(col)
        sd = math.sqrt(sum((v - mean) ** 2 for v in col) / len(col)) or 1.0
        cols.append([(v - mean) / sd for v in col])
    return [list(r) for r in zip(*cols)]


def solve(a, b):
    n = len(b)
    m = [row + [v] for row, v in zip(a, b)]
    for c in range(n):
        pivot = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[pivot] = m[pivot], m[c]
        for r in range(c + 1, n):
            factor = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= factor * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def ridge(X, y, ids, penalty):
    """Fit on the labelled ids and return predictions for every player."""
    d = len(X[0])
    x_mean = [sum(X[i][j] for i in ids) / len(ids) for j in range(d)]
    y_mean = sum(y) / len(y)
    Z = [[X[i][j] - x_mean[j] for j in range(d)] for i in ids]
    A = [[sum(z[j] * z[k] for z in Z) + (penalty if j == k else 0.0)
          for k in range(d)] for j in range(d)]
    b = [sum(z[j] * (v - y_mean) for z, v in zip(Z, y)) for j in range(d)]
    w = solve(A, b)
    return [y_mean + sum(wj * (x[j] - x_mean[j]) for j, wj in enumerate(w))
            for x in X]


def age_trend(labels, ids):
    """Least-squares line: typical OVR as a function of age."""
    ages = [labels[i]["Age-"] for i in ids]
    ovrs = [labels[i]["OVR+"] for i in ids]
    ma, mo = sum(ages) / len(ages), sum(ovrs) / len(ovrs)
    var = sum((a - ma) ** 2 for a in ages)
    slope = sum((a - ma) * (o - mo) for a, o in zip(ages, ovrs)) / var if var else 0.0
    return lambda age: mo + slope * (age - ma)


def buy(i, labels):
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


def main():
    names, players = load()
    X = features(names, players)
    n = len(players)
    labels = {}

    sample = random.Random(SEED).sample(range(n), N_RANDOM)
    for i in sample:
        if not buy(i, labels):
            break
    base = [i for i in sample if i in labels]
    if not base:
        raise SystemExit("No labels available.")
    expected = age_trend(labels, base)

    open_budget = True
    while open_budget and len(labels) < BUDGET:
        ids = list(labels)
        ovr = ridge(X, [labels[i]["OVR+"] for i in ids], ids, 8.0)
        age = ridge(X, [labels[i]["Age-"] for i in ids], ids, 15.0)

        def promise(i):
            guess = max(17.0, age[i])
            return ovr[i] - expected(guess) - 1.5 * max(0.0, guess - YOUNG_AGE + 1)

        ranked = sorted((i for i in range(n) if i not in labels),
                        key=promise, reverse=True)
        for i in ranked[:min(BATCH, BUDGET - len(labels))]:
            if not buy(i, labels):
                open_budget = False
                break

    def surplus(i):
        return labels[i]["OVR+"] - expected(labels[i]["Age-"])

    def order(i):
        # Young players first (by surplus); others only fill any empty places.
        over = max(0.0, labels[i]["Age-"] - YOUNG_AGE)
        return (over == 0, surplus(i) - 3.0 * over)

    picks = sorted(labels, key=order, reverse=True)[:10]

    print(f"Labelled {spent()} of {n} players.")
    print(f"Young = age {YOUNG_AGE} or less. 'Above age norm' = OVR minus the "
          f"typical OVR at that age (line fitted on {len(base)} random players).")
    print(f"{'rank':>4} {'row':>4} {'OVR':>4} {'age':>4} {'above age norm':>15}")
    for rank, i in enumerate(picks, 1):
        note = "" if labels[i]["Age-"] <= YOUNG_AGE else "  (over age limit)"
        print(f"{rank:>4} {i:>4} {labels[i]['OVR+']:>4.0f} "
              f"{labels[i]['Age-']:>4.0f} {surplus(i):>+15.1f}{note}")
    print("These are the best among the players labelled, not a proof of the "
          "best in the whole file.")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
