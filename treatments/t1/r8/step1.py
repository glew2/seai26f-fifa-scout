"""Step 1: "Find me unusually good young players".

Rating (OVR+) and age (Age-) must be bought, at most 50 players per run.
1. Label a diverse starting set, chosen from the free columns only.
2. Fit ridge regressions that predict rating and age from the free columns.
3. Repeatedly buy the most promising unlabelled players and refit.
4. Report the 10 best players among those actually labelled (verified values).

"Unusually good young" means close to the ideal of top rating and youngest age,
with both goals weighted equally after scaling to 0..1.
"""
import csv
import json
import math
import random

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
START = 20
BATCH = 5
TOP = 10


def load(path):
    """Return the standardised free columns, one list per player."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    names = [c for c in rows[0] if not c.strip().endswith(("+", "-"))]
    columns = []
    for name in names:
        values = []
        for row in rows:
            try:
                values.append(float(row[name]))
            except (TypeError, ValueError):
                values.append(None)
        known = [v for v in values if v is not None]
        mean = sum(known) / len(known) if known else 0.0
        values = [mean if v is None else v for v in values]
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)) or 1.0
        columns.append([(v - mean) / sd for v in values])
    return [list(x) for x in zip(*columns)]


def distance(a, b):
    return sum((p - q) ** 2 for p, q in zip(a, b))


def diverse_start(X, n, rng):
    """k-means++ style sampling: spread the first labels over player types."""
    chosen = [rng.randrange(len(X))]
    nearest = [distance(x, X[chosen[0]]) for x in X]
    while len(chosen) < min(n, len(X)):
        if sum(nearest) > 0:
            i = rng.choices(range(len(X)), weights=nearest)[0]
        else:
            i = rng.choice([j for j in range(len(X)) if j not in chosen])
        if i in chosen:
            continue
        chosen.append(i)
        nearest = [min(d, distance(x, X[i])) for d, x in zip(nearest, X)]
    return chosen


def solve(A, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [v] for row, v in zip(A, b)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(c + 1, n):
            factor = M[r][c] / M[c][c]
            for k in range(c, n + 1):
                M[r][k] -= factor * M[c][k]
    out = [0.0] * n
    for r in range(n - 1, -1, -1):
        rest = sum(M[r][k] * out[k] for k in range(r + 1, n))
        out[r] = (M[r][n] - rest) / M[r][r]
    return out


def ridge(X, known, goal, penalty=5.0):
    """Fit on the labelled rows and return predictions for every row."""
    ids = list(known)
    width = len(X[0])
    centre = [sum(X[i][j] for i in ids) / len(ids) for j in range(width)]
    mean_y = sum(known[i][goal] for i in ids) / len(ids)
    Z = [[X[i][j] - centre[j] for j in range(width)] for i in ids]
    y = [known[i][goal] - mean_y for i in ids]
    cols = list(zip(*Z))
    A = [[sum(p * q for p, q in zip(cols[j], cols[k])) + (penalty if j == k else 0.0)
          for k in range(width)] for j in range(width)]
    b = [sum(p * q for p, q in zip(cols[j], y)) for j in range(width)]
    w = solve(A, b)
    return [mean_y + sum(wj * (xj - cj) for wj, xj, cj in zip(w, x, centre))
            for x in X]


def scorer(known):
    """Score in 0..1 (higher is better), scaled by the labelled ranges."""
    ovrs = [v["OVR+"] for v in known.values()]
    ages = [v["Age-"] for v in known.values()]
    lo_o, span_o = min(ovrs), (max(ovrs) - min(ovrs)) or 1.0
    lo_a, span_a = min(ages), (max(ages) - min(ages)) or 1.0

    def score(ovr, age):
        miss_ovr = 1 - (ovr - lo_o) / span_o
        miss_age = (age - lo_a) / span_a
        return 1 - math.sqrt((miss_ovr ** 2 + miss_age ** 2) / 2)

    return score


def buy(i, known):
    try:
        known[i] = label(i)
        return True
    except BudgetSpent:
        return False


def search(X):
    rng = random.Random(1)
    known = {}
    for i in diverse_start(X, START, rng):
        if not buy(i, known):
            return known
    while len(known) < min(BUDGET, len(X)) and spent() < BUDGET:
        pred_o = ridge(X, known, "OVR+")
        pred_a = ridge(X, known, "Age-")
        score = scorer(known)
        pool = [i for i in range(len(X)) if i not in known]
        # Distance to the closest labelled player: a cheap measure of uncertainty.
        novelty = {i: math.sqrt(min(distance(X[i], X[k]) for k in known)) for i in pool}
        biggest = max(novelty.values()) or 1.0
        pool.sort(key=lambda i: score(pred_o[i], pred_a[i]) + 0.1 * novelty[i] / biggest,
                  reverse=True)
        for i in pool[:min(BATCH, BUDGET - spent())]:
            if not buy(i, known):
                return known
    return known


def main():
    X = load(DATA)
    known = search(X)
    if not known:
        raise SystemExit("No labels available: the label budget is already spent.")
    score = scorer(known)
    ranked = sorted(known, key=lambda i: score(known[i]["OVR+"], known[i]["Age-"]),
                    reverse=True)
    picks = ranked[:TOP]

    print("Unusually good young players (high rating and low age, equal weight)")
    print(f"Labelled {len(known)} of {len(X)} players; values below are verified.")
    print("This is the best of those checked, not proof of the best in the file.\n")
    print(f"{'rank':>4} {'row':>5} {'OVR':>5} {'age':>5} {'score':>6}")
    for rank, i in enumerate(picks, 1):
        ovr, age = known[i]["OVR+"], known[i]["Age-"]
        print(f"{rank:>4} {i:>5} {ovr:>5.0f} {age:>5.0f} {score(ovr, age):>6.3f}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
