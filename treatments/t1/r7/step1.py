"""Step 1: find unusually good young players with at most 50 bought labels.

"Unusually good and young" is scored as OVR - AGE_WEIGHT * Age, so one year
younger is worth AGE_WEIGHT rating points. Ridge regression models trained on
the bought labels decide whom to label next. The final picks come only from
labelled players, so their OVR and age are facts rather than predictions.
"""
import csv
import json
import random
import statistics

from oracle import label, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
START = 20          # random labels used to get the models going
BATCH = 5           # labels bought between model refits
MODELS = 30         # bootstrap models, used to estimate uncertainty
AGE_WEIGHT = 1.5
RIDGE = 3.0
EXPLORE = 1.0       # bonus per standard deviation of model disagreement


def load_features():
    with open(DATA, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    names = [n for n in rows[0] if not n.endswith(("+", "-"))]
    columns = []
    for name in names:
        raw = []
        for row in rows:
            try:
                raw.append(float(row[name]))
            except ValueError:
                raw.append(None)
        known = [v for v in raw if v is not None]
        mean = statistics.fmean(known)
        sd = statistics.pstdev(known) or 1.0
        columns.append([0.0 if v is None else (v - mean) / sd for v in raw])
    return [list(values) for values in zip(*columns)]


def solve(a, b):
    """Solve a x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [a[i] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(c + 1, n):
            factor = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= factor * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        tail = sum(m[r][k] * x[k] for k in range(r + 1, n))
        x[r] = (m[r][n] - tail) / m[r][r]
    return x


def fit_ridge(xs, ys):
    d = len(xs[0])
    x_mean = [statistics.fmean(col) for col in zip(*xs)]
    y_mean = statistics.fmean(ys)
    centred = [[v - m for v, m in zip(x, x_mean)] for x in xs]
    cols = list(zip(*centred))
    a = [[sum(p * q for p, q in zip(cols[i], cols[j])) + (RIDGE if i == j else 0.0)
          for j in range(d)] for i in range(d)]
    b = [sum(p * (y - y_mean) for p, y in zip(cols[i], ys)) for i in range(d)]
    w = solve(a, b)
    base = y_mean - sum(wi * mi for wi, mi in zip(w, x_mean))
    return lambda x: base + sum(wi * xi for wi, xi in zip(w, x))


def value(got):
    return got["OVR+"] - AGE_WEIGHT * got["Age-"]


def buy(i, known):
    try:
        known[i] = label(i)
        return True
    except BudgetSpent:
        return False


def search(features):
    rng = random.Random(1)
    known = {}
    for i in rng.sample(range(len(features)), START):
        if not buy(i, known):
            return known
    while len(known) < BUDGET:
        ids = list(known)
        models = []
        for _ in range(MODELS):
            boot = [rng.choice(ids) for _ in ids]
            models.append(fit_ridge([features[i] for i in boot],
                                    [value(known[i]) for i in boot]))
        scores = {}
        for i, x in enumerate(features):
            if i not in known:
                preds = [model(x) for model in models]
                scores[i] = statistics.fmean(preds) + EXPLORE * statistics.pstdev(preds)
        room = min(BATCH, BUDGET - len(known))
        for i in sorted(scores, key=scores.get, reverse=True)[:room]:
            if not buy(i, known):
                return known
    return known


def main():
    known = search(load_features())
    if not known:
        print("No labels could be bought, so there is nothing to rank.")
        print(json.dumps({"picks": []}))
        return

    picks = sorted(known, key=lambda i: (-value(known[i]), known[i]["Age-"], i))[:10]

    # Typical rating at each age: a straight line through the labelled players.
    ages = [g["Age-"] for g in known.values()]
    ovrs = [g["OVR+"] for g in known.values()]
    age_mean, ovr_mean = statistics.fmean(ages), statistics.fmean(ovrs)
    spread = sum((a - age_mean) ** 2 for a in ages)
    slope = (sum((a - age_mean) * (o - ovr_mean) for a, o in zip(ages, ovrs)) / spread
             if spread else 0.0)

    print(f"Labelled {len(known)} players. Score = OVR - {AGE_WEIGHT} x Age.")
    print("'vs age' = rating points above the trend of the labelled players")
    print("(a rough guide: they were chosen for promise, not at random).\n")
    print(f"{'rank':>4} {'row':>4} {'OVR':>5} {'Age':>4} {'score':>6} {'vs age':>7}")
    for rank, i in enumerate(picks, 1):
        ovr, age = known[i]["OVR+"], known[i]["Age-"]
        above = ovr - (ovr_mean + slope * (age - age_mean))
        print(f"{rank:>4} {i:>4} {ovr:>5.0f} {age:>4.0f} {value(known[i]):>6.1f} {above:>+7.1f}")
    print()
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
