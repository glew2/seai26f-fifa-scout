"""Step 1: find unusually good young players (high OVR+, low Age-) with at most 50 labels."""
import csv, json, os
from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
GOALS = ("OVR+", "Age-")
BUDGET = 50
SEED_N = 20
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
AGE_HINTS = ["Acceleration", "Sprint Speed", "Agility", "Balance", "Stamina",
             "Reactions", "Composure", "Strength", "Skill moves"]


def num(v):
    try:
        return float(v)
    except ValueError:
        return 0.0


def load(path=PATH):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [{k: num(v) for k, v in r.items() if k not in GOALS} for r in rows]


def proxy(r):
    """Free guess of overall rating: best of outfield face stats or keeper stats."""
    top = sorted((r[c] for c in MAIN), reverse=True)[:4]
    return max(sum(top) / 4, sum(r[c] for c in GK) / len(GK))


def features(r):
    return [1.0, proxy(r)] + [r[c] for c in AGE_HINTS]


def ridge(X, y, lam=1.0):
    """Least squares via normal equations + Gaussian elimination (stdlib only)."""
    n = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) + (lam if i == j and i else 0) for j in range(n)]
         for i in range(n)]
    b = [sum(x[i] * t for x, t in zip(X, y)) for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda k: abs(A[k][c]))
        A[c], A[p], b[c], b[p] = A[p], A[c], b[p], b[c]
        if abs(A[c][c]) < 1e-12:
            continue
        for k in range(n):
            if k != c:
                f = A[k][c] / A[c][c]
                A[k] = [a - f * d for a, d in zip(A[k], A[c])]
                b[k] -= f * b[c]
    return [b[i] / A[i][i] if abs(A[i][i]) > 1e-12 else 0.0 for i in range(n)]


def zs(vals):
    m = sum(vals) / len(vals)
    s = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
    return [(v - m) / s for v in vals]


def find_young_stars(rows, k=10, budget=BUDGET):
    labels = {}

    def buy(i):
        if i not in labels:
            try:
                labels[i] = label(i)
            except BudgetSpent:
                return False
        return True

    # Stage 1: label the strongest-looking players by free stats.
    order = sorted(range(len(rows)), key=lambda i: -proxy(rows[i]))
    for i in order[:SEED_N]:
        buy(i)

    # Stage 2: learn OVR and Age from free columns, label best predicted trade-off.
    X = [features(rows[i]) for i in labels]
    wo = ridge(X, [labels[i]["OVR+"] for i in labels])
    wa = ridge(X, [labels[i]["Age-"] for i in labels])
    dot = lambda w, x: sum(a * b for a, b in zip(w, x))
    po = [dot(wo, features(r)) for r in rows]
    pa = [dot(wa, features(r)) for r in rows]
    zo, za = zs(po), zs(pa)
    pred = sorted(range(len(rows)), key=lambda i: -(zo[i] - 0.7 * za[i]))
    for i in pred:
        if len(labels) >= budget or not buy(i):
            break

    # Rank labelled players: Pareto layers on (high OVR, low Age), then combined z-score.
    ids = list(labels)
    o = zs([labels[i]["OVR+"] for i in ids])
    a = zs([labels[i]["Age-"] for i in ids])
    score = {i: o[n] - 0.7 * a[n] for n, i in enumerate(ids)}
    layer, rest, d = {}, set(ids), 0
    while rest:
        front = {i for i in rest if not any(
            labels[j]["OVR+"] >= labels[i]["OVR+"] and labels[j]["Age-"] <= labels[i]["Age-"]
            and labels[j] != labels[i] for j in rest)}
        for i in front:
            layer[i] = d
        rest -= front
        d += 1
    ranked = sorted(ids, key=lambda i: (layer[i], -score[i]))
    return ranked[:k], labels


if __name__ == "__main__":
    rows = load()
    picks, labels = find_young_stars(rows)
    print(f"Labelled {spent()} players. Top young talents:")
    print(f"{'row':>5} {'OVR':>5} {'Age':>5}")
    for i in picks:
        print(f"{i:>5} {labels[i]['OVR+']:>5.0f} {labels[i]['Age-']:>5.0f}")
    print(json.dumps({"picks": picks}))
