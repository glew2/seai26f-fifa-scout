"""Step 1: find unusually good young players with at most 50 oracle labels."""
import csv
import json
import os

from oracle import label, spent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
STAGE1 = 20
RIDGE = 1.0


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    data = [{h: num(v) for h, v in zip(head, r)} for r in rows[1:]]
    return head, data


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else 0.0


def features(r):
    out = [mean([r[c] for c in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY")])]
    out.append(max(r[c] or 0 for c in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY")))
    out.append(mean([r[c] for c in ("GK Diving", "GK Handling", "GK Kicking",
                                    "GK Positioning", "GK Reflexes")]))
    out.append(r["Reactions"] or 0)
    out.append(r["Composure"] or 0)
    out.append(mean([r["Acceleration"], r["Sprint Speed"], r["Agility"]]))
    out.append(r["Stamina"] or 0)
    out.append(r["Strength"] or 0)
    out.append(r["Skill moves"] or 0)
    return out


def zscores(vals):
    m = sum(vals) / len(vals)
    sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
    return [(v - m) / sd for v in vals]


def solve(A, b):
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(M[i][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c] or 1e-12
        for j in range(c, n + 1):
            M[c][j] /= piv
        for i in range(n):
            if i != c and M[i][c]:
                f = M[i][c]
                for j in range(c, n + 1):
                    M[i][j] -= f * M[c][j]
    return [M[i][n] for i in range(n)]


def ridge_fit(X, y, lam=RIDGE):
    X = [x + [1.0] for x in X]
    d = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) + (lam if i == j and i < d - 1 else 0)
          for j in range(d)] for i in range(d)]
    b = [sum(x[i] * t for x, t in zip(X, y)) for i in range(d)]
    w = solve(A, b)
    return lambda x: sum(a * b for a, b in zip(w, x + [1.0]))


def standardize(F):
    cols = list(zip(*F))
    zs = [zscores(list(c)) for c in cols]
    return [list(r) for r in zip(*zs)]


def pareto_ranks(points):
    """points: list of (ovr, age); maximize ovr, minimize age."""
    left = set(range(len(points)))
    rank = {}
    level = 0
    while left:
        front = [i for i in left if not any(
            points[j][0] >= points[i][0] and points[j][1] <= points[i][1]
            and points[j] != points[i] for j in left)]
        for i in front:
            rank[i] = level
        left -= set(front)
        level += 1
    return rank


def find_young_stars(k=10):
    _, data = load()
    F = standardize([features(r) for r in data])
    n = len(data)

    # Stage 1: cheap proxy = overall skill + youth hints (pace up, reactions/composure down)
    skill = zscores([max(f[0], f[2]) + 0.5 * f[1] for f in F])
    youth = zscores([f[5] - 0.5 * f[3] - 0.5 * f[4] for f in F])
    proxy = [s + 0.5 * y for s, y in zip(skill, youth)]
    order = sorted(range(n), key=lambda i: -proxy[i])
    labels = {}
    for i in order[:STAGE1]:
        labels[i] = label(i)

    # Stage 2: learn OVR and Age from free columns, spend the rest on best predictions
    while len(labels) < BUDGET:
        ids = list(labels)
        X = [F[i] for i in ids]
        f_ovr = ridge_fit(X, [labels[i]["OVR+"] for i in ids])
        f_age = ridge_fit(X, [labels[i]["Age-"] for i in ids])
        po = zscores([f_ovr(F[i]) for i in range(n)])
        pa = zscores([f_age(F[i]) for i in range(n)])
        pred = [o - a for o, a in zip(po, pa)]
        batch = [i for i in sorted(range(n), key=lambda i: -pred[i]) if i not in labels]
        for i in batch[:min(10, BUDGET - len(labels))]:
            labels[i] = label(i)

    ids = list(labels)
    pts = [(labels[i]["OVR+"], labels[i]["Age-"]) for i in ids]
    zo = zscores([p[0] for p in pts])
    za = zscores([p[1] for p in pts])
    rank = pareto_ranks(pts)
    best = sorted(range(len(ids)), key=lambda j: (rank[j], -(zo[j] - za[j])))
    return [(ids[j], pts[j][0], pts[j][1], rank[j]) for j in best[:k]]


if __name__ == "__main__":
    picks = find_young_stars()
    print(f"Labelled {spent()} players.")
    print("Unusually good young players (best first):")
    print(f"{'row':>5} {'OVR':>5} {'Age':>5} {'front':>6}")
    for row, ovr, age, fr in picks:
        print(f"{row:>5} {ovr:>5.0f} {age:>5.0f} {fr:>6}")
    print(json.dumps({"picks": [p[0] for p in picks]}))
