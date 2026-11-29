"""Step 9: spot scouting reports whose free stats look like data entry errors."""
import json, os
from oracle import spent
from step1 import load, ridge
from step3 import pearson

SUSPECT_PATH = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
K = 6  # predict each stat from its K most correlated stats
RANGE = {"Weak foot": (1, 5), "Skill moves": (1, 5)}


def fit_checks(rows):
    """For each column: a small ridge model from its most correlated columns, and its residual sd."""
    cols = list(rows[0])
    data = {c: [r[c] for r in rows] for c in cols}
    models = {}
    for c in cols:
        others = sorted((d for d in cols if d != c), key=lambda d: -abs(pearson(data[c], data[d])))[:K]
        X = [[1.0] + [r[d] for d in others] for r in rows]
        w = ridge(X, data[c])
        res = [sum(a * b for a, b in zip(w, x)) - t for x, t in zip(X, data[c])]
        sd = (sum(e * e for e in res) / len(res)) ** 0.5 or 1.0
        models[c] = (others, w, sd)
    return models


def oddness(r, models):
    """Largest standardized surprise over all columns, plus out-of-range penalties."""
    worst, col = 0.0, None
    for c, (others, w, sd) in models.items():
        z = abs(sum(a * b for a, b in zip(w, [1.0] + [r[d] for d in others])) - r[c]) / sd
        lo, hi = RANGE.get(c, (1, 99))
        if not lo <= r[c] <= hi:
            z += 10.0
        if z > worst:
            worst, col = z, c
    return worst, col


if __name__ == "__main__":
    rows = load()  # free columns of the 1,000-player pool: no labels needed
    models = fit_checks(rows)
    reports = load(SUSPECT_PATH)
    scored = sorted(((*oddness(r, models), i) for i, r in enumerate(reports)), reverse=True)
    print(f"Labelled {spent()} players. Most suspicious reports (stat far from what the others imply):")
    print(f"{'row':>5} {'surprise (sd)':>14} {'odd stat':>20} {'value':>7}")
    for z, c, i in scored[:10]:
        print(f"{i:>5} {z:>14.1f} {c:>20} {reports[i][c]:>7.1f}")
    suspects = [i for z, c, i in scored[:10] if z > 4.0] or [scored[0][2]]
    print(json.dumps({"suspects": suspects}))
