"""Step 9: spot scouting reports whose stats look like data entry errors (no labels needed).

Each free stat is predicted from all the other stats by step 1's ridge model, fitted on the
scout1000 pool. A report is suspicious when one stat is far from what its other stats imply,
or when a value is impossible (outside 0-99, or outside 1-5 stars)."""
import csv, json, os
from oracle import spent
from step1 import DATA, load, ridge, zstats
from step4 import num
from step8 import STAR_COLS

SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
TOP = 10

if __name__ == "__main__":
    head, feats, X = load()
    p = len(feats)
    with open(DATA, newline="") as f:
        raw = list(csv.DictReader(f))
    stats = [zstats([v for v in (num(r[c]) for r in raw) if v is not None]) for c in feats]

    # one leave-one-column-out ridge model per stat, fitted on a subsample for speed
    sub = X[::3]
    models = []
    for j in range(p):
        drop = lambda x, j=j: x[:j] + x[j + 1:]
        f = ridge([drop(x) for x in sub], [x[j] for x in sub], 3.0)
        sd = (sum((f(drop(x)) - x[j]) ** 2 for x in X) / len(X)) ** 0.5 or 1.0
        models.append((f, drop, sd))

    results = []
    with open(SUSPECT, newline="") as f:
        for k, r in enumerate(csv.DictReader(f)):
            vals = [num(r[c]) for c in feats]
            x = [0.0 if v is None else (v - m) / s for v, (m, s) in zip(vals, stats)]
            best = (0.0, None, None)
            for j, (fj, drop, sd) in enumerate(models):
                if vals[j] is None:
                    continue
                z = abs(x[j] - fj(drop(x))) / sd
                lo, hi = STAR_COLS.get(feats[j], (0.0, 99.0))
                if not lo <= vals[j] <= hi:
                    z += 100.0  # impossible value
                if z > best[0]:
                    best = (z, feats[j], vals[j])
            results.append((best[0], k, best[1], best[2]))

    results.sort(reverse=True)
    print(f"Labelled {spent()} players (none needed). Most suspicious reports:")
    print(f"{'row':>4} {'score':>7} {'odd stat':>20} {'value':>8}")
    for sc, k, c, v in results[:TOP]:
        print(f"{k:>4} {sc:>7.2f} {c:>20} {v:>8.1f}")
    print(json.dumps({"suspects": [k for _, k, _, _ in results[:TOP]]}))
