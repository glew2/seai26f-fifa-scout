"""Step 9: spot scouting reports whose stats look like data entry errors (no labels needed)."""
import json
import os

from oracle import spent
from step1 import load, ridge_fit
from step4 import mean_sd, scaler

SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
FIT_ROWS = 300   # pool rows used to learn how each stat follows from the others (keeps it fast)
TOP_K = 10


def in_range(c, v):
    return 1 <= v <= 5 if c in ("Weak foot", "Skill moves") else 0 <= v <= 99


def find_suspects(k=TOP_K):
    head, pool = load()
    _, new = load(SUSPECT)
    cols = [h for h in head if h[-1] not in "+-"]
    means = {c: mean_sd([r[c] for r in pool if r[c] is not None])[0] for c in cols}

    def vec(r):
        return [r[c] if r[c] is not None else means[c] for c in cols]

    z = scaler([vec(r) for r in pool])  # pool defines what normal stats look like
    Zp = [z(vec(r)) for r in pool[:FIT_ROWS]]
    Zn = [z(vec(r)) for r in new]

    # Each stat predicted from all the others; a big miss means an inconsistent entry
    resid = [[0.0] * len(cols) for _ in new]
    for j, c in enumerate(cols):
        X = [row[:j] + row[j + 1:] for row in Zp]
        f = ridge_fit(X, [row[j] for row in Zp], 1.0)
        _, sd = mean_sd([f(x) - row[j] for x, row in zip(X, Zp)])
        for i, row in enumerate(Zn):
            resid[i][j] = abs(f(row[:j] + row[j + 1:]) - row[j]) / sd

    results = []
    for i, r in enumerate(new):
        hard = [c for c in cols if r[c] is None or not in_range(c, r[c])]
        j = max(range(len(cols)), key=lambda j: resid[i][j])
        score = 100.0 * len(hard) + resid[i][j]
        why = f"missing/out of range: {', '.join(hard)}" if hard else \
            f"{cols[j]}={r[cols[j]]:.0f} inconsistent with other stats ({resid[i][j]:.1f} sd)"
        results.append((score, i, why))
    results.sort(reverse=True)
    return results[:k]


if __name__ == "__main__":
    top = find_suspects()
    print(f"Labelled {spent()} players (none needed: errors show up as stats that don't fit together).")
    print(f"{'row':>5} {'score':>7}  reason")
    for s, i, why in top:
        print(f"{i:>5} {s:>7.1f}  {why}")
    print(json.dumps({"suspects": [i for _, i, _ in top]}))
