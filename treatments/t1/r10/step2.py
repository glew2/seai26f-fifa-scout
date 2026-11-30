"""Step 2: "Guess a player's overall rating from his stats".

Approach (at most 50 labels per run; the oracle cannot label the new players):
  1. Read the free columns for the 1,000 scouting players and the 200 new
     players, then build a compact set of features from them. The features are
     the face stats, the best-3 and best-4 stat means, Reactions, Composure,
     a goalkeeper flag and interactions.
  2. Choose whom to label by covering the new players. Repeatedly find the new
     player who is farthest from everyone labelled so far, then label the
     nearest unlabelled pool player. The labelled sample then looks like the
     players we must guess.
  3. Fit ridge regressions for OVR+ on several feature subsets and penalties.
     Pick the one with the best leave-one-out error.
  4. Predict OVR+ for the 200 new players and clip to a sane range.
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent
from step1 import ridge_fit, predict

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")
BUDGET = 50
FACE = ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY")


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], [r for r in rows[1:] if r]
    out = []
    for r in body:
        d = {}
        for i, h in enumerate(header):
            if h.endswith("+") or h.endswith("-"):
                continue
            try:
                d[h] = float(r[i])
            except (ValueError, IndexError):
                d[h] = None
        out.append(d)
    return header, out


def fill_missing(rows_a, rows_b):
    keys = list(rows_a[0].keys())
    for k in keys:
        vals = [r[k] for r in rows_a + rows_b if r.get(k) is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for r in rows_a + rows_b:
            if r.get(k) is None:
                r[k] = m


def features(r):
    face = [r.get(c, 0.0) for c in FACE]
    gk = sorted((v for k, v in r.items() if k.startswith("GK")), reverse=True)
    gk3 = sum(gk[:3]) / 3 if len(gk) >= 3 else 0.0
    fs = sorted(face, reverse=True)
    top1 = fs[0]
    top3 = sum(fs[:3]) / 3
    top4 = sum(fs[:4]) / 4
    is_gk = 1.0 if gk3 > 40 and gk3 >= top3 - 5 else 0.0
    proxy = max(top3, gk3) if is_gk else top3
    react = r.get("Reactions", 0.0)
    comp = r.get("Composure", 0.0)
    return face + [proxy, top1, top4, react, comp, is_gk,
                   is_gk * proxy, is_gk * react, gk3]


# Feature subsets (indices into the features() vector).
SUBSETS = {
    "proxy": [6],
    "proxy+gk": [6, 11, 12],
    "compact": [6, 7, 8, 9, 10, 11, 12, 13],
    "all": list(range(15)),
}
LAMBDAS = [0.01, 0.3, 1.0, 3.0, 10.0, 30.0]


def zscore(F_all):
    d = len(F_all[0])
    n = len(F_all)
    mu = [sum(f[j] for f in F_all) / n for j in range(d)]
    sd = []
    for j in range(d):
        v = sum((f[j] - mu[j]) ** 2 for f in F_all) / n
        sd.append(math.sqrt(v) if v > 1e-12 else 1.0)
    return lambda f: [(f[j] - mu[j]) / sd[j] for j in range(d)]


labels = {}


def buy(i):
    if i in labels:
        return True
    if len(labels) >= BUDGET:
        return False
    try:
        g = label(i)
    except BudgetSpent:
        return False
    labels[i] = float(g["OVR+"])
    return True


def dist2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def loo_rmse(X, y, lam):
    n = len(X)
    err = 0.0
    for k in range(n):
        Xt = X[:k] + X[k + 1:]
        yt = y[:k] + y[k + 1:]
        m = ridge_fit(Xt, yt, lam)
        err += (predict(m, X[k]) - y[k]) ** 2
    return math.sqrt(err / n)


def main():
    _, pool = read(DATA)
    _, new = read(GUESS)
    fill_missing(pool, new)
    Fp = [features(r) for r in pool]
    Fg = [features(r) for r in new]
    zf = zscore(Fp + Fg)
    Zp = [zf(f) for f in Fp]
    Zg = [zf(f) for f in Fg]
    print(f"Loaded {len(pool)} pool players and {len(new)} new players.")

    # Choose labels so that they cover the new players (k-centre style).
    sel_space = SUBSETS["compact"]
    Sp = [[z[j] for j in sel_space] for z in Zp]
    Sg = [[z[j] for j in sel_space] for z in Zg]
    nearest = [float("inf")] * len(Sg)
    while len(labels) < BUDGET:
        g = max(range(len(Sg)), key=lambda i: nearest[i])
        cand = [i for i in range(len(Sp)) if i not in labels]
        if not cand:
            break
        p = min(cand, key=lambda i: dist2(Sp[i], Sg[g]))
        if not buy(p):
            break
        for i in range(len(Sg)):
            d = dist2(Sg[i], Sp[p])
            if d < nearest[i]:
                nearest[i] = d
    print(f"Oracle spent: {spent()} labels")

    rows = list(labels)
    y = [labels[i] for i in rows]

    # Model selection by leave-one-out error.
    best = None
    print(f"\n{'features':>10} {'lambda':>7} {'LOO RMSE':>9}")
    for name, cols in SUBSETS.items():
        X = [[Zp[i][j] for j in cols] for i in rows]
        for lam in LAMBDAS:
            e = loo_rmse(X, y, lam)
            print(f"{name:>10} {lam:>7.2f} {e:>9.3f}")
            if best is None or e < best[0]:
                best = (e, name, lam)
    e, name, lam = best
    cols = SUBSETS[name]
    print(f"\nChosen model: {name}, lambda={lam}, LOO RMSE={e:.3f}")

    X = [[Zp[i][j] for j in cols] for i in rows]
    model = ridge_fit(X, y, lam)
    lo, hi = min(y) - 10, max(y) + 10
    guesses = []
    for z in Zg:
        v = predict(model, [z[j] for j in cols])
        v = min(hi, max(lo, v))
        guesses.append(round(v, 2))

    print("\nFirst 10 guesses (row: OVR):")
    for i, v in enumerate(guesses[:10]):
        print(f"  {i:>3}: {v:.1f}")
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
