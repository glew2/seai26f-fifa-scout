"""Step 2: guess a player's overall rating (OVR+) from his other stats.

Method (standard library only):
  * Learn from fifa1000.csv, then predict OVR+ for every row of guess_reports.csv.
  * Model = ridge (L2-regularised) linear regression on standardized features.
  * Two feature sets are compared by 5-fold cross-validation:
      - "plain": every column except OVR+
      - "plain+": the same plus goalkeeper-aware features. Goalkeepers are detected
        because their face stats equal their integer GK stats; outfield players carry
        fractional (imputed) GK stats. Extra features: GK flag, GK stats * flag,
        face stats * (1 - flag), best face stat and mean of the top-3 face stats.
  * The feature set and ridge strength with the lowest CV mean absolute error win.
  * The final model is refit on all 1,000 players. Guesses are clipped to the
    observed OVR range and rounded to one decimal place.
"""
import csv
import json
import math
import os

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")
TARGET = "OVR+"
FOLDS = 5
LAMBDAS = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0]
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GKS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def to_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            rows.append([to_float(c.strip()) for c in r])
    return header, rows


def impute(rows, means):
    return [[means[j] if v is None else v for j, v in enumerate(r)] for r in rows]


def is_gk(r, idx):
    d = r[idx["GK Diving"]]
    p = r[idx["PAC"]]
    return abs(d - round(d)) < 1e-6 and abs(p - d) < 1e-6


def features(r, idx, base_cols, extended):
    x = [r[j] for j in base_cols]
    if extended:
        g = 1.0 if is_gk(r, idx) else 0.0
        face = [r[idx[c]] for c in FACE]
        x.append(g)
        x.extend(g * r[idx[c]] for c in GKS)
        x.extend((1.0 - g) * v for v in face)
        top = sorted(face, reverse=True)
        x.append((1.0 - g) * top[0])
        x.append((1.0 - g) * sum(top[:3]) / 3.0)
    return x


def standardize(X):
    p = len(X[0])
    n = len(X)
    mu = [sum(r[j] for r in X) / n for j in range(p)]
    sd = []
    for j in range(p):
        v = sum((r[j] - mu[j]) ** 2 for r in X) / max(1, n - 1)
        sd.append(math.sqrt(v) or 1.0)
    return mu, sd


def apply_std(X, mu, sd):
    return [[1.0] + [(v - m) / s for v, m, s in zip(r, mu, sd)] for r in X]


def gram(Z, y):
    p = len(Z[0])
    G = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for z, t in zip(Z, y):
        for a in range(p):
            za = z[a]
            if za == 0.0:
                continue
            Ga = G[a]
            for c in range(a, p):
                Ga[c] += za * z[c]
            b[a] += za * t
    for a in range(p):
        for c in range(a):
            G[a][c] = G[c][a]
    return G, b


def solve(G, b, lam):
    p = len(b)
    A = [G[i][:] + [b[i]] for i in range(p)]
    for i in range(1, p):  # no penalty on intercept (column 0)
        A[i][i] += lam
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(A[r][col]))
        if abs(A[piv][col]) < 1e-12:
            continue
        A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        rowc = A[col]
        for r in range(p):
            if r != col:
                f = A[r][col] / pv
                if f != 0.0:
                    rr = A[r]
                    for c in range(col, p + 1):
                        rr[c] -= f * rowc[c]
    return [A[i][p] / A[i][i] if abs(A[i][i]) > 1e-12 else 0.0 for i in range(p)]


def predict(w, z):
    return sum(a * b for a, b in zip(w, z))


def add(M1, M2):
    return [[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(M1, M2)]


def sub(M1, M2):
    return [[a - b for a, b in zip(r1, r2)] for r1, r2 in zip(M1, M2)]


def cross_validate(Z, y):
    n = len(Z)
    folds = [list(range(k, n, FOLDS)) for k in range(FOLDS)]
    parts = [gram([Z[i] for i in f], [y[i] for i in f]) for f in folds]
    Gt, bt = parts[0][0], parts[0][1][:]
    for G, b in parts[1:]:
        Gt = add(Gt, G)
        bt = [u + v for u, v in zip(bt, b)]
    results = {}
    for lam in LAMBDAS:
        err = 0.0
        for f, (G, b) in zip(folds, parts):
            w = solve(sub(Gt, G), [u - v for u, v in zip(bt, b)], lam)
            err += sum(abs(predict(w, Z[i]) - y[i]) for i in f)
        results[lam] = err / n
    return results, (Gt, bt)


def main():
    header, rows = load(DATA)
    idx = {h: j for j, h in enumerate(header)}
    it = idx[TARGET]
    rows = [r for r in rows if r[it] is not None]
    ncol = len(header)
    means = []
    for j in range(ncol):
        vals = [r[j] for r in rows if r[j] is not None]
        means.append(sum(vals) / len(vals) if vals else 0.0)
    rows = impute(rows, means)
    y = [r[it] for r in rows]
    base_cols = [j for j in range(ncol) if j != it]

    gh, grows = load(GUESS)
    gidx = {h: j for j, h in enumerate(gh)}
    # Reorder guess columns to training order (missing columns -> training mean).
    aligned = []
    for r in grows:
        aligned.append([r[gidx[h]] if h in gidx and gidx[h] < len(r) else None
                        for h in header])
    grows = impute(aligned, means)

    print(f"Loaded {len(rows)} training players from {DATA}")
    print(f"Loaded {len(grows)} players to guess from {GUESS}")
    n_gk = sum(1 for r in rows if is_gk(r, idx))
    print(f"Detected {n_gk} goalkeepers in training data\n")

    best = None
    print(f"{'features':>9} {'lambda':>7} {'CV MAE':>7}")
    for name, ext in (("plain", False), ("plain+", True)):
        X = [features(r, idx, base_cols, ext) for r in rows]
        mu, sd = standardize(X)
        Z = apply_std(X, mu, sd)
        res, full = cross_validate(Z, y)
        for lam in LAMBDAS:
            print(f"{name:>9} {lam:>7g} {res[lam]:>7.3f}")
            if best is None or res[lam] < best[0]:
                best = (res[lam], name, ext, lam, mu, sd, full)

    mae, name, ext, lam, mu, sd, (G, b) = best
    w = solve(G, b, lam)
    lo, hi = min(y), max(y)

    train_pred = [predict(w, z) for z in
                  apply_std([features(r, idx, base_cols, ext) for r in rows], mu, sd)]
    train_mae = sum(abs(p - t) for p, t in zip(train_pred, y)) / len(y)

    Zg = apply_std([features(r, idx, base_cols, ext) for r in grows], mu, sd)
    guesses = [round(min(hi, max(lo, predict(w, z))), 1) for z in Zg]

    print(f"\nChosen model: ridge regression, features='{name}', lambda={lam:g}")
    print(f"Cross-validated MAE: {mae:.3f} OVR points (training MAE {train_mae:.3f})")
    print(f"\nFirst guesses (of {len(guesses)}):")
    print(f"{'row':>5} {'age':>5} {'GK':>3} {'guess OVR':>10}")
    ia = idx["Age-"]
    for i, g in enumerate(guesses[:15]):
        r = grows[i]
        print(f"{i:>5} {r[ia]:>5.0f} {'yes' if is_gk(r, idx) else '':>3} {g:>10.1f}")
    print()
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
