"""Step 2: guess a player's overall rating (OVR+) from his other stats.

How it works:
  1. Learn from fifa1000.csv. Every column except OVR+ is used as an input.
  2. Inputs are standardized with the training mean and sd. A missing or
     non-numeric value is filled with the training mean.
  3. Two ridge regression models are tried:
       - linear: the standardized stats
       - quadratic: the standardized stats plus their squares
     The penalty (lambda) and the model are chosen by 5-fold
     cross-validation, using mean absolute error (MAE).
  4. The chosen model is refit on all 1,000 players. It then predicts OVR+
     for each row of guess_reports.csv, in file order.
"""
import csv
import json
import os

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
GUESS_PATH = os.path.join("..", "..", "..", "data", "guess_reports.csv")
TARGET = "OVR+"
LAMBDAS = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
FOLDS = 5


def to_float(v):
    try:
        return float(v)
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
            r = r + [""] * (len(header) - len(r))
            rows.append({h: to_float(r[j]) for j, h in enumerate(header)})
    return header, rows


def solve(a, b):
    """Solve a linear system with Gaussian elimination and partial pivoting."""
    n = len(b)
    m = [a[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        piv = m[c][c]
        if abs(piv) < 1e-12:
            piv = 1e-12
            m[c][c] = piv
        rowc = m[c]
        for r in range(c + 1, n):
            f = m[r][c] / piv
            if f != 0.0:
                rowr = m[r]
                for k in range(c, n + 1):
                    rowr[k] -= f * rowc[k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = m[i][n] - sum(m[i][k] * x[k] for k in range(i + 1, n))
        x[i] = s / m[i][i]
    return x


class Scaler:
    def __init__(self, rows, cols):
        self.cols = cols
        self.mean, self.sd = {}, {}
        for c in cols:
            vals = [r[c] for r in rows if r.get(c) is not None]
            mu = sum(vals) / len(vals) if vals else 0.0
            var = sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1)
            self.mean[c] = mu
            self.sd[c] = var ** 0.5 or 1.0

    def base(self, r):
        out = []
        for c in self.cols:
            v = r.get(c)
            if v is None:
                v = self.mean[c]
            out.append((v - self.mean[c]) / self.sd[c])
        return out


def expand(z, quadratic):
    # The leading 1.0 is the intercept column.
    feats = [1.0] + z
    if quadratic:
        feats += [v * v for v in z]
    return feats


def gram(X, y, idx):
    p = len(X[0])
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for i in idx:
        x = X[i]
        yi = y[i]
        for a in range(p):
            xa = x[a]
            b[a] += xa * yi
            Aa = A[a]
            for c in range(a, p):
                Aa[c] += xa * x[c]
    for a in range(p):
        for c in range(a):
            A[a][c] = A[c][a]
    return A, b


def ridge(A, b, lam):
    p = len(b)
    M = [row[:] for row in A]
    for j in range(1, p):  # do not penalize the intercept
        M[j][j] += lam
    return solve(M, b)


def predict(w, x):
    return sum(wi * xi for wi, xi in zip(w, x))


def cross_validate(X, y, quadratic):
    n = len(y)
    folds = [[i for i in range(n) if i % FOLDS == f] for f in range(FOLDS)]
    pieces = [gram(X, y, idx) for idx in folds]
    p = len(X[0])
    totA = [[sum(pc[0][a][c] for pc in pieces) for c in range(p)]
            for a in range(p)]
    totb = [sum(pc[1][a] for pc in pieces) for a in range(p)]
    results = {}
    for lam in LAMBDAS:
        abs_err = 0.0
        for f, idx in enumerate(folds):
            A = [[totA[a][c] - pieces[f][0][a][c] for c in range(p)]
                 for a in range(p)]
            b = [totb[a] - pieces[f][1][a] for a in range(p)]
            w = ridge(A, b, lam)
            abs_err += sum(abs(predict(w, X[i]) - y[i]) for i in idx)
        results[lam] = abs_err / n
    return results


def main():
    header, train = load(DATA_PATH)
    _, guess = load(GUESS_PATH)
    train = [r for r in train if r.get(TARGET) is not None]
    feats = [c for c in header if c != TARGET]
    y = [r[TARGET] for r in train]
    lo, hi = min(y), max(y)

    scaler = Scaler(train, feats)
    Zt = [scaler.base(r) for r in train]
    Zg = [scaler.base(r) for r in guess]

    print(f"Loaded {len(train)} training players from {DATA_PATH}")
    print(f"Loaded {len(guess)} players to guess from {GUESS_PATH}")
    print(f"Inputs: {len(feats)} stats\n")

    best = None
    for quadratic in (False, True):
        X = [expand(z, quadratic) for z in Zt]
        res = cross_validate(X, y, quadratic)
        name = "quadratic" if quadratic else "linear"
        print(f"{FOLDS}-fold CV MAE, {name} ridge:")
        for lam, mae in res.items():
            print(f"  lambda={lam:>7g}  MAE={mae:.3f}")
            if best is None or mae < best[0]:
                best = (mae, quadratic, lam)
    mae, quadratic, lam = best
    print(f"\nChosen: {'quadratic' if quadratic else 'linear'} ridge, "
          f"lambda={lam:g}, CV MAE={mae:.3f} OVR points")

    X = [expand(z, quadratic) for z in Zt]
    A, b = gram(X, y, range(len(y)))
    w = ridge(A, b, lam)
    train_mae = sum(abs(predict(w, X[i]) - y[i]) for i in range(len(y))) / len(y)
    print(f"Training MAE (refit on all data): {train_mae:.3f}")

    guesses = []
    for z in Zg:
        g = predict(w, expand(z, quadratic))
        g = min(max(g, lo - 5), hi + 5)
        guesses.append(round(g, 1))

    print("\nFirst guesses (row: guessed OVR):")
    for i, g in enumerate(guesses[:15]):
        print(f"  {i:>4}: {g:.1f}")
    print()
    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
