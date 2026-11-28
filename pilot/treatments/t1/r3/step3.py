import math
import random
import statistics

from step1 import load, DATA_PATH

SEED = 11
FOLDS = 5
LAMBDAS = [0.1, 1, 10, 30, 100, 300, 1000]
TEST_FRAC = 0.2
TARGET = "OVR+"
EXCLUDE = {"OVR+", "Age-"}  # predict from playing stats only, not from age


def prepare(X, y):
    """Standardize features, center target, build normal-equation pieces."""
    n, p = len(X), len(X[0])
    cols = list(zip(*X))
    mu = [statistics.fmean(c) for c in cols]
    sd = [statistics.pstdev(c) or 1.0 for c in cols]
    ym = statistics.fmean(y)
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for row, t in zip(X, y):
        z = [(v - m) / s for v, m, s in zip(row, mu, sd)]
        tc = t - ym
        for i in range(p):
            zi = z[i]
            if zi == 0.0:
                continue
            Ai = A[i]
            for j in range(i, p):
                Ai[j] += zi * z[j]
            b[i] += zi * tc
    for i in range(p):
        for j in range(i):
            A[i][j] = A[j][i]
    return {"mu": mu, "sd": sd, "ym": ym, "A": A, "b": b}


def solve(A, b, lam):
    """Solve (A + lam*I) w = b by Gaussian elimination with pivoting."""
    p = len(b)
    M = [A[i][:] + [b[i]] for i in range(p)]
    for i in range(p):
        M[i][i] += lam
    for c in range(p):
        piv = max(range(c, p), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        d = M[c][c]
        if abs(d) < 1e-12:
            d = 1e-12
        for r in range(c + 1, p):
            f = M[r][c] / d
            if f:
                Mr, Mc = M[r], M[c]
                for k in range(c, p + 1):
                    Mr[k] -= f * Mc[k]
    w = [0.0] * p
    for i in range(p - 1, -1, -1):
        s = M[i][p] - sum(M[i][k] * w[k] for k in range(i + 1, p))
        d = M[i][i] if abs(M[i][i]) > 1e-12 else 1e-12
        w[i] = s / d
    return w


def predict(model, row):
    w = model["w"]
    return model["ym"] + sum(
        wi * (v - m) / s for wi, v, m, s in zip(w, row, model["mu"], model["sd"]))


def fit(X, y, lam):
    prep = prepare(X, y)
    prep["w"] = solve(prep["A"], prep["b"], lam)
    return prep


def metrics(y, pred):
    n = len(y)
    err = [p - t for p, t in zip(pred, y)]
    rmse = math.sqrt(sum(e * e for e in err) / n)
    mae = sum(abs(e) for e in err) / n
    ym = statistics.fmean(y)
    sst = sum((t - ym) ** 2 for t in y)
    r2 = 1 - sum(e * e for e in err) / sst if sst else 0.0
    return rmse, mae, r2


def main():
    header, rows = load(DATA_PATH)
    t_i = header.index(TARGET)
    feat_idx = [i for i, h in enumerate(header) if h not in EXCLUDE]
    names = [header[i] for i in feat_idx]
    X = [[r[i] for i in feat_idx] for r in rows]
    y = [r[t_i] for r in rows]
    n = len(rows)

    rng = random.Random(SEED)
    order = list(range(n))
    rng.shuffle(order)
    n_test = int(n * TEST_FRAC)
    test_idx = order[:n_test]
    train_idx = order[n_test:]
    Xtr = [X[i] for i in train_idx]
    ytr = [y[i] for i in train_idx]
    Xte = [X[i] for i in test_idx]
    yte = [y[i] for i in test_idx]

    print(f"Players: {n}; predicting {TARGET} from {len(names)} stat columns "
          f"(age excluded)")
    print(f"Train {len(train_idx)} / test {len(test_idx)}")

    # Cross-validation on training data to choose ridge strength.
    folds = [list(range(f, len(Xtr), FOLDS)) for f in range(FOLDS)]
    cv_err = {lam: 0.0 for lam in LAMBDAS}
    for f in folds:
        fs = set(f)
        Xa = [Xtr[i] for i in range(len(Xtr)) if i not in fs]
        ya = [ytr[i] for i in range(len(Xtr)) if i not in fs]
        prep = prepare(Xa, ya)
        for lam in LAMBDAS:
            m = dict(prep)
            m["w"] = solve(prep["A"], prep["b"], lam)
            for i in f:
                cv_err[lam] += (predict(m, Xtr[i]) - ytr[i]) ** 2
    print()
    print("Ridge strength selection (5-fold CV RMSE on training data):")
    for lam in LAMBDAS:
        print(f"  lambda={lam:<6}: RMSE {math.sqrt(cv_err[lam] / len(Xtr)):.3f}")
    best_lam = min(LAMBDAS, key=lambda l: cv_err[l])
    print(f"Chosen lambda = {best_lam}")

    model = fit(Xtr, ytr, best_lam)

    base = statistics.fmean(ytr)
    base_m = metrics(yte, [base] * len(yte))
    pred_te = [predict(model, r) for r in Xte]
    m = metrics(yte, pred_te)
    print()
    print("=== Held-out test performance ===")
    print(f"  Baseline (always guess {base:.1f}): RMSE {base_m[0]:.2f}, MAE {base_m[1]:.2f}")
    print(f"  Ridge model:                      RMSE {m[0]:.2f}, MAE {m[1]:.2f}, R^2 {m[2]:.3f}")
    within1 = sum(abs(p - t) <= 1 for p, t in zip(pred_te, yte)) / len(yte)
    within3 = sum(abs(p - t) <= 3 for p, t in zip(pred_te, yte)) / len(yte)
    print(f"  Within 1 point: {100 * within1:.1f}%   within 3 points: {100 * within3:.1f}%")

    print()
    print("=== Most influential stats (standardized weights) ===")
    ranked = sorted(zip(names, model["w"]), key=lambda t: -abs(t[1]))
    for nm, w in ranked[:10]:
        print(f"  {nm:<20} {w:>7.2f}")

    print()
    print("=== Sample guesses (test players) ===")
    print(f"{'Row':>5} {'Actual':>7} {'Guess':>7} {'Error':>6}")
    for k in range(min(12, len(test_idx))):
        i = test_idx[k]
        p = pred_te[k]
        print(f"{i + 2:>5} {yte[k]:>7.0f} {p:>7.1f} {p - yte[k]:>+6.1f}")

    # Final model on all data for scouting use.
    final = fit(X, y, best_lam)
    res = [(predict(final, X[i]) - y[i], i) for i in range(n)]
    print()
    print("=== Biggest underrated players (rating well below what stats suggest) ===")
    print(f"{'Row':>5} {'OVR':>5} {'Guess':>7}")
    for e, i in sorted(res, key=lambda t: -t[0])[:5]:
        print(f"{i + 2:>5} {y[i]:>5.0f} {y[i] + e:>7.1f}")
    print()
    print("Use predict(model, stats_row) to guess a new player's rating.")


if __name__ == "__main__":
    main()
