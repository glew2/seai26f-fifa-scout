import random
from step1 import load, goal_indices
from step2 import standardize


def solve(A, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [v] for row, v in zip(A, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        for r in range(i + 1, n):
            f = M[r][i] / M[i][i]
            for c in range(i, n + 1):
                M[r][c] -= f * M[i][c]
    w = [0.0] * n
    for i in reversed(range(n)):
        w[i] = (M[i][n] - sum(M[i][j] * w[j] for j in range(i + 1, n))) / M[i][i]
    return w


def fit_ridge(X, y, lam=1.0):
    """Returns (intercept, weights) for standardized X."""
    my = sum(y) / len(y)
    p = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) + (lam if i == j else 0.0) for j in range(p)] for i in range(p)]
    b = [sum(x[i] * (t - my) for x, t in zip(X, y)) for i in range(p)]
    return my, solve(A, b)


def predict(model, x):
    my, w = model
    return my + sum(a * b for a, b in zip(w, x))


def main():
    header, rows = load()
    goal_cols = {i for i, _ in goal_indices(header)}
    cols = [i for i in range(len(header)) if i not in goal_cols]
    ovr = header.index("OVR+")
    X = standardize(rows, cols)
    y = [r[ovr] for r in rows]

    idx = list(range(len(rows)))
    random.Random(0).shuffle(idx)
    cut = int(0.8 * len(idx))
    tr, te = idx[:cut], idx[cut:]
    model = fit_ridge([X[i] for i in tr], [y[i] for i in tr])

    preds = [predict(model, X[i]) for i in te]
    errs = [p - y[i] for p, i in zip(preds, te)]
    rmse = (sum(e * e for e in errs) / len(errs)) ** 0.5
    mae = sum(abs(e) for e in errs) / len(errs)
    mt = sum(y[i] for i in te) / len(te)
    sst = sum((y[i] - mt) ** 2 for i in te)
    r2 = 1 - sum(e * e for e in errs) / sst

    print(f"Predicting OVR from {len(cols)} skill columns (ridge regression), "
          f"trained on {len(tr)} players, tested on {len(te)} unseen players:")
    print(f"  typical error (MAE): {mae:.2f} rating points, RMSE {rmse:.2f}, R^2 {r2:.3f}")

    print("\nStats that move the rating most (per 1 std dev):")
    top = sorted(range(len(cols)), key=lambda t: -abs(model[1][t]))[:8]
    for t in top:
        print(f"  {header[cols[t]]:<18} {model[1][t]:+.2f}")

    print("\nSample test players:")
    print("  Row  actual  guess")
    for i, p in list(zip(te, preds))[:8]:
        print(f"{i:5d} {y[i]:7.0f} {p:7.1f}")


if __name__ == "__main__":
    main()
