import random
import statistics

from step1 import load, goals


def ridge(X, y, lam=1.0):
    """Solve (X'X + lam*I) w = X'y by Gaussian elimination."""
    n = len(X[0])
    A = [[sum(r[i] * r[j] for r in X) + (lam if i == j else 0) for j in range(n)]
         + [sum(r[i] * t for r, t in zip(X, y))] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(A[r][c]))
        A[c], A[p] = A[p], A[c]
        for r in range(n):
            if r != c:
                f = A[r][c] / A[c][c]
                A[r] = [a - f * b for a, b in zip(A[r], A[c])]
    return [A[i][n] / A[i][i] for i in range(n)]


def main():
    header, rows = load()
    goal_idx = {i for i, _ in goals(header)}
    feats = [i for i in range(len(header)) if i not in goal_idx]
    ovr_i = header.index("OVR+")

    idx = list(range(len(rows)))
    random.Random(0).shuffle(idx)
    cut = int(len(idx) * 0.8)
    train, test = idx[:cut], idx[cut:]

    mu = [statistics.fmean(rows[j][i] for j in train) for i in feats]
    sd = [statistics.pstdev([rows[j][i] for j in train]) or 1 for i in feats]

    def x(j):
        return [(rows[j][i] - m) / s for i, m, s in zip(feats, mu, sd)]

    my = statistics.fmean(rows[j][ovr_i] for j in train)
    w = ridge([x(j) for j in train], [rows[j][ovr_i] - my for j in train])

    def predict(j):
        return my + sum(a * b for a, b in zip(w, x(j)))

    errs = [predict(j) - rows[j][ovr_i] for j in test]
    ys = [rows[j][ovr_i] for j in test]
    mae = statistics.fmean(abs(e) for e in errs)
    rmse = statistics.fmean(e * e for e in errs) ** 0.5
    base = statistics.fmean(abs(y - my) for y in ys)
    r2 = 1 - sum(e * e for e in errs) / sum((y - statistics.fmean(ys)) ** 2 for y in ys)

    print(f"Ridge regression of OVR on {len(feats)} skill stats "
          f"(train {len(train)}, test {len(test)})")
    print(f"  test MAE {mae:.2f} (guessing the mean: {base:.2f}), RMSE {rmse:.2f}, R^2 {r2:.3f}")
    print("\nMost influential stats (standardized weight):")
    for k in sorted(range(len(feats)), key=lambda k: -abs(w[k]))[:8]:
        print(f"  {header[feats[k]]}: {w[k]:+.2f}")
    print("\nSample test predictions:")
    for j in test[:8]:
        print(f"  row {j + 2}: actual {rows[j][ovr_i]:.0f}, predicted {predict(j):.1f}")


if __name__ == "__main__":
    main()
