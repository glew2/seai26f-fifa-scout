import random
import statistics as st
from step1 import load

TARGET = "OVR+"


def fit_ridge(X, y, lam=1.0):
    """Ridge regression on standardized features; returns a predict function."""
    n, p = len(X), len(X[0])
    mu = [st.fmean(c) for c in zip(*X)]
    sd = [st.pstdev(c) or 1.0 for c in zip(*X)]
    Z = [[(v - m) / s for v, m, s in zip(x, mu, sd)] for x in X]
    my = st.fmean(y)
    # normal equations A w = b, augmented matrix
    A = [[sum(z[i] * z[j] for z in Z) + (lam if i == j else 0.0) for j in range(p)]
         + [sum(z[i] * (t - my) for z, t in zip(Z, y))] for i in range(p)]
    for i in range(p):  # Gauss-Jordan with partial pivoting
        k = max(range(i, p), key=lambda r: abs(A[r][i]))
        A[i], A[k] = A[k], A[i]
        piv = A[i][i]
        A[i] = [v / piv for v in A[i]]
        for r in range(p):
            if r != i and A[r][i]:
                f = A[r][i]
                A[r] = [a - f * b for a, b in zip(A[r], A[i])]
    w = [A[i][p] for i in range(p)]
    return lambda x: my + sum(wi * (v - m) / s for wi, v, m, s in zip(w, x, mu, sd)), w


if __name__ == "__main__":
    data = load()
    feats = [k for k in data[0] if k != TARGET]
    rows = data[:]
    random.Random(0).shuffle(rows)
    cut = int(0.8 * len(rows))
    train, test = rows[:cut], rows[cut:]
    vec = lambda r: [r[f] for f in feats]
    predict, w = fit_ridge([vec(r) for r in train], [r[TARGET] for r in train])

    ys = [r[TARGET] for r in test]
    ps = [predict(vec(r)) for r in test]
    mae = st.fmean(abs(p - y) for p, y in zip(ps, ys))
    ss_res = sum((p - y) ** 2 for p, y in zip(ps, ys))
    ss_tot = sum((y - st.fmean(ys)) ** 2 for y in ys)
    print(f"Predict {TARGET} from {len(feats)} stats; train {len(train)}, test {len(test)}")
    print(f"Test MAE: {mae:.2f} rating points, R^2: {1 - ss_res / ss_tot:.3f}")
    print("\nMost influential stats (standardized weight):")
    for f, v in sorted(zip(feats, w), key=lambda t: -abs(t[1]))[:8]:
        print(f"  {f}: {v:+.2f}")
    print("\nSample predictions:")
    for r, p in list(zip(test, ps))[:8]:
        print(f"  actual {r[TARGET]:.0f}  predicted {p:.1f}")
