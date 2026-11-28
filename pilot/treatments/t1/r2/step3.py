import math
import random

from step1 import load, PATH

TARGET = "OVR+"
EXCLUDE = {TARGET, "id"}


def feature_names(players):
    return [k for k in players[0] if k not in EXCLUDE]


def fit_scaler(rows, feats):
    n = len(rows)
    means, sds = {}, {}
    for f in feats:
        vals = [r[f] for r in rows]
        m = sum(vals) / n
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / n) or 1.0
        means[f], sds[f] = m, sd
    return means, sds


def transform(rows, feats, means, sds):
    return [[(r[f] - means[f]) / sds[f] for f in feats] for r in rows]


def solve(A, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c] or 1e-12
        for r in range(c + 1, n):
            f = M[r][c] / pv
            if f:
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / (M[i][i] or 1e-12)
    return x


def ridge_fit(X, y, lam):
    """Ridge regression on standardized X; returns (intercept, weights)."""
    n, d = len(X), len(X[0])
    my = sum(y) / n
    yc = [v - my for v in y]
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for row, t in zip(X, yc):
        for i in range(d):
            xi = row[i]
            b[i] += xi * t
            Ai = A[i]
            for j in range(i, d):
                Ai[j] += xi * row[j]
    for i in range(d):
        for j in range(i):
            A[i][j] = A[j][i]
        A[i][i] += lam
    w = solve(A, b)
    return my, w


def predict_std(x, model):
    b0, w = model
    return b0 + sum(a * c for a, c in zip(x, w))


def metrics(y, pred):
    n = len(y)
    my = sum(y) / n
    sse = sum((a - b) ** 2 for a, b in zip(y, pred))
    sst = sum((a - my) ** 2 for a in y) or 1.0
    mae = sum(abs(a - b) for a, b in zip(y, pred)) / n
    return math.sqrt(sse / n), mae, 1 - sse / sst


def cv_lambda(players, feats, lambdas, folds=5, seed=0):
    idx = list(range(len(players)))
    random.Random(seed).shuffle(idx)
    best = None
    for lam in lambdas:
        sse = 0.0
        for k in range(folds):
            test = set(idx[k::folds])
            tr = [players[i] for i in idx if i not in test]
            te = [players[i] for i in idx if i in test]
            means, sds = fit_scaler(tr, feats)
            m = ridge_fit(transform(tr, feats, means, sds), [p[TARGET] for p in tr], lam)
            Xte = transform(te, feats, means, sds)
            sse += sum((predict_std(x, m) - p[TARGET]) ** 2 for x, p in zip(Xte, te))
        rmse = math.sqrt(sse / len(players))
        print(f"  lambda={lam:<7g} CV RMSE {rmse:.3f}")
        if best is None or rmse < best[0]:
            best = (rmse, lam)
    return best[1]


class OverallModel:
    """Predicts a player's OVR from his other stats (ridge regression)."""

    def __init__(self, players, feats, lam):
        self.feats = feats
        self.means, self.sds = fit_scaler(players, feats)
        X = transform(players, feats, self.means, self.sds)
        self.model = ridge_fit(X, [p[TARGET] for p in players], lam)

    def predict(self, player):
        x = [(player[f] - self.means[f]) / self.sds[f] for f in self.feats]
        return predict_std(x, self.model)

    def top_drivers(self, n=10):
        w = self.model[1]
        return sorted(zip(self.feats, w), key=lambda t: -abs(t[1]))[:n]


def main():
    players = load(PATH)
    print(f"Loaded {len(players)} players")
    feats = feature_names(players)
    print(f"Predicting {TARGET} from {len(feats)} stats")

    print("\nChoosing ridge strength by 5-fold cross-validation:")
    lam = cv_lambda(players, feats, [0.01, 0.1, 1, 10, 30, 100, 300])
    print(f"Chosen lambda = {lam:g}")

    # Hold-out evaluation
    rng = random.Random(1)
    idx = list(range(len(players)))
    rng.shuffle(idx)
    cut = int(len(idx) * 0.8)
    train = [players[i] for i in idx[:cut]]
    test = [players[i] for i in idx[cut:]]
    m = OverallModel(train, feats, lam)
    y = [p[TARGET] for p in test]
    pred = [m.predict(p) for p in test]
    rmse, mae, r2 = metrics(y, pred)
    my = sum(p[TARGET] for p in train) / len(train)
    base_rmse = math.sqrt(sum((v - my) ** 2 for v in y) / len(y))
    print(f"\nHold-out ({len(test)} unseen players):")
    print(f"  RMSE {rmse:.2f}  MAE {mae:.2f}  R^2 {r2:.3f}")
    print(f"  baseline (always guess mean) RMSE {base_rmse:.2f}")

    final = OverallModel(players, feats, lam)
    print("\nStats that move the rating most (standardized weights):")
    for f, w in final.top_drivers():
        print(f"  {f:20s} {w:+.2f}")

    print("\nSample guesses (final model, first 8 players):")
    for p in players[:8]:
        g = final.predict(p)
        print(f"  row {p['id']:4d}  actual {p[TARGET]:3.0f}  guess {g:5.1f}  error {g - p[TARGET]:+.1f}")


if __name__ == "__main__":
    main()
