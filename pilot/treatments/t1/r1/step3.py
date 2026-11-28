import random
import statistics

from step1 import load, DATA_PATH, OVR, AGE

EXCLUDE = {OVR, "_id", "_z", "_type"}


def feature_names(players, use_age=False):
    ex = set(EXCLUDE)
    if not use_age:
        ex.add(AGE)
    return [k for k in players[0] if k not in ex]


def solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        if abs(pv) < 1e-12:
            continue
        for r in range(c + 1, n):
            f = M[r][c] / pv
            if f:
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0
    return x


class Ridge:
    def __init__(self, feats, lam=1.0):
        self.feats = feats
        self.lam = lam

    def fit(self, rows):
        F = self.feats
        self.mu = {f: statistics.fmean(r[f] for r in rows) for f in F}
        self.sd = {f: (statistics.pstdev(r[f] for r in rows) or 1.0) for f in F}
        X = [[(r[f] - self.mu[f]) / self.sd[f] for f in F] for r in rows]
        y = [r[OVR] for r in rows]
        self.ym = statistics.fmean(y)
        yc = [v - self.ym for v in y]
        d = len(F)
        A = [[0.0] * d for _ in range(d)]
        b = [0.0] * d
        for x, t in zip(X, yc):
            for i in range(d):
                xi = x[i]
                b[i] += xi * t
                Ai = A[i]
                for j in range(i, d):
                    Ai[j] += xi * x[j]
        for i in range(d):
            for j in range(i):
                A[i][j] = A[j][i]
            A[i][i] += self.lam
        self.w = solve(A, b)
        return self

    def predict(self, r):
        return self.ym + sum(w * (r[f] - self.mu[f]) / self.sd[f]
                             for f, w in zip(self.feats, self.w))


def metrics(model, rows):
    errs = [model.predict(r) - r[OVR] for r in rows]
    rmse = (sum(e * e for e in errs) / len(errs)) ** 0.5
    mae = sum(abs(e) for e in errs) / len(errs)
    var = statistics.pvariance([r[OVR] for r in rows])
    r2 = 1 - (rmse ** 2) / var if var else 0.0
    w3 = sum(abs(e) <= 3 for e in errs) / len(errs)
    return rmse, mae, r2, w3


def cv_lambda(rows, feats, lams, k=5, seed=0):
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    best = None
    for lam in lams:
        tot = 0.0
        for i in range(k):
            test = [rows[j] for j in folds[i]]
            train = [rows[j] for f in range(k) if f != i for j in folds[f]]
            m = Ridge(feats, lam).fit(train)
            tot += metrics(m, test)[0]
        score = tot / k
        if best is None or score < best[0]:
            best = (score, lam)
    return best[1], best[0]


def run(rows_train, rows_test, feats, label):
    lam, cv = cv_lambda(rows_train, feats, [0.1, 1, 3, 10, 30, 100, 300])
    m = Ridge(feats, lam).fit(rows_train)
    rmse, mae, r2, w3 = metrics(m, rows_test)
    print(f"{label}: lambda={lam} (CV RMSE {cv:.2f}) | test RMSE {rmse:.2f}, "
          f"MAE {mae:.2f}, R2 {r2:.3f}, within 3 OVR: {w3:.0%}")
    return m


def main():
    players = load(DATA_PATH)
    print(f"Loaded {len(players)} players\n")

    rng = random.Random(42)
    idx = list(range(len(players)))
    rng.shuffle(idx)
    cut = int(len(idx) * 0.8)
    train = [players[i] for i in idx[:cut]]
    test = [players[i] for i in idx[cut:]]
    print(f"Train {len(train)} players, test {len(test)} players (held out)\n")

    mean_ovr = statistics.fmean(p[OVR] for p in train)
    base = (sum((p[OVR] - mean_ovr) ** 2 for p in test) / len(test)) ** 0.5
    print(f"Baseline (always guess {mean_ovr:.1f}): test RMSE {base:.2f}\n")

    feats = feature_names(players)
    model = run(train, test, feats, "Stats only      ")
    run(train, test, feature_names(players, use_age=True), "Stats + age      ")

    # Final model on all data for use
    final = Ridge(feats, model.lam).fit(players)

    print("\nMost influential stats (standardized weights):")
    ranked = sorted(zip(final.feats, final.w), key=lambda t: -abs(t[1]))[:10]
    for f, w in ranked:
        print(f"  {f:<20} {w:+.2f}")

    print("\nBiggest misses on held-out players (row, actual, guess):")
    worst = sorted(test, key=lambda p: -abs(model.predict(p) - p[OVR]))[:5]
    for p in worst:
        print(f"  row {p['_id']:>4}  actual {int(p[OVR])}  guess {model.predict(p):.1f}")

    print("\nSample guesses on held-out players:")
    print(f"{'row':>5} {'actual':>7} {'guess':>7}")
    for p in test[:8]:
        print(f"{p['_id']:>5} {int(p[OVR]):>7} {model.predict(p):>7.1f}")

    print("\nTo guess for a new player: build a dict with the stat columns "
          "and call final.predict(player).")


if __name__ == "__main__":
    main()
