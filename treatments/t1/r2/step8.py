"""Step 8: which one stat should each youngster work on to raise his rating most?

The scout wants one concrete training focus per young player.

How it works:
  1. Load fifa1000.csv. Row numbers count data rows from 0. A missing or
     non-numeric value is filled with the column mean.
  2. Only stats a player can actually train are candidates:
       - not OVR+ (the goal itself) and not Age-
       - not the six card summary stats (PAC, SHO, PAS, DRI, DEF, PHY).
         They are averages of the detailed stats, so they cannot be
         trained directly.
       - not Weak foot or Skill moves. These are 1-5 star scales, not
         0-99 stats.
  3. How much a stat is worth depends on the kind of player. A keeper gains
     from GK Diving, a striker from Finishing. So each youngster gets his own
     local model:
       - Find his K most similar players in standardized trainable stats.
       - Fit a linear ridge regression of OVR+ on those stats, using only
         these neighbours.
  4. The gain for stat j is the slope (OVR points per stat point) times a
     realistic improvement of +STEP points, capped at 99. The stat with the
     largest expected OVR gain is the advice.
  5. Stability check: the local fit is repeated with K-30 and K+30 neighbours,
     and the script reports whether the advice stays the same.
"""
import csv
import json
import os

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
EXCLUDE = {TARGET, AGE, "PAC", "SHO", "PAS", "DRI", "DEF", "PHY",
           "Weak foot", "Skill moves"}
K = 150
K_CHECK = [K - 30, K + 30]
LAMBDA = 5.0
STEP = 10.0
CAP = 99.0


def to_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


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
        if abs(m[c][c]) < 1e-12:
            m[c][c] = 1e-12
        rowc = m[c]
        piv = rowc[c]
        for r in range(c + 1, n):
            f = m[r][c] / piv
            if f:
                rowr = m[r]
                for k in range(c, n + 1):
                    rowr[k] -= f * rowc[k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = m[i][n] - sum(m[i][k] * x[k] for k in range(i + 1, n))
        x[i] = s / m[i][i]
    return x


def ridge_fit(X, y, idx, lam):
    """Ridge on rows idx; X rows start with an intercept 1.0 (not penalized)."""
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
        if a > 0:
            A[a][a] += lam
    return solve(A, b)


def gains_for(i, order, X, y, k, feats, sd, raw):
    """Expected OVR gain per stat for player i, from a local ridge model."""
    idx = order[:k]
    w = ridge_fit(X, y, idx, LAMBDA)
    gains = {}
    for j, c in enumerate(feats, start=1):
        slope = w[j] / sd[c]  # OVR points per raw stat point
        room = max(min(STEP, CAP - raw[c][i]), 0.0)
        gains[c] = slope * room
    return gains


def best_of(gains):
    return sorted(gains, key=lambda c: (-gains[c], c))


def main():
    header, rows = load(DATA_PATH)
    n = len(rows)
    feats = [c for c in header if c not in EXCLUDE]

    mean, sd = {}, {}
    for c in header:
        vals = [r[c] for r in rows if r.get(c) is not None]
        mu = sum(vals) / len(vals) if vals else 0.0
        var = sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1)
        mean[c], sd[c] = mu, (var ** 0.5) or 1.0
    raw = {c: [r[c] if r.get(c) is not None else mean[c] for r in rows]
           for c in header}
    y = raw[TARGET]
    Z = [[(raw[c][i] - mean[c]) / sd[c] for c in feats] for i in range(n)]
    X = [[1.0] + z for z in Z]

    print(f"Loaded {n} players from {DATA_PATH}")
    print(f"Trainable stats considered: {len(feats)} "
          f"(excluded: {', '.join(sorted(EXCLUDE))})")
    print(f"Local ridge model: {K} most similar players, lambda={LAMBDA:g}; "
          f"gain = slope x min(+{STEP:.0f}, {CAP:.0f} - current)\n")

    advice = {}
    print(f"{'row':>4} {'age':>4} {'OVR':>4}  {'work on':<20} {'now':>4} "
          f"{'+OVR':>6}  runner-up (+OVR)                stable?")
    for i in YOUNGSTERS:
        if not 0 <= i < n:
            print(f"{i:>4}  (row not in data, skipped)")
            continue
        zi = Z[i]
        dist = [sum((a - b) ** 2 for a, b in zip(zi, Z[t])) for t in range(n)]
        order = sorted(range(n), key=lambda t: (dist[t], t))

        gains = gains_for(i, order, X, y, K, feats, sd, raw)
        ranked = best_of(gains)
        top = ranked[0]
        advice[str(i)] = top

        checks = []
        for k in K_CHECK:
            g2 = gains_for(i, order, X, y, min(k, n), feats, sd, raw)
            checks.append(best_of(g2)[0])
        same = sum(1 for c in checks if c == top)
        second = ranked[1]
        print(f"{i:>4} {raw[AGE][i]:>4.0f} {y[i]:>4.0f}  {top:<20} "
              f"{raw[top][i]:>4.0f} {gains[top]:>+6.2f}  "
              f"{second:<20} ({gains[second]:+.2f})   "
              f"{same}/{len(checks)} alt K agree")

    print("\n(+OVR = expected rating gain if this one stat improves by up to "
          f"{STEP:.0f} points, judged from similar players.")
    print(" An estimate from the data, not a promise: training also depends "
          "on the player.)")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
