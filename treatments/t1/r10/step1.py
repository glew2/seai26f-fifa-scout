"""Step 1: "Find me unusually good young players".

Approach (labels are expensive, at most 50 per run):
  1. Read the free columns for all 1,000 players and standardise them.
  2. Seed: label a few top players by a free "quality proxy" plus a diverse
     spread of players (farthest-point sampling) so the models see the
     whole range.
  3. Active search: fit ridge regressions that predict OVR+ and Age- from
     the free columns. Repeatedly label the unlabelled players with the best
     predicted "good AND young" score, with a small bonus for uncertainty,
     and refit after each batch.
  4. Rank only labelled players, using their true goals. Players are sorted
     by Pareto front (high OVR, low Age), then by z(OVR) - z(Age).
"""
import csv
import json
import math
import os

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_TOP_SEED = 8
N_DIVERSE_SEED = 12
BATCH = 5
RIDGE_LAMBDA = 5.0


# ---------------------------------------------------------------- data
def load():
    with open(DATA, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    free_idx = [i for i in range(len(header)) if i not in goal_idx]

    raw = []
    for r in body:
        vals = []
        for i in free_idx:
            try:
                vals.append(float(r[i]))
            except (ValueError, IndexError):
                vals.append(None)
        raw.append(vals)

    # Fill missing values with the column mean.
    d = len(free_idx)
    means = []
    for j in range(d):
        col = [v[j] for v in raw if v[j] is not None]
        means.append(sum(col) / len(col) if col else 0.0)
    for v in raw:
        for j in range(d):
            if v[j] is None:
                v[j] = means[j]
    return header, free_idx, raw


def standardise(raw):
    d = len(raw[0])
    n = len(raw)
    mu = [sum(r[j] for r in raw) / n for j in range(d)]
    sd = []
    for j in range(d):
        var = sum((r[j] - mu[j]) ** 2 for r in raw) / n
        sd.append(math.sqrt(var) if var > 1e-12 else 1.0)
    return [[(r[j] - mu[j]) / sd[j] for j in range(d)] for r in raw]


def quality_proxy(raw, header, free_idx):
    """Free estimate of overall: mean of the best three face stats, or of
    the best three GK stats if those are higher (goalkeepers)."""
    names = [header[i] for i in free_idx]
    face = [names.index(c) for c in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY") if c in names]
    gk = [j for j, c in enumerate(names) if c.startswith("GK")]
    out = []
    for r in raw:
        best = 0.0
        if face:
            best = sum(sorted((r[j] for j in face), reverse=True)[:3]) / 3
        if gk:
            best = max(best, sum(sorted((r[j] for j in gk), reverse=True)[:3]) / 3)
        out.append(best)
    return out


# ---------------------------------------------------------------- ridge
def solve(A, b):
    """Gaussian elimination with partial pivoting."""
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        if abs(piv) < 1e-12:
            continue
        for r in range(c + 1, n):
            f = M[r][c] / piv
            if f:
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][k] * x[k] for k in range(i + 1, n))
        x[i] = s / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0
    return x


def ridge_fit(X, y, lam):
    """Returns (intercept, weights, residual sd). The intercept is not penalised."""
    n, d = len(X), len(X[0])
    ym = sum(y) / n
    xm = [sum(r[j] for r in X) / n for j in range(d)]
    Xc = [[r[j] - xm[j] for j in range(d)] for r in X]
    yc = [v - ym for v in y]
    A = [[sum(Xc[i][a] * Xc[i][b] for i in range(n)) for b in range(d)] for a in range(d)]
    for a in range(d):
        A[a][a] += lam
    rhs = [sum(Xc[i][a] * yc[i] for i in range(n)) for a in range(d)]
    w = solve(A, rhs)
    b0 = ym - sum(w[j] * xm[j] for j in range(d))
    res = [y[i] - (b0 + sum(w[j] * X[i][j] for j in range(d))) for i in range(n)]
    rsd = math.sqrt(sum(r * r for r in res) / max(1, n - 1))
    return b0, w, rsd


def predict(model, x):
    b0, w, _ = model
    return b0 + sum(wj * xj for wj, xj in zip(w, x))


# ---------------------------------------------------------------- labelling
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
    labels[i] = (float(g["OVR+"]), float(g["Age-"]))
    return True


def farthest_points(Z, start, k, exclude):
    chosen = list(start)
    dist = [min(sum((a - b) ** 2 for a, b in zip(Z[i], Z[c])) for c in chosen)
            if chosen else float("inf") for i in range(len(Z))]
    out = []
    for _ in range(k):
        cand = [i for i in range(len(Z)) if i not in exclude and i not in out]
        if not cand:
            break
        nxt = max(cand, key=lambda i: dist[i])
        out.append(nxt)
        for i in range(len(Z)):
            dd = sum((a - b) ** 2 for a, b in zip(Z[i], Z[nxt]))
            if dd < dist[i]:
                dist[i] = dd
    return out


def zstats(vals):
    m = sum(vals) / len(vals)
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)) or 1.0
    return m, s


def pareto_rank(items):
    """items: {row: (ovr, age)} -> {row: front number} (0 is best).
    Higher OVR and lower Age are better."""
    rank, remaining, front = {}, set(items), 0
    while remaining:
        cur = []
        for i in remaining:
            oi, ai = items[i]
            dominated = any(
                (items[j][0] >= oi and items[j][1] <= ai)
                and (items[j][0] > oi or items[j][1] < ai)
                for j in remaining if j != i)
            if not dominated:
                cur.append(i)
        for i in cur:
            rank[i] = front
        remaining -= set(cur)
        front += 1
    return rank


def main():
    header, free_idx, raw = load()
    n = len(raw)
    Z = standardise(raw)
    proxy = quality_proxy(raw, header, free_idx)
    pz_m, pz_s = zstats(proxy)
    # Add the standardised proxy as an extra feature.
    X = [Z[i] + [(proxy[i] - pz_m) / pz_s] for i in range(n)]
    print(f"Loaded {n} players with {len(free_idx)} free columns.")

    # Seed: top players by the proxy, plus a diverse spread.
    top = sorted(range(n), key=lambda i: -proxy[i])[:N_TOP_SEED]
    for i in top:
        buy(i)
    for i in farthest_points(Z, top, N_DIVERSE_SEED, set(labels)):
        buy(i)
    print(f"Seed labels: {len(labels)}")

    # Active search, refitting after each batch.
    while len(labels) < BUDGET:
        rows = list(labels)
        Xl = [X[i] for i in rows]
        m_ovr = ridge_fit(Xl, [labels[i][0] for i in rows], RIDGE_LAMBDA)
        m_age = ridge_fit(Xl, [labels[i][1] for i in rows], RIDGE_LAMBDA)
        om, osd = zstats([labels[i][0] for i in rows])
        am, asd = zstats([labels[i][1] for i in rows])
        bonus = 0.25 * (m_ovr[2] / osd + m_age[2] / asd)
        scored = []
        for i in range(n):
            if i in labels:
                continue
            s = (predict(m_ovr, X[i]) - om) / osd - (predict(m_age, X[i]) - am) / asd
            scored.append((s + bonus * 0.0, i))
        scored.sort(reverse=True)
        bought = 0
        for _, i in scored[:BATCH]:
            if buy(i):
                bought += 1
        if bought == 0:
            break
        print(f"  labelled {len(labels)} (fit resid sd: OVR {m_ovr[2]:.2f}, Age {m_age[2]:.2f})")

    print(f"Oracle spent: {spent()} labels")

    # Final ranking uses true labels only.
    om, osd = zstats([v[0] for v in labels.values()])
    am, asd = zstats([v[1] for v in labels.values()])
    fronts = pareto_rank(labels)

    def util(i):
        return (labels[i][0] - om) / osd - (labels[i][1] - am) / asd

    ranked = sorted(labels, key=lambda i: (fronts[i], -util(i)))
    picks = ranked[:10]

    print("\nUnusually good young players (best first):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'front':>6} {'score':>7}")
    for k, i in enumerate(picks, 1):
        o, a = labels[i]
        print(f"{k:>4} {i:>5} {o:>6.1f} {a:>5.1f} {fronts[i]:>6} {util(i):>7.2f}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
