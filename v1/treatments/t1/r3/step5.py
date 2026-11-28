"""Step 5: Why are the low-rated players low-rated?

Approach:
  1. Load fifa1000.csv. Row numbers count data rows from 0.
  2. "Low-rated" means the bottom 25% of players by overall rating (OVR+).
  3. First, a simple look: for each stat, how far below the rest are the
     low-rated players? This gap is measured in standard deviations.
  4. Many stats move together, so a raw gap alone does not say which stats
     drive the rating. To handle this, fit a ridge regression of OVR on all
     stats at once. The features are standardized, and the penalty is picked
     by 5-fold cross-validation. Age and a goalkeeper flag are included as
     controls, but they are not counted as stats to blame.
  5. Blame for a stat = its weight in the model x (low group's average minus
     the overall average, in standardized units). This is the number of OVR
     points the stat costs the low group. These blames add up to the low
     group's rating gap.
  6. The 3 stats with the most negative blame are the most to blame.
     A bootstrap shows how often each stat lands in the top 3.
"""
import csv
import json
import os
import random
import statistics

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
CONTROLS = ["Age-"]
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF"]
GKS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
LOW_SHARE = 0.25
LAMBDAS = [1.0, 10.0, 30.0, 100.0, 300.0]
FOLDS = 5
BOOT = 20
SEED = 0


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c.strip() for c in reader.fieldnames if c is not None]
        rows = []
        for r in reader:
            row = {}
            for k, v in r.items():
                if k is None or v is None:
                    continue
                v = v.strip()
                try:
                    row[k.strip()] = float(v)
                except ValueError:
                    pass
            rows.append(row)
    return cols, rows


def is_gk(r):
    hits = 0
    for a, b in zip(FACE, GKS):
        x, y = r.get(a), r.get(b)
        if x is not None and y is not None and abs(x - y) < 0.5:
            hits += 1
    return hits >= 4


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        p = M[col][col]
        if abs(p) < 1e-12:
            continue
        rowc = M[col]
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col] / p
                rowr = M[r]
                for c in range(col, n + 1):
                    rowr[c] -= f * rowc[c]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def ridge_fit(Z, y, lam):
    """Z already standardized. Returns (intercept, weights)."""
    d = len(Z[0])
    ym = statistics.fmean(y)
    zm = [statistics.fmean(row[j] for row in Z) for j in range(d)]
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for row, yi in zip(Z, y):
        zc = [row[j] - zm[j] for j in range(d)]
        yc = yi - ym
        for j in range(d):
            zj = zc[j]
            if zj == 0.0:
                continue
            b[j] += zj * yc
            Aj = A[j]
            for k in range(j, d):
                Aj[k] += zj * zc[k]
    for j in range(d):
        for k in range(j):
            A[j][k] = A[k][j]
        A[j][j] += lam
    w = solve(A, b)
    a0 = ym - sum(wj * m for wj, m in zip(w, zm))
    return a0, w


def predict(a0, w, Z):
    return [a0 + sum(wj * zj for wj, zj in zip(w, row)) for row in Z]


def cv_mae(Z, y, lam):
    idx = list(range(len(Z)))
    random.Random(SEED).shuffle(idx)
    errs = []
    for f in range(FOLDS):
        test = idx[f::FOLDS]
        ts = set(test)
        train = [i for i in idx if i not in ts]
        a0, w = ridge_fit([Z[i] for i in train], [y[i] for i in train], lam)
        p = predict(a0, w, [Z[i] for i in test])
        errs.extend(abs(a - y[i]) for a, i in zip(p, test))
    return statistics.fmean(errs)


def blames(Z, w, low, stat_idx):
    n = len(Z)
    out = {}
    for j in stat_idx:
        m_all = sum(Z[i][j] for i in range(n)) / n
        m_low = statistics.fmean(Z[i][j] for i in low)
        out[j] = w[j] * (m_low - m_all)
    return out


def main():
    cols, rows = load(DATA)
    stats = [c for c in cols if c != TARGET and c not in CONTROLS]
    need = [TARGET] + stats + CONTROLS
    rows = [r for r in rows if all(r.get(c) is not None for c in need)]
    n = len(rows)
    print(f"Loaded {n} usable players from {DATA}")

    y = [r[TARGET] for r in rows]
    cut = sorted(y)[max(0, int(LOW_SHARE * n) - 1)]
    low = [i for i in range(n) if y[i] <= cut]
    rest = [i for i in range(n) if y[i] > cut]
    gk = [1.0 if is_gk(r) else 0.0 for r in rows]
    print(f"Low-rated group: OVR <= {cut:.0f} ({len(low)} players, "
          f"mean OVR {statistics.fmean(y[i] for i in low):.1f} vs "
          f"{statistics.fmean(y[i] for i in rest):.1f} for the rest)")
    print(f"Goalkeepers: {int(sum(gk[i] for i in low))} of the low group, "
          f"{int(sum(gk))} overall")

    feat_names = stats + CONTROLS + ["is_GK"]
    raw = [[r[c] for c in stats + CONTROLS] + [g] for r, g in zip(rows, gk)]
    d = len(feat_names)
    mu = [statistics.fmean(row[j] for row in raw) for j in range(d)]
    sd = [statistics.pstdev([row[j] for row in raw]) or 1.0 for j in range(d)]
    Z = [[(row[j] - mu[j]) / sd[j] for j in range(d)] for row in raw]
    stat_idx = list(range(len(stats)))

    # Simple view: raw gaps.
    print("\nBiggest raw gaps (low group vs rest, in standard deviations):")
    gaps = []
    for j in stat_idx:
        gl = statistics.fmean(raw[i][j] for i in low)
        gr = statistics.fmean(raw[i][j] for i in rest)
        gaps.append(((gl - gr) / sd[j], stats[j], gl, gr))
    gaps.sort()
    print(f"  {'stat':<20} {'low avg':>8} {'rest avg':>9} {'gap sd':>7}")
    for g, name, gl, gr in gaps[:8]:
        print(f"  {name:<20} {gl:>8.1f} {gr:>9.1f} {g:>+7.2f}")

    # Model view: choose penalty.
    print("\nRidge model of OVR on all stats (cross-validated):")
    best = None
    for lam in LAMBDAS:
        e = cv_mae(Z, y, lam)
        print(f"  lambda={lam:<6} CV MAE={e:.2f}")
        if best is None or e < best[0]:
            best = (e, lam)
    lam = best[1]
    a0, w = ridge_fit(Z, y, lam)
    print(f"  chosen lambda={lam}")

    bl = blames(Z, w, low, stat_idx)
    total_gap = statistics.fmean(y[i] for i in low) - statistics.fmean(y)
    ctrl = blames(Z, w, low, range(len(stats), d))
    ranked = sorted(stat_idx, key=lambda j: (bl[j], j))

    # Bootstrap stability.
    rng = random.Random(SEED)
    top3_count = {j: 0 for j in stat_idx}
    for _ in range(BOOT):
        s = [rng.randrange(n) for _ in range(n)]
        Zb = [Z[i] for i in s]
        yb = [y[i] for i in s]
        lowb = [k for k, i in enumerate(s) if y[i] <= cut]
        if not lowb:
            continue
        a0b, wb = ridge_fit(Zb, yb, lam)
        bb = blames(Zb, wb, lowb, stat_idx)
        for j in sorted(stat_idx, key=lambda j: bb[j])[:3]:
            top3_count[j] += 1

    print(f"\nWhere the low group's {total_gap:+.1f} OVR points (vs average) come from:")
    print(f"  {'rank':>4} {'stat':<20} {'OVR pts':>8} {'weight':>7} {'top3 in boot':>13}")
    for k, j in enumerate(ranked[:10], 1):
        print(f"  {k:>4} {stats[j]:<20} {bl[j]:>+8.2f} {w[j]:>+7.2f}"
              f" {top3_count[j]:>6}/{BOOT}")
    print(f"  controls: " + ", ".join(f"{feat_names[j]} {v:+.2f}" for j, v in ctrl.items()))
    print("  'OVR pts' = model weight x how far below average the low group is;"
          " the most negative stats cost them the most.")

    top = [stats[j] for j in ranked[:3]]
    print("\nAnswer: the low-rated players are held back most by "
          + ", ".join(top) + ".")
    print("Note: this is an association from the rating model, not proof of cause.")
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
