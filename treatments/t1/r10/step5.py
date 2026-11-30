"""Step 5: "Why are the low-rated players low-rated?"

Approach (at most 50 labels per run):
  1. Read the free columns for all 1,000 players. Goalkeepers are rated on
     their GK stats, so they would blur the picture. We detect them for free
     (best GK stats above the best face stats) and leave them out. Every
     outfield column is standardised over the outfield pool.
  2. Choose whom to label. Sort outfield players by a free quality proxy and
     label 50 of them at quantile positions that lean towards the low end.
     This puts plenty of low-rated players in the sample, but it still spans
     the whole range, so there is a "good" group to compare against.
  3. Buy OVR+ for those players. Split the labelled players into "low-rated"
     (bottom third by true OVR) and "the rest".
  4. For each free column, blame = gap x relevance, where
       gap       = mean z(rest) - mean z(low), i.e. how far the low-rated
                   players fall behind, in pool standard deviations;
       relevance = max(0, Pearson correlation of the column with OVR).
     A column is to blame when low-rated players are clearly worse at it AND
     it moves with the rating.
  5. A bootstrap over the labelled players shows how stable the top-3 is.
"""
import json
import math
import random

from oracle import label, spent, BudgetSpent
from step3 import load, proxy

BUDGET = 50
SEED = 2024
N_BOOT = 400
LOW_FRAC = 1 / 3
SKEW = 1.6  # >1 leans the sample towards low proxy values
FACE = ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY")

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
    labels[i] = float(g["OVR+"])
    return True


def is_gk(r):
    face = sorted((r[c] for c in FACE), reverse=True)
    gk = sorted((v for k, v in r.items() if k.startswith("GK")), reverse=True)
    if len(gk) < 3:
        return False
    return sum(gk[:3]) / 3 > sum(face[:3]) / 3


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def blame_scores(rows, ovr, Z, cols):
    order = sorted(rows, key=lambda i: ovr[i])
    k = max(2, int(round(len(order) * LOW_FRAC)))
    low, rest = order[:k], order[k:]
    ys = [ovr[i] for i in rows]
    out = {}
    for j, c in enumerate(cols):
        ml = sum(Z[i][j] for i in low) / len(low)
        mr = sum(Z[i][j] for i in rest) / len(rest)
        gap = mr - ml
        r = pearson([Z[i][j] for i in rows], ys)
        out[c] = (gap * max(0.0, r), gap, r, ml)
    return out


def main():
    rng = random.Random(SEED)
    header, pool = load()
    n = len(pool)
    cols = [h for h in header
            if not (h.endswith("+") or h.endswith("-"))]
    # Fill missing values with the column mean.
    for c in cols:
        vals = [r[c] for r in pool if r.get(c) is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for r in pool:
            if r.get(c) is None:
                r[c] = m

    outfield = [i for i in range(n) if not is_gk(pool[i])]
    acols = [c for c in cols if not c.startswith("GK")]
    print(f"Loaded {n} players; {len(outfield)} outfield, "
          f"{n - len(outfield)} goalkeepers left out.")

    # Standardise over the outfield pool.
    Z = {}
    mu, sd = {}, {}
    for c in acols:
        v = [pool[i][c] for i in outfield]
        m = sum(v) / len(v)
        s = math.sqrt(sum((x - m) ** 2 for x in v) / len(v)) or 1.0
        mu[c], sd[c] = m, s
    for i in outfield:
        Z[i] = [(pool[i][c] - mu[c]) / sd[c] for c in acols]

    # Label selection: skewed quantiles of the free proxy.
    q = {i: proxy(pool[i]) for i in outfield}
    srt = sorted(outfield, key=lambda i: q[i])
    m = len(srt)
    jitter = rng.random()
    picks = []
    for j in range(BUDGET):
        u = ((j + jitter) / BUDGET) ** SKEW
        idx = min(m - 1, int(u * m))
        while srt[idx] in picks and idx + 1 < m:
            idx += 1
        picks.append(srt[idx])
    for i in picks:
        buy(i)
    print(f"Oracle spent: {spent()} labels")

    rows = [i for i in labels if i in Z]
    ovr = labels
    ys = sorted(ovr[i] for i in rows)
    k = max(2, int(round(len(rows) * LOW_FRAC)))
    print(f"Labelled OVR range {ys[0]:.0f}-{ys[-1]:.0f}; "
          f"'low-rated' = bottom {k} (OVR <= {ys[k - 1]:.0f})")

    scores = blame_scores(rows, ovr, Z, acols)
    ranked = sorted(acols, key=lambda c: -scores[c][0])

    # Bootstrap stability of the top 3.
    top3_count = {c: 0 for c in acols}
    for _ in range(N_BOOT):
        b = [rows[rng.randrange(len(rows))] for _ in rows]
        if len(set(ovr[i] for i in b)) < 3:
            continue
        sc = blame_scores(b, ovr, Z, acols)
        for c in sorted(acols, key=lambda c: -sc[c][0])[:3]:
            top3_count[c] += 1

    print(f"\n{'column':>20} {'blame':>6} {'gap(sd)':>8} {'corr':>6} "
          f"{'low z':>6} {'boot top3':>9}")
    for c in ranked[:12]:
        b, gap, r, ml = scores[c]
        print(f"{c:>20} {b:>6.2f} {gap:>8.2f} {r:>6.2f} {ml:>6.2f} "
              f"{100 * top3_count[c] / N_BOOT:>8.0f}%")

    top = ranked[:3]
    print("\nAnswer: low-rated players are low-rated mostly because of weak "
          + ", ".join(top) + " (worst first). They sit furthest below the "
          "better players on these stats, and these stats track OVR most "
          "closely.")
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
