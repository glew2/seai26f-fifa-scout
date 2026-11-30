"""Step 8: "Which one stat should this youngster work on to raise his rating
the most?"

Approach (at most 50 labels per run):
  1. Read the free columns for all 1,000 players. A player's rating is built
     from his detailed stats, and the weights depend on his position. So we
     describe each player's position by his stat *shape*: each detailed stat
     minus his own average stat. Players with a similar shape play a similar
     role, whatever their level. Goalkeepers are detected for free (best GK
     stats above the best face stats).
  2. Labels: first the 10 youngsters themselves. Then, for each youngster,
     the 20 unlabelled players closest in shape, and 4 of them bought at
     evenly spaced quality levels. Each local model then sees a range of
     ratings for the same kind of player.
  3. For each youngster, fit a local, kernel-weighted, non-negative ridge
     regression of OVR+ on the trainable detailed stats. The weights fall off
     with shape distance. Coefficients must be >= 0, because a better stat
     never lowers a rating. Goalkeepers use the GK stats and Reactions.
     Outfield players use the outfield detailed stats. Face stats
     (PAC...PHY) are left out because they are summaries, as are Weak foot,
     Skill moves and the goals.
  4. Gain of a stat = (OVR points per stat point) x (realistic improvement):
     10 points, capped by the room left below 99. The advice is the stat with
     the largest gain. A bootstrap over the labelled players shows how stable
     each answer is.
"""
import json
import math
import random

from oracle import label, spent, BudgetSpent
from step3 import load, proxy

BUDGET = 50
YOUNG = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
NEAR_POOL = 20
PER_YOUNG = 4
K_BW = 8
W_FLOOR = 0.02
LAM = 0.3
STEP = 10.0
CAP = 99.0
SWEEPS = 300
N_BOOT = 60
SEED = 808
FACE = ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY")
NOT_TRAINABLE = set(FACE) | {"Weak foot", "Skill moves"}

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
    face = sorted((r[c] for c in FACE if c in r), reverse=True)
    gk = sorted((v for k, v in r.items() if k.startswith("GK")), reverse=True)
    if len(gk) < 3 or len(face) < 3:
        return False
    return sum(gk[:3]) / 3 > sum(face[:3]) / 3


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def nn_ridge(rows, w, X, y, lam):
    """Weighted ridge with beta >= 0, solved by coordinate descent.
    X rows are pool-standardised. Returns beta (per sd)."""
    W = sum(w)
    d = len(X[rows[0]])
    xm = [sum(wi * X[i][j] for wi, i in zip(w, rows)) / W for j in range(d)]
    ym = sum(wi * y[i] for wi, i in zip(w, rows)) / W
    Xc = [[X[i][j] - xm[j] for j in range(d)] for i in rows]
    yc = [y[i] - ym for i in rows]
    A = [[sum(w[k] * Xc[k][a] * Xc[k][b] for k in range(len(rows)))
          for b in range(d)] for a in range(d)]
    bv = [sum(w[k] * Xc[k][a] * yc[k] for k in range(len(rows))) for a in range(d)]
    lamW = lam * W
    beta = [0.0] * d
    for _ in range(SWEEPS):
        change = 0.0
        for j in range(d):
            s = bv[j] - sum(A[j][k] * beta[k] for k in range(d) if k != j)
            nb = max(0.0, s / (A[j][j] + lamW)) if A[j][j] + lamW > 1e-12 else 0.0
            change = max(change, abs(nb - beta[j]))
            beta[j] = nb
        if change < 1e-7:
            break
    return beta


def main():
    rng = random.Random(SEED)
    header, pool = load()
    n = len(pool)
    cols = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    for c in cols:
        vals = [r[c] for r in pool if r.get(c) is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for r in pool:
            if r.get(c) is None:
                r[c] = m
    print(f"Loaded {n} players with {len(cols)} free columns.")

    detail = [c for c in cols if c not in NOT_TRAINABLE]
    out_cols = [c for c in detail if not c.startswith("GK")]
    gk_cols = [c for c in detail if c.startswith("GK")] + (
        ["Reactions"] if "Reactions" in detail else [])
    mu, sd = {}, {}
    for c in detail:
        v = [r[c] for r in pool]
        mu[c] = sum(v) / n
        sd[c] = math.sqrt(sum((x - mu[c]) ** 2 for x in v) / n) or 1.0

    # Shape (role) vectors: stat minus own mean, scaled by pool sd.
    shape = []
    for r in pool:
        m = sum(r[c] for c in detail) / len(detail)
        shape.append([(r[c] - m) / sd[c] for c in detail])
    gkflag = [is_gk(r) for r in pool]
    q = [proxy(r) for r in pool]

    # ---- labelling
    young = [i for i in YOUNG if 0 <= i < n]
    for i in young:
        buy(i)
    for y in young:
        cand = [i for i in range(n) if i not in labels and gkflag[i] == gkflag[y]]
        cand.sort(key=lambda i: dist(shape[i], shape[y]))
        near = sorted(cand[:NEAR_POOL], key=lambda i: q[i])
        if not near:
            continue
        k = min(PER_YOUNG, len(near))
        step = len(near) / k
        for j in range(k):
            buy(near[min(len(near) - 1, int((j + 0.5) * step))])
    # Spend anything left on players nearest to any youngster.
    if len(labels) < BUDGET:
        rest = sorted((i for i in range(n) if i not in labels),
                      key=lambda i: min(dist(shape[i], shape[y]) for y in young))
        for i in rest:
            if len(labels) >= BUDGET or not buy(i):
                break
    print(f"Oracle spent: {spent()} labels")

    Zs = {c: [(pool[i][c] - mu[c]) / sd[c] for i in range(n)] for c in detail}

    def advise(y, rows):
        cset = gk_cols if gkflag[y] else out_cols
        rows = [i for i in rows if gkflag[i] == gkflag[y]] or list(rows)
        ds = sorted(dist(shape[i], shape[y]) for i in rows if i != y)
        h = ds[min(K_BW, len(ds)) - 1] if ds else 1.0
        h = h if h > 1e-9 else 1.0
        w = [max(W_FLOOR, math.exp(-0.5 * (dist(shape[i], shape[y]) / h) ** 2))
             for i in rows]
        X = {i: [Zs[c][i] for c in cset] for i in set(rows)}
        beta = nn_ridge(rows, w, X, labels, LAM)
        gains = {}
        for j, c in enumerate(cset):
            per_pt = beta[j] / sd[c]
            room = max(0.0, min(STEP, CAP - pool[y][c]))
            gains[c] = (per_pt * room, per_pt, room)
        if max(g[0] for g in gains.values()) <= 0:
            # Fallback: weakest relevant stat by plain headroom.
            for c in cset:
                gains[c] = (1e-6 * gains[c][2], 0.0, gains[c][2])
        best = max(cset, key=lambda c: gains[c][0])
        return best, gains

    rows = list(labels)
    advice = {}
    for y in young:
        best, gains = advise(y, rows)
        votes = {}
        for _ in range(N_BOOT):
            b = [rows[rng.randrange(len(rows))] for _ in rows]
            if y not in b:
                b.append(y)
            bb, _ = advise(y, b)
            votes[bb] = votes.get(bb, 0) + 1
        advice[str(y)] = best
        top = sorted(gains, key=lambda c: -gains[c][0])[:3]
        role = "GK" if gkflag[y] else "outfield"
        print(f"\nRow {y} ({role}, OVR {labels[y]:.0f}):")
        print(f"  {'stat':>20} {'now':>5} {'OVR/pt':>7} {'room':>5} {'gain':>6}")
        for c in top:
            g, per, room = gains[c]
            print(f"  {c:>20} {pool[y][c]:>5.0f} {per:>7.3f} {room:>5.0f} {g:>6.2f}")
        print(f"  -> work on {best} (chosen in {100 * votes.get(best, 0) / N_BOOT:.0f}% "
              f"of bootstrap refits)")

    print("\nAdvice: the one stat each youngster should train to raise his "
          "rating the most:")
    for y in young:
        print(f"  row {y}: {advice[str(y)]}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
