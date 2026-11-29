"""step5.py - Why are the low-rated players low-rated?

Approach (label budget: 50 players):
  1. Read the free columns for all 1,000 players (no labels needed).
  2. Build a free "quality proxy" for each player: the mean of his best three face
     stats, or his best goalkeeper stat if that is higher. This covers both outfield
     players and keepers.
  3. Spend the 50 labels on a stratified random sample over the proxy: split the
     players into 10 proxy bands and label 5 at random from each band. The sample
     then covers the whole rating range, including the low end the scout asks about.
  4. On the labelled players, call the bottom 30% by true OVR+ the "low-rated" group.
     For every free stat, measure:
       - deficit: how far the low group sits below the rest, in pooled standard
         deviations (positive means the low group is weaker on that stat),
       - rho: the Spearman correlation of the stat with OVR+.
     Blame = deficit * rho, counted only when both are positive. A stat is blamed
     when low-rated players are clearly weaker on it AND it tracks rating overall.
  5. Average the blame over 500 bootstrap resamples of the labelled players for
     stability. Report the 3 stats most to blame, worst first.
"""
import csv
import json
import os
import numpy as np
from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_BANDS = 10
LOW_Q = 30          # bottom 30% of labelled OVR = "low-rated"
N_BOOT = 500
RNG = np.random.default_rng(0)
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def num(v):
    try:
        return float(v)
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = rows[0]
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feat_idx = [i for i in range(len(header)) if i not in goal_idx]
    X = np.array([[num(r[i]) if i < len(r) else np.nan for i in feat_idx]
                  for r in rows[1:]], dtype=float)
    col_mean = np.nanmean(X, axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    rr, cc = np.where(np.isnan(X))
    X[rr, cc] = col_mean[cc]
    return [header[i] for i in feat_idx], X


labels = {}


def buy(i):
    i = int(i)
    if i in labels:
        return True
    if spent() >= BUDGET:
        return False
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else 0.0


def blame_scores(X, y):
    """Return (blame, deficit, rho) per feature for labelled data X, y."""
    thr = np.percentile(y, LOW_Q)
    low = y <= thr
    rest = ~low
    nf = X.shape[1]
    deficit = np.zeros(nf)
    rho = np.zeros(nf)
    if low.sum() < 2 or rest.sum() < 2:
        return np.zeros(nf), deficit, rho
    for k in range(nf):
        a, b = X[low, k], X[rest, k]
        sd = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
        deficit[k] = (b.mean() - a.mean()) / sd if sd > 1e-9 else 0.0
        rho[k] = spearman(X[:, k], y)
    blame = np.where((deficit > 0) & (rho > 0), deficit * rho, 0.0)
    return blame, deficit, rho


def main():
    feats, X = load(PATH)
    n = len(X)
    pos = {f: k for k, f in enumerate(feats)}
    print(f"Loaded {n} players, {len(feats)} free stats.")

    # Quality proxy from free columns.
    face = [pos[f] for f in FACE if f in pos]
    gk = [pos[f] for f in GK if f in pos]
    proxy = np.zeros(n)
    if face:
        proxy = (-np.sort(-X[:, face], axis=1))[:, :3].mean(1)
    if gk:
        proxy = np.maximum(proxy, X[:, gk].max(1))

    # Stratified random sample across proxy bands.
    order = np.argsort(proxy, kind="mergesort")
    bands = np.array_split(order, N_BANDS)
    per = BUDGET // N_BANDS
    extra = BUDGET - per * N_BANDS
    for b_i, band in enumerate(bands):
        want = per + (1 if b_i < extra else 0)
        for j in RNG.permutation(band)[:want]:
            if not buy(j):
                break
    print(f"Labels bought: {spent()} / {BUDGET}")

    idx = np.array(sorted(labels))
    y = np.array([labels[i]["OVR+"] for i in idx], dtype=float)
    Xl = X[idx]
    thr = np.percentile(y, LOW_Q)
    low = y <= thr
    print(f"Labelled OVR range {y.min():.1f}..{y.max():.1f}; "
          f"low-rated = OVR <= {thr:.1f} ({int(low.sum())} players)")

    blame, deficit, rho = blame_scores(Xl, y)

    # Bootstrap for stability.
    boot = np.zeros(len(feats))
    m = len(y)
    used = 0
    for _ in range(N_BOOT):
        b = RNG.integers(0, m, m)
        if len(set(y[b])) < 3:
            continue
        boot += blame_scores(Xl[b], y[b])[0]
        used += 1
    boot = boot / max(used, 1)
    final = 0.5 * blame + 0.5 * boot

    rank = np.argsort(-final, kind="mergesort")
    print("\nStats where low-rated players fall short (worst first):")
    print(f"{'stat':>20} {'low mean':>9} {'rest mean':>10} {'deficit(sd)':>12} "
          f"{'rho':>6} {'blame':>7}")
    for k in rank[:10]:
        print(f"{feats[k]:>20} {Xl[low, k].mean():>9.1f} {Xl[~low, k].mean():>10.1f} "
              f"{deficit[k]:>12.2f} {rho[k]:>6.2f} {final[k]:>7.3f}")

    top = [feats[k] for k in rank[:3]]
    print("\nAnswer: low-rated players are low-rated mainly because of weak "
          + ", ".join(top) + ".")
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
