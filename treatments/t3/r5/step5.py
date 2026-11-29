"""step5.py - Why are the low-rated players low-rated?

OVR+ is hidden and must be bought from the label oracle (max 50 rows per run).
Plan:
  1. Read the free columns of the 1,000 scout players.
  2. Spend the 50 labels on a sample that covers the whole quality range:
       - 30 labels go to a diverse k-means sample (one per cluster centre).
       - 20 labels are spread evenly over the quantiles of a free quality proxy
         (the mean face stat). This makes sure we see enough weak players.
  3. Learn how each stat goes with OVR+ on the labelled players. We use the
     Spearman rank correlation, which is robust with only 50 players.
  4. Fit a random forest + ridge blend for OVR+ and predict it for all 1,000
     players. The "low-rated" group is the bottom 25% of predicted OVR+
     (labelled players use their true OVR+). For every stat we measure the gap
     between the rest and the low group, in standard deviations.
  5. Blame of a stat = (its link with OVR+) x (how far behind low-rated players
     are on it). A stat is only to blame if it goes with a higher rating AND
     low-rated players are weak at it. A bootstrap over the labelled players
     shows how stable the top three are.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_KMEANS = 30
SEED = 0
LOW_FRAC = 0.25
N_BOOT = 300
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    names = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    pos = {h: i for i, h in enumerate(header)}
    X = np.array([[to_float(r[pos[c]]) if pos[c] < len(r) else np.nan for c in names]
                  for r in rows[1:]], dtype=float)
    return names, X


def rankdata(a):
    a = np.asarray(a, dtype=float)
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    return (start + (cnt - 1) / 2.0)[inv]


def spearman_cols(X, y):
    ry = rankdata(y)
    ry = ry - ry.mean()
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        rx = rankdata(X[:, j])
        rx = rx - rx.mean()
        den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
        out[j] = float((rx * ry).sum() / den) if den > 0 else 0.0
    return out


def main():
    rng = np.random.RandomState(SEED)
    names, X = load(PATH)
    n = len(X)
    print(f"Loaded {n} players with {len(names)} free columns.")

    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    r, c = np.where(np.isnan(X))
    X[r, c] = mu[c]
    Xs = StandardScaler().fit_transform(X)

    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            res = label(i)
        except BudgetSpent:
            return False
        v = to_float(res.get("OVR+"))
        if np.isnan(v):
            return False
        labels[i] = v
        return True

    # --- Label sample: diverse + spread over a free quality proxy ---
    km = KMeans(n_clusters=N_KMEANS, n_init=10, random_state=SEED).fit(Xs)
    for cen in km.cluster_centers_:
        d = ((Xs - cen) ** 2).sum(1)
        for i in np.argsort(d):
            if int(i) not in labels:
                buy(i)
                break
    fc = [names.index(c) for c in FACE if c in names]
    proxy = X[:, fc].mean(1) if fc else Xs.mean(1)
    order = np.argsort(proxy)
    left = BUDGET - spent()
    for q in np.linspace(0, 1, max(left, 1)):
        if spent() >= BUDGET:
            break
        pos = int(round(q * (n - 1)))
        for step in range(n):
            cand = [pos - step, pos + step]
            done = False
            for p_ in cand:
                if 0 <= p_ < n and int(order[p_]) not in labels:
                    done = buy(order[p_])
                    break
            if done or spent() >= BUDGET:
                break
    print(f"Labels used: {spent()} / {BUDGET}")

    idx = np.array(sorted(labels))
    y = np.array([labels[i] for i in idx])
    print(f"Labelled OVR+: mean {y.mean():.1f}, range {y.min():.0f}-{y.max():.0f}")

    # --- Predict OVR+ for everyone to define the low-rated group ---
    rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1).fit(Xs[idx], y)
    rg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25))).fit(Xs[idx], y)
    pred = 0.5 * rf.predict(Xs) + 0.5 * rg.predict(Xs)
    pred[idx] = y  # use true values where known
    cut = float(np.quantile(pred, LOW_FRAC))
    low = pred <= cut
    print(f"Low-rated group: bottom {LOW_FRAC:.0%} (OVR+ <= {cut:.1f}), {int(low.sum())} players")

    sd = X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    gap = (X[~low].mean(0) - X[low].mean(0)) / sd  # how far behind the low group is

    rho = spearman_cols(X[idx], y)
    blame = np.clip(rho, 0, None) * np.clip(gap, 0, None)

    # Bootstrap stability over labelled players.
    top3_count = np.zeros(len(names))
    for _ in range(N_BOOT):
        b = rng.randint(0, len(idx), len(idx))
        if np.unique(y[b]).size < 3:
            continue
        rb = spearman_cols(X[idx][b], y[b])
        bb = np.clip(rb, 0, None) * np.clip(gap, 0, None)
        top3_count[np.argsort(-bb)[:3]] += 1

    rank = np.argsort(-blame)
    print("\nStats most to blame for low ratings:")
    print(f"{'rank':>4} {'stat':<20} {'rho(OVR)':>9} {'low mean':>9} {'rest mean':>10} "
          f"{'gap(sd)':>8} {'blame':>7} {'top3%':>6}")
    for r_, j in enumerate(rank[:12], 1):
        print(f"{r_:>4} {names[j]:<20} {rho[j]:>+9.3f} {X[low, j].mean():>9.1f} "
              f"{X[~low, j].mean():>10.1f} {gap[j]:>+8.2f} {blame[j]:>7.3f} "
              f"{100 * top3_count[j] / N_BOOT:>5.0f}%")

    stats = [names[j] for j in rank[:3]]
    print("\nAnswer: low-rated players are low-rated mainly because they are weak at "
          + ", ".join(stats) + " - stats that go strongly with OVR+ and where they "
          "trail the rest of the players the most.")
    print(json.dumps({"stats": stats}))


if __name__ == "__main__":
    main()
