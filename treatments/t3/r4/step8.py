"""step8.py - Which one stat should each youngster work on to raise his rating the most?

"This youngster" means each of the scout1000.csv rows 8, 263, 311, 398, 433, 443,
466, 477, 501 and 899.

Approach (label budget: 50 players):
  1. Read the free columns for all 1,000 players and standardise them.
  2. Spend the 50 labels where they help this question most:
       - the 10 youngsters themselves (10 labels),
       - their 3 nearest pool neighbours each, so the local picture around every
         youngster is known (up to 30 labels),
       - diverse k-means seeds for the rest, so a global model sees the whole pool.
  3. Model OVR+ as a linear function of the raw free stats. Ratings are weighted sums
     of stats, and the weights depend on the player's role, so each youngster gets
     two models:
       - a global ridge model on all labelled players,
       - a local ridge model that weights labelled players by their similarity to
         him (a Gaussian kernel on standardised stats).
     The local and global slopes are averaged. Bootstrap resamples (100) of the
     labelled players smooth the slopes.
  4. For each stat, the realistic gain is slope * room to improve, where the room is
     min(5 points, 99 - current value). A goalkeeper stat is only considered for a
     goalkeeper, and an outfield stat only for an outfielder. The stat with the
     largest expected gain is the advice.
"""
import csv
import json
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV, Ridge
from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
BUDGET = 50
NEIGH = 3
STEP = 5.0          # training gain, in stat points
CAP = 99.0
N_BOOT = 100
RNG = 0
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


def slopes(Xs, y, w, alpha, sd):
    """Ridge slopes in raw stat units (OVR points per stat point)."""
    m = Ridge(alpha=alpha).fit(Xs, y, sample_weight=w)
    return m.coef_ / sd


def main():
    feats, X = load(PATH)
    n = len(X)
    pos = {f: k for k, f in enumerate(feats)}
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    sd = np.where(scaler.scale_ > 1e-9, scaler.scale_, 1.0)
    print(f"Loaded {n} players, {len(feats)} free columns.")

    young = [y for y in YOUNGSTERS if 0 <= y < n]

    # 1. The youngsters themselves.
    for y in young:
        buy(y)
    # 2. Their nearest neighbours.
    for y in young:
        d = np.linalg.norm(Xs - Xs[y], axis=1)
        got = 0
        for j in np.argsort(d):
            if got >= NEIGH or spent() >= BUDGET:
                break
            if int(j) == y or int(j) in labels:
                continue
            if buy(j):
                got += 1
    print(f"Labels after youngsters + neighbours: {spent()}")
    # 3. Diverse seeds for the rest.
    left = BUDGET - spent()
    if left > 0:
        km = KMeans(n_clusters=left, n_init=5, random_state=RNG).fit(Xs)
        for c in km.cluster_centers_:
            d = np.linalg.norm(Xs - c, axis=1)
            for j in np.argsort(d):
                if int(j) not in labels:
                    buy(j)
                    break
    print(f"Labels bought: {spent()} / {BUDGET}")

    idx = np.array(sorted(labels))
    yl = np.array([labels[i]["OVR+"] for i in idx], dtype=float)
    Xl = Xs[idx]
    print(f"Labelled OVR range {yl.min():.1f}..{yl.max():.1f} (mean {yl.mean():.1f})")

    alpha = float(RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Xl, yl).alpha_)
    print(f"Ridge alpha (CV): {alpha:.3g}")

    d_all = np.linalg.norm(Xl[:, None, :] - Xl[None, :, :], axis=2)
    h = float(np.median(d_all[d_all > 0])) * 0.6 if (d_all > 0).any() else 1.0

    rng = np.random.default_rng(RNG)
    boots = [rng.integers(0, len(yl), len(yl)) for _ in range(N_BOOT)]

    gk_idx = [pos[f] for f in GK if f in pos]
    gk_set = set(gk_idx)
    skip = {pos[f] for f in ("Age-",) if f in pos}

    advice = {}
    print(f"\n{'row':>4} {'OVR':>5}  top stats to train (expected OVR gain for +{STEP:.0f})")
    for y in young:
        x = X[y]
        dist = np.linalg.norm(Xl - Xs[y], axis=1)
        w_loc = np.exp(-0.5 * (dist / h) ** 2) + 1e-3
        w_glob = np.ones(len(yl))
        coef = np.zeros(len(feats))
        for b in boots:
            if len(set(yl[b])) < 3:
                continue
            coef += 0.5 * slopes(Xl[b], yl[b], w_glob[b], alpha, sd)
            coef += 0.5 * slopes(Xl[b], yl[b], w_loc[b], alpha, sd)
        coef /= N_BOOT

        # Is he a goalkeeper? Best GK stat above his best outfield face stat.
        face = [pos[f] for f in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"] if f in pos]
        is_gk = bool(gk_idx) and face and x[gk_idx].max() > x[face].max()

        room = np.minimum(STEP, np.maximum(CAP - x, 0.0))
        gain = coef * room
        for k in range(len(feats)):
            if k in skip or (k in gk_set) != is_gk:
                gain[k] = -np.inf
            if feats[k] in ("Weak foot", "Skill moves"):
                room_k = min(1.0, max(5.0 - x[k], 0.0))  # star scales 1..5
                gain[k] = coef[k] * room_k if (not is_gk) else -np.inf
        order = np.argsort(-gain)
        best = feats[int(order[0])]
        advice[str(y)] = best
        own = labels.get(y, {}).get("OVR+", float("nan"))
        top = ", ".join(f"{feats[int(k)]} {gain[int(k)]:+.2f}" for k in order[:3])
        print(f"{y:>4} {own:>5.1f}  {'(GK) ' if is_gk else ''}{top}")

    print("\nAdvice: each youngster should work on the first stat listed above.")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
