"""step4.py - Flag new scouting reports worth a closer look, one at a time.

"Worth a closer look" means the same thing as in step 1: a high overall
rating (OVR+) together with youth (low Age-). The utility is OVR and youth,
each scaled to about [0, 1], with equal weight.

Strategy (label budget: 50 pool players; stream players cannot be labelled):
  1. Before the stream starts, read the free columns of the 1,000-player
     pool and add summary features (best face stat, top-3 mean, keeper mean,
     best role score).
  2. Label 50 pool players in two parts:
       - 30 for coverage: the player nearest each of 30 KMeans centres.
       - 20 targeted: fit forests, then label the pool players with the
         highest optimistic (UCB) utility, in batches of 5. This makes the
         models sharper among the good, young players, where decisions matter.
  3. Fit final models: OVR = mean of ridge and extra trees; Age = mean of
     ridge and random forest. Predict utility for every pool player.
  4. Set a bar: the 90th percentile of predicted utility in the pool. A
     report is "worth a closer look" when its predicted utility clears that
     bar.
  5. Stream: read stream_reports.csv one row at a time, in file order.
     Fill missing values with the pool medians, predict, and decide at once.
     No report ever looks at later reports. As reports arrive, the bar is
     blended with the percentile of reports seen so far (pool weighted 1000,
     stream weighted by count). This keeps the flag rate near 10% if the
     stream is stronger or weaker than the pool.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
STREAM_PATH = os.path.join("..", "..", "..", "data", "stream_reports.csv")
BUDGET = 50
N_SEED = 30
BATCH = 5
SEED = 0
TOP_Q = 90.0  # flag reports above this percentile of predicted utility
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def num(v):
    v = v.strip()
    if v in ("", "?"):
        return np.nan
    try:
        return float(v)
    except ValueError:
        return np.nan


def read_header_rows(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return [h.strip() for h in rows[0]], rows[1:]


def load_pool(path):
    header, data = read_header_rows(path)
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free_idx = [j for j, h in enumerate(header) if h not in goals]
    X = np.array([[num(r[j]) if j < len(r) else np.nan for j in free_idx]
                  for r in data], dtype=float)
    return [header[j] for j in free_idx], X


def stream_reports(path, cols):
    """Yield one report at a time, in file order, as a vector in pool order."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = None
        for r in reader:
            if not r:
                continue
            if header is None:
                header = [h.strip() for h in r]
                pos = {h: j for j, h in enumerate(header)}
                continue
            yield np.array([num(r[pos[c]]) if c in pos and pos[c] < len(r)
                            else np.nan for c in cols], dtype=float)


def fill(X, med):
    X = np.array(X, dtype=float, copy=True)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[-1])
    return X


def engineer(X, cols):
    X = np.atleast_2d(X)
    ci = {c: j for j, c in enumerate(cols)}
    face = X[:, [ci[c] for c in FACE if c in ci]]
    gk = X[:, [ci[c] for c in GK if c in ci]]
    srt = np.sort(face, axis=1)[:, ::-1]
    best = srt[:, 0]
    top3 = srt[:, :3].mean(1)
    gk_mean = gk.mean(1) if gk.shape[1] else np.zeros(len(X))
    role = np.maximum(top3, gk_mean)
    return np.column_stack([X, best, top3, gk_mean, role])


def utility(ovr, age, rng_):
    o_lo, o_hi, a_lo, a_hi = rng_
    o = (ovr - o_lo) / max(o_hi - o_lo, 1e-9)
    y = (a_hi - age) / max(a_hi - a_lo, 1e-9)
    return o + y


def main():
    cols, Xp_raw = load_pool(PATH)
    med = np.nanmedian(Xp_raw, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xp = engineer(fill(Xp_raw, med), cols)
    n = len(Xp)
    sc = StandardScaler().fit(Xp)
    Zp = sc.transform(Xp)
    print(f"Pool: {n} players, {Xp.shape[1]} features (incl. engineered).")

    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            r = label(i)
        except BudgetSpent:
            return False
        labels[i] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    # ---- 1. coverage seed -------------------------------------------------
    km = KMeans(n_clusters=N_SEED, n_init=10, random_state=SEED).fit(Zp)
    for c in km.cluster_centers_:
        for i in np.argsort(np.linalg.norm(Zp - c, axis=1)):
            if int(i) not in labels:
                buy(i)
                break
    print(f"Coverage labels: {len(labels)}")

    # ---- 2. targeted labels (UCB on utility) ------------------------------
    rnd = 0
    while spent() < BUDGET:
        rnd += 1
        L = np.array(sorted(labels))
        yo = np.array([labels[i][0] for i in L])
        ya = np.array([labels[i][1] for i in L])
        rf_o = RandomForestRegressor(n_estimators=150, random_state=SEED + rnd,
                                     n_jobs=-1).fit(Zp[L], yo)
        rf_a = RandomForestRegressor(n_estimators=150, min_samples_leaf=2,
                                     random_state=SEED + rnd, n_jobs=-1).fit(Zp[L], ya)
        to = np.stack([t.predict(Zp) for t in rf_o.estimators_])
        ta = np.stack([t.predict(Zp) for t in rf_a.estimators_])
        tu = utility(to, ta, (yo.min(), yo.max(), ya.min(), ya.max()))
        ucb = tu.mean(0) + 0.8 * tu.std(0)
        ucb[L] = -np.inf
        before = spent()
        for i in np.argsort(-ucb)[:min(BATCH, BUDGET - spent())]:
            buy(i)
        print(f"Targeted round {rnd}: spent={spent()}")
        if spent() == before:
            break

    L = np.array(sorted(labels))
    yo = np.array([labels[i][0] for i in L])
    ya = np.array([labels[i][1] for i in L])
    urange = (yo.min(), yo.max(), ya.min(), ya.max())
    print(f"Labelled {len(L)} players: OVR {yo.min():.0f}-{yo.max():.0f}, "
          f"Age {ya.min():.0f}-{ya.max():.0f}")

    # ---- 3. final models ---------------------------------------------------
    def ridge():
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 40)))

    m_o = [ridge().fit(Xp[L], yo),
           ExtraTreesRegressor(n_estimators=300, random_state=SEED,
                               n_jobs=-1).fit(Xp[L], yo)]
    m_a = [ridge().fit(Xp[L], ya),
           RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                 random_state=SEED, n_jobs=-1).fit(Xp[L], ya)]

    def predict(X):
        o = np.mean([m.predict(X) for m in m_o], axis=0)
        a = np.mean([m.predict(X) for m in m_a], axis=0)
        return o, a, utility(o, a, urange)

    _, _, u_pool = predict(Xp)
    u_pool = u_pool.copy()
    # labelled pool players: use their true utility
    u_pool[L] = utility(yo, ya, urange)
    pool_bar = float(np.percentile(u_pool, TOP_Q))
    print(f"Pool bar (p{TOP_Q:.0f} of utility): {pool_bar:.3f}")

    # ---- 4. stream: decide on each report as it arrives -------------------
    flagged, seen_u = [], []
    print(f"\n{'row':>4} {'pred OVR':>8} {'pred Age':>8} {'util':>6} {'bar':>6}  decision")
    for k, x_raw in enumerate(stream_reports(STREAM_PATH, cols)):
        x = engineer(fill(x_raw[None, :], med), cols)
        o, a, u = predict(x)
        o, a, u = float(o[0]), float(a[0]), float(u[0])
        if seen_u:
            s_bar = float(np.percentile(seen_u, TOP_Q))
            w = len(seen_u) / (len(seen_u) + n)
            bar = (1 - w) * pool_bar + w * s_bar
        else:
            bar = pool_bar
        flag = u >= bar
        seen_u.append(u)
        if flag:
            flagged.append(k)
        print(f"{k:>4} {o:>8.1f} {a:>8.1f} {u:>6.3f} {bar:>6.3f}  "
              f"{'LOOK CLOSER' if flag else '-'}")

    print(f"\nReports read: {len(seen_u)}, flagged: {len(flagged)}")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
