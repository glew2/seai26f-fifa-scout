"""step10.py - Does our scouting method beat just picking players at random?

The question is about the search method from step 1: diverse seed labels,
then optimistic (UCB) active learning on a utility of high OVR+ and youth.
Utility means the same thing as in steps 1, 4 and 6: OVR and youth, each
scaled to about [0, 1], with equal weight.

A fair test gives both strategies the same budget and judges them on true
labels. The label budget is 50, so it is split in half:

  1. Random arm (25 labels): pick 25 pool players at random and buy their
     labels. A scout who picks at random keeps the best 10 of those.
  2. Method arm (25 labels): 10 diverse seed players (nearest KMeans centres),
     then UCB active learning in batches of 5. Its picks are the best 10 of
     the 25 players it labelled. It never sees the random arm's labels. If it
     asks for a row the random arm already bought, that label is free.
  3. Score both on ONE shared utility scale, using all true labels.
  4. Compare:
       - mean true utility of the method's top 10 against the random arm's
         top 10 (same budget, same rule for picking the final 10),
       - against simply naming 10 players at random (the random sample mean),
       - share of picks in the pool's top 10% (bar estimated from the random
         sample, which is unbiased for the pool).
     For the noise in a single random draw, bootstrap the random strategy:
     resample 25 players from the random arm, keep the best 10, repeat. The
     p-value is the share of random runs that do at least as well as the
     method.
  5. Verdict "yes" if the method's top 10 beats the random top 10 and the
     bootstrap p-value is below 0.05.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
ARM = 25          # labels per strategy
N_SEED = 10
BATCH = 5
TOP_K = 10
SEED = 0
N_BOOT = 5000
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


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free_idx = [j for j, h in enumerate(header) if h not in goals]
    X = np.array([[num(r[j]) if j < len(r) else np.nan for j in free_idx]
                  for r in data], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    return [header[j] for j in free_idx], X


def engineer(X, cols):
    ci = {c: j for j, c in enumerate(cols)}
    face = X[:, [ci[c] for c in FACE if c in ci]]
    gk = X[:, [ci[c] for c in GK if c in ci]]
    srt = np.sort(face, axis=1)[:, ::-1]
    best = srt[:, 0]
    top3 = srt[:, :3].mean(1)
    gk_mean = gk.mean(1) if gk.shape[1] else np.zeros(len(X))
    role = np.maximum(top3, gk_mean)
    return np.column_stack([X, best, top3, gk_mean, role])


def utility(ovr, age, r):
    o_lo, o_hi, a_lo, a_hi = r
    o = (ovr - o_lo) / max(o_hi - o_lo, 1e-9)
    y = (a_hi - age) / max(a_hi - a_lo, 1e-9)
    return o + y


def main():
    rng = np.random.default_rng(SEED)
    cols, X = load(PATH)
    n = len(X)
    Z = StandardScaler().fit_transform(engineer(X, cols))
    print(f"Loaded {n} players, {len(cols)} free columns.")
    print(f"Budget split: {ARM} labels random arm, {ARM} labels method arm.")

    cache = {}  # every label bought this run: row -> (ovr, age)

    def buy(i):
        i = int(i)
        if i in cache:
            return True
        if spent() >= BUDGET:
            return False
        try:
            r = label(i)
        except BudgetSpent:
            return False
        cache[i] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    # ---- 1. random arm -----------------------------------------------------
    rand_rows = [int(i) for i in rng.choice(n, ARM, replace=False)]
    rand_rows = [i for i in rand_rows if buy(i)]
    print(f"Random arm labelled {len(rand_rows)} players (spent={spent()}).")

    # ---- 2. method arm (step-1 style search, own labels only) ---------------
    mlab = {}

    def mbuy(i):
        i = int(i)
        if i in mlab:
            return True
        if len(mlab) >= ARM or not buy(i):
            return False
        mlab[i] = cache[i]
        return True

    km = KMeans(n_clusters=N_SEED, n_init=10, random_state=SEED).fit(Z)
    for c in km.cluster_centers_:
        for i in np.argsort(np.linalg.norm(Z - c, axis=1)):
            if int(i) not in mlab:
                mbuy(i)
                break
    print(f"Method seed labels: {len(mlab)}")

    rnd = 0
    while len(mlab) < ARM:
        rnd += 1
        L = np.array(sorted(mlab))
        yo = np.array([mlab[i][0] for i in L])
        ya = np.array([mlab[i][1] for i in L])
        rf_o = RandomForestRegressor(n_estimators=200, random_state=SEED + rnd,
                                     n_jobs=-1).fit(Z[L], yo)
        rf_a = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                     random_state=SEED + rnd, n_jobs=-1).fit(Z[L], ya)
        to = np.stack([t.predict(Z) for t in rf_o.estimators_])
        ta = np.stack([t.predict(Z) for t in rf_a.estimators_])
        tu = utility(to, ta, (yo.min(), yo.max(), ya.min(), ya.max()))
        kappa = 1.5 * (1 - len(mlab) / ARM) + 0.3
        ucb = tu.mean(0) + kappa * tu.std(0)
        ucb[L] = -np.inf
        before = len(mlab)
        for i in np.argsort(-ucb)[:min(BATCH, ARM - len(mlab))]:
            mbuy(i)
        print(f"Method round {rnd}: kappa={kappa:.2f}, method labels={len(mlab)}, "
              f"spent={spent()}")
        if len(mlab) == before:
            break

    # ---- 3. shared utility scale ------------------------------------------
    allL = np.array(sorted(cache))
    ao = np.array([cache[i][0] for i in allL])
    aa = np.array([cache[i][1] for i in allL])
    urange = (ao.min(), ao.max(), aa.min(), aa.max())

    def u_of(rows):
        rows = list(rows)
        return np.array([utility(cache[i][0], cache[i][1], urange) for i in rows])

    rand_u = u_of(rand_rows)
    mrows = sorted(mlab)
    m_u = u_of(mrows)
    m_order = np.argsort(-m_u)[:TOP_K]
    picks = [int(mrows[j]) for j in m_order]
    pick_u = m_u[m_order]
    r_order = np.argsort(-rand_u)[:TOP_K]
    rand_top = [int(rand_rows[j]) for j in r_order]
    rand_top_u = rand_u[r_order]

    # ---- 4. comparisons -----------------------------------------------------
    m_mean = float(pick_u.mean())
    r_top_mean = float(rand_top_u.mean())
    r_any_mean = float(rand_u.mean())
    star_bar = float(np.percentile(rand_u, 90))

    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        s = rand_u[rng.integers(0, len(rand_u), ARM)]
        boots[b] = np.sort(s)[::-1][:TOP_K].mean()
    p = float((np.sum(boots >= m_mean) + 1) / (N_BOOT + 1))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    def summary(name, rows, us):
        o = np.mean([cache[i][0] for i in rows])
        a = np.mean([cache[i][1] for i in rows])
        print(f"  {name:<28} mean OVR {o:5.1f}  mean Age {a:5.1f}  "
              f"mean utility {np.mean(us):.3f}  in top 10%: "
              f"{int(np.sum(np.asarray(us) >= star_bar))}/{len(rows)}")

    print("\nMethod's top 10 (true labels):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'util':>6}")
    for r, (i, uu) in enumerate(zip(picks, pick_u), 1):
        print(f"{r:>4} {i:>5} {cache[i][0]:>6.1f} {cache[i][1]:>5.1f} {uu:>6.3f}")

    print("\nComparison on one shared utility scale (true labels):")
    summary("Method top 10 (25 labels)", picks, pick_u)
    summary("Random top 10 (25 labels)", rand_top, rand_top_u)
    summary("10 players named at random*", rand_rows, rand_u)
    print("  * all 25 random players: what naming players blind gives on average")
    print(f"\nRandom strategy, bootstrapped: best-10-of-25 mean utility "
          f"{boots.mean():.3f}, 95% range [{lo:.3f}, {hi:.3f}]")
    print(f"Method: {m_mean:.3f}  ->  lift over random top 10 "
          f"{m_mean - r_top_mean:+.3f}, over blind picks {m_mean - r_any_mean:+.3f}")
    print(f"Share of random runs at least as good as the method: p = {p:.4f}")

    yes = bool(m_mean > r_top_mean and p < 0.05)
    print("\nAnswer:")
    if yes:
        print("  Yes. With the same number of labels, the scouting method finds "
              "clearly better young, high-rated players than random picking.")
    else:
        print("  No clear win. With this budget the method's picks are not "
              "reliably better than the best of a random sample.")
    print("Note: one run with 25 labels per arm; the bootstrap reuses the 25 random "
          "players, so it can understate how lucky a random draw might get.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
