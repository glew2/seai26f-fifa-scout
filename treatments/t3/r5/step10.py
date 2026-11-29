"""step10.py - Does our scouting method beat just picking players at random?

OVR+ and Age- are hidden and must be bought from the label oracle (max 50 rows).
We split the budget into two arms and compare them on true labels.

Plan:
  1. Read the free columns and add role-aware features, as in earlier steps.
  2. Random arm (15 labels): draw 15 players uniformly at random and label them.
     Their true goodness shows what "picking at random" gives.
  3. Method arm (35 labels): our scouting method from steps 1, 4 and 6.
       - 15 labels go to a diverse k-means sample.
       - 20 labels go to active-learning batches of 5. A random forest + ridge
         blend gives an optimistic score that favours good young players.
     Rows from the random arm are excluded, so the two arms stay independent.
     The method's 10 picks are its labelled players with the best true goodness.
  4. Goodness = 1 - distance to the ideal point (highest OVR, youngest age).
     Bounds come from all labelled players, so both arms share one scale.
  5. Compare the method's 10 picks with the random players:
       - mean goodness, mean OVR and mean age,
       - a one-sided permutation test on the difference in mean goodness,
       - a bootstrap 95% confidence interval for that difference.
     As a harder check, we also compare against the best 10 of the 15 random
     players. This is "random labelling, then pick the best".
  6. Verdict "yes" if the method's picks have higher mean goodness than random
     picks and the permutation p-value is below 0.05.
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
N_RANDOM = 15
N_INIT = 15
BATCH = 5
N_PICKS = 10
SEED = 0
N_PERM = 10000
N_BOOT = 5000
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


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


def engineer(X, names):
    def cols(lst):
        return [names.index(c) for c in lst if c in names]

    extra = []
    fc = cols(FACE)
    F = None
    if fc:
        F = np.sort(X[:, fc], axis=1)[:, ::-1]
        extra += [F[:, 0], F[:, :2].mean(1), F[:, :3].mean(1), F.mean(1)]
    gc = cols(GK)
    if gc:
        g = X[:, gc].mean(1)
        extra += [g, np.maximum(g, F[:, :3].mean(1) if F is not None else g)]
    oc = [i for i, c in enumerate(names) if c not in FACE and c not in GK
          and c not in ("Weak foot", "Skill moves")]
    if oc:
        O = np.sort(X[:, oc], axis=1)[:, ::-1]
        extra += [O[:, :10].mean(1), O[:, :15].mean(1)]
    rc = cols(["Reactions", "Composure"])
    if rc:
        extra.append(X[:, rc].mean(1))
    return np.column_stack([X] + extra) if extra else X


def goodness(ovr, age, lo_o, hi_o, lo_a, hi_a):
    on = (np.asarray(ovr) - lo_o) / max(hi_o - lo_o, 1e-9)
    an = (np.asarray(age) - lo_a) / max(hi_a - lo_a, 1e-9)
    return 1.0 - np.sqrt(((1 - on) ** 2 + an ** 2) / 2)


def perm_test(a, b, rng, n=N_PERM):
    """One-sided: is mean(a) > mean(b)?"""
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b])
    na = len(a)
    cnt = 0
    for _ in range(n):
        p = rng.permutation(pool)
        if p[:na].mean() - p[na:].mean() >= obs - 1e-12:
            cnt += 1
    return float(obs), (cnt + 1) / (n + 1)


def boot_ci(a, b, rng, n=N_BOOT):
    d = [a[rng.randint(0, len(a), len(a))].mean() - b[rng.randint(0, len(b), len(b))].mean()
         for _ in range(n)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    rng = np.random.RandomState(SEED)
    names, X = load(PATH)
    n = len(X)
    print(f"Loaded {n} players with {len(names)} free columns.")
    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    r, c = np.where(np.isnan(X))
    X[r, c] = mu[c]

    XF = engineer(X, names)
    Xs = StandardScaler().fit_transform(XF)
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
        o, a = to_float(res.get("OVR+")), to_float(res.get("Age-"))
        if np.isnan(o) or np.isnan(a):
            return False
        labels[i] = (o, a)
        return True

    # --- Random arm ---
    rand_rows = []
    for i in rng.permutation(n):
        if len(rand_rows) >= N_RANDOM or spent() >= BUDGET:
            break
        if buy(i):
            rand_rows.append(int(i))
    rand_set = set(rand_rows)
    print(f"Random arm labelled: {len(rand_rows)}")

    # --- Method arm ---
    method = []

    def buy_m(i):
        i = int(i)
        if i in rand_set or i in method:
            return False
        if buy(i):
            method.append(i)
            return True
        return False

    km = KMeans(n_clusters=N_INIT, n_init=10, random_state=SEED).fit(Xs)
    for cen in km.cluster_centers_:
        d = ((Xs - cen) ** 2).sum(1)
        for i in np.argsort(d):
            if int(i) not in rand_set and int(i) not in method:
                buy_m(i)
                break
    print(f"Method starting sample labelled: {len(method)}")

    def fit_predict(idx):
        yo = np.array([labels[i][0] for i in idx])
        ya = np.array([labels[i][1] for i in idx])
        out = {}
        for key, y in (("o", yo), ("a", ya)):
            rf = RandomForestRegressor(n_estimators=200, random_state=SEED,
                                       min_samples_leaf=2, n_jobs=-1).fit(Xs[idx], y)
            rg = make_pipeline(StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 4, 25))).fit(Xs[idx], y)
            trees = np.stack([t.predict(Xs) for t in rf.estimators_])
            out[key] = (0.5 * trees.mean(0) + 0.5 * rg.predict(Xs), trees.std(0))
        return out, yo, ya

    while spent() < BUDGET:
        idx = np.array(sorted(method))  # the method learns from its own labels only
        p, yo, ya = fit_predict(idx)
        mo, so = p["o"]
        ma, sa = p["a"]
        lo_o, hi_o = min(yo.min(), mo.min()), max(yo.max(), mo.max())
        lo_a, hi_a = min(ya.min(), ma.min()), max(ya.max(), ma.max())
        k = 1.0 * (1 - spent() / BUDGET) + 0.3
        acq = goodness(mo + k * so, ma - k * sa, lo_o, hi_o, lo_a, hi_a)
        acq[idx] = -np.inf
        acq[rand_rows] = -np.inf
        bought = 0
        for i in np.argsort(-acq):
            if bought >= BATCH or spent() >= BUDGET or not np.isfinite(acq[i]):
                break
            if buy_m(i):
                bought += 1
        if bought == 0:
            break
        print(f"Labelled so far: {spent()} (method {len(method)}, random {len(rand_rows)})")
    print(f"Labels used: {spent()} / {BUDGET}")

    # --- Common goodness scale over all labelled players ---
    all_idx = sorted(labels)
    ao = np.array([labels[i][0] for i in all_idx])
    aa = np.array([labels[i][1] for i in all_idx])
    lo_o, hi_o, lo_a, hi_a = ao.min(), ao.max(), aa.min(), aa.max()

    def g_of(rows):
        return goodness([labels[i][0] for i in rows], [labels[i][1] for i in rows],
                        lo_o, hi_o, lo_a, hi_a)

    gm = g_of(method)
    picks = [method[j] for j in np.argsort(-gm)[:N_PICKS]]
    g_pick = g_of(picks)
    g_rand = g_of(rand_rows)
    g_rand_best = np.sort(g_rand)[::-1][:N_PICKS]

    def summary(name, rows, g):
        o = np.mean([labels[i][0] for i in rows])
        a = np.mean([labels[i][1] for i in rows])
        print(f"  {name:<34} n={len(rows):>2}  goodness {np.mean(g):.3f}  "
              f"OVR {o:5.1f}  age {a:4.1f}")

    print("\nTrue-label comparison:")
    summary("Method picks (top 10)", picks, g_pick)
    summary("Random players (random picks)", rand_rows, g_rand)
    rb_rows = [rand_rows[j] for j in np.argsort(-g_rand)[:N_PICKS]]
    summary("Best 10 of random players", rb_rows, g_rand_best)
    summary("All method-labelled players", method, gm)

    diff, p = perm_test(g_pick, g_rand, rng)
    lo, hi = boot_ci(g_pick, g_rand, rng)
    print(f"\nMethod picks vs random picks: goodness diff {diff:+.3f}, "
          f"95% CI [{lo:+.3f}, {hi:+.3f}], one-sided permutation p = {p:.4f}")
    diff2, p2 = perm_test(g_pick, g_rand_best, rng)
    print(f"Harder check vs best 10 of random sample: diff {diff2:+.3f}, "
          f"one-sided permutation p = {p2:.4f}")
    beat = float(np.mean(g_pick[:, None] > g_rand[None, :]))
    print(f"Chance a method pick beats a random player: {beat:.0%}")

    print("\nMethod picks (true labels):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'good':>6}")
    for rk, i in enumerate(picks, 1):
        o, a = labels[i]
        print(f"{rk:>4} {i:>5} {o:>6.1f} {a:>5.1f} {float(g_of([i])[0]):>6.3f}")

    yes = diff > 0 and p < 0.05
    print("\nAnswer: " + ("Yes - our method finds clearly better young players than random picks."
                          if yes else
                          "No - the method's picks are not clearly better than random picks."))
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
