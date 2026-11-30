"""Step 10: does our scouting method beat just picking players at random?

Approach:
  * The 50-label budget is split so that one run can test both strategies
    fairly:
      - 15 labels go to a uniform RANDOM sample of the pool. This is an
        unbiased look at what random picking delivers.
      - 35 labels go to OUR METHOD (as in step 1): a diverse k-means
        sample (10 labels), then active learning (25 labels). Random-forest
        surrogates for OVR and Age pick players that look good, young and
        uncertain (optimistic distance-to-heaven).
    Our method may also use the 15 random rows it has already seen, so no
    label is wasted. Its 10 picks are the 10 best labelled players by TRUE
    d2h.
  * Quality score: d2h on true goals (max OVR, min Age). Both goals are
    normalised with bounds fixed from all 50 true labels, so both
    strategies are scored on the same scale. Lower d2h is better.
  * Two random baselines:
      A) "pick 10 at random": bootstrap 10 players from the 15 truly random
         labels. p = share of draws at least as good as our picks.
      B) "label 50 at random, keep the best 10" (same budget as ours).
         This cannot be bought, so it is simulated. A surrogate trained on
         all 50 labels predicts every pool player, plus resampled
         cross-validated residuals as noise. Each simulated draw labels 50
         random players and keeps the best 10. We count how often it beats
         our picks.
  * Verdict "yes" if our picks beat baseline A with p < 0.05 AND beat
    baseline B in at least 95% of simulations.
"""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
N_RANDOM = 15
N_INIT = 10
BATCH = 5
N_PICK = 10
SEED = 10
N_SIM = 4000


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        if not r or all(not v.strip() for v in r):
            continue
        vals = []
        for v in r:
            try:
                vals.append(float(v.strip()))
            except ValueError:
                vals.append(float("nan"))
        vals += [float("nan")] * (len(header) - len(vals))
        data.append(vals[:len(header)])
    return header, np.array(data, dtype=float)


header, D = load(DATA)
goal_cols = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
feat_names = [h for i, h in enumerate(header) if i not in goal_cols]
X = D[:, [header.index(h) for h in feat_names]]
col_mean = np.nanmean(X, axis=0)
col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
X = np.where(np.isnan(X), col_mean, X)
Z = np.nan_to_num(StandardScaler().fit_transform(X))
n = len(X)

labels = {}


def buy(i):
    i = int(i)
    if i in labels:
        return True
    if len(labels) >= BUDGET:
        return False
    try:
        y = label(i)
    except BudgetSpent:
        return False
    labels[i] = (float(y["OVR+"]), float(y["Age-"]))
    return True


def d2h(ovr, age, b):
    lo_o, hi_o, lo_a, hi_a = b
    no = np.clip((np.asarray(ovr) - lo_o) / (hi_o - lo_o + 1e-9), 0, 1)
    na = np.clip((np.asarray(age) - lo_a) / (hi_a - lo_a + 1e-9), 0, 1)
    return np.sqrt(((1 - no) ** 2 + na ** 2) / 2)


rng = np.random.RandomState(SEED)

# ---- 1) the random strategy's own unbiased sample ----
random_rows = [int(r) for r in rng.choice(n, N_RANDOM, replace=False)]
for r in random_rows:
    buy(r)

# ---- 2) our method: diverse start ----
km = KMeans(n_clusters=N_INIT, n_init=5, random_state=SEED).fit(Z)
for c in km.cluster_centers_:
    for j in np.argsort(((Z - c) ** 2).sum(1)):
        if int(j) not in labels:
            buy(j)
            break

# ---- 3) our method: active, optimistic d2h ----
it = 0
while len(labels) < BUDGET:
    idx = np.array(sorted(labels))
    Y = np.array([labels[i] for i in idx])
    mu, sd = [], []
    for k in range(2):
        rf = RandomForestRegressor(n_estimators=150, random_state=SEED + it, n_jobs=-1)
        rf.fit(Z[idx], Y[:, k])
        pt = np.stack([t.predict(Z) for t in rf.estimators_])
        mu.append(pt.mean(0))
        sd.append(pt.std(0))
    kappa = 1.0 if len(labels) < 40 else 0.3
    oo, oa = mu[0] + kappa * sd[0], mu[1] - kappa * sd[1]
    b = (min(oo.min(), Y[:, 0].min()), max(oo.max(), Y[:, 0].max()),
         min(oa.min(), Y[:, 1].min()), max(oa.max(), Y[:, 1].max()))
    score = d2h(oo, oa, b)
    taken = 0
    for j in np.argsort(score):
        if int(j) in labels:
            continue
        if not buy(j):
            break
        taken += 1
        if taken >= BATCH or len(labels) >= BUDGET:
            break
    it += 1
    if taken == 0:
        break

idx = np.array(sorted(labels))
Y = np.array([labels[i] for i in idx])
print(f"Labelled {spent()} players (budget {BUDGET}): {N_RANDOM} uniformly random, "
      f"{len(idx) - N_RANDOM} chosen by our method.")

bounds = (Y[:, 0].min(), Y[:, 0].max(), Y[:, 1].min(), Y[:, 1].max())
true_d = d2h(Y[:, 0], Y[:, 1], bounds)
order = np.argsort(true_d)[:N_PICK]
picks = [int(idx[o]) for o in order]
pick_d = true_d[order]
pick_mean = float(pick_d.mean())

pos = {int(r): k for k, r in enumerate(idx)}
rand_k = np.array([pos[r] for r in random_rows])
rand_d = true_d[rand_k]

print("\nOur method's 10 picks (true labels):")
print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'d2h':>6}")
for r, o in enumerate(order, 1):
    print(f"{r:>4} {int(idx[o]):>5} {Y[o, 0]:>6.1f} {Y[o, 1]:>5.1f} {true_d[o]:>6.3f}")

print(f"\nOur picks:        mean OVR {Y[order, 0].mean():.1f}, mean Age {Y[order, 1].mean():.1f}, "
      f"mean d2h {pick_mean:.3f}")
print(f"Random sample:    mean OVR {Y[rand_k, 0].mean():.1f}, mean Age {Y[rand_k, 1].mean():.1f}, "
      f"mean d2h {rand_d.mean():.3f}  (n={N_RANDOM}, true labels)")

# ---- baseline A: pick 10 at random (bootstrap from the true random sample) ----
boot = np.array([rng.choice(rand_d, N_PICK, replace=True).mean() for _ in range(N_SIM)])
p_a = float((np.sum(boot <= pick_mean) + 1) / (N_SIM + 1))
print(f"\nBaseline A - pick 10 at random: mean d2h {boot.mean():.3f} "
      f"(95% range {np.percentile(boot, 2.5):.3f}-{np.percentile(boot, 97.5):.3f}); "
      f"p(random >= ours) = {p_a:.4f}")

# ---- baseline B: label 50 at random, keep the best 10 (simulated) ----
kf = KFold(5, shuffle=True, random_state=SEED)
sim_pred, resid = [], []
for k in range(2):
    rf = RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)
    cvp = cross_val_predict(rf, Z[idx], Y[:, k], cv=kf)
    resid.append(Y[:, k] - cvp)
    rf.fit(Z[idx], Y[:, k])
    sim_pred.append(rf.predict(Z))
resid = np.column_stack(resid)
print(f"Surrogate CV MAE: OVR {np.mean(np.abs(resid[:, 0])):.2f}, "
      f"Age {np.mean(np.abs(resid[:, 1])):.2f}")

sim_best = np.empty(N_SIM)
for s in range(N_SIM):
    rows = rng.choice(n, BUDGET, replace=False)
    e = resid[rng.randint(0, len(resid), BUDGET)]
    o = sim_pred[0][rows] + e[:, 0]
    a = sim_pred[1][rows] + e[:, 1]
    known = np.isin(rows, idx)
    if known.any():
        kr = np.array([pos[int(r)] for r in rows[known]])
        o[known], a[known] = Y[kr, 0], Y[kr, 1]
    sim_best[s] = np.sort(d2h(o, a, bounds))[:N_PICK].mean()
win_b = float(np.mean(pick_mean < sim_best))
print(f"Baseline B - label 50 at random, keep best 10 (simulated): mean d2h "
      f"{sim_best.mean():.3f} (95% range {np.percentile(sim_best, 2.5):.3f}-"
      f"{np.percentile(sim_best, 97.5):.3f}); our method wins {win_b:.0%} of simulations")

yes = p_a < 0.05 and win_b >= 0.95
print("\nAnswer: " + (
    "YES - our scouting method finds clearly better (higher-rated, younger) players "
    "than random picking, even random picking with the same label budget."
    if yes else
    "NO - the evidence does not show that our method reliably beats random picking."))
print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))
