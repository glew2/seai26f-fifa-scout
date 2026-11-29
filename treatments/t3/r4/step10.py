"""step10.py - Does our scouting method beat just picking players at random?

"Our scouting method" is the one from steps 1, 4, 6 and 7: look for players who are
good (high OVR+) and young (low Age-). Score = z(OVR) - z(Age).

Approach (label budget: 50 players):
  1. Read the free columns, add position-agnostic features, and standardise them.
  2. Split the budget into two independent parts:
       - RANDOM arm (15 labels): a simple random sample of the pool. It gives an
         unbiased picture of what a randomly picked player looks like. It also sets
         the z-score scale (population mean and spread of OVR and Age).
       - METHOD arm (35 labels): 10 diverse k-means seeds, then active learning.
         Ridge + random-forest models (trained on every label bought so far) pick
         the players with the best optimistic score, 5 at a time.
  3. The method's 10 picks are the method-arm players with the best TRUE score.
     All picks are verified, never guessed.
  4. Compare the method's picks with random picks:
       - Permutation test: method picks vs the random sample, on the mean score.
       - Bootstrap: draw many random "teams" of 10 from the random sample and see
         how often a random team matches the method's mean score.
       - Tougher baseline (for information only): a scout who labels 35 random
         players and keeps the best 10. This is simulated from a normal fit to the
         random sample.
  5. Verdict "yes" if the method's mean score is clearly higher (permutation
     p < 0.05 and above the 95th percentile of random teams), otherwise "no".
"""
import csv
import json
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
RANDOM_N = 15
SEED_N = 10
BATCH = 5
N_PICKS = 10
RNG = 0
N_PERM = 10000
N_BOOT = 10000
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


def engineer(X, feats):
    pos = {f: k for k, f in enumerate(feats)}
    extra = []
    face = [pos[f] for f in FACE if f in pos]
    if face:
        s = -np.sort(-X[:, face], axis=1)
        extra.append(s)
        extra.append(s[:, :3].mean(1, keepdims=True))
    gk = [pos[f] for f in GK if f in pos]
    if gk:
        extra.append(X[:, gk].max(1, keepdims=True))
        extra.append(X[:, gk].mean(1, keepdims=True))
    return np.hstack([X] + extra) if extra else X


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


class Model:
    """Average of ridge and random forest; the forest also gives an uncertainty."""

    def fit(self, X, y):
        self.r = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(X, y)
        self.f = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                       random_state=RNG).fit(X, y)
        return self

    def predict(self, X, with_std=False):
        trees = np.stack([t.predict(X) for t in self.f.estimators_])
        m = 0.5 * (self.r.predict(X) + trees.mean(0))
        return (m, trees.std(0)) if with_std else m


def arrays(rows):
    rows = np.array(sorted(rows), dtype=int)
    yo = np.array([labels[i]["OVR+"] for i in rows], dtype=float)
    ya = np.array([labels[i]["Age-"] for i in rows], dtype=float)
    return rows, yo, ya


def main():
    feats, X = load(PATH)
    n = len(X)
    Ps = StandardScaler().fit_transform(engineer(X, feats))
    rng = np.random.default_rng(RNG)
    print(f"Loaded {n} players, {len(feats)} free columns.")

    # 1. Random arm.
    random_rows = []
    for j in rng.permutation(n):
        if len(random_rows) >= RANDOM_N:
            break
        if buy(j):
            random_rows.append(int(j))
    print(f"Random arm: {len(random_rows)} players labelled.")

    # 2. Method arm: diverse seeds, then active learning.
    method_rows = []

    def mbuy(j):
        j = int(j)
        if j in labels:
            return False
        if buy(j):
            method_rows.append(j)
            return True
        return False

    km = KMeans(n_clusters=min(SEED_N, n), n_init=5, random_state=RNG).fit(Ps)
    for c in km.cluster_centers_:
        d = np.linalg.norm(Ps - c, axis=1)
        for j in np.argsort(d):
            if int(j) not in labels:
                mbuy(j)
                break
    print(f"Method seeds labelled: {len(method_rows)}")

    while spent() < BUDGET:
        idx, yo, ya = arrays(labels)
        mo, ma = Model().fit(Ps[idx], yo), Model().fit(Ps[idx], ya)
        po, uo = mo.predict(Ps, with_std=True)
        pa, ua = ma.predict(Ps, with_std=True)
        so, sa = max(yo.std(), 1e-9), max(ya.std(), 1e-9)
        remaining = BUDGET - spent()
        kappa = 1.0 if remaining > 15 else 0.3
        ucb = (po + kappa * uo - yo.mean()) / so - (pa - kappa * ua - ya.mean()) / sa
        got = 0
        for j in np.argsort(-ucb):
            if got >= min(BATCH, remaining):
                break
            if int(j) not in labels and mbuy(j):
                got += 1
        if got == 0:
            break
    print(f"Method arm: {len(method_rows)} players labelled. Total labels: {spent()} / {BUDGET}")

    # 3. Common score scale from the unbiased random sample.
    r_idx, r_o, r_a = arrays(random_rows)
    m_idx, m_o, m_a = arrays(method_rows)
    mu_o, sd_o = r_o.mean(), max(r_o.std(ddof=1), 1e-9)
    mu_a, sd_a = r_a.mean(), max(r_a.std(ddof=1), 1e-9)

    def score(o, a):
        return (o - mu_o) / sd_o - (a - mu_a) / sd_a

    r_s = score(r_o, r_a)
    m_s = score(m_o, m_a)
    order = np.argsort(-m_s, kind="mergesort")[:N_PICKS]
    picks = [int(m_idx[k]) for k in order]
    p_s, p_o, p_a = m_s[order], m_o[order], m_a[order]

    print("\nMethod's top picks (verified labels):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}")
    for r, (i, o, a, s) in enumerate(zip(picks, p_o, p_a, p_s), 1):
        print(f"{r:>4} {i:>5} {o:>6.1f} {a:>5.1f} {s:>7.2f}")

    # 4. Comparison.
    diff = p_s.mean() - r_s.mean()
    pooled = np.concatenate([p_s, r_s])
    k = len(p_s)
    perm = np.empty(N_PERM)
    for t in range(N_PERM):
        z = rng.permutation(pooled)
        perm[t] = z[:k].mean() - z[k:].mean()
    p_perm = (np.sum(perm >= diff) + 1) / (N_PERM + 1)

    teams = np.array([rng.choice(r_s, size=N_PICKS, replace=True).mean()
                      for _ in range(N_BOOT)])
    team95 = float(np.percentile(teams, 95))
    p_team = (np.sum(teams >= p_s.mean()) + 1) / (N_BOOT + 1)

    # Tougher baseline: label 35 random players, keep the best 10 (normal model).
    n_arm = len(method_rows)
    sims = np.sort(rng.normal(r_s.mean(), max(r_s.std(ddof=1), 1e-9),
                              size=(N_BOOT, n_arm)), axis=1)[:, -N_PICKS:].mean(1)
    p_best = (np.sum(sims >= p_s.mean()) + 1) / (N_BOOT + 1)

    print(f"\n{'group':>32} {'n':>3} {'mean OVR':>9} {'mean Age':>9} {'mean score':>11}")
    print(f"{'method picks':>32} {len(p_s):>3} {p_o.mean():>9.1f} {p_a.mean():>9.1f} "
          f"{p_s.mean():>11.2f}")
    print(f"{'random players':>32} {len(r_s):>3} {r_o.mean():>9.1f} {r_a.mean():>9.1f} "
          f"{r_s.mean():>11.2f}")
    print(f"\nScore gap (method - random): {diff:+.2f}")
    print(f"Permutation test p-value (one-sided): {p_perm:.4f}")
    print(f"Random teams of {N_PICKS}: 95th pct mean score {team95:.2f}; "
          f"chance a random team does as well: {p_team:.4f}")
    print(f"Tougher baseline (best {N_PICKS} of {n_arm} random labels): "
          f"mean score ~{sims.mean():.2f}; chance it does as well: {p_best:.4f}")

    yes = diff > 0 and p_perm < 0.05 and p_s.mean() > team95
    if yes:
        print("\nAnswer: yes - the scouting method finds clearly better, younger players "
              "than random picking.")
    else:
        print("\nAnswer: no - the method's picks are not clearly better than random picks.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
