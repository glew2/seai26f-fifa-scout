"""
step10.py - "Does our scouting method beat just picking players at random?"

Approach (a fair head-to-head inside one 50-label budget):
  1. Read the free columns for all 1,000 players and standardise them.
     OVR+ (maximize) and Age- (minimize) are hidden; each costs one label.
  2. Random baseline: spend 20 labels on players drawn uniformly at random
     (fixed seed). Their true labels are an unbiased picture of what
     "picking at random" gets you.
  3. Our method (as in step 1): those same random players also act as the
     seed set. The remaining 30 labels are spent in active batches of 5.
     Extra-trees ensembles predict OVR and Age for every unlabelled player.
     We rank players by an optimistic (UCB) "distance to heaven" (d2h:
     high OVR, young age) and label the most promising.
  4. The method's 10 picks are the labelled players with the best TRUE d2h,
     so every pick has a bought label behind it.
  5. Compare on one d2h scale, fixed from all bought labels:
       - mean d2h, OVR and Age of the method's picks against the random
         sample;
       - bootstrap: draw 20,000 "random scouts" who each pick 10 players
         at random (resampled from the random sample). p = share of random
         scouts whose 10 picks are at least as good on average as ours;
       - how many of our picks beat the median random player.
     Verdict "yes" if our picks have the lower mean d2h and p < 0.05.
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

BUDGET = 50
RANDOM_N = 20
BATCH = 5
N_PICKS = 10
RNG = 42
N_BOOT = 20000


def find_csv():
    rel = os.path.join("..", "..", "..", "data", "scout1000.csv")
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        p = os.path.normpath(os.path.join(base, rel))
        if os.path.exists(p):
            return p
    return rel


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    free_idx = [i for i, h in enumerate(header)
                if not (h.endswith("+") or h.endswith("-"))]

    def num(r, i):
        v = r[i].strip() if i < len(r) else ""
        try:
            return float(v) if v not in ("", "?") else np.nan
        except ValueError:
            return np.nan

    X = np.array([[num(r, i) for i in free_idx] for r in data], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    rr, cc = np.where(np.isnan(X))
    X[rr, cc] = med[cc]
    return [header[i] for i in free_idx], X


class Labeller:
    def __init__(self):
        self.y = {}

    def get(self, i):
        i = int(i)
        if i in self.y:
            return self.y[i]
        if len(self.y) >= BUDGET:
            return None
        try:
            r = label(i)
        except BudgetSpent:
            return None
        self.y[i] = (float(r["OVR+"]), float(r["Age-"]))
        return self.y[i]


def d2h(ovr, age, lo_o, hi_o, lo_a, hi_a):
    no = np.clip((np.asarray(ovr) - lo_o) / max(hi_o - lo_o, 1e-9), 0, 1)
    na = np.clip((np.asarray(age) - lo_a) / max(hi_a - lo_a, 1e-9), 0, 1)
    return np.sqrt(((1 - no) ** 2 + na ** 2) / 2)


def main():
    path = find_csv()
    names, X = load(path)
    n = len(X)
    print(f"Loaded {n} players, {len(names)} free columns from {path}")
    Xs = StandardScaler().fit_transform(X)
    lab = Labeller()
    rng = np.random.default_rng(RNG)

    # ---- 1. random baseline sample (also our seed set) ----
    rand_rows = [int(i) for i in rng.choice(n, size=min(RANDOM_N, n),
                                            replace=False)]
    rand_rows = [i for i in rand_rows if lab.get(i) is not None]
    print(f"Random sample labelled: {len(rand_rows)} players")

    # ---- 2. active batches toward heaven ----
    it = 0
    while len(lab.y) < BUDGET:
        it += 1
        idx = np.array(sorted(lab.y))
        Y = np.array([lab.y[i] for i in idx])
        stats = []
        for k in range(2):
            m = ExtraTreesRegressor(n_estimators=150, random_state=RNG + it,
                                    n_jobs=-1).fit(Xs[idx], Y[:, k])
            per = np.stack([t.predict(Xs) for t in m.estimators_])
            stats.append((per.mean(0), per.std(0)))
        (mo, so), (ma, sa) = stats
        lo_o, hi_o = min(mo.min(), Y[:, 0].min()), max(mo.max(), Y[:, 0].max())
        lo_a, hi_a = min(ma.min(), Y[:, 1].min()), max(ma.max(), Y[:, 1].max())
        kappa = 1.0 * (1 - len(lab.y) / BUDGET) + 0.2
        score = d2h(mo + kappa * so, ma - kappa * sa, lo_o, hi_o, lo_a, hi_a)
        score[idx] = np.inf
        take = min(BATCH, BUDGET - len(lab.y))
        chosen = [int(j) for j in np.argsort(score)[:take]]
        got = [lab.get(j) for j in chosen]
        print(f"Active iter {it}: labelled {chosen} -> "
              + ", ".join(f"(OVR {g[0]:.0f}, Age {g[1]:.0f})" for g in got if g))
        if any(g is None for g in got):
            break

    # ---- 3. common d2h scale from all true labels ----
    idx = np.array(sorted(lab.y))
    Y = np.array([lab.y[i] for i in idx])
    lo_o, hi_o = Y[:, 0].min(), Y[:, 0].max()
    lo_a, hi_a = Y[:, 1].min(), Y[:, 1].max()
    D = d2h(Y[:, 0], Y[:, 1], lo_o, hi_o, lo_a, hi_a)
    pos = {int(i): k for k, i in enumerate(idx)}

    order = np.argsort(D)
    picks = [int(idx[o]) for o in order[:N_PICKS]]
    pk = np.array([pos[i] for i in picks])
    rk = np.array([pos[i] for i in rand_rows])

    d_pick, d_rand = D[pk], D[rk]
    print(f"\nLabels spent: {spent()} / {BUDGET}")
    print(f"Our method's {len(picks)} picks (true labels, best first):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>5} {'Age':>5} {'d2h':>6}")
    for r, k in enumerate(pk, 1):
        print(f"{r:>4} {int(idx[k]):>5} {Y[k,0]:>5.0f} {Y[k,1]:>5.0f} {D[k]:>6.3f}")

    print(f"\n{'group':<22} {'n':>3} {'mean OVR':>9} {'mean Age':>9} {'mean d2h':>9}")
    print(f"{'our picks':<22} {len(pk):>3} {Y[pk,0].mean():>9.1f} "
          f"{Y[pk,1].mean():>9.1f} {d_pick.mean():>9.3f}")
    print(f"{'random players':<22} {len(rk):>3} {Y[rk,0].mean():>9.1f} "
          f"{Y[rk,1].mean():>9.1f} {d_rand.mean():>9.3f}")

    # ---- 4. bootstrap "random scouts" ----
    boot = rng.choice(d_rand, size=(N_BOOT, len(pk)), replace=True).mean(1)
    p = (1 + (boot <= d_pick.mean()).sum()) / (N_BOOT + 1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    beat = int((d_pick < np.median(d_rand)).sum())
    print(f"\nRandom scout picking {len(pk)}: mean d2h 95% range "
          f"{lo:.3f} to {hi:.3f}; ours {d_pick.mean():.3f}")
    print(f"Share of {N_BOOT} random scouts doing at least as well: p = {p:.4f}")
    print(f"{beat} of our {len(pk)} picks beat the median random player")

    yes = d_pick.mean() < d_rand.mean() and p < 0.05
    if yes:
        print("\nAnswer: YES - our picks are clearly better and younger "
              "than picking players at random.")
    else:
        print("\nAnswer: NO - our picks are not clearly better than "
              "picking players at random.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
