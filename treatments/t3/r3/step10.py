"""Step 10: does our scouting method beat just picking players at random?

"Good pick" means the same as in steps 1, 4, 6 and 7: a player who is
unusually good for his age. The score is z(OVR) - z(Age), so a player has
to be both strong and young.

Approach (one run, one 50-label budget, a fair head-to-head):
1. Read the free columns for all 1,000 players. Add the step 2 extra
   features (best main rating, top-3 mean, GK mean, GK-outfield gap, ...).
2. Random arm: label 15 players drawn uniformly at random (fixed seed).
   - They are the "just pick at random" baseline.
   - They also give unbiased estimates of the pool's mean and spread of
     OVR+ and Age-. These set the z-scores, so the score scale does not
     depend on the method's own choices.
3. Method arm: the remaining 35 labels follow the step 1 method.
   Extra-trees models are trained on everything labelled so far. In small
   batches, we label the players with the best optimistic predicted score
   (an uncertainty bonus that shrinks over time). The method's 10 picks are
   the 10 best players by TRUE labelled score among those the method chose.
   Random-arm players are never counted as method picks.
4. Compare the two arms on true labels:
   - mean score of the 10 picks vs the random players
     (one-sided permutation test, plus a bootstrap of random 10-player
     squads)
   - mean OVR and mean age of each arm
   - hit rate: share of each arm above the 90th percentile of the pool score.
     This cut is estimated from model predictions over all 1,000 players,
     with true values where we have them.
5. Verdict "yes" if the method's picks score higher than random AND the
   permutation p-value is below 0.05.
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_RANDOM = 15
BATCH = 5
N_PICKS = 10
SEED = 0
N_PERM = 10000
N_BOOT = 10000
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def num(s):
    try:
        return float(str(s).strip())
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    feats = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    pos = {h: i for i, h in enumerate(header)}
    X = np.array([[num(r[pos[c]]) if pos[c] < len(r) else np.nan for c in feats]
                  for r in rows[1:]], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    bad = np.isnan(X)
    X[bad] = np.take(med, np.where(bad)[1])
    return feats, X


def engineer(X, feats):
    idx = {f: i for i, f in enumerate(feats)}
    extra = []
    m = [idx[c] for c in MAIN if c in idx]
    g = [idx[c] for c in GK if c in idx]
    if m:
        M = X[:, m]
        srt = np.sort(M, axis=1)[:, ::-1]
        extra += [M.max(1), srt[:, :3].mean(1), M.mean(1)]
    if g:
        G = X[:, g]
        extra += [G.mean(1)]
        if m:
            extra += [G.mean(1) - X[:, m].mean(1)]
    srt_all = np.sort(X, axis=1)[:, ::-1]
    extra += [srt_all[:, :10].mean(1)]
    return np.column_stack([X] + extra)


def trees(seed):
    return ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2,
                               random_state=seed, n_jobs=-1)


def main():
    rng = np.random.default_rng(SEED)
    feats, X = load(PATH)
    n = len(X)
    F = engineer(X, feats)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    print(f"Loaded {n} players, {len(feats)} free columns ({F.shape[1]} with extras).")

    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        try:
            r = label(i)
        except BudgetSpent:
            return False
        labels[i] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    # ---- Random arm ----
    rand_arm = [int(i) for i in rng.choice(n, size=N_RANDOM, replace=False)]
    rand_arm = [i for i in rand_arm if buy(i)]
    print(f"Random arm: labelled {len(rand_arm)} players picked uniformly at random.")

    # ---- Method arm: step 1 style active search ----
    method_arm = []
    rnd = 0
    while len(labels) < BUDGET and spent() < BUDGET:
        rnd += 1
        idx = np.array(sorted(labels))
        preds = []
        for k in (0, 1):
            y = np.array([labels[i][k] for i in idx])
            m = trees(SEED + rnd).fit(Z[idx], y)
            pt = np.stack([t.predict(Z) for t in m.estimators_])
            preds.append((pt.mean(0), pt.std(0)))
        (mo, so), (ma, sa) = preds
        kappa = 1.0 if len(labels) < 35 else 0.3
        acq = ((mo + kappa * so - mo.mean()) / (mo.std() or 1.0)
               - (ma - kappa * sa - ma.mean()) / (ma.std() or 1.0))
        acq[list(labels)] = -np.inf
        take = min(BATCH, BUDGET - len(labels))
        got = 0
        for i in np.argsort(-acq)[:take]:
            if buy(int(i)):
                method_arm.append(int(i))
                got += 1
        print(f"  method round {rnd}: +{got} (total {len(labels)}, oracle spent {spent()})")
        if got == 0:
            break

    # ---- Score scale from the unbiased random sample ----
    r_ovr = np.array([labels[i][0] for i in rand_arm])
    r_age = np.array([labels[i][1] for i in rand_arm])
    o_mu, o_sd = r_ovr.mean(), (r_ovr.std(ddof=1) if len(r_ovr) > 1 else 1.0) or 1.0
    a_mu, a_sd = r_age.mean(), (r_age.std(ddof=1) if len(r_age) > 1 else 1.0) or 1.0

    def score(o, a):
        return (np.asarray(o) - o_mu) / o_sd - (np.asarray(a) - a_mu) / a_sd

    print(f"\nPool estimates from the random arm: OVR {o_mu:.1f} +- {o_sd:.1f}, "
          f"age {a_mu:.1f} +- {a_sd:.1f}")

    # ---- Method picks: top 10 by true score among method-chosen players ----
    m_ovr = np.array([labels[i][0] for i in method_arm])
    m_age = np.array([labels[i][1] for i in method_arm])
    m_sc = score(m_ovr, m_age)
    order = np.argsort(-m_sc)[:N_PICKS]
    picks = [int(method_arm[j]) for j in order]
    p_ovr, p_age, p_sc = m_ovr[order], m_age[order], m_sc[order]
    r_sc = score(r_ovr, r_age)

    print("\nMethod's 10 picks (true labelled values):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5} {'score':>7}")
    for r, j in enumerate(order, 1):
        print(f"{r:>4} {method_arm[j]:>5} {m_ovr[j]:>6.1f} {m_age[j]:>5.1f} {m_sc[j]:>7.2f}")

    # ---- Comparison ----
    diff = p_sc.mean() - r_sc.mean()
    both = np.concatenate([p_sc, r_sc])
    k = len(p_sc)
    perm = np.empty(N_PERM)
    for b in range(N_PERM):
        s = rng.permutation(both)
        perm[b] = s[:k].mean() - s[k:].mean()
    p_perm = (np.sum(perm >= diff) + 1) / (N_PERM + 1)

    boot = np.array([rng.choice(r_sc, N_PICKS, replace=True).mean() for _ in range(N_BOOT)])
    p_boot = (np.sum(boot >= p_sc.mean()) + 1) / (N_BOOT + 1)
    boot_best = np.array([np.sort(rng.choice(r_sc, N_PICKS, replace=True))[-1]
                          for _ in range(2000)])

    # Star cut from model estimates over the whole pool (true where labelled).
    idx = np.array(sorted(labels))
    est = []
    for kk in (0, 1):
        y = np.array([labels[i][kk] for i in idx])
        p = trees(SEED).fit(Z[idx], y).predict(Z)
        p[idx] = y
        est.append(p)
    pool_sc = score(est[0], est[1])
    cut = float(np.percentile(pool_sc, 90))
    hit_m = float(np.mean(p_sc >= cut))
    hit_r = float(np.mean(r_sc >= cut))

    print("\nHead-to-head on true labels:")
    print(f"{'arm':>14} {'n':>3} {'mean OVR':>9} {'mean age':>9} {'mean score':>11} {'hit rate':>9}")
    print(f"{'method picks':>14} {len(p_sc):>3} {p_ovr.mean():>9.1f} {p_age.mean():>9.1f} "
          f"{p_sc.mean():>11.2f} {hit_m:>9.0%}")
    print(f"{'random':>14} {len(r_sc):>3} {r_ovr.mean():>9.1f} {r_age.mean():>9.1f} "
          f"{r_sc.mean():>11.2f} {hit_r:>9.0%}")
    print(f"(hit = score in the estimated top 10% of the pool, score >= {cut:.2f}; "
          f"random expectation 10%)")
    print(f"\nScore advantage of the method: {diff:+.2f} "
          f"(one-sided permutation p = {p_perm:.4f})")
    print(f"Bootstrap: a random squad of 10 matches the method's mean score in "
          f"{p_boot:.2%} of {N_BOOT} draws.")
    print(f"Even the single best player of a random squad averages a score of "
          f"{boot_best.mean():.2f}; the method's 10th pick scores {p_sc.min():.2f}.")

    yes = diff > 0 and p_perm < 0.05
    print("\nAnswer: " + (
        "YES - the scouting method finds clearly better young players than random picking."
        if yes else
        "NO - the method's picks are not clearly better than random picks in this sample."))
    print(f"Labels used: {spent()} / {BUDGET} "
          f"({len(rand_arm)} random arm, {len(method_arm)} method arm)")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
