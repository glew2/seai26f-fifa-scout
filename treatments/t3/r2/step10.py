"""step10.py - Does our scouting method beat just picking players at random?

Ask: "Does our scouting method beat just picking players at random?"

What "good pick" means here (same idea as steps 1, 4 and 6): an unusually
good young player, scored as

    score = z(OVR) - z(Age)    (higher rating is better, younger is better)

Approach (one run, at most 50 oracle labels)
1. A random control group: 15 players drawn uniformly at random from the
   1,000-player pool and labelled. This is exactly what "just picking at
   random" would produce. It also gives an unbiased estimate of the pool's
   OVR and Age mean and spread, so the z-scores are on a fair scale.
2. Our scouting method (as in steps 1 and 6) spends the other 35 labels:
   FIFA-style position ratings, random forest + ridge models for OVR and
   Age, and upper-confidence-bound picks in batches of 5. The random group
   doubles as its starting training set, so the method uses all 50 labels.
3. The method's 10 picks are the 10 labelled players with the best true
   score (all verified).
4. Two comparisons, each with a bootstrap from the random group:
   a. Random 10: pick 10 players at random. How often does their mean
      score reach ours?
   b. Random scouting with the same budget: label 50 random players and
      keep the best 10. Simulated with a smoothed bootstrap (small jitter
      around the random group), so random draws can land beyond the 15
      players actually seen.
   Verdict "yes" if our picks beat both baselines clearly (p < 0.05).
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_RANDOM = 15
N_PICKS = 10
BATCH = 5
KAPPA = 1.0
N_BOOT = 10000
ALPHA = 0.05
SEED = 0

POSITIONS = {
    "ST": {"Finishing": .18, "Positioning": .13, "Heading Accuracy": .10, "Shot Power": .10,
           "Reactions": .08, "Dribbling": .07, "Ball Control": .10, "Volleys": .02,
           "Long Shots": .03, "Acceleration": .04, "Sprint Speed": .05, "Strength": .05,
           "Short Passing": .05},
    "W": {"Crossing": .09, "Dribbling": .16, "Ball Control": .14, "Short Passing": .09,
          "Acceleration": .07, "Sprint Speed": .06, "Finishing": .10, "Positioning": .07,
          "Reactions": .07, "Agility": .03, "Vision": .06, "Long Shots": .04},
    "CAM": {"Short Passing": .16, "Vision": .14, "Ball Control": .15, "Dribbling": .13,
            "Reactions": .07, "Positioning": .09, "Agility": .03, "Acceleration": .04,
            "Long Shots": .05, "Finishing": .07, "Shot Power": .05},
    "CM": {"Short Passing": .17, "Long Passing": .13, "Vision": .13, "Ball Control": .14,
           "Dribbling": .07, "Reactions": .08, "Interceptions": .05, "Positioning": .06,
           "Standing Tackle": .05, "Long Shots": .04, "Stamina": .06},
    "CDM": {"Short Passing": .14, "Interceptions": .14, "Def Awareness": .14,
            "Standing Tackle": .12, "Long Passing": .10, "Ball Control": .10,
            "Reactions": .07, "Strength": .06, "Aggression": .05, "Sliding Tackle": .05,
            "Stamina": .06, "Vision": .04},
    "FB": {"Sliding Tackle": .14, "Standing Tackle": .11, "Interceptions": .12,
           "Def Awareness": .08, "Crossing": .09, "Stamina": .08, "Reactions": .08,
           "Ball Control": .07, "Short Passing": .07, "Sprint Speed": .07,
           "Heading Accuracy": .04, "Acceleration": .05},
    "CB": {"Def Awareness": .14, "Standing Tackle": .17, "Sliding Tackle": .14,
           "Heading Accuracy": .10, "Strength": .10, "Interceptions": .13,
           "Aggression": .07, "Reactions": .05, "Jumping": .03, "Short Passing": .05,
           "Ball Control": .04},
    "GK": {"GK Diving": .21, "GK Handling": .21, "GK Kicking": .05,
           "GK Positioning": .21, "GK Reflexes": .21, "Reactions": .11},
}


def to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def load():
    with open(DATA, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]
    idx = {h: k for k, h in enumerate(header)}
    X = np.array([[to_float(r[idx[c]]) if idx[c] < len(r) else np.nan for c in free]
                  for r in rows[1:]], dtype=float)
    means = np.nanmean(X, axis=0)
    means = np.where(np.isnan(means), 0.0, means)
    bad = np.where(np.isnan(X))
    X[bad] = np.take(means, bad[1])
    return free, X


def position_features(X, cols):
    fi = {c: k for k, c in enumerate(cols)}
    feats = []
    for w in POSITIONS.values():
        use = {c: v for c, v in w.items() if c in fi}
        if use:
            tot = sum(use.values())
            feats.append(sum(X[:, fi[c]] * v for c, v in use.items()) / tot)
    P = np.stack(feats, axis=1)
    srt = np.sort(P, axis=1)
    extra = np.stack([srt[:, -1], srt[:, -2], srt[:, -1] - srt[:, -2]], axis=1)
    return np.hstack([P, extra])


def main():
    rng = np.random.RandomState(SEED)
    free, X = load()
    n = len(X)
    PX = position_features(X, free)
    FX = np.hstack([PX, X])

    cap = max(0, BUDGET - spent())
    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if len(labels) >= cap:
            return False
        try:
            r = label(i)
        except BudgetSpent:
            return False
        labels[i] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    # ---------------- 1. Random control group ----------------
    n_rand = min(N_RANDOM, cap)
    rand_rows = []
    for i in rng.choice(n, size=n_rand, replace=False):
        if buy(i):
            rand_rows.append(int(i))
    if len(rand_rows) < 5:
        raise SystemExit("Not enough oracle budget left to run the comparison.")
    R = np.array(rand_rows)
    r_o = np.array([labels[i][0] for i in R])
    r_a = np.array([labels[i][1] for i in R])
    mo, so_ = r_o.mean(), r_o.std(ddof=1) + 1e-9
    ma, sa_ = r_a.mean(), r_a.std(ddof=1) + 1e-9

    def true_score(o, a):
        return (np.asarray(o) - mo) / so_ - (np.asarray(a) - ma) / sa_

    # ---------------- 2. Our method: model-guided UCB labelling ----------------
    alphas = np.logspace(-2, 3, 20)

    def fit_predict():
        L = np.array(sorted(labels))
        yo = np.array([labels[i][0] for i in L])
        ya = np.array([labels[i][1] for i in L])
        rf_o = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                     random_state=SEED, n_jobs=-1).fit(FX[L], yo)
        rf_a = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                     random_state=SEED + 1, n_jobs=-1).fit(FX[L], ya)
        rg_o = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(PX[L], yo)
        rg_a = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(FX[L], ya)
        to = np.stack([t.predict(FX) for t in rf_o.estimators_])
        ta = np.stack([t.predict(FX) for t in rf_a.estimators_])
        o = np.clip(0.5 * (to.mean(0) + rg_o.predict(PX)), yo.min() - 5, yo.max() + 5)
        a = np.clip(0.5 * (ta.mean(0) + rg_a.predict(FX)), ya.min() - 3, ya.max() + 3)
        s = true_score(o, a)
        s_sd = np.sqrt((to.std(0) / so_) ** 2 + (ta.std(0) / sa_) ** 2)
        return s, s_sd

    rounds = 0
    while len(labels) < cap:
        rounds += 1
        s, s_sd = fit_predict()
        ucb = s + KAPPA * s_sd
        ucb[list(labels)] = -np.inf
        added = 0
        for i in np.argsort(-ucb):
            if added >= BATCH or len(labels) >= cap or not np.isfinite(ucb[i]):
                break
            if not buy(i):
                break
            added += 1
        if added == 0:
            break

    L = np.array(sorted(labels))
    lab_score = true_score([labels[i][0] for i in L], [labels[i][1] for i in L])
    order = np.argsort(-lab_score)
    picks = [int(L[k]) for k in order[:N_PICKS]]
    pick_scores = np.array([float(true_score(*labels[i])) for i in picks])
    ours = float(pick_scores.mean())
    k_picks = len(picks)

    # ---------------- 3. Baselines by bootstrap from the random group ----------------
    rand_score = true_score(r_o, r_a)

    # a. Pick 10 at random.
    boot_a = rand_score[rng.randint(0, len(R), (N_BOOT, k_picks))].mean(1)
    p_a = float((np.sum(boot_a >= ours) + 1) / (N_BOOT + 1))

    # b. Label the same budget at random, keep the best 10 (smoothed bootstrap).
    m_budget = max(k_picks, len(L))
    h_o = 1.06 * so_ * len(R) ** (-0.2)
    h_a = 1.06 * sa_ * len(R) ** (-0.2)
    idx = rng.randint(0, len(R), (N_BOOT, m_budget))
    bo = r_o[idx] + rng.normal(0, h_o, idx.shape)
    ba = r_a[idx] + rng.normal(0, h_a, idx.shape)
    bs = np.sort(true_score(bo, ba), axis=1)[:, -k_picks:]
    boot_b = bs.mean(1)
    p_b = float((np.sum(boot_b >= ours) + 1) / (N_BOOT + 1))

    # Share of picks above the (estimated) top-10% line of the pool.
    top_line = float(np.percentile(true_score(bo.ravel()[:200000], ba.ravel()[:200000]), 90))
    hits = int(np.sum(pick_scores >= top_line))

    # ---------------- Report ----------------
    print(f"Players: {n}, labelled: {len(L)} (oracle spent={spent()}): "
          f"{len(R)} random control + {len(L) - len(R)} chosen by the method "
          f"({rounds} active rounds)")
    print("Score = z(OVR) - z(Age): high rating AND young age.")
    print(f"Pool scale from the random group: OVR mean {mo:.1f} sd {so_:.1f}, "
          f"Age mean {ma:.1f} sd {sa_:.1f}")

    print("\nOur method's 10 picks (verified labels):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>5} {'Age':>5} {'score':>7}")
    for r, i in enumerate(picks, 1):
        print(f"{r:>4} {i:>5} {labels[i][0]:>5.0f} {labels[i][1]:>5.0f} "
              f"{float(true_score(*labels[i])):>+7.2f}")

    print("\nRandom control group (what random picking gives):")
    print(f"  mean OVR {r_o.mean():.1f}, mean Age {r_a.mean():.1f}, "
          f"mean score {rand_score.mean():+.2f}")

    print("\nComparison (mean score of 10 picks, higher is better):")
    print(f"  our method:                          {ours:+.2f}  "
          f"(mean OVR {np.mean([labels[i][0] for i in picks]):.1f}, "
          f"mean Age {np.mean([labels[i][1] for i in picks]):.1f})")
    print(f"  a. 10 random players:                {boot_a.mean():+.2f}  "
          f"(95% range {np.percentile(boot_a, 2.5):+.2f} to {np.percentile(boot_a, 97.5):+.2f}), "
          f"p = {p_a:.4f}")
    print(f"  b. best 10 of {m_budget} random labels:      {boot_b.mean():+.2f}  "
          f"(95% range {np.percentile(boot_b, 2.5):+.2f} to {np.percentile(boot_b, 97.5):+.2f}), "
          f"p = {p_b:.4f}")
    print(f"  picks above the pool's top-10% line (score >= {top_line:+.2f}): "
          f"{hits} of {k_picks} (random would give about 1)")

    yes = ours > boot_a.mean() and p_a < ALPHA and p_b < ALPHA
    print("\nAnswer:", "Yes - our method's picks are clearly better than random picks, "
          "even random scouting with the same label budget." if yes else
          "No - with this budget the method's picks are not clearly better than random.")
    print("Note: baselines are estimated from 15 random labels, so the p-values are "
          "approximate.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
