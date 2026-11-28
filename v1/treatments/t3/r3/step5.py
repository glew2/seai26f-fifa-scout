"""Step 5: "Why are the low-rated players low-rated?"

Reading of the ask:
  * "Low-rated" means the bottom 25% of the pool by OVR+.
  * "Why" means: which stats pull their rating down the most, compared with
    the rest of the pool. A stat only gets blame if two things are true:
      - low-rated players are weaker in it, and
      - that stat actually drives OVR.
    A stat that is low but does not matter for the rating gets no blame.
  * Method (a gap decomposition):
      - Players are split into likely goalkeepers and outfield players, using
        the same heuristic as step 3. Keepers are rated on different skills,
        so each group gets its own model.
      - In each group, a ridge regression is fitted: OVR ~ all other columns.
        Features are standardized and the penalty is chosen by cross-validation.
      - Each low-rated player is compared with the typical non-low player of
        his own group. The contribution of stat j is
            coef_j * (player value_j - reference mean_j),
        measured in OVR points. Added over all stats, these contributions
        explain that player's predicted rating gap.
      - Blame of stat j = minus the average contribution over all low-rated
        players. It is the number of OVR points that stat costs them.
  * Only playing attributes are ranked. Age- stays in the model as a control,
    so that "being young" is not credited to a skill. Its share is reported
    separately but it is not a candidate "stat".
  * Stability: a bootstrap (200 resamples of players) shows how often each
    stat lands in the top 3.
"""
import csv
import json
import os
import time

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
NON_STATS = {"Age-"}
LOW_PCT = 25
SEED = 0
N_BOOT = 200
ALPHAS = np.logspace(-3, 3, 25)


def to_float(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or not any(c.strip() for c in r):
                continue
            vals = [to_float(v.strip()) for v in r[:len(header)]]
            vals += [np.nan] * (len(header) - len(vals))
            rows.append(vals)
    return header, np.array(rows, dtype=float).reshape(-1, len(header))


def raw_coefs(X, y, alpha=None):
    """Ridge on standardized X. Returns (coefs in raw units, alpha used)."""
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    if alpha is None:
        m = RidgeCV(alphas=ALPHAS).fit(Xs, y)
        alpha = float(m.alpha_)
    else:
        m = Ridge(alpha=alpha).fit(Xs, y)
    return m.coef_ / sc.scale_, alpha


def blame_vector(X, y, low, groups, alphas=None):
    """Average OVR points each feature costs the low-rated players.

    Returns (blame per feature, alphas used, mean predicted gap).
    """
    n, p = X.shape
    contrib_sum = np.zeros(p)
    n_low = 0
    used = {}
    for g in np.unique(groups):
        gm = groups == g
        Xg, yg, lg = X[gm], y[gm], low[gm]
        if lg.sum() == 0 or (~lg).sum() == 0:
            continue
        b, a = raw_coefs(Xg, yg, None if alphas is None else alphas.get(g))
        used[g] = a
        ref = Xg[~lg].mean(axis=0)
        contrib_sum += ((Xg[lg] - ref) * b).sum(axis=0)
        n_low += int(lg.sum())
    contrib = contrib_sum / max(n_low, 1)
    return -contrib, used, contrib.sum()


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    header, D = load(DATA_PATH)
    col = {n: i for i, n in enumerate(header)}
    feats = [n for n in header if n != TARGET]

    y = D[:, col[TARGET]]
    keep = ~np.isnan(y)
    D, y = D[keep], y[keep]
    X = D[:, [col[n] for n in feats]]
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    fidx = {n: i for i, n in enumerate(feats)}

    # Goalkeeper detection (same heuristic as step 3).
    gk_cols = [c for c in ["GK Diving", "GK Handling", "GK Positioning", "GK Reflexes"] if c in fidx]
    if gk_cols and "Finishing" in fidx and "Standing Tackle" in fidx:
        gk_mean = X[:, [fidx[c] for c in gk_cols]].mean(axis=1)
        is_gk = (gk_mean >= 50) & (X[:, fidx["Finishing"]] < 35) & (X[:, fidx["Standing Tackle"]] < 35)
    else:
        is_gk = np.zeros(len(y), dtype=bool)
    if is_gk.sum() < 30 or (~is_gk).sum() < 30:
        is_gk = np.zeros(len(y), dtype=bool)
    groups = np.where(is_gk, 1, 0)
    gname = {0: "outfield", 1: "goalkeepers"}

    low_cut = np.percentile(y, LOW_PCT)
    low = y <= low_cut

    print(f"Loaded {len(y)} players, {len(feats)} candidate columns from {DATA_PATH}")
    print(f"'Low-rated' = OVR <= {low_cut:g} (bottom {LOW_PCT}%) -> {int(low.sum())} players; "
          f"rest mean OVR {y[~low].mean():.1f} vs low mean {y[low].mean():.1f} "
          f"(gap {y[~low].mean() - y[low].mean():.1f})")
    for g in np.unique(groups):
        gm = groups == g
        print(f"  {gname[g]:<12}: {int(gm.sum()):>4} players, {int((low & gm).sum()):>4} low-rated")

    # How well do the per-group models explain OVR? (5-fold CV)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for g in np.unique(groups):
        gm = groups == g
        mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
        pred = cross_val_predict(mdl, X[gm], y[gm], cv=kf)
        r2 = 1 - ((pred - y[gm]) ** 2).sum() / ((y[gm] - y[gm].mean()) ** 2).sum()
        print(f"  ridge model fit ({gname[g]}): CV R^2 = {r2:.3f}, "
              f"CV MAE = {np.abs(pred - y[gm]).mean():.2f}")
    print()

    blame, alphas, total = blame_vector(X, y, low, groups)
    stat_names = [n for n in feats if n not in NON_STATS]
    order = sorted(stat_names, key=lambda n: (-blame[fidx[n]], n))

    # Descriptive gaps (in own-group terms, pooled).
    print("Stats ranked by blame (OVR points each stat costs a low-rated player, on average):")
    print(f"{'rank':>4} {'stat':<22} {'blame':>7} {'low mean':>9} {'rest mean':>10} {'effect d':>9}")
    for r, n in enumerate(order[:12], 1):
        j = fidx[n]
        lm, rm = X[low, j].mean(), X[~low, j].mean()
        sp = np.sqrt((X[low, j].var(ddof=1) + X[~low, j].var(ddof=1)) / 2) or 1.0
        print(f"{r:>4} {n:<22} {blame[j]:>+7.2f} {lm:>9.1f} {rm:>10.1f} {(lm - rm) / sp:>+9.2f}")
    for n in NON_STATS:
        if n in fidx:
            print(f"     ({n} as control: {blame[fidx[n]]:+.2f} OVR points)")
    print(f"Model-explained average gap: {-total:.2f} OVR points; "
          f"top 3 stats account for {sum(blame[fidx[n]] for n in order[:3]):.2f}")
    print()

    # Bootstrap stability of the top 3.
    top3_count = {n: 0 for n in stat_names}
    n = len(y)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        lowb = yb <= np.percentile(yb, LOW_PCT)
        bb, _, _ = blame_vector(X[idx], yb, lowb, groups[idx], alphas)
        ob = sorted(stat_names, key=lambda s: (-bb[fidx[s]], s))
        for s in ob[:3]:
            top3_count[s] += 1
    print(f"Bootstrap ({N_BOOT} resamples): share of resamples where a stat is in the top 3")
    for s in sorted(top3_count, key=lambda s: -top3_count[s])[:8]:
        if top3_count[s]:
            print(f"  {s:<22} {top3_count[s] / N_BOOT:>6.1%}")
    print()

    top = order[:3]
    print("Answer: low-rated players are low-rated mainly because of weak "
          + ", ".join(top) + ".")
    print(f"(done in {time.time() - t0:.1f}s)")
    print()
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
