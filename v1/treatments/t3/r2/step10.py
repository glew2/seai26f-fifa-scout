"""Step 10: Does our scouting method beat just picking players at random?

Approach
--------
1. "Our scouting method" is the step 1 method. It fits a quadratic curve of
   OVR+ on age, computes how many robust sd each player is above the typical
   OVR for his age (z), keeps young players (age <= 23, or the lower age
   quartile if higher), and takes the top 10 by z.
2. The scout wants players who are good AND young. A yardstick that does not
   depend on the method's own curve is the "dominance share": the fraction
   of all other players that a player beats on both goals. He beats someone
   if his OVR is at least as high and his age at least as low, with a real
   edge in one of them (the Pareto idea from step 7). A pick's value is his
   dominance share, and a list is scored by the mean over its 10 picks.
3. Random baselines. Draw many random lists of 10:
   - from all players (pure chance);
   - from young players only (a scout who just picks youngsters).
   The p-value is the share of random lists that score at least as well as
   the method (one-sided Monte Carlo test).
4. Honesty check (no peeking at the picks' own OVR). The method above uses
   each player's OVR to choose him, so it could look good by construction.
   In a "blind" version, OVR is predicted from the player's other stats by
   a gradient boosting model, out of fold (as in step 2). The age curve is
   also fit only on the other folds. The 10 young players with the highest
   predicted z are picked, then judged on their real OVR and age.
5. Verdict "yes" if the method beats both random baselines (p < 0.05) and
   the blind version also beats random young picks (p < 0.05).
"""

import csv
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
TOP_K = 10
N_DRAWS = 10000
ALPHA = 0.05
SEED = 0


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[to_float(x) for x in r] for r in reader if r and any(c.strip() for c in r)]
    return header, np.array(rows, dtype=float).reshape(-1, len(header))


def age_model(age, ovr):
    """Quadratic fit of OVR on age with robust residual sd (as in step 1)."""
    m = ~(np.isnan(age) | np.isnan(ovr))
    coefs = np.polyfit(age[m], ovr[m], deg=2)
    r = ovr[m] - np.polyval(coefs, age[m])
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    sd = mad if mad > 1e-9 else (np.std(r) if np.std(r) > 1e-9 else 1.0)
    return coefs, sd


def top_young(z, ovr, age, young, k):
    idx = [int(i) for i in np.where(young & ~np.isnan(z))[0]]
    idx.sort(key=lambda i: (-z[i], -ovr[i], age[i], i))
    return idx[:k]


def dominance_share(ovr, age, valid):
    """For each valid player, share of other valid players he Pareto-dominates."""
    v = np.where(valid)[0]
    o, a = ovr[v], age[v]
    ge = o[:, None] >= o[None, :]
    le = a[:, None] <= a[None, :]
    strict = (o[:, None] > o[None, :]) | (a[:, None] < a[None, :])
    dom = (ge & le & strict).sum(axis=1) / max(len(v) - 1, 1)
    out = np.full(len(ovr), np.nan)
    out[v] = dom
    return out


def random_scores(values, pool, k, n_draws, rng):
    pool = np.asarray(pool)
    if len(pool) < k:
        return np.array([np.nanmean(values[pool])])
    pick = np.argsort(rng.random((n_draws, len(pool))), axis=1)[:, :k]
    return values[pool[pick]].mean(axis=1)


def compare(label, picks, values, pools, rng):
    score = float(np.mean(values[picks]))
    res = {}
    for name, pool in pools.items():
        rs = random_scores(values, pool, TOP_K, N_DRAWS, rng)
        p = (np.sum(rs >= score - 1e-12) + 1) / (len(rs) + 1)
        res[name] = (float(rs.mean()), float(np.percentile(rs, 95)), float(p))
    print(f"\n{label}: mean dominance share of its 10 picks = {score:.3f}")
    print(f"  {'baseline':>22} {'random mean':>12} {'random 95%':>11} {'p-value':>8}")
    for name, (m, q, p) in res.items():
        print(f"  {name:>22} {m:>12.3f} {q:>11.3f} {p:>8.4f}")
    return score, res


def main():
    rng = np.random.default_rng(SEED)
    header, data = load_csv(DATA_PATH)
    col = {h: i for i, h in enumerate(header)}
    ovr = data[:, col[TARGET]]
    age = data[:, col[AGE]]
    n = len(data)
    valid = ~(np.isnan(ovr) | np.isnan(age))
    print(f"Loaded {n} players; {int(valid.sum())} have both OVR+ and age.")

    young_cut = max(23.0, float(np.percentile(age[~np.isnan(age)], 25)))
    young = valid & (age <= young_cut)
    print(f"Young cutoff: age <= {young_cut:g} ({int(young.sum())} players).")

    dom = dominance_share(ovr, age, valid)
    pools = {"random (all players)": np.where(valid)[0],
             "random (young only)": np.where(young)[0]}

    # 1. The scouting method (step 1).
    coefs, sd = age_model(age, ovr)
    with np.errstate(invalid="ignore"):
        z = (ovr - np.polyval(coefs, age)) / sd
    picks = top_young(z, ovr, age, young, TOP_K)

    print("\nMethod picks (step 1):")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'z':>6} {'beats':>6}")
    for i in picks:
        print(f"{i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f} {z[i]:>6.2f} {100 * dom[i]:>5.1f}%")
    print(f"Picks: mean OVR {ovr[picks].mean():.1f}, mean age {age[picks].mean():.1f}  |  "
          f"all players: mean OVR {ovr[valid].mean():.1f}, mean age {age[valid].mean():.1f}  |  "
          f"young: mean OVR {ovr[young].mean():.1f}, mean age {age[young].mean():.1f}")

    score, res = compare("Scouting method", picks, dom, pools, rng)

    # 2. Blind version: OVR predicted out of fold from the other stats.
    feats = [h for h in header if h != TARGET]
    X = data[:, [col[h] for h in feats]]
    pred = np.full(n, np.nan)
    exp_ovr = np.full(n, np.nan)
    sd_fold = np.full(n, np.nan)
    rows = np.where(valid)[0]
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(rows):
        tr, te = rows[tr], rows[te]
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                          max_leaf_nodes=15, l2_regularization=1.0,
                                          random_state=SEED).fit(X[tr], ovr[tr])
        pred[te] = m.predict(X[te])
        c, s = age_model(age[tr], ovr[tr])
        exp_ovr[te] = np.polyval(c, age[te])
        sd_fold[te] = s
    mae = float(np.nanmean(np.abs(pred[valid] - ovr[valid])))
    print(f"\nBlind check: OVR predicted from other stats out of fold (MAE {mae:.2f}).")
    z_blind = (pred - exp_ovr) / sd_fold
    blind = top_young(z_blind, pred, age, young, TOP_K)
    overlap = len(set(blind) & set(picks))
    print(f"Blind picks: {blind}  (overlap with method picks: {overlap} of {TOP_K}); "
          f"real mean OVR {ovr[blind].mean():.1f}, mean age {age[blind].mean():.1f}")
    b_score, b_res = compare("Blind method (judged on real OVR/age)", blind, dom, pools, rng)

    yes = (all(p < ALPHA for _, _, p in res.values())
           and b_res["random (young only)"][2] < ALPHA)

    print("\nAnswer:")
    if yes:
        r_all = res["random (all players)"][0]
        r_young = res["random (young only)"][0]
        print(f"  Yes. The method's picks each beat {100 * score:.0f}% of the pool on both "
              f"rating and youth on average, versus {100 * r_all:.0f}% for random picks and "
              f"{100 * r_young:.0f}% for random youngsters; no random list out of "
              f"{N_DRAWS} did as well often enough to be chance (p < {ALPHA}). "
              f"Even picking blind from other stats it scores {100 * b_score:.0f}%.")
    else:
        print("  No clear evidence. The method does not reliably beat random picks "
              "in at least one of the checks above.")

    print(json.dumps({"verdict": "yes" if yes else "no", "picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
