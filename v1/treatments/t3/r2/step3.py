"""Step 3: Do players with more skill moves really have higher ratings?

Approach
--------
1. Group players by "Skill moves" (1-5 stars) and show the count, mean and
   median OVR+ for each level.
2. Measure the link between skill moves and OVR+ with Spearman's rank
   correlation, which suits a 1-5 ordinal scale. Ties get average ranks.
3. Test whether the link could be chance with a permutation test: shuffle
   skill moves many times and count how often the shuffled correlation is
   at least as large as the real one (one-sided, "higher ratings").
4. Check that the link holds up:
   - partial correlation controlling for age, since older players can be
     both better and more skilled;
   - outfield players only, because goalkeepers almost all have 1 star.
     A goalkeeper is a player whose mean GK stats are well above his
     mean outfield skills.
   - a bootstrap 95% confidence interval for the correlation.
5. Verdict "yes" if the overall correlation is positive and significant
   (p < 0.05) and stays positive after the robustness checks.
"""

import csv
import json
import os

import numpy as np

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
SEED = 0
N_PERM = 5000
N_BOOT = 2000
ALPHA = 0.05


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def load_data(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[to_float(x) for x in r] for r in reader if r and any(c.strip() for c in r)]
    return header, np.array(rows, dtype=float)


def rankdata(a):
    """Ranks with ties given their average rank (1-based)."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(len(a), dtype=float)
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


def spearman(x, y):
    return pearson(rankdata(x), rankdata(y))


def perm_pvalue(x, y, n_perm, rng):
    """One-sided permutation p-value for a positive Spearman correlation."""
    rx, ry = rankdata(x), rankdata(y)
    obs = pearson(rx, ry)
    count = 0
    for _ in range(n_perm):
        if pearson(rng.permutation(rx), ry) >= obs:
            count += 1
    return obs, (count + 1) / (n_perm + 1)


def bootstrap_ci(x, y, n_boot, rng):
    n = len(x)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(spearman(x[idx], y[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def residualize(v, z):
    """Residual of v after linear regression on z (with intercept)."""
    A = np.column_stack([np.ones(len(z)), z])
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    return v - A @ coef


def main():
    rng = np.random.default_rng(SEED)
    header, X = load_data(DATA_PATH)
    col = {h: i for i, h in enumerate(header)}
    ovr = X[:, col["OVR+"]]
    sm = X[:, col["Skill moves"]]
    age = X[:, col["Age-"]]
    ok = ~(np.isnan(ovr) | np.isnan(sm))
    print(f"Loaded {len(X)} players; {int(ok.sum())} have both OVR+ and Skill moves.")

    o, s, a = ovr[ok], sm[ok], age[ok]

    # 1. Group summary.
    print("\nOVR+ by number of skill moves:")
    print(f"{'stars':>5} {'count':>6} {'mean':>7} {'median':>7}")
    levels = sorted(set(s.tolist()))
    means = []
    for lv in levels:
        g = o[s == lv]
        means.append(float(g.mean()))
        print(f"{lv:>5.0f} {len(g):>6} {g.mean():>7.2f} {np.median(g):>7.1f}")
    rising = sum(1 for i in range(1, len(means)) if means[i] > means[i - 1])
    print(f"Mean OVR rises in {rising} of {len(means) - 1} steps between levels.")

    # 2-3. Overall correlation + permutation test.
    rho, p = perm_pvalue(s, o, N_PERM, rng)
    lo, hi = bootstrap_ci(s, o, N_BOOT, rng)
    print(f"\nSpearman rho (skill moves vs OVR): {rho:+.3f}  "
          f"95% CI [{lo:+.3f}, {hi:+.3f}]")
    print(f"Permutation test (one-sided, {N_PERM} shuffles): p = {p:.4f}")

    # 4a. Controlling for age.
    am = ~np.isnan(a)
    rs, ro = rankdata(s[am]), rankdata(o[am])
    ra = rankdata(a[am])
    partial = pearson(residualize(rs, ra), residualize(ro, ra))
    print(f"Partial Spearman controlling for age: {partial:+.3f}")

    # 4b. Outfield players only.
    gk_cols = [c for c in header if c.startswith("GK ")]
    out_cols = [c for c in ["Finishing", "Short Passing", "Dribbling", "Ball Control",
                            "Standing Tackle", "Crossing"] if c in col]
    if gk_cols and out_cols:
        gk_mean = np.nanmean(X[:, [col[c] for c in gk_cols]], axis=1)[ok]
        out_mean = np.nanmean(X[:, [col[c] for c in out_cols]], axis=1)[ok]
        is_gk = gk_mean > out_mean + 20
    else:
        is_gk = np.zeros(len(o), dtype=bool)
    print(f"Detected {int(is_gk.sum())} goalkeepers; "
          f"their skill-move levels: {sorted(set(s[is_gk].astype(int).tolist()))}")
    field = ~is_gk
    rho_f, p_f = perm_pvalue(s[field], o[field], N_PERM // 2, rng)
    print(f"Outfield only ({int(field.sum())} players): rho = {rho_f:+.3f}, p = {p_f:.4f}")

    # Verdict.
    yes = rho > 0 and p < ALPHA and partial > 0 and rho_f > 0
    print("\nAnswer:")
    if yes:
        print(f"  Yes. Players with more skill moves tend to have higher OVR "
              f"(rho {rho:+.2f}, p {p:.4f}); the link holds after controlling for age "
              f"and among outfield players. It is a tendency, not a rule.")
    else:
        print(f"  No clear evidence. The link between skill moves and OVR is weak, "
              f"not significant, or disappears in the robustness checks.")

    print(json.dumps({"verdict": "yes" if yes else "no"}))


if __name__ == "__main__":
    main()
