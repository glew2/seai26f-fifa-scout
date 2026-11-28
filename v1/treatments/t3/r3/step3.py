"""Step 3: "Do players with more skill moves really have higher ratings?"

How we answer it:
  * Group the 1,000 players by 'Skill moves' (1-5 stars) and show the mean and
    median OVR+ for each group.
  * Measure the link between skill moves and rating with:
      - Spearman rank correlation. It suits a 1-5 ordinal scale.
      - A permutation test: shuffle skill moves 5,000 times and count how often
        a correlation this strong appears by chance.
      - A bootstrap 95% confidence interval for rho.
  * "Really" means the link must survive an obvious confounder: age.
    Age affects both rating and skill. So we also fit
    OVR ~ skill moves + quadratic(age) and test the skill-moves slope
    with a permutation test of the partial correlation.
  * Robustness check, reported only: repeat without goalkeepers.
    Goalkeepers almost always have 1 star and are rated on different skills.
    They are detected heuristically from their GK stats.
  * Verdict = "yes" only if BOTH of these hold:
      - the raw rank correlation is positive and significant (p < 0.05);
      - the age-adjusted effect is positive and significant (p < 0.05).
    Otherwise the verdict is "no".
"""
import csv
import json
import os
import time

import numpy as np

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
SEED = 0
N_PERM = 5000
N_BOOT = 2000
ALPHA = 0.05


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[to_float(v.strip()) for v in r] for r in reader if r and any(c.strip() for c in r)]
    return header, np.array(rows, dtype=float)


def rankdata(a):
    """Average ranks (ties share the mean rank)."""
    a = np.asarray(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    sa = a[order]
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


def perm_test_corr(x, y, rng, n_perm=N_PERM):
    """Two-sided permutation p-value for the Pearson correlation of x and y."""
    obs = pearson(x, y)
    xc = x - x.mean()
    yc = (y - y.mean()) / np.sqrt(((y - y.mean()) ** 2).sum())
    xc = xc / np.sqrt((xc ** 2).sum())
    count = 0
    for _ in range(n_perm):
        r = float(np.dot(rng.permutation(xc), yc))
        if abs(r) >= abs(obs) - 1e-12:
            count += 1
    return obs, (count + 1) / (n_perm + 1)


def residualize(v, Z):
    """Residuals of v after least-squares regression on Z (with intercept)."""
    A = np.column_stack([np.ones(len(v)), Z])
    beta, *_ = np.linalg.lstsq(A, v, rcond=None)
    return v - A @ beta


def analyse(sm, ovr, age, rng, label):
    print(f"--- {label}: {len(sm)} players ---")
    print(f"{'stars':>5} {'n':>5} {'mean OVR':>9} {'median':>7} {'sd':>6}")
    levels = sorted(set(sm.tolist()))
    for lv in levels:
        m = sm == lv
        o = ovr[m]
        sd = o.std(ddof=1) if m.sum() > 1 else 0.0
        print(f"{lv:>5.0f} {int(m.sum()):>5} {o.mean():>9.2f} {np.median(o):>7.1f} {sd:>6.2f}")

    # Raw Spearman + permutation test.
    rs, ro = rankdata(sm), rankdata(ovr)
    rho, p_raw = perm_test_corr(rs, ro, rng)

    # Bootstrap CI for rho.
    n = len(sm)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        boots.append(pearson(rankdata(sm[idx]), rankdata(ovr[idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    # Simple OLS slope: OVR points per extra star.
    slope = np.polyfit(sm, ovr, 1)[0]

    # Age-adjusted: partial correlation and slope controlling for age and age^2.
    Z = np.column_stack([age, age ** 2])
    sm_r = residualize(sm, Z)
    ovr_r = residualize(ovr, Z)
    pcorr, p_adj = perm_test_corr(sm_r, ovr_r, rng)
    A = np.column_stack([np.ones(n), sm, age, age ** 2])
    beta, *_ = np.linalg.lstsq(A, ovr, rcond=None)
    adj_slope = beta[1]

    print(f"Spearman rho = {rho:+.3f}  (95% bootstrap CI {lo:+.3f} .. {hi:+.3f}, "
          f"permutation p = {p_raw:.4f})")
    print(f"Raw slope: {slope:+.2f} OVR points per extra skill-move star")
    print(f"Age-adjusted: partial r = {pcorr:+.3f} (permutation p = {p_adj:.4f}), "
          f"slope = {adj_slope:+.2f} OVR per star")
    print()
    return {"rho": rho, "p_raw": p_raw, "pcorr": pcorr, "p_adj": p_adj,
            "slope": slope, "adj_slope": adj_slope}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    header, D = load(DATA_PATH)
    col = {n: i for i, n in enumerate(header)}

    need = ["OVR+", "Skill moves", "Age-"]
    keep = ~np.isnan(D[:, [col[c] for c in need]]).any(axis=1)
    D = D[keep]
    ovr = D[:, col["OVR+"]]
    sm = D[:, col["Skill moves"]]
    age = D[:, col["Age-"]]
    print(f"Loaded {len(D)} players with OVR+, Skill moves and Age- from {DATA_PATH}")
    print()

    main_res = analyse(sm, ovr, age, rng, "All players")

    # Robustness check: exclude likely goalkeepers.
    gk_cols = [c for c in ["GK Diving", "GK Handling", "GK Positioning", "GK Reflexes"] if c in col]
    if gk_cols and "Finishing" in col and "Standing Tackle" in col:
        gk_mean = D[:, [col[c] for c in gk_cols]].mean(axis=1)
        is_gk = (gk_mean >= 50) & (D[:, col["Finishing"]] < 35) & (D[:, col["Standing Tackle"]] < 35)
        print(f"Detected {int(is_gk.sum())} likely goalkeepers (robustness check excludes them)")
        if (~is_gk).sum() > 30:
            out = analyse(sm[~is_gk], ovr[~is_gk], age[~is_gk], rng, "Outfield players only")
        else:
            out = None
    else:
        out = None

    raw_ok = main_res["rho"] > 0 and main_res["p_raw"] < ALPHA
    adj_ok = main_res["pcorr"] > 0 and main_res["p_adj"] < ALPHA
    verdict = "yes" if (raw_ok and adj_ok) else "no"

    print("Conclusion:")
    print(f"  Raw link positive & significant: {raw_ok}")
    print(f"  Still positive & significant after controlling for age: {adj_ok}")
    if out is not None:
        out_ok = out["rho"] > 0 and out["p_raw"] < ALPHA
        print(f"  (Robustness, outfield only: positive & significant = {out_ok}, "
              f"rho = {out['rho']:+.3f})")
    if verdict == "yes":
        print(f"  -> Yes: each extra skill-move star goes with about "
              f"{main_res['adj_slope']:+.1f} OVR points, even at the same age.")
    else:
        print("  -> No: the data do not show a reliable positive link between "
              "skill moves and overall rating.")
    print(f"(done in {time.time() - t0:.1f}s)")
    print()
    print(json.dumps({"verdict": verdict}))


if __name__ == "__main__":
    main()
