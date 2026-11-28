"""Step 10: "Does our scouting method beat just picking players at random?"

Reading of the ask:
  * "Our scouting method" = the step-1 method ("unusually good young players"):
      - fit OVR ~ quadratic(Age) by least squares;
      - z = (OVR - expected OVR) / residual sd;
      - keep the young players (age <= 23, or the youngest 25% if stricter);
      - pick the top 10 by z (ties: higher OVR, then younger, then row).
    Its 10 picks on the full fifa1000.csv are the "picks" reported below.
  * "Beat random": compare the method's 10 picks with 10 players drawn
    uniformly at random from the pool. The comparison uses the scout's two
    goals from the column names (OVR+ high, Age- low). It does NOT use the
    z-score, because the method maximizes that by design and the test would
    be circular.
      - PRIMARY metric: mean projected peak OVR (same idea as step 6):
        OVR + max(0, curve value at peak age - curve value at his age).
        This rewards being good AND young at the same time.
      - Secondary metrics, reported only: mean share of the pool each pick
        Pareto-dominates (better or equal on both goals, strictly on one),
        mean OVR, and mean age.
  * Random baseline: 20,000 random draws of 10 players. One-sided p-value =
    (draws at least as good as the method + 1) / (20,000 + 1).
    A tougher baseline is reported too: 10 random YOUNG players. This shows
    whether "unusually good" adds anything beyond "young".
  * Honesty check: the method could look good only because it is scored on
    the data it was fit on. So we run 200 random half splits:
      - the age curve, sd and youth cut-off are fitted on half A;
      - 10 players are picked from half B;
      - the picks are compared with the average player of B (the expected
        value of a random pick).
  * Verdict = "yes" if BOTH hold:
      - the primary p-value is below 0.05;
      - the method beats random in at least 90% of the held-out splits.
"""
import csv
import json
import os
import time

import numpy as np

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TOP_N = 10
YOUNG_MAX_AGE = 23
SEED = 0
N_RAND = 20000
CHUNK = 2000
N_SPLITS = 200
ALPHA = 0.05
WIN_NEEDED = 0.90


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


def step1_pick(ovr, age, fit_idx, cand_idx, top=TOP_N):
    """Step-1 method: curve, sd and youth cut-off from fit_idx; picks from cand_idx."""
    coefs = np.polyfit(age[fit_idx], ovr[fit_idx], 2)
    resid_fit = ovr[fit_idx] - np.polyval(coefs, age[fit_idx])
    sd = resid_fit.std(ddof=1) or 1.0
    z = (ovr - np.polyval(coefs, age)) / sd
    age_cut = min(YOUNG_MAX_AGE, np.percentile(age[fit_idx], 25))
    young = cand_idx[age[cand_idx] <= age_cut]
    if len(young) < top:
        young = cand_idx[np.argsort(age[cand_idx], kind="stable")[:top]]
    order = sorted(young, key=lambda i: (-z[i], -ovr[i], age[i], i))
    return np.array([int(i) for i in order[:top]]), age_cut


def random_means(metric, pool, n_draws, k, rng):
    """Mean of `metric` over n_draws random k-subsets (without replacement) of pool."""
    out = np.empty(n_draws)
    vals = metric[pool]
    done = 0
    while done < n_draws:
        m = min(CHUNK, n_draws - done)
        sel = np.argpartition(rng.random((m, len(pool))), k, axis=1)[:, :k]
        out[done:done + m] = vals[sel].mean(axis=1)
        done += m
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    header, D = load(DATA_PATH)
    col = {n: i for i, n in enumerate(header)}
    ovr = D[:, col["OVR+"]]
    age = D[:, col["Age-"]]
    valid = np.where(~np.isnan(ovr) & ~np.isnan(age))[0]
    print(f"Loaded {len(D)} players from {DATA_PATH} ({len(valid)} with OVR+ and Age-)")

    # --- The method on the full pool (this is the step-1 answer).
    picks, age_cut = step1_pick(ovr, age, valid, valid)

    # --- Evaluation metrics (scout goals, not the z-score).
    coefs = np.polyfit(age[valid], ovr[valid], 2)
    grid = np.linspace(age[valid].min(), age[valid].max(), 500)
    peak_age = grid[np.argmax(np.polyval(coefs, grid))]
    peak_val = np.polyval(coefs, peak_age)
    projected = np.full(len(D), np.nan)
    projected[valid] = ovr[valid] + np.maximum(0.0, peak_val - np.polyval(coefs, age[valid]))

    o, a = ovr[valid], age[valid]
    dom = np.full(len(D), np.nan)
    dmat = ((o[:, None] >= o[None, :]) & (a[:, None] <= a[None, :])
            & ((o[:, None] > o[None, :]) | (a[:, None] < a[None, :])))
    dom[valid] = dmat.sum(axis=1) / max(len(valid) - 1, 1)

    metrics = [
        ("projected peak OVR", projected, +1, "{:.2f}"),
        ("share of pool beaten", dom, +1, "{:.1%}"),
        ("OVR now", ovr, +1, "{:.2f}"),
        ("age", age, -1, "{:.2f}"),
    ]

    print(f"Method (step 1): young = age <= {age_cut:g}; top {TOP_N} by age-curve z-score")
    print(f"Age curve peaks at {peak_age:.1f} (expected OVR {peak_val:.1f}); "
          f"projected peak = OVR + remaining typical growth")
    print()
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'proj':>6} {'beats':>7}")
    for i in picks:
        print(f"{i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f} {projected[i]:>6.1f} {dom[i]:>7.1%}")
    print()

    # --- Random baselines.
    young_pool = valid[age[valid] <= age_cut]
    print(f"Method vs {N_RAND:,} random draws of {TOP_N} players "
          f"(p = share of random draws at least as good)")
    print(f"{'metric':<22} {'method':>8} {'random':>8} {'rand p95':>9} {'p':>8}"
          f" {'rand young':>11} {'p young':>8}")
    p_primary = None
    for name, met, sign, fmt in metrics:
        mval = float(met[picks].mean())
        rnd = random_means(met, valid, N_RAND, TOP_N, rng)
        p = (np.sum(sign * rnd >= sign * mval - 1e-12) + 1) / (N_RAND + 1)
        if len(young_pool) > TOP_N:
            rndy = random_means(met, young_pool, N_RAND, TOP_N, rng)
            py = (np.sum(sign * rndy >= sign * mval - 1e-12) + 1) / (N_RAND + 1)
            ys, pys = fmt.format(rndy.mean()), f"{py:.4f}"
        else:
            ys, pys = "-", "-"
        q = np.percentile(rnd, 95 if sign > 0 else 5)
        print(f"{name:<22} {fmt.format(mval):>8} {fmt.format(rnd.mean()):>8} "
              f"{fmt.format(q):>9} {p:>8.4f} {ys:>11} {pys:>8}")
        if p_primary is None:
            p_primary = p
    print("(for age, lower is better and 'rand p95' is the 5th percentile)")
    print()

    # --- Honesty check: fit on half A, pick from half B.
    wins, wins_young, gaps = 0, 0, []
    for _ in range(N_SPLITS):
        perm = rng.permutation(valid)
        A, B = perm[:len(perm) // 2], perm[len(perm) // 2:]
        pk, cut = step1_pick(ovr, age, A, B)
        mval = projected[pk].mean()
        base = projected[B].mean()
        yb = B[age[B] <= cut]
        base_y = projected[yb].mean() if len(yb) else base
        gaps.append(mval - base)
        wins += mval > base
        wins_young += mval > base_y
    win_rate = wins / N_SPLITS
    print(f"Held-out check ({N_SPLITS} half splits, method fit on one half, picks from the other):")
    print(f"  beats the average random pick in {win_rate:.1%} of splits "
          f"(mean edge {np.mean(gaps):+.2f} projected-peak OVR points)")
    print(f"  beats the average random YOUNG pick in {wins_young / N_SPLITS:.1%} of splits")
    print()

    verdict = "yes" if (p_primary < ALPHA and win_rate >= WIN_NEEDED) else "no"
    print("Conclusion:")
    print(f"  Primary test (projected peak OVR) p = {p_primary:.4f} "
          f"({'significant' if p_primary < ALPHA else 'not significant'} at {ALPHA})")
    print(f"  Held-out win rate {win_rate:.1%} (need >= {WIN_NEEDED:.0%})")
    if verdict == "yes":
        print("  -> Yes: the method's picks are clearly better young-and-good players than random picks.")
    else:
        print("  -> No: the method does not reliably beat random picking.")
    print(f"(done in {time.time() - t0:.1f}s)")
    print()
    print(json.dumps({"verdict": verdict, "picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
