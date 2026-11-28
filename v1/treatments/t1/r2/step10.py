"""Step 10: does our scouting method beat picking players at random?

The scout's method (step 1) picks the 10 young players (age <= 23) whose
overall rating (OVR+) is furthest above normal for their age.

How it works:
  1. The step 1 method is rebuilt exactly, with the same quadratic
     OVR-by-age curve, the same z-scores and the same tie-breaks. This gives
     the 10 picks.
  2. The picks are scored with a measure the method does not optimize
     directly: the age-peer percentile. For each player, it is the share of
     players within +/-1 year of his age that have a lower OVR. Ties count
     as half. It uses no fitted curve, so it is a model-free check. It
     answers the scout's question: "is this player better than others his
     age?"
  3. Two random baselines are used. Each draws 20,000 random sets of 10
     players with a fixed seed.
       a. 10 random young players (age <= 23). This is the fair rival,
          because the scout would scout youngsters anyway.
       b. 10 random players from all 1,000.
     The p-value is the share of random sets that score at least as well as
     the method. It is one-sided, with +1 smoothing.
  4. Context is also printed for each pick set: mean OVR, mean age, how many
     picks are on the OVR/Age Pareto front, and how many players beat each
     pick on both counts.
  5. Honesty check against overfitting (split-half). The age curve is fitted
     on one half of the players. Picks are made from the other half only,
     and they are compared with random youngsters from that half. This is
     done both ways.
  6. Verdict: "yes" if the method beats both full-data baselines (p < 0.05).
     The split-half results are reported as supporting evidence.
     Caveat: the data are a single snapshot. "Beats random" means the method
     finds players who are already unusually good for their age. It cannot
     show whether they will develop into stars later.
"""
import csv
import json
import os
import random

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUNG_MAX_AGE = 23
TOP_N = 10
N_DRAWS = 20000
ALPHA = 0.05
SEED = 10
AGE_WINDOW = 1.0


def to_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            r = r + [""] * (len(header) - len(r))
            rows.append({h: to_float(r[j]) for j, h in enumerate(header)})
    return rows


def solve3(a, b):
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        if abs(m[c][c]) < 1e-12:
            m[c][c] = 1e-12
        for r in range(3):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, 4):
                    m[r][k] -= f * m[c][k]
    return [m[i][3] / m[i][i] for i in range(3)]


def fit_quadratic(xs, ys):
    mx = sum(xs) / len(xs)
    s = [[0.0] * 3 for _ in range(3)]
    t = [0.0] * 3
    for x, y in zip(xs, ys):
        d = x - mx
        v = [1.0, d, d * d]
        for i in range(3):
            t[i] += v[i] * y
            for j in range(3):
                s[i][j] += v[i] * v[j]
    c = solve3(s, t)
    return lambda x: c[0] + c[1] * (x - mx) + c[2] * (x - mx) ** 2


def method_picks(ages, ovrs, fit_idx, pick_idx):
    """Step 1 method: curve and z fitted on fit_idx, picks taken from pick_idx."""
    expected = fit_quadratic([ages[i] for i in fit_idx],
                             [ovrs[i] for i in fit_idx])
    resid_fit = [ovrs[i] - expected(ages[i]) for i in fit_idx]
    mr = sum(resid_fit) / len(resid_fit)
    sd = (sum((x - mr) ** 2 for x in resid_fit)
          / (len(resid_fit) - 1)) ** 0.5 or 1.0
    z = {i: (ovrs[i] - expected(ages[i]) - mr) / sd for i in pick_idx}
    young = [i for i in pick_idx if ages[i] <= YOUNG_MAX_AGE]
    if len(young) < TOP_N:
        young = list(pick_idx)
    ranked = sorted(young, key=lambda i: (-z[i], ages[i], -ovrs[i], i))
    return ranked[:TOP_N], young, z


def peer_percentile(ages, ovrs, idx):
    """Model-free score: share of +/-1-year age peers (within idx) with lower OVR."""
    out = {}
    for i in idx:
        less = eq = tot = 0
        for j in idx:
            if abs(ages[j] - ages[i]) <= AGE_WINDOW:
                tot += 1
                if ovrs[j] < ovrs[i]:
                    less += 1
                elif ovrs[j] == ovrs[i]:
                    eq += 1
        out[i] = (less + 0.5 * eq) / tot if tot else 0.5
    return out


def dominators(ages, ovrs, idx):
    out = {}
    for i in idx:
        out[i] = sum(1 for j in idx
                     if ovrs[j] >= ovrs[i] and ages[j] <= ages[i]
                     and (ovrs[j] > ovrs[i] or ages[j] < ages[i]))
    return out


def random_test(score, picks, pool, rng, n_draws=N_DRAWS):
    obs = sum(score[i] for i in picks) / len(picks)
    k = min(len(picks), len(pool))
    hits = 0
    total = 0.0
    for _ in range(n_draws):
        s = rng.sample(pool, k)
        m = sum(score[i] for i in s) / k
        total += m
        if m >= obs - 1e-12:
            hits += 1
    return obs, total / n_draws, (hits + 1) / (n_draws + 1)


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else float("nan")


def main():
    rows = load(DATA_PATH)
    valid = [i for i, r in enumerate(rows)
             if r.get(TARGET) is not None and r.get(AGE) is not None]
    ages = {i: rows[i][AGE] for i in valid}
    ovrs = {i: rows[i][TARGET] for i in valid}
    n = len(valid)

    picks, young, z = method_picks(ages, ovrs, valid, valid)
    pct = peer_percentile(ages, ovrs, valid)
    dom = dominators(ages, ovrs, valid)

    print(f"Loaded {n} players from {DATA_PATH}")
    print(f"Method (step 1): top {TOP_N} young players (age <= "
          f"{YOUNG_MAX_AGE}, {len(young)} eligible) by OVR z-score for age")
    print(f"Yardstick: age-peer percentile = share of players within "
          f"+/-{AGE_WINDOW:.0f} yr of his age with a lower OVR "
          f"(model-free)\n")

    print("Method's picks:")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'z':>6} {'peer pct':>9} "
          f"{'beaten by':>10}")
    for i in picks:
        print(f"{i:>5} {ages[i]:>4.0f} {ovrs[i]:>4.0f} {z[i]:>+6.2f} "
              f"{pct[i]:>9.1%} {dom[i]:>10}")

    rng = random.Random(SEED)
    obs, rand_y, p_young = random_test(pct, picks, young, rng)
    _, rand_a, p_all = random_test(pct, picks, valid, rng)

    print(f"\nMean age-peer percentile over {N_DRAWS} random draws of "
          f"{TOP_N}:")
    print(f"  method picks:           {obs:.1%}")
    print(f"  random young players:   {rand_y:.1%}   p = {p_young:.5f}")
    print(f"  random any players:     {rand_a:.1%}   p = {p_all:.5f}")

    def context(idx_list, label):
        on_front = sum(1 for i in idx_list if dom[i] == 0)
        print(f"  {label:<22} mean OVR {mean(ovrs[i] for i in idx_list):5.1f}, "
              f"mean age {mean(ages[i] for i in idx_list):4.1f}, "
              f"avg players beating them on both counts "
              f"{mean(dom[i] for i in idx_list):6.1f}, "
              f"on Pareto front {on_front}")

    print("\nContext (one fixed random draw shown for comparison):")
    context(picks, "method picks")
    context(sorted(random.Random(SEED + 1).sample(young, TOP_N)),
            "random young players")
    context(sorted(random.Random(SEED + 2).sample(valid, TOP_N)),
            "random any players")
    print(f"  pool averages: young mean OVR "
          f"{mean(ovrs[i] for i in young):.1f}, all mean OVR "
          f"{mean(ovrs[i] for i in valid):.1f}")

    # Split-half honesty check.
    print("\nSplit-half check (curve fitted on one half, picks and judging "
          "on the other):")
    halves = [[i for k, i in enumerate(valid) if k % 2 == h] for h in (0, 1)]
    split_ok = True
    for h in (0, 1):
        test = halves[h]
        train = halves[1 - h]
        sp, syoung, _ = method_picks(ages, ovrs, train, test)
        spct = peer_percentile(ages, ovrs, test)
        o, r, p = random_test(spct, sp, syoung, random.Random(SEED + 10 + h),
                              5000)
        split_ok = split_ok and p < ALPHA
        print(f"  picks from half {h}: method {o:.1%} vs random young "
              f"{r:.1%}, p = {p:.4f}")

    yes = p_young < ALPHA and p_all < ALPHA
    print()
    if yes:
        print(f"Answer: YES. The method's picks sit at the {obs:.0%} "
              f"percentile of their age peers, versus about {rand_y:.0%} for "
              f"random youngsters. Random picks almost never do that well.")
    else:
        print("Answer: NO. The method's picks are not reliably better than "
              "random picks.")
    print("Split-half check " + ("agrees" if split_ok else "does NOT fully "
                                 "agree") + " (method still wins on unseen "
                                            "players).")
    print("(Caveat: this is a single snapshot. It shows the picks are "
          "already unusually good for their age, not that they will become "
          "stars.)")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
