import random
import statistics

from step1 import load, DATA_PATH, OVR, AGE
from step3 import Ridge, feature_names

TOP_N = 20
YOUNG_Q = 0.35
PERMS = 5000
BOOTS = 2000


def mean(v):
    return statistics.fmean(v)


def perm_pvalue(selected_vals, pool_vals, rng, reps=PERMS):
    """P(random group of same size drawn from pool has mean >= observed)."""
    n = len(selected_vals)
    obs = mean(selected_vals)
    hits = 0
    for _ in range(reps):
        if mean(rng.sample(pool_vals, n)) >= obs:
            hits += 1
    return (hits + 1) / (reps + 1)


def boot_ci(a, b, rng, reps=BOOTS):
    diffs = []
    for _ in range(reps):
        ra = [rng.choice(a) for _ in a]
        rb = [rng.choice(b) for _ in b]
        diffs.append(mean(ra) - mean(rb))
    diffs.sort()
    return diffs[int(0.025 * reps)], diffs[int(0.975 * reps)]


def cohens_d(a, b):
    sa, sb = statistics.pvariance(a), statistics.pvariance(b)
    pooled = ((len(a) * sa + len(b) * sb) / (len(a) + len(b))) ** 0.5
    return (mean(a) - mean(b)) / pooled if pooled else 0.0


def crossfit_scores(players, feats, lam, rng):
    """Out-of-fold ridge predictions from the given stats only, so a player's
    own OVR label never influences his score."""
    idx = list(range(len(players)))
    rng.shuffle(idx)
    halves = [idx[0::2], idx[1::2]]
    scores = [0.0] * len(players)
    for i in range(2):
        train = [players[j] for j in halves[1 - i]]
        m = Ridge(feats, lam).fit(train)
        for j in halves[i]:
            scores[j] = m.predict(players[j])
    return scores


def main():
    players = load(DATA_PATH)
    n = len(players)
    print(f"Loaded {n} players")

    ages = sorted(p[AGE] for p in players)
    cutoff = ages[int(n * YOUNG_Q)]
    young_idx = [i for i, p in enumerate(players) if p[AGE] <= cutoff]
    print(f"Young = age <= {int(cutoff)} ({len(young_idx)} players); "
          f"prospect list = top {TOP_N}\n")

    all_feats = feature_names(players)
    rng = random.Random(2024)

    print("Question: if we pick prospects using only part of the evidence, are they")
    print("really better on a measure that played no role in picking them (OVR)?")
    print("Prospects are chosen from out-of-fold scores built from a random half of the")
    print("stat columns; OVR of the player is never used for his own selection.\n")

    print(f"{'split':>5} {'prospect OVR':>13} {'rest-young':>11} {'all':>6} "
          f"{'gap vs young [95% CI]':>26} {'d':>5} {'perm p':>8}")

    sig = 0
    gaps = []
    splits = 6
    for s in range(splits):
        feats = all_feats[:]
        rng.shuffle(feats)
        half = feats[: len(feats) // 2]
        scores = crossfit_scores(players, half, 10.0, rng)

        ranked = sorted(young_idx, key=lambda i: -scores[i])
        sel = ranked[:TOP_N]
        sel_set = set(sel)
        sel_ovr = [players[i][OVR] for i in sel]
        rest_young = [players[i][OVR] for i in young_idx if i not in sel_set]
        pool = [players[i][OVR] for i in young_idx]
        all_ovr = [p[OVR] for p in players]

        gap = mean(sel_ovr) - mean(rest_young)
        lo, hi = boot_ci(sel_ovr, rest_young, rng)
        d = cohens_d(sel_ovr, rest_young)
        p = perm_pvalue(sel_ovr, pool, rng)
        gaps.append(gap)
        if p < 0.05 and lo > 0:
            sig += 1
        print(f"{s + 1:>5} {mean(sel_ovr):>13.1f} {mean(rest_young):>11.1f} "
              f"{mean(all_ovr):>6.1f} {gap:>+10.1f} [{lo:+.1f},{hi:+.1f}] "
              f"{d:>5.2f} {p:>8.4f}")

    # Regression to the mean check for the naive list (picked by OVR itself)
    print("\nNaive list (top young by OVR) re-checked on independent evidence:")
    naive = sorted(young_idx, key=lambda i: -players[i][OVR])[:TOP_N]
    naive_set = set(naive)
    rng2 = random.Random(5)
    shrink = []
    for _ in range(4):
        feats = all_feats[:]
        rng2.shuffle(feats)
        half = feats[: len(feats) // 2]
        sc = crossfit_scores(players, half, 10.0, rng2)
        a = [sc[i] for i in naive]
        b = [sc[i] for i in young_idx if i not in naive_set]
        sd = statistics.pstdev([sc[i] for i in young_idx]) or 1.0
        shrink.append((mean(a) - mean(b)) / sd)
    print(f"  Prospects' stat-based score is on average {mean(shrink):+.2f} SD above "
          f"other young players")
    naive_gap = mean(players[i][OVR] for i in naive) - mean(
        players[i][OVR] for i in young_idx if i not in naive_set)
    print(f"  (their raw OVR gap is {naive_gap:+.1f}, which is partly guaranteed "
          f"by selecting on OVR)")

    print("\nVerdict:")
    print(f"  {sig}/{splits} independent selections beat chance (p<0.05, CI above 0); "
          f"average OVR gap vs other young players {mean(gaps):+.1f}.")
    if sig == splits:
        print("  The top prospects are genuinely better, not just lucky: "
              "the advantage holds when the player's own rating is not used to pick him.")
    elif sig >= splits // 2:
        print("  Mostly real, but the advantage varies with the evidence used; "
              "treat the list with some caution.")
    else:
        print("  The evidence is weak: the list may largely reflect luck.")


if __name__ == "__main__":
    main()
