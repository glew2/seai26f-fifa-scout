import math
import random

from step1 import load, PATH, find_unusually_good_young

B = 2000
SEED = 7
EXCLUDE = {"OVR+", "Age-", "id"}


def mean(v):
    return sum(v) / len(v)


def sd(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1))


def composite(players):
    """Average standardized value of all non-OVR, non-age stats per player.
    Independent of how prospects were picked (picked on OVR vs age)."""
    feats = [k for k in players[0] if k not in EXCLUDE]
    stats = {}
    for f in feats:
        vals = [p[f] for p in players]
        m = mean(vals)
        s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1.0
        stats[f] = (m, s)
    return {p["id"]: mean([(p[f] - stats[f][0]) / stats[f][1] for f in feats])
            for p in players}


def cohen_d(a, b):
    na, nb = len(a), len(b)
    pooled = math.sqrt(((na - 1) * sd(a) ** 2 + (nb - 1) * sd(b) ** 2) / max(na + nb - 2, 1)) or 1.0
    return (mean(a) - mean(b)) / pooled


def bootstrap_diff(a, b, rng, n=B):
    diffs = []
    for _ in range(n):
        ra = [rng.choice(a) for _ in a]
        rb = [rng.choice(b) for _ in b]
        diffs.append(mean(ra) - mean(rb))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def perm_test(values_pool, k, observed, rng, n=B):
    """P(random group of k players from the pool averages >= observed)."""
    hits = 0
    for _ in range(n):
        if mean(rng.sample(values_pool, k)) >= observed:
            hits += 1
    return (hits + 1) / (n + 1)


def compare(name, prospects_vals, rest_vals, pool_vals, rng):
    obs = mean(prospects_vals)
    diff = obs - mean(rest_vals)
    lo, hi = bootstrap_diff(prospects_vals, rest_vals, rng)
    p = perm_test(pool_vals, len(prospects_vals), obs, rng)
    d = cohen_d(prospects_vals, rest_vals)
    print(f"\n{name}")
    print(f"  prospects mean {obs:.3f}  vs other young players {mean(rest_vals):.3f}")
    print(f"  difference {diff:+.3f}  95% bootstrap CI [{lo:+.3f}, {hi:+.3f}]  effect size d = {d:.2f}")
    print(f"  chance a random group of {len(prospects_vals)} young players does this well: p = {p:.4f}")
    return p, lo


def main():
    rng = random.Random(SEED)
    players = load(PATH)
    print(f"Loaded {len(players)} players")

    picks, z, age_cut, (a, b, s) = find_unusually_good_young(players)
    ids = {p["id"] for p in picks}
    young = [p for p in players if p["Age-"] <= age_cut]
    rest_young = [p for p in young if p["id"] not in ids]
    print(f"Young = age <= {age_cut:.0f} ({len(young)} players); "
          f"prospects = {len(picks)} with OVR >= 1.5 sd above the age trend")
    if len(picks) < 3 or len(rest_young) < 3:
        print("Too few prospects to test.")
        return

    comp = composite(players)
    print("\nNote: prospects were chosen on OVR, so a high OVR is expected by construction.")
    print("The real test is whether they also stand out on things they were NOT picked on.")

    results = []
    results.append(compare("1) Overall rating (OVR) - expected to be high by selection",
                           [p["OVR+"] for p in picks], [p["OVR+"] for p in rest_young],
                           [p["OVR+"] for p in young], rng))
    results.append(compare("2) Independent check: average of all other attribute z-scores",
                           [comp[p["id"]] for p in picks], [comp[p["id"]] for p in rest_young],
                           [comp[p["id"]] for p in young], rng))

    print("\n3) Headline stats (prospects vs other young players):")
    wins = 0
    heads = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY", "Reactions", "Composure", "Ball Control"]
    for f in heads:
        pv = [p[f] for p in picks]
        rv = [p[f] for p in rest_young]
        lo, hi = bootstrap_diff(pv, rv, rng, 500)
        better = lo > 0
        wins += better
        print(f"  {f:13s} {mean(pv):6.1f} vs {mean(rv):6.1f}  diff {mean(pv)-mean(rv):+5.1f} "
              f"CI [{lo:+.1f}, {hi:+.1f}] {'clearly better' if better else 'not clear'}")

    # Regression-to-the-mean check: do prospects stay good when judged by stats alone?
    print("\n4) Luck check (regression to the mean):")
    print(f"  Prospects' avg age-adjusted z on OVR: {mean([z[p['id']] for p in picks]):+.2f}")
    comp_vals = [comp[p["id"]] for p in players]
    cm, cs = mean(comp_vals), sd(comp_vals)
    cz = mean([(comp[p['id']] - cm) / cs for p in picks])
    print(f"  Their avg z on the independent stat composite: {cz:+.2f} (all players = 0)")
    print("  The shrinkage from the first number to the second is the part that is")
    print("  selection noise; whatever remains above 0 is the genuine edge.")

    p_ind, lo_ind = results[1]
    print("\nVerdict:")
    if p_ind < 0.01 and lo_ind > 0:
        print(f"  Yes - the prospects are genuinely better, not just lucky: they also lead on")
        print(f"  independent stats (p = {p_ind:.4f}, CI excludes 0), and clearly beat other")
        print(f"  young players on {wins} of {len(heads)} headline stats.")
    elif p_ind < 0.05:
        print(f"  Probably better, but evidence is moderate (p = {p_ind:.3f}). Keep watching them.")
    else:
        print(f"  Can't tell from this data (p = {p_ind:.3f}); results could be luck.")


if __name__ == "__main__":
    main()
