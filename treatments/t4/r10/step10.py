"""Step 10: does our scouting method beat picking players at random? Split the 50 labels fairly."""
import json

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import BUDGET, Labeller, active_search, bounds_of, heaven_distance, load, rank_labelled

HALF = BUDGET // 2
TOP = 10


def main():
    _, _, X, _ = load()
    Xs = StandardScaler().fit_transform(X)

    # Random arm: half the budget on players drawn uniformly at random.
    rng = np.random.default_rng(0)
    rand_lab = Labeller(budget=HALF)
    rand_rows = [int(i) for i in rng.choice(len(X), HALF, replace=False)]
    for i in rand_rows:
        rand_lab.get(i)

    # Method arm: the other half on step 1's active search.
    meth = active_search(Xs, lab=Labeller())
    meth_rows = list(meth)

    # Score everyone on one common scale (bounds from all labelled players).
    allc = {**rand_lab.cache, **meth}
    b = bounds_of([v["OVR+"] for v in allc.values()], [v["Age-"] for v in allc.values()])

    def dist(rows):
        return heaven_distance([allc[i]["OVR+"] for i in rows], [allc[i]["Age-"] for i in rows], b)

    d_rand, d_meth = dist(rand_rows), dist(meth_rows)
    picks = [int(r[0]) for r in rank_labelled(meth, top=TOP)]
    d_picks = dist(picks)
    d_rand_best = np.sort(d_rand)[:TOP]

    # Baseline A: pick 10 players at random (resampled from the unbiased random sample).
    boot = np.array([rng.choice(d_rand, TOP, replace=True).mean() for _ in range(5000)])
    p_pick = (np.sum(boot <= d_picks.mean()) + 1) / (len(boot) + 1)
    # Baseline B: label at random, then keep the best 10 of those.
    # Overall: are the method's labelled players closer to ideal than random ones?
    p_mw = mannwhitneyu(d_meth, d_rand, alternative="less").pvalue

    print(f"Labelled {spent()} players: {len(rand_rows)} at random, {len(meth_rows)} by the method.")
    print("Distance to ideal (good AND young); lower is better.")
    print(f"  method top-{TOP} picks mean:            {d_picks.mean():.3f}")
    print(f"  {TOP} random players mean:              {d_rand.mean():.3f}  (p = {p_pick:.4f})")
    print(f"  best {TOP} of {len(rand_rows)} random labels mean:     {d_rand_best.mean():.3f}")
    print(f"  all method labels vs all random labels: {np.mean(d_meth):.3f} vs {np.mean(d_rand):.3f} "
          f"(Mann-Whitney one-sided p = {p_mw:.4f})")
    print(f"  method picks mean OVR+ {np.mean([allc[i]['OVR+'] for i in picks]):.1f}, "
          f"Age- {np.mean([allc[i]['Age-'] for i in picks]):.1f}; random mean OVR+ "
          f"{np.mean([allc[i]['OVR+'] for i in rand_rows]):.1f}, "
          f"Age- {np.mean([allc[i]['Age-'] for i in rand_rows]):.1f}")

    verdict = "yes" if (p_pick < 0.05 and p_mw < 0.05 and d_picks.mean() <= d_rand_best.mean()) else "no"
    print("Our method beats random picking." if verdict == "yes"
          else "No clear evidence our method beats random picking.")
    print(json.dumps({"verdict": verdict, "picks": picks}))


if __name__ == "__main__":
    main()
