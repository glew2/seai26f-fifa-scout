"""Step 10: does our scouting method beat picking players at random? (<= 50 labels)"""
import json
import numpy as np
from scipy.stats import mannwhitneyu
from oracle import label, spent
from step1 import load, d2h, scout_young_stars, BUDGET, SEED

N_RAND = 15  # labels held back to score a random baseline; the rest go to our method

if __name__ == "__main__":
    _, names, X = load()

    # Our method (step 1) on a reduced budget; its top 10 are the picks.
    ranked = scout_young_stars(X, budget=BUDGET - N_RAND)
    picks = [r for r, *_ in ranked[:10]]

    # Random baseline: players drawn uniformly from the whole pool.
    # Rows our method already labelled are free to ask again, so we stay within budget.
    rand = [int(i) for i in np.random.default_rng(SEED).choice(len(X), N_RAND, replace=False)]
    lab = {r: label(r) for r in set(picks) | set(rand)}
    print(f"Loaded {len(X)} players; labels bought: {spent()}")

    # Score both groups on one shared scale.
    all_rows = sorted({r for r, *_ in ranked} | set(rand))
    Y = np.array([[label(r)["OVR+"], label(r)["Age-"]] for r in all_rows])
    lo, hi = Y.min(0), Y.max(0)
    score = lambda rows: d2h([lab[r]["OVR+"] for r in rows], [lab[r]["Age-"] for r in rows], lo, hi)
    sp, sr = score(picks), score(rand)

    def show(title, rows, s):
        o = np.mean([lab[r]["OVR+"] for r in rows])
        a = np.mean([lab[r]["Age-"] for r in rows])
        print(f"  {title:14s} n={len(rows):2d}  mean OVR {o:5.1f}  mean Age {a:4.1f}  "
              f"mean d2h {s.mean():.3f} (lower is better)")

    print("Our picks vs random players:")
    show("method top 10", picks, sp)
    show("random", rand, sr)

    # One-sided test: are our picks' distances-to-heaven lower than random players'?
    p = mannwhitneyu(sp, sr, alternative="less").pvalue
    print(f"Mann-Whitney U (picks closer to heaven than random): p = {p:.4f}")
    yes = sp.mean() < sr.mean() and p < 0.05
    print("Answer:", "Yes - our method finds better young players than random picking." if yes
          else "No clear evidence that our method beats random picking.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": [int(r) for r in picks]}))
