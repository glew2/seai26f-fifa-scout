"""Step 10: does our scouting method beat picking players at random? (<= 50 labels total)"""
import json
import numpy as np
from scipy.stats import mannwhitneyu
from oracle import label, spent
from step1 import load, score, find_good_young, BUDGET

N_PICK = 10
N_RANDOM = 10  # labels kept back to see what random picking gives


if __name__ == "__main__":
    X, _ = load()
    # Our method (step 1) with the budget minus what the random baseline needs.
    ranked = find_good_young(X, budget=BUDGET - N_RANDOM)
    picks = [r for r, *_ in ranked[:N_PICK]]
    # Random baseline: 10 players chosen blindly from those the method did not label.
    used = {r for r, *_ in ranked}
    rng = np.random.default_rng(0)
    rand = [int(i) for i in rng.choice([i for i in range(len(X)) if i not in used], N_RANDOM, replace=False)]

    rows = picks + rand
    lab = [label(i) for i in rows]  # re-asking for picks is free
    ovr = np.array([d["OVR+"] for d in lab])
    age = np.array([d["Age-"] for d in lab])
    # Score both groups on one common scale (all labels bought this run).
    all_rows = sorted(used | set(rand))
    ref = [label(i) for i in all_rows]
    ref_o = np.array([d["OVR+"] for d in ref])
    ref_a = np.array([d["Age-"] for d in ref])
    s = score(ovr, age, ref_o, ref_a)
    sm, sr = s[:N_PICK], s[N_PICK:]
    p = mannwhitneyu(sm, sr, alternative="greater").pvalue
    yes = sm.mean() > sr.mean() and p < 0.05

    print(f"Labelled {spent()} players ({BUDGET - N_RANDOM} for our method, {N_RANDOM} for random picks).")
    print(f"{'group':>8} {'mean OVR':>9} {'mean Age':>9} {'mean score':>11}")
    print(f"{'method':>8} {ovr[:N_PICK].mean():>9.1f} {age[:N_PICK].mean():>9.1f} {sm.mean():>11.2f}")
    print(f"{'random':>8} {ovr[N_PICK:].mean():>9.1f} {age[N_PICK:].mean():>9.1f} {sr.mean():>11.2f}")
    print(f"One-sided Mann-Whitney p = {p:.4f}")
    print("Our method beats random picking." if yes
          else "No clear evidence our method beats random picking.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))
