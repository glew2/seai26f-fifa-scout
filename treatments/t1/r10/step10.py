"""Step 10: "Does our scouting method beat just picking players at random?"

Approach (at most 50 labels per run):
  1. Read the free columns for all 1,000 players and standardise them. Add the
     free quality proxy (best face or GK stats) as an extra model feature, as
     in step 1.
  2. Random baseline sample (20 labels). Label 20 players drawn uniformly at
     random with a fixed seed. This is an unbiased sample of the whole pool.
     It tells us what blind picks look like, and it gives population
     estimates of the mean and sd of OVR and Age. Those estimates set the
     common scale for "good AND young":
         u = z(OVR) - z(Age).
     The random players also act as a diverse training seed for the method.
  3. Our scouting method (the remaining 30 labels), as in steps 1, 6 and 7:
       - label the top players by the free quality proxy;
       - run an active search: fit ridge models for OVR+ and Age-, label the
         unlabelled players with the best predicted u, and refit after each
         batch.
     The method's 10 picks are the labelled players with the highest true u.
  4. Compare the method with random picking. The question is how good a
     blind pick of 10 players would be. To answer it, use a two-level
     bootstrap: resample the 20 random players to form a pseudo-population,
     then draw 10 from it without replacement. Repeat 5,000 times. This
     covers both the luck of a random 10-pick and our uncertainty about the
     population. The p-value is the share of random 10-picks whose mean u
     reaches the method's mean u. We also compare mean OVR and mean Age.
  5. Verdict "yes" if the method's mean u is above the random mean and
     p < 0.05. Otherwise "no".
"""
import json
import math
import random

from oracle import label, spent, BudgetSpent
from step1 import (load, standardise, quality_proxy, ridge_fit, predict,
                   zstats)

BUDGET = 50
N_RANDOM = 20
N_TOP_SEED = 6
BATCH = 4
LAM_OVR = 5.0
LAM_AGE = 20.0
N_PICKS = 10
N_SIM = 5000
SEED = 1010
ALPHA = 0.05

labels = {}


def buy(i):
    if i in labels:
        return True
    if len(labels) >= BUDGET:
        return False
    try:
        g = label(i)
    except BudgetSpent:
        return False
    labels[i] = (float(g["OVR+"]), float(g["Age-"]))
    return True


def mean(v):
    return sum(v) / len(v) if v else 0.0


def quantile(vals, q):
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def main():
    rng = random.Random(SEED)
    header, free_idx, raw = load()
    n = len(raw)
    Z = standardise(raw)
    proxy = quality_proxy(raw, header, free_idx)
    pm, ps = zstats(proxy)
    X = [Z[i] + [(proxy[i] - pm) / ps] for i in range(n)]
    print(f"Loaded {n} players with {len(free_idx)} free columns.")

    # ---- 1. random baseline sample
    rand_rows = rng.sample(range(n), N_RANDOM)
    for i in rand_rows:
        buy(i)
    ro = [labels[i][0] for i in rand_rows]
    ra = [labels[i][1] for i in rand_rows]
    om, osd = zstats(ro)
    am, asd = zstats(ra)
    print(f"Random sample: {N_RANDOM} players, mean OVR {om:.1f} (sd {osd:.1f}), "
          f"mean Age {am:.1f} (sd {asd:.1f})")

    def util(o, a):
        return (o - om) / osd - (a - am) / asd

    # ---- 2. our scouting method
    for i in sorted(range(n), key=lambda i: -proxy[i])[:N_TOP_SEED]:
        buy(i)
    while len(labels) < BUDGET:
        rows = list(labels)
        Xl = [X[i] for i in rows]
        mo = ridge_fit(Xl, [labels[i][0] for i in rows], LAM_OVR)
        ma = ridge_fit(Xl, [labels[i][1] for i in rows], LAM_AGE)
        sc = sorted(((util(predict(mo, X[i]), predict(ma, X[i])), i)
                     for i in range(n) if i not in labels), reverse=True)
        bought = sum(1 for _, i in sc[:min(BATCH, BUDGET - len(labels))] if buy(i))
        if bought == 0:
            break
        print(f"  active search: labelled {len(labels)} "
              f"(resid sd OVR {mo[2]:.2f}, Age {ma[2]:.2f})")
    print(f"Oracle spent: {spent()} labels")

    U = {i: util(*labels[i]) for i in labels}
    picks = sorted(labels, key=lambda i: -U[i])[:N_PICKS]
    m_u = mean([U[i] for i in picks])
    m_o = mean([labels[i][0] for i in picks])
    m_a = mean([labels[i][1] for i in picks])

    print("\nOur method's picks (true goals):")
    print(f"{'rank':>4} {'row':>5} {'OVR':>5} {'Age':>5} {'util':>6}")
    for k, i in enumerate(picks, 1):
        o, a = labels[i]
        print(f"{k:>4} {i:>5} {o:>5.0f} {a:>5.0f} {U[i]:>6.2f}")

    # ---- 3. random 10-picks by two-level bootstrap
    ru = [U[i] for i in rand_rows]
    rand_pts = [(labels[i][0], labels[i][1], U[i]) for i in rand_rows]
    sim_u, sim_o, sim_a = [], [], []
    ge = 0
    for _ in range(N_SIM):
        pseudo = [rand_pts[rng.randrange(N_RANDOM)] for _ in range(N_RANDOM)]
        draw = rng.sample(pseudo, N_PICKS)
        mu_ = mean([p[2] for p in draw])
        sim_u.append(mu_)
        sim_o.append(mean([p[0] for p in draw]))
        sim_a.append(mean([p[1] for p in draw]))
        if mu_ >= m_u - 1e-12:
            ge += 1
    p = (ge + 1) / (N_SIM + 1)
    beat_o = mean([1.0 if m_o > v else 0.0 for v in sim_o])
    beat_a = mean([1.0 if m_a < v else 0.0 for v in sim_a])

    print(f"\n{'':>22} {'method':>8} {'random':>8} {'random 95% range':>20}")
    print(f"{'mean utility':>22} {m_u:>8.2f} {mean(ru):>8.2f} "
          f"   [{quantile(sim_u, 0.025):+.2f}, {quantile(sim_u, 0.975):+.2f}]")
    print(f"{'mean OVR':>22} {m_o:>8.1f} {mean(ro):>8.1f} "
          f"   [{quantile(sim_o, 0.025):.1f}, {quantile(sim_o, 0.975):.1f}]")
    print(f"{'mean Age':>22} {m_a:>8.1f} {mean(ra):>8.1f} "
          f"   [{quantile(sim_a, 0.025):.1f}, {quantile(sim_a, 0.975):.1f}]")
    print(f"\nThe method beats {100 * (1 - ge / N_SIM):.1f}% of {N_SIM} simulated "
          f"random 10-picks on utility (p = {p:.4f}).")
    print(f"It has a higher mean OVR than {100 * beat_o:.0f}% of them and is "
          f"younger than {100 * beat_a:.0f}% of them.")

    yes = m_u > mean(ru) and p < ALPHA
    if yes:
        print("\nAnswer: YES - our scouting method picks clearly better "
              "good-and-young players than picking at random.")
    else:
        print("\nAnswer: NO - the data do not show that our method clearly "
              "beats random picking.")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
