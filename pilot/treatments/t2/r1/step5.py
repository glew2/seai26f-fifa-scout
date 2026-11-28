import random
import statistics as st
from step1 import load, unusual_young

def perm_test(pros, pool, key, n=5000, seed=0):
    """Chance that a random same-size group from the pool scores at least as high as the prospects."""
    rnd = random.Random(seed)
    obs = st.fmean(r[key] for r in pros)
    sims = [st.fmean(r[key] for r in rnd.sample(pool, len(pros))) for _ in range(n)]
    p = (1 + sum(s >= obs for s in sims)) / (n + 1)
    return obs, st.fmean(sims), st.pstdev(sims) or 1.0, p

if __name__ == "__main__":
    data = load()
    pros = [r for _, r in unusual_young(data)]
    med_age = st.median(r["Age-"] for r in data)
    pros_ids = {id(r) for r in pros}
    young_rest = [r for r in data if r["Age-"] <= med_age and id(r) not in pros_ids]
    print(f"{len(pros)} top young prospects vs {len(young_rest)} other young players (age <= {med_age:.0f})")
    print("Permutation test: could a random same-size group of young players look this good by luck?\n")
    for key in ["OVR+", "Reactions", "Composure", "Ball Control", "Age-"]:
        obs, mu, sd, p = perm_test(pros, young_rest, key)
        print(f"{key:13s} prospects {obs:6.2f} | random groups {mu:6.2f} (sd {sd:.2f}) "
              f"| z={(obs - mu) / sd:+.1f} | p={p:.4f}")
    print("\nVerdict:", "prospects are really better than other young players, not luck."
          if perm_test(pros, young_rest, "OVR+")[3] < 0.01 else "difference could be luck.")
    print("Note: prospects were selected on OVR, so OVR is biased in their favour; "
          "the other stats (Reactions, Composure, Ball Control) are the fairer check.")
