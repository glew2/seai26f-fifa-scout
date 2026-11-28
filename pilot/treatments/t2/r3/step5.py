import random
from step1 import load, goal_indices, pareto_front
from step2 import standardize

N_PERM = 5000


def perm_test(values, group, n=N_PERM, seed=0):
    """Chance that a random group of the same size scores at least as high on average."""
    rnd = random.Random(seed)
    obs = sum(values[i] for i in group) / len(group)
    k = len(group)
    hits = sum(sum(values[i] for i in rnd.sample(range(len(values)), k)) / k >= obs
               for _ in range(n))
    return obs, (hits + 1) / (n + 1)


def main():
    header, rows = load()
    goals = goal_indices(header)
    goal_cols = {i for i, _ in goals}
    cols = [i for i in range(len(header)) if i not in goal_cols]
    front = pareto_front(rows, goals)
    X = standardize(rows, cols)
    skill = [sum(x) / len(x) for x in X]  # overall skill score (avg standardized stat)
    ovr, age = header.index("OVR+"), header.index("Age-")
    n = len(rows)

    print(f"Top young prospects (Pareto front): {len(front)} of {n} players")
    print(f"Permutation test: {N_PERM} random groups of {len(front)} players vs the prospects\n")

    for name, vals in (("OVR", [r[ovr] for r in rows]),
                       ("Age", [r[age] for r in rows]),
                       ("Skill score (avg std. stat)", skill)):
        obs, p = perm_test(vals, front)
        allm = sum(vals) / n
        print(f"{name:<28} prospects avg {obs:7.2f} vs all players {allm:7.2f}  "
              f"p(random group >= this) = {p:.4f}")

    # Skill-level check: which individual stats are genuinely higher (Bonferroni-corrected)?
    alpha = 0.05 / len(cols)
    good = []
    for t, c in enumerate(cols):
        obs, p = perm_test([x[t] for x in X], front, n=1000)
        if p <= alpha or p <= 1 / 1001:
            good.append((obs, header[c], p))
    good.sort(reverse=True)
    print(f"\nIndividual stats clearly higher than chance ({len(good)} of {len(cols)}), "
          "avg std. units:")
    for obs, h, p in good[:8]:
        print(f"  {h:<18} {obs:+.2f}  p={p:.4f}")

    p_skill = perm_test(skill, front)[1]
    print("\nVerdict:", "the prospects are genuinely better, not luck."
          if p_skill < 0.01 else "can't rule out luck for the prospects' skills.")


if __name__ == "__main__":
    main()
