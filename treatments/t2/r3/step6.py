import random
from step1 import load, goal_indices
from step2 import standardize
from step3 import fit_ridge, predict

N_PERM = 5000


def corr(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    saa = sum((x - ma) ** 2 for x in a)
    sbb = sum((y - mb) ** 2 for y in b)
    return sab / (saa * sbb) ** 0.5


def perm_corr(a, b, n=N_PERM, seed=0):
    """Correlation and two-sided permutation p-value."""
    rnd = random.Random(seed)
    obs = corr(a, b)
    b2 = b[:]
    hits = 0
    for _ in range(n):
        rnd.shuffle(b2)
        hits += abs(corr(a, b2)) >= abs(obs)
    return obs, (hits + 1) / (n + 1)


def main():
    header, rows = load()
    goal_cols = {i for i, _ in goal_indices(header)}
    sm = header.index("Skill moves")
    ovr, age = header.index("OVR+"), header.index("Age-")
    s = [r[sm] for r in rows]
    y = [r[ovr] for r in rows]

    print("Average OVR by number of skill moves:")
    for v in sorted(set(s)):
        g = [r[ovr] for r in rows if r[sm] == v]
        print(f"  {v:.0f} star skill moves: {len(g):4d} players, avg OVR {sum(g) / len(g):.1f}")

    r, p = perm_corr(s, y)
    print(f"\nRaw correlation skill moves vs OVR: r = {r:+.3f}, p = {p:.4f}")

    # Control: does skill moves still matter once the other skill stats are accounted for?
    cols = [i for i in range(len(header)) if i not in goal_cols and i != sm]
    X = standardize(rows, cols)
    model = fit_ridge(X, y)
    resid = [t - predict(model, x) for x, t in zip(X, y)]
    r2, p2 = perm_corr(s, resid)
    print(f"After accounting for the other {len(cols)} skill stats: r = {r2:+.3f}, p = {p2:.4f}")

    ra, pa = perm_corr(s, [r_[age] for r_ in rows])
    print(f"Skill moves vs age: r = {ra:+.3f}, p = {pa:.4f}")

    print("\nVerdict:", end=" ")
    if p < 0.01 and r > 0:
        print("yes, players with more skill moves do have higher ratings"
              + (", even beyond what their other stats explain." if p2 < 0.01 and r2 > 0
                 else ", but this is largely explained by their other stats."))
    else:
        print("no clear evidence that more skill moves go with higher ratings.")


if __name__ == "__main__":
    main()
