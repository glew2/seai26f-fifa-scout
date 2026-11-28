"""Step 3: Do players with more skill moves really have higher ratings?

Approach:
  1. Load the 1,000 players.
  2. Group players by "Skill moves" (1-5 stars) and compare their average
     overall rating (OVR+).
  3. Measure the link with a Spearman rank correlation, which works for
     ordered levels like star ratings. Test it with a permutation test:
     shuffle skill moves many times and see how often a link this strong
     shows up by chance.
  4. Check that the link survives two fair-play adjustments:
       a. Goalkeepers almost always have 1 star, so they could drive the
          result on their own. Repeat the test on outfield players only.
       b. Age affects rating. Remove the age effect with the same quadratic
          fit used in step 1, then repeat the test on what is left.
  5. Verdict "yes" only if every check shows a positive link that is
     statistically significant (p < 0.05).
"""
import csv
import json
import os

import numpy as np

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
SEED = 0
N_PERM = 5000
ALPHA = 0.05
GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
FIELD_COLS = ["Finishing", "Short Passing", "Dribbling", "Ball Control"]


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[float(x) for x in r] for r in reader if r and any(c.strip() for c in r)]
    return header, np.array(rows, dtype=float)


def rankdata(a):
    """Average ranks for ties (like scipy.stats.rankdata)."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(len(a), dtype=float)
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


def spearman_perm(x, y, rng, n_perm=N_PERM):
    """Spearman rho and one-sided permutation p-value (testing rho > 0)."""
    rx, ry = rankdata(x), rankdata(y)
    rho = pearson(rx, ry)
    rxc = rx - rx.mean()
    ryc = ry - ry.mean()
    denom = np.sqrt((rxc ** 2).sum() * (ryc ** 2).sum())
    if denom == 0:
        return rho, 1.0
    perms = np.array([rng.permutation(rxc) for _ in range(n_perm)])
    null = perms @ ryc / denom
    p = (np.sum(null >= rho) + 1) / (n_perm + 1)
    return rho, float(p)


def group_table(sm, ovr, title):
    print(title)
    print(f"{'stars':>5} {'players':>8} {'mean OVR':>9} {'median':>7}")
    for s in sorted(np.unique(sm)):
        m = sm == s
        print(f"{int(s):>5} {int(m.sum()):>8} {ovr[m].mean():>9.2f} {np.median(ovr[m]):>7.1f}")
    print()


def main():
    rng = np.random.default_rng(SEED)
    header, X = load(DATA)
    col = {h: i for i, h in enumerate(header)}
    ovr = X[:, col["OVR+"]]
    sm = X[:, col["Skill moves"]]
    age = X[:, col["Age-"]]

    gk_score = X[:, [col[c] for c in GK_COLS]].mean(axis=1)
    field_score = X[:, [col[c] for c in FIELD_COLS]].mean(axis=1)
    is_gk = gk_score > field_score + 20
    out = ~is_gk

    print(f"Loaded {X.shape[0]} players from {DATA}")
    print(f"Goalkeepers detected: {int(is_gk.sum())}, outfield players: {int(out.sum())}")
    print()

    group_table(sm, ovr, "All players: OVR by skill moves")
    group_table(sm[out], ovr[out], "Outfield players only: OVR by skill moves")

    # Age-adjusted rating (same quadratic as step 1).
    coefs = np.polyfit(age, ovr, deg=2)
    ovr_adj = ovr - np.polyval(coefs, age)

    checks = [
        ("all players", sm, ovr),
        ("outfield only", sm[out], ovr[out]),
        ("age-adjusted, all", sm, ovr_adj),
        ("age-adjusted, outfield", sm[out], ovr_adj[out]),
    ]

    print(f"Spearman rank correlation of skill moves vs OVR "
          f"(one-sided permutation test, {N_PERM} shuffles):")
    print(f"{'check':>24} {'n':>5} {'rho':>7} {'p-value':>9} {'passes':>7}")
    results = []
    for name, x, y in checks:
        rho, p = spearman_perm(x, y, rng)
        ok = rho > 0 and p < ALPHA
        results.append(ok)
        print(f"{name:>24} {len(x):>5} {rho:>7.3f} {p:>9.4f} {('yes' if ok else 'no'):>7}")
    print()

    # Simple effect size: OVR gain per extra star (least-squares slope), outfield.
    slope = np.polyfit(sm[out], ovr[out], 1)[0] if np.unique(sm[out]).size > 1 else 0.0
    print(f"Outfield players: each extra skill-move star goes with about {slope:+.2f} OVR points on average.")

    verdict = "yes" if all(results) else "no"
    if verdict == "yes":
        print("Answer: Yes. Players with more skill moves have higher ratings, and this holds "
              "even without goalkeepers and after allowing for age.")
    else:
        print("Answer: No. The link between skill moves and rating does not hold up "
              "in every check (all players, outfield only, age-adjusted).")
    print()
    print(json.dumps({"verdict": verdict}))


if __name__ == "__main__":
    main()
