import random
import statistics

from step1 import load, goals
from step2 import kmeans


def main(k=6):
    header, rows = load()
    goal_idx = {i for i, _ in goals(header)}
    feats = [i for i in range(len(header)) if i not in goal_idx]
    ovr_i, age_i = header.index("OVR+"), header.index("Age-")

    # Hold out a few players as "new" players; build types from the rest.
    new_players, known = rows[:5], rows[5:]
    cols = [[r[i] for r in known] for i in feats]
    mu = [statistics.fmean(c) for c in cols]
    sd = [statistics.pstdev(c) or 1 for c in cols]

    def z(r):
        return [(r[i] - m) / s for i, m, s in zip(feats, mu, sd)]

    rng = random.Random(0)
    _, labels, cents = min((kmeans([z(r) for r in known], k, rng) for _ in range(5)),
                           key=lambda t: t[0])

    def classify(r):
        p = z(r)
        d = [sum((a - b) ** 2 for a, b in zip(p, c)) ** 0.5 for c in cents]
        return min(range(k), key=d.__getitem__), d

    def describe(c):
        order = sorted(range(len(feats)), key=lambda j: -cents[c][j])
        return ", ".join(header[feats[j]] for j in order[:4])

    print("New player classification:")
    for n, r in enumerate(new_players):
        c, d = classify(r)
        size = sum(l == c for l in labels)
        print(f"\nPlayer {n + 1} (age {r[age_i]:.0f}, OVR {r[ovr_i]:.0f}): "
              f"Type {c + 1} ({size} players), distance {d[c]:.2f}")
        print(f"  type's strongest stats: {describe(c)}")
        alt = sorted(range(k), key=d.__getitem__)[1]
        print(f"  runner-up: Type {alt + 1} (distance {d[alt]:.2f})")


if __name__ == "__main__":
    main()
