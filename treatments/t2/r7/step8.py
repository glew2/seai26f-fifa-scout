import json
from statistics import mean, pstdev

from oracle import label, spent
from step1 import load, features, ridge
from step5 import COMPOSITES

YOUNGSTERS = (8, 263, 311, 398, 433, 443, 466, 477, 501, 899)
BUDGET = 50
NEAREST = 20  # labelled players used to explain each youngster's rating


def is_keeper(r):
    return all(float(r[a]) == float(r[b]) for a, b in
               (("PAC", "GK Diving"), ("SHO", "GK Handling"), ("PAS", "GK Kicking")))


def main():
    rows = load()
    keeper = [is_keeper(r) for r in rows]
    skip = COMPOSITES + ("OVR+", "Age-", "Weak foot", "Skill moves")
    names, pools, X, shape = {}, {}, {}, {}
    for kind in (False, True):
        names[kind] = [n for n in rows[0] if n not in skip and
                       (n.startswith("GK ") or n == "Reactions" if kind else not n.startswith("GK "))]
        pools[kind] = [i for i in range(len(rows)) if keeper[i] == kind]
        detail = [{n: rows[i][n] for n in names[kind]} for i in pools[kind]]
        X.update(zip(pools[kind], features(detail)))
        for i, d in zip(pools[kind], detail):
            values = [float(v) for v in d.values()]
            shape[i] = [v - mean(values) for v in values]  # playing style, whatever the level

    def distance(i, j):
        return sum((a - b) ** 2 for a, b in zip(shape[i], shape[j]))

    # Youngsters take turns buying the label of the most similar player not yet bought.
    near = {y: sorted((i for i in pools[keeper[y]] if i not in YOUNGSTERS),
                      key=lambda i: distance(y, i)) for y in YOUNGSTERS}
    known = {}
    while len(known) < BUDGET:
        for y in YOUNGSTERS:
            if len(known) < BUDGET:
                i = next(i for i in near[y] if i not in known)
                known[i] = label(i)["OVR+"]

    print("Which one stat should each youngster work on to raise his rating the most?")
    advice = {}
    for y in YOUNGSTERS:
        kind = keeper[y]
        ids = [i for i in near[y] if i in known][:NEAREST]
        model = ridge([X[i] for i in ids], [known[i] for i in ids])
        n = len(names[kind])
        gains = {}
        for j, name in enumerate(names[kind]):
            weight = model([int(k == j) for k in range(n)]) - model([0] * n)
            spread = pstdev(float(rows[i][name]) for i in pools[kind])
            # A realistic step: half a standard deviation, without going past 99.
            step = min(spread / 2, 99 - float(rows[y][name]))
            gains[name] = (weight * step / (spread or 1), step)
        best = max(gains, key=lambda name: gains[name][0])
        advice[str(y)] = best
        gain, step = gains[best]
        print(f"  row {y:3d} ({'keeper' if kind else 'outfield'}): {best:16s} "
              f"now {float(rows[y][best]):.0f}, +{step:.0f} points -> about {gain:+.1f} OVR "
              f"(from {len(ids)} similar players)")

    print(f"Labels used: {spent()}. These are estimates from associations among similar players,")
    print("not proof that training a stat will raise the rating by this much.")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
