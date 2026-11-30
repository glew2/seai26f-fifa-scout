"""Step 8: which one stat should each youngster work on to raise OVR the most?"""
import math
from statistics import mean, pstdev
import json

from oracle import label, spent
from step1 import load, ridge
from step2 import DATA, features, read

YOUNGSTERS = (8, 263, 311, 398, 433, 443, 466, 477, 501, 899)
BUDGET = 50
STEP = 10      # points of improvement compared for every stat (stats stop at 99)
NEAREST = 20   # labelled players with the most similar profile used per youngster


def main():
    names, X = load()
    records = read(DATA)
    keeper = [x[-1] != 0 for x in features()[0]]
    outfield_columns = range(names.index("Acceleration"), names.index("Weak foot"))
    keeper_columns = [j for j, name in enumerate(names) if name.startswith("GK ")]

    def columns(i):
        return keeper_columns if keeper[i] else outfield_columns

    def row(i, like):
        return [X[i][j] for j in columns(like)]

    def shape(i, like):
        """Strengths relative to the player's own level (roughly, playing position)."""
        values = row(i, like)
        level = mean(values)
        return [v - level for v in values]

    def similar(y, pool):
        target = shape(y, y)
        return sorted((i for i in pool if keeper[i] == keeper[y]),
                      key=lambda i: math.dist(shape(i, y), target))

    # Label the youngsters, then take turns buying each one's closest lookalikes.
    known = {i: label(i)["OVR+"] for i in YOUNGSTERS}
    queues = {y: similar(y, range(len(X))) for y in YOUNGSTERS}
    while len(known) < BUDGET and any(queues.values()):
        for y, queue in queues.items():
            while queue and queue[0] in known:
                queue.pop(0)
            if queue and len(known) < BUDGET:
                i = queue.pop(0)
                known[i] = label(i)["OVR+"]

    advice = {}
    print(f"Labelled {spent()} players. Estimated OVR gain from +{STEP} points in one stat:")
    print(f"{'row':>4}  {'OVR':>3}  {'work on':<20} {'now':>3} {'gain':>5}  "
          f"{'second choice':<20} {'gain':>5}  {'model error':>11}")
    for y in YOUNGSTERS:
        group = similar(y, known)[:NEAREST]
        A = [row(i, y) for i in group]
        ratings = [known[i] for i in group]
        model = ridge(A, ratings)
        zero = [0.0] * len(columns(y))
        gains = []
        for k, j in enumerate(columns(y)):
            unit = zero[:]
            unit[k] = 1.0
            sd = pstdev(float(r[names[j]]) for r in records) or 1.0
            per_point = (model(unit) - model(zero)) / sd
            now = float(records[y][names[j]])
            gains.append((per_point * max(0.0, min(STEP, 99 - now)), names[j], now))
        gains.sort(reverse=True)
        (gain, stat, now), (second_gain, second, _) = gains[:2]
        # Typical miss when each player in the group is left out in turn.
        error = mean(abs(ridge(A[:n] + A[n + 1:], ratings[:n] + ratings[n + 1:])(A[n])
                         - ratings[n]) for n in range(len(A)))
        advice[str(y)] = stat
        print(f"{y:>4}  {known[y]:>3.0f}  {stat:<20} {now:>3.0f} {gain:>+5.1f}  "
              f"{second:<20} {second_gain:>+5.1f}  {error:>11.1f}")

    print("Model error is the typical miss in OVR points when guessing a left-out player.")
    print("When the two gains are close, treat the two stats as equally good choices.")
    print("These are estimates from players with similar profiles; they do not prove that "
          "training a stat will raise the rating, or say how hard each stat is to improve.")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
