"""Step 1: find unusually good young players, buying at most 50 labels."""
import csv
import json
import math
import random

from oracle import label, spent

DATA = "../../../data/scout1000.csv"
BUDGET, START, BATCH, PICKS = 50, 20, 5, 10


def load(path=DATA):
    """Return the rows and their free columns, scaled to 0..1."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cols = []
    for name in rows[0]:
        if name[-1] not in "+-":
            xs = [float(r[name]) for r in rows]
            lo, hi = min(xs), max(xs)
            cols.append([(x - lo) / (hi - lo or 1) for x in xs])
    return rows, list(zip(*cols))


def scorer(labels):
    """Return score(goals): higher means better and younger (1 is ideal)."""
    ovr = [v["OVR+"] for v in labels]
    age = [v["Age-"] for v in labels]

    def score(v):
        good = (v["OVR+"] - min(ovr)) / (max(ovr) - min(ovr) or 1)
        young = (max(age) - v["Age-"]) / (max(age) - min(age) or 1)
        return 1 - math.hypot(1 - good, 1 - young) / math.sqrt(2)
    return score


def predict(i, X, known, k=5):
    """Guess a player's goals from the k most similar labelled players."""
    near = sorted((math.dist(X[i], X[j]), j) for j in known)[:k]
    weights = [1 / (d + 1e-6) for d, _ in near]
    return {g: sum(w * known[j][g] for w, (_, j) in zip(weights, near)) / sum(weights)
            for g in ("OVR+", "Age-")}


def search(X, seed=1):
    """Label a spread-out start, then repeatedly label the most promising."""
    rng = random.Random(seed)
    todo = [rng.randrange(len(X))]
    while len(todo) < START:  # farthest-point sampling
        todo.append(max(range(len(X)),
                        key=lambda i: min(math.dist(X[i], X[j]) for j in todo)))
    known = {i: label(i) for i in todo}
    while len(known) < BUDGET:
        score = scorer(known.values())
        rest = [i for i in range(len(X)) if i not in known]
        rest.sort(key=lambda i: score(predict(i, X, known)), reverse=True)
        for i in rest[:min(BATCH, BUDGET - len(known))]:
            known[i] = label(i)
    return known


def main():
    _, X = load()
    known = search(X)
    score = scorer(known.values())
    picks = sorted(known, key=lambda i: score(known[i]), reverse=True)[:PICKS]
    print(f"Labelled {spent()} of {len(X)} players. Best young players found:")
    print("rank  row  OVR  age  score")
    for rank, i in enumerate(picks, 1):
        v = known[i]
        print(f"{rank:4} {i:4} {v['OVR+']:4.0f} {v['Age-']:4.0f}  {score(v):.3f}")
    print(json.dumps({"picks": picks}))


if __name__ == "__main__":
    main()
