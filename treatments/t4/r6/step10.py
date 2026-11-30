"""Step 10: does our scouting method beat picking players at random?"""
import json

import numpy as np

from oracle import label, spent
from step1 import BUDGET, best, load, score, search

HALF = BUDGET // 2  # both ways of scouting get the same number of labels
KEEP = 10


def main():
    _, X = load()
    ours = search(X, budget=HALF)
    rng = np.random.default_rng(1)
    chance = {int(i): label(int(i)) for i in rng.choice(len(X), HALF, replace=False)}
    picks = [i for i, _ in best(ours, KEEP)]
    random_picks = [i for i, _ in best(chance, KEEP)]

    # Judge both groups on one common scale.
    both = {**ours, **chance}

    def scores(group, ids):
        return score([group[i]["OVR+"] for i in ids], [group[i]["Age-"] for i in ids], both)

    print(f"Each way got {HALF} labels and kept its best {KEEP} ({spent()} different players labelled).")
    print("picked by   mean OVR  mean age  mean score")
    for title, group, ids in (("our method", ours, picks), ("random", chance, random_picks)):
        print(f"{title:10} {np.mean([group[i]['OVR+'] for i in ids]):9.1f}"
              f" {np.mean([group[i]['Age-'] for i in ids]):9.1f} {scores(group, ids).mean():11.2f}")

    # Permutation test: how often does a random split of the labelled players give as big a lead?
    pooled = np.concatenate([scores(ours, list(ours)), scores(chance, list(chance))])

    def lead(values):
        return np.sort(values[:len(ours)])[-KEEP:].mean() - np.sort(values[len(ours):])[-KEEP:].mean()

    observed = lead(pooled)
    shuffled = np.array([lead(rng.permutation(pooled)) for _ in range(10000)])
    p = (1 + np.sum(shuffled >= observed - 1e-12)) / (1 + len(shuffled))
    verdict = "yes" if observed > 0 and p < 0.05 else "no"

    print(f"Our lead in mean score: {observed:+.2f} (one-sided permutation p = {p:.4f}).")
    if verdict == "yes":
        print("Yes: in this trial our method found better young players than random picking.")
    else:
        print("No: this trial gives no clear evidence that our method beats random picking.")
    print(f"This is one trial with {HALF} labels each, not the full {BUDGET}, so treat it as indicative.")
    print(json.dumps({"verdict": verdict, "picks": picks}))


if __name__ == "__main__":
    main()
