"""Step 10: does our scouting method beat picking players at random?"""
import json
import random
from statistics import mean

from oracle import spent
from step1 import load, search

START = 20  # step 1 begins with this many purely random players


def main():
    _, X = load()
    known, score = search(X, start=START)
    order = list(known)  # in the order bought: random ones first, then the method's
    groups = {"random": order[:START], "our method": order[START:]}
    scores = [score(known[i]) for i in order]

    def lead(values):
        """Average score of the method's players minus that of the random ones."""
        return mean(values[START:]) - mean(values[:START])

    observed = lead(scores)
    rng = random.Random(1)
    trials = 10000
    hits = sum(lead(rng.sample(scores, len(scores))) >= observed for _ in range(trials))
    p = (hits + 1) / (trials + 1)
    verdict = "yes" if observed > 0 and p < 0.05 else "no"
    picks = sorted(order, key=lambda i: score(known[i]), reverse=True)[:10]

    print(f"Labelled {spent()} players: {START} at random, then "
          f"{len(order) - START} chosen by the step 1 method.")
    print("Score = high OVR and young age (higher is better).")
    print(f"{'group':<11} {'players':>7} {'avg OVR':>8} {'avg age':>8} "
          f"{'avg score':>10} {'in best 10':>11}")
    for title, group in groups.items():
        print(f"{title:<11} {len(group):>7} "
              f"{mean(known[i]['OVR+'] for i in group):>8.1f} "
              f"{mean(known[i]['Age-'] for i in group):>8.1f} "
              f"{mean(score(known[i]) for i in group):>10.2f} "
              f"{len(set(group) & set(picks)):>11}")
    print(f"The method's players score {observed:+.2f} compared with random ones "
          f"(one-sided permutation p = {p:.4f}).")
    answer = ("Yes: the method found better players than random picking."
              if verdict == "yes" else
              "No: this run does not show that the method beats random picking.")
    print(answer)
    print("Caveats: this is one run with one random start. The method learns as it goes, "
          "so its choices are not independent and the p-value is only approximate.")
    print(json.dumps({"verdict": verdict, "picks": picks}))


if __name__ == "__main__":
    main()
