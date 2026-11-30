import json
import random
from statistics import mean

from oracle import spent
from step1 import load, features, search

START = 20  # search() labels this many random players before it starts choosing


def main():
    known, score = search(features(load()), start=START)
    ids = list(known)  # in the order they were labelled
    groups = {"picked at random": ids[:START], "chosen by our method": ids[START:]}
    chance, ours = ([score(known[i]) for i in g] for g in groups.values())

    rng = random.Random(1)
    boots = sorted(mean(rng.choices(ours, k=len(ours))) - mean(rng.choices(chance, k=len(chance)))
                   for _ in range(4000))
    low, high = boots[100], boots[-101]
    verdict = "yes" if low > 0 else "no"
    picks = sorted(ids, key=lambda i: score(known[i]), reverse=True)[:10]

    print("Does our scouting method beat picking players at random?")
    print("Score = high rating plus low age, in standard deviations (higher is better).")
    for title, g in groups.items():
        print(f"  {len(g)} players {title:21s} mean OVR {mean(known[i]['OVR+'] for i in g):.1f}, "
              f"mean age {mean(known[i]['Age-'] for i in g):.1f}, "
              f"mean score {mean(score(known[i]) for i in g):+.2f}")
    print(f"Method minus random: {mean(ours) - mean(chance):+.2f} score "
          f"(95% bootstrap range {low:+.2f} to {high:+.2f})")
    print(f"Of the best 10 players found, {sum(i in ids[START:] for i in picks)} were chosen by the method "
          f"(it used {len(ours)} of the {len(ids)} labels).")
    print(f"Answer: {verdict.upper()}, "
          + ("the method's choices are better than random ones." if verdict == "yes"
             else "this run does not show that the method is better than random."))
    print(f"Labels used: {spent()}. This is one run with a small random group, so treat the size")
    print("of the advantage as rough.")
    for i in picks:
        print(f"  row {i:4d}  OVR {known[i]['OVR+']:.0f}  age {known[i]['Age-']:.0f}"
              f"  score {score(known[i]):.2f}")
    print(json.dumps({"verdict": verdict, "picks": picks}))


if __name__ == "__main__":
    main()
