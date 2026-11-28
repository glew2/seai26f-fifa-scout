"""Step 10: does our scouting method beat just picking players at random?

Our method is step1's young_gems: the 10 young players (Age <= YOUNG_MAX)
whose OVR+ is furthest above same-age peers. We compare its 10 picks with
many random picks of 10 players on the scout's two goals: higher mean OVR+
and lower mean Age-. A random pick "matches" ours when it is at least as good
on both goals. The method beats random when such a match happens in under 5%
of draws (p < 0.05).

The check runs twice:
  - on all 1,000 players, and
  - on the last 200 rows only (method rerun on them), to see that the result
    is not tied to one sample.
The method was built to favour high OVR and youth, so beating random on those
goals is expected. The test checks that the edge is large and not luck. It
does not show that the picks become better senior players later.
"""
import json
import random
import statistics

from step1 import load, young_gems

DRAWS = 10000
ALPHA = 0.05


def mean_goals(rows, idx):
    return (statistics.mean(rows[i]["OVR+"] for i in idx),
            statistics.mean(rows[i]["Age-"] for i in idx))


def test(rows, label, rng):
    picks = [i for *_, i in young_gems(rows)]
    ovr, age = mean_goals(rows, picks)
    rand = [mean_goals(rows, rng.sample(range(len(rows)), 10)) for _ in range(DRAWS)]
    matches = sum(o >= ovr and a <= age for o, a in rand)
    p = (matches + 1) / (DRAWS + 1)
    r_ovr = statistics.mean(o for o, _ in rand)
    r_age = statistics.mean(a for _, a in rand)
    print(f"{label}:")
    print(f"  method picks : mean OVR {ovr:5.1f}, mean age {age:4.1f}")
    print(f"  random picks : mean OVR {r_ovr:5.1f}, mean age {r_age:4.1f} (avg of {DRAWS} draws)")
    print(f"  random draws as good on both goals: {matches} of {DRAWS} (p = {p:.4f})")
    return picks, p


def main():
    rows = load()
    rng = random.Random(0)
    picks, p_all = test(rows, "All 1,000 players", rng)
    _, p_hold = test(rows[800:], "Last 200 players only (method rerun on them)", rng)

    yes = p_all < ALPHA and p_hold < ALPHA
    print("\nAnswer:", "Yes - our picks are younger and better than random picks, "
          "far beyond luck." if yes else "No - random picks do about as well.")
    print("(The method aims at youth and rating, so this checks the size of its edge. "
          "It does not show the picks will develop into better senior players.)")
    print(json.dumps({"verdict": "yes" if yes else "no", "picks": picks}))


if __name__ == "__main__":
    main()
