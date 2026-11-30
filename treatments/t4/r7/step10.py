"""Step 10: does our scouting method (step1) beat picking players at random?"""
import contextlib
import io
import json

import numpy as np

# Importing step1 runs its search, which buys all 50 labels. Its own report is hidden here.
with contextlib.redirect_stdout(io.StringIO()):
    import step1

known, picks = step1.known, step1.picks
order = list(known)
# step1's first labels were drawn at random: they show what random picking finds, at no extra cost.
random_ids, aimed_ids = order[:step1.START], order[step1.START:]


def value(i):
    """Points above typical for the age, minus 3 per year over the young limit."""
    age, ovr = known[i]["Age-"], known[i]["OVR+"]
    return step1.surprise(ovr, age) - 3 * max(age - step1.YOUNG, 0)


def standout(i):
    return known[i]["Age-"] <= step1.YOUNG and value(i) > 0


# Simulate a random scout: 50 players, same ranking rule, best 10 kept.
# The player mix is estimated from the 20 random labels, and varied to reflect how uncertain it is.
rng = np.random.default_rng(1)
ranked = sorted(random_ids, key=step1.rank)
values = np.array([value(i) for i in ranked])
simulated = []
for _ in range(10000):
    share = rng.dirichlet(np.ones(len(ranked)))
    drawn = np.sort(rng.choice(len(ranked), step1.BUDGET, p=share))  # lower index = better rank
    simulated.append(values[drawn[:10]].mean())
simulated = np.array(simulated)

ours = np.mean([value(i) for i in picks])
beaten = np.mean(ours > simulated)
verdict = "yes" if beaten >= 0.95 else "no"

print(f"Labelled {step1.spent()} players: {len(random_ids)} at random, {len(aimed_ids)} chosen by the method.")
print(f"A standout is age {step1.YOUNG} or under and rated above typical for that age.")
for name, ids in (("Random labels", random_ids), ("Method's choices", aimed_ids)):
    hits = sum(standout(i) for i in ids)
    print(f"  {name:<17} {hits:>2} of {len(ids)} are standouts ({hits / len(ids):.0%})")
print("Score of 10 picks = average points above typical, minus 3 per year over the age limit.")
print(f"  Our 10 picks:                       {ours:+.1f}")
print(f"  Random scout's 10 picks (simulated): {np.median(simulated):+.1f} typical, "
      f"{np.quantile(simulated, 0.95):+.1f} in a lucky run (1 in 20)")
print(f"Our picks score higher than {beaten:.1%} of simulated random runs.")
if verdict == "yes":
    print("Yes: the method beats random picking on this evidence.")
else:
    print("No: this evidence does not show that the method beats random picking.")
print("Caution: this is one run of the method. The random scout is simulated from only 20 players,")
print("so it cannot find anyone better than those, and may be underrated. The 'typical rating' curve")
print("also comes from those 20 players.")
print(json.dumps({"verdict": verdict, "picks": picks}))
