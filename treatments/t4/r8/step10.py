import contextlib
import io
import json

import numpy as np

# Importing step1 runs the scouting method (this run's 50 labels). Its printout is hidden.
with contextlib.redirect_stdout(io.StringIO()):
    import step1

# step1's first 20 labels were drawn at random and the other 30 were chosen by the method.
# No labels are left for a separate random run, so those 20 stand in for random picking.
ids = list(step1.known)
values = np.array([[step1.known[i]["OVR+"], step1.known[i]["Age-"]] for i in ids])
scores = step1.score(values[:, 0], values[:, 1])
random_ids, chosen = slice(0, 20), slice(20, None)
picks = step1.picks
picked = [ids.index(i) for i in picks]

# Simulate random scouting with the same budget: 50 players resampled from the random
# ones, keeping the best 10.
rng = np.random.default_rng(1)
runs = rng.choice(scores[random_ids], size=(10000, 50))
random_top = np.sort(runs, axis=1)[:, -10:].mean(1)
ours = scores[picked].mean()
share = (1 + (random_top >= ours).sum()) / (1 + len(random_top))
verdict = "yes" if share < 0.05 else "no"

print("Young-star score: higher is better (high rating combined with young age).")
print("Group                     players  avg OVR  avg age  avg score")
for name, group in (("random picks", random_ids), ("chosen by the method", chosen),
                    ("method's final 10", picked)):
    print(f"{name:24s}  {len(scores[group]):7d}  {values[group, 0].mean():7.1f}"
          f"  {values[group, 1].mean():7.1f}  {scores[group].mean():9.3f}")
print(f"Simulated random scouting, best 10 of 50: average score {random_top.mean():.3f} "
      f"(95% of runs below {np.quantile(random_top, 0.95):.3f}).")
print(f"Method's best 10: {ours:.3f}. Share of random runs doing as well: {share:.4f}")
if verdict == "yes":
    print("Yes: the method's 10 players are better than random picking would be expected to find.")
else:
    print("No: this run gives no clear evidence that the method beats random picking.")
print("Caution: random scouting is simulated from only 20 random players, so it can never")
print("find anyone better than the best of those. This may flatter the method. It is also")
print("one run with one random seed, not a repeated head-to-head trial.")
print(json.dumps({"verdict": verdict, "picks": picks}))
