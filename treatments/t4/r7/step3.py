# Earlier steps have no side-effect-free functions: importing step1 or step2 would spend
# all 50 labels on samples chosen for other purposes. So this file draws its own sample.
import csv
import json

import numpy as np

from oracle import label, spent

DATA = "../../../data/scout1000.csv"

with open(DATA, newline="") as f:
    skill = np.array([int(float(r["Skill moves"])) for r in csv.DictReader(f)])

rng = np.random.default_rng(1)
# 1 star is almost entirely goalkeepers, who are rated on different abilities: leave them out.
pools = {int(s): list(rng.permutation(np.flatnonzero(skill == s))) for s in np.unique(skill) if s > 1}

# Take turns between star levels, picking at random within each, so rare levels are covered.
ids = []
while len(ids) < 50 and any(pools.values()):
    for pool in pools.values():
        if pool and len(ids) < 50:
            ids.append(int(pool.pop()))

labels = [label(i) for i in ids]
ovr = np.array([v["OVR+"] for v in labels])
age = np.array([v["Age-"] for v in labels])
stars = skill[ids]

print(f"Labelled {spent()} players, picked at random within each skill-move level.")
print("1-star players (mostly goalkeepers) are left out.")
print(f"{'skill moves':>11} {'in file':>8} {'sampled':>8} {'mean OVR':>9} {'mean age':>9}")
for s in pools:
    m = stars == s
    print(f"{s:>11} {np.sum(skill == s):>8} {m.sum():>8} {ovr[m].mean():>9.1f} {age[m].mean():>9.1f}")

# Permutation test: how often does shuffling the ratings give a link at least this strong?
r = np.corrcoef(stars, ovr)[0, 1]
shuffled = np.array([np.corrcoef(stars, rng.permutation(ovr))[0, 1] for _ in range(10000)])
p = (1 + np.sum(shuffled >= r)) / (1 + len(shuffled))
slope = np.polyfit(stars, ovr, 1)[0]
verdict = "yes" if r > 0 and p < 0.05 else "no"

print(f"Each extra skill-move star goes with {slope:+.1f} rating points "
      f"(correlation {r:.2f}, chance of a link this strong by luck {p:.4f}).")
if verdict == "yes":
    print("Yes: on average, players with more skill moves are rated higher.")
else:
    print("No: this sample does not show that players with more skill moves are rated higher.")
print("This is an average pattern, not proof that learning tricks raises a rating.")
print(json.dumps({"verdict": verdict}))
