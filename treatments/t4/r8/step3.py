import csv
import json
import random

import numpy as np

from oracle import label, spent

# step1.py and step2.py are not imported: both run their whole search on import and
# spend the label budget on samples chosen for other questions.

with open("../../../data/scout1000.csv", newline="") as f:
    rows = list(csv.DictReader(f))

# Goalkeepers are left out: they barely get any skill moves because of their position,
# so they would distort the comparison. Their GK stats are whole numbers
# (outfield players have fractional filler values).
keeper_cols = [c for c in rows[0] if c.startswith("GK ")]
outfield = [i for i, r in enumerate(rows)
            if not all(float(r[c]).is_integer() for c in keeper_cols)]

rng = random.Random(1)
groups = {}
for i in outfield:
    groups.setdefault(int(float(rows[i]["Skill moves"])), []).append(i)
for members in groups.values():
    rng.shuffle(members)
sizes = {level: len(members) for level, members in groups.items()}

# Take one random player from each skill level in turn, so rare levels are covered.
chosen = []
while len(chosen) < min(50, len(outfield)):
    for level in sorted(groups):
        if groups[level] and len(chosen) < 50:
            chosen.append(groups[level].pop())

skill = np.array([float(rows[i]["Skill moves"]) for i in chosen])
ovr = np.array([label(i)["OVR+"] for i in chosen])

# Permutation test: how often does shuffled data show a link at least this strong?
r = np.corrcoef(skill, ovr)[0, 1]
shuffler = np.random.default_rng(1)
shuffled = [np.corrcoef(shuffler.permutation(skill), ovr)[0, 1] for _ in range(10000)]
p = (1 + sum(s >= r for s in shuffled)) / (1 + len(shuffled))
verdict = "yes" if r > 0 and p < 0.05 else "no"

print(f"Labelled {spent()} outfield players, spread across skill-move levels.")
print("Skill moves  players in file  sampled  average OVR  (range)")
for level in sorted(sizes):
    v = ovr[skill == level]
    if len(v):
        print(f"{level:11d}  {sizes[level]:15d}  {len(v):7d}  {v.mean():11.1f}"
              f"  ({v.min():.0f}-{v.max():.0f})")
print(f"Correlation in sample: {r:+.2f}, one-sided permutation p = {p:.4f}")
if verdict == "yes":
    print("Yes: outfield players with more skill moves tend to be rated higher.")
else:
    print("No: this sample gives no clear evidence that more skill moves mean a higher rating.")
print("This is a tendency across players, not proof that skill moves raise a rating.")
print(json.dumps({"verdict": verdict}))
