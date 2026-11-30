"""Step 6: a hand-usable rule of thumb for spotting a future star."""
import contextlib
import io
import json

import numpy as np

# step4 imports step1 (which buys the 50 labels aimed at young standouts) and defines
# estimate() and the "best tenth" bar. Their own reports are hidden here.
with contextlib.redirect_stdout(io.StringIO()):
    import step4

step1 = step4.step1
X, features, ids = step1.X, step1.features, step4.ids

# "Future star" = reaches step4's bar. Use bought labels where we have them, estimates elsewhere.
score = step4.estimate(X)[3]
for i in ids:
    age, ovr = step1.known[i]["Age-"], step1.known[i]["OVR+"]
    score[i] = step1.surprise(ovr, age) - 3 * max(age - step1.YOUNG, 0)
star = score >= step4.bar

# Every possible single condition, with whole-number cut-offs.
conditions, masks = [], []
for j, name in enumerate(features):
    for cut in np.unique(np.round(np.quantile(X[:, j], np.linspace(0.05, 0.95, 19)))):
        for op, mask in ((">=", X[:, j] >= cut), ("<=", X[:, j] <= cut)):
            conditions.append([name, op, int(cut)])
            masks.append(mask)
masks = np.array(masks)

# Beam search for up to 3 conditions. F0.5 favours being right over catching every star.
beam = [(0.0, [], np.ones(len(X), bool))]
best_value, rule, chosen = beam[0]
for _ in range(3):
    grown = []
    for _, parts, current in beam:
        both = masks & current
        values = 1.25 * (both & star).sum(1) / (0.25 * star.sum() + both.sum(1))
        for k in np.argsort(values)[::-1][:30]:
            grown.append((float(values[k]), parts + [conditions[k]], both[k]))
    beam = sorted(grown, key=lambda g: g[0], reverse=True)[:30]
    # A longer rule must be clearly better to be worth remembering.
    if beam[0][0] > best_value + 0.01:
        best_value, rule, chosen = beam[0]

print(f"Learned from {step1.spent()} labelled players; the other players' status is estimated.")
print("Rule of thumb: take a closer look when ALL of these hold:")
for name, op, cut in rule:
    print(f"  {name} {op} {cut}")

hits = int((chosen & star).sum())
print(f"In the file the rule picks {chosen.sum()} of {len(X)} players; {hits} of them "
      f"({hits / max(chosen.sum(), 1):.0%}) look like future stars, against {star.mean():.0%} overall.")
print(f"It catches {hits} of the {star.sum()} likely stars.")

matched = [i for i in ids if chosen[i]]
good = sum(step1.known[i]["Age-"] <= step1.YOUNG
           and step1.surprise(step1.known[i]["OVR+"], step1.known[i]["Age-"]) > 0
           for i in matched)
print(f"Bought labels: {good} of {len(matched)} matching players are age {step1.YOUNG} or under "
      "and rated above typical for their age.")
print("Caution: the rule was built from these same players and from model guesses, so it is "
      "likely to do worse on new reports. Use it to shortlist, not to decide.")
print(json.dumps({"rule": rule}))
