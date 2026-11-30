import contextlib
import io
import json

import numpy as np

# Importing step1 runs its search for good young players (this run's 50 labels).
with contextlib.redirect_stdout(io.StringIO()):
    import step1

X, cols, known = step1.X, step1.cols, step1.known
ids = list(known)
truth = np.array([[known[i]["OVR+"], known[i]["Age-"]] for i in ids])
forest = step1.forest.fit(X[ids], truth)

# Young-star score: estimated for everyone, replaced by the real one where bought.
trees = np.array([t.predict(X) for t in forest.estimators_])
score = step1.score(trees[:, :, 0], trees[:, :, 1]).mean(0)
score[ids] = step1.score(truth[:, 0], truth[:, 1])
star = score >= np.quantile(score, 0.9)  # "future star" = top 10%

# Every possible single condition, with whole-number thresholds.
conditions = [(c, op, int(t))
              for j, c in enumerate(cols)
              for t in np.unique(np.round(np.quantile(X[:, j], np.linspace(0.05, 0.95, 19))))
              for op in (">=", "<=")]
masks = np.array([X[:, cols.index(c)] >= t if op == ">=" else X[:, cols.index(c)] <= t
                  for c, op, t in conditions])


def f1(m):
    """Balance between catching stars and not raising false alarms."""
    return 2 * (m & star).sum(-1) / (m.sum(-1) + star.sum())


# Beam search: extend the 40 best rules by one condition, up to 3 conditions.
beam = [((), np.ones(len(X), dtype=bool))]
best_value, rule, match = 0, (), beam[0][1]
for size in range(3):
    found = {}
    for parts, mask in beam:
        joined = masks & mask
        values = f1(joined)
        for k in np.argsort(-values)[:40]:
            found[tuple(sorted(parts + (int(k),)))] = (values[k], joined[k])
    top = sorted(found, key=lambda p: -found[p][0])[:40]
    beam = [(p, found[p][1]) for p in top]
    # A longer rule must be clearly better to be worth remembering.
    if found[top[0]][0] > best_value + 0.01:
        best_value, rule, match = found[top[0]][0], top[0], found[top[0]][1]

answer = [list(conditions[k]) for k in dict.fromkeys(rule)]
hits = (match & star).sum()
bought = np.array([match[i] for i in ids])

print("Rule of thumb: look closer at a player if ALL of these hold:")
for c, op, t in answer:
    print(f"  {c} {op} {t}")
print("'Future star' here means the top 10% for high rating combined with young age.")
print(f"In the database the rule matches {match.sum()} players; "
      f"{hits / max(match.sum(), 1):.0%} of them are stars (base rate {star.mean():.0%}).")
print(f"It catches {hits / star.sum():.0%} of all stars.")
for name, group in (("matching", bought), ("not matching", ~bought)):
    if group.any():
        print(f"Bought labels, {name}: {group.sum()} players, "
              f"average OVR {truth[group, 0].mean():.1f}, age {truth[group, 1].mean():.1f}")
print("Caution: most star labels are model estimates, and the rule was tuned on the same")
print("players it is measured on, so expect it to do worse on new reports.")
print(json.dumps({"rule": answer}))
