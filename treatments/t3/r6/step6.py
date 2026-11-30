"""Step 6: a hand-applied rule of thumb for spotting a future star.

A "star" means the same as in steps 1 and 4: good and young (high OVR+, low Age-).
Most of the 50 labels teach models which players are likely stars. A short rule of
free columns is then searched to match them. The remaining labels check the finished
rule on random players it selects that were not used to build it.
"""
import json

import numpy as np

import step1
from step2 import features
from step4 import feature_names, fit
from oracle import label, spent, BudgetSpent

BUDGET = 50
LEARN = 38
TOP_SHARE = 0.10
ROUNDS = 30
MIN_MATCHES = 30
BEAM = 300
EXTRA_GAIN = 0.01
SEED = 1


def star_chances(F, known, rng):
    """For each player, how often resampled models put him in the top share."""
    ids = np.array(list(known))
    ovr = np.array([known[int(i)]["OVR+"] for i in ids], dtype=float)
    age = np.array([known[int(i)]["Age-"] for i in ids], dtype=float)
    chance = np.zeros(len(F))
    for _ in range(ROUNDS):
        pick = rng.integers(0, len(ids), len(ids))
        s = step1.scores(fit(F[ids[pick]], ovr[pick])(F),
                         fit(F[ids[pick]], age[pick])(F), known)
        chance += s >= np.quantile(s, 1 - TOP_SHARE)
    chance /= ROUNDS
    # For bought players the truth is known: compare with the bar from a full model.
    s = step1.scores(fit(F[ids], ovr)(F), fit(F[ids], age)(F), known)
    bar = float(np.quantile(s, 1 - TOP_SHARE))
    chance[ids] = (step1.scores(ovr, age, known) >= bar).astype(float)
    return chance, bar


def conditions(X, names):
    """Every single 'column >= number' or 'column <= number' worth trying."""
    found, masks = [], []
    for k, name in enumerate(names):
        cuts = np.unique(np.rint(np.quantile(X[:, k], np.arange(0.05, 0.96, 0.05))))
        for cut in cuts:
            for op in (">=", "<="):
                mask = X[:, k] >= cut if op == ">=" else X[:, k] <= cut
                if MIN_MATCHES <= mask.sum() < len(X):
                    found.append((name, op, int(cut)))
                    masks.append(mask)
    return found, np.array(masks)


def search(found, masks, chance):
    """Beam search for the rule with the best balance of precision and coverage (F1)."""
    M = masks.astype(float)
    total = chance.sum()
    beam = [((), np.ones(len(chance), dtype=bool))]
    best_value, best_rule = -1.0, ()
    for size in (1, 2, 3):
        candidates = []
        for rule, mask in beam:
            n = M @ mask.astype(float)
            tp = M @ (mask * chance)
            value = np.where(n >= MIN_MATCHES, 2 * tp / (n + total), -1.0)
            used = {(found[c][0], found[c][1]) for c in rule}
            for c in np.argsort(-value, kind="stable")[:BEAM]:
                if value[c] >= 0 and (found[c][0], found[c][1]) not in used:
                    candidates.append((float(value[c]), tuple(sorted(rule + (int(c),)))))
        beam, seen = [], set()
        for value, rule in sorted(candidates, key=lambda t: (-t[0], t[1])):
            if rule not in seen:
                seen.add(rule)
                beam.append((rule, masks[list(rule)].all(axis=0)))
                if len(beam) == 1 and (size == 1 or value > best_value + EXTRA_GAIN):
                    best_value, best_rule = value, rule
            if len(beam) == BEAM:
                break
    return [found[c] for c in best_rule]


def main():
    X = step1.load(step1.DATA)
    names = feature_names(step1.DATA)
    rng = np.random.default_rng(SEED)

    step1.BUDGET = LEARN  # keep some labels back for checking the rule
    known = {}
    for i in step1.initial_rows(X):
        if not step1.buy(i, known):
            break
    if known:
        step1.acquire(X, known)
    if len(known) < 10:
        print("Not enough labels available to build a rule.")
        print(json.dumps({"rule": []}))
        return

    chance, bar = star_chances(features(X, names), known, rng)
    found, masks = conditions(X, names)
    rule = search(found, masks, chance)

    match = np.ones(len(X), dtype=bool)
    for name, op, cut in rule:
        column = X[:, names.index(name)]
        match &= column >= cut if op == ">=" else column <= cut

    # Fresh check: random matching players that played no part in building the rule.
    fresh = [int(i) for i in rng.permutation(np.where(match)[0]) if int(i) not in known]
    checked = {}
    for i in fresh[:BUDGET - len(known)]:
        try:
            checked[i] = label(i)
        except BudgetSpent:
            break

    print("RULE OF THUMB: take a closer look at a player if ALL of these hold:")
    for name, op, cut in rule:
        word = "at least" if op == ">=" else "at most"
        print(f"  - {name} is {word} {cut}")

    print(f"\nBuilt from {len(known)} labelled players; oracle count in total: {spent()}.")
    print(f"'Star' here means roughly the top {TOP_SHARE:.0%} for being both highly rated "
          "and young.")
    inside = chance[match].mean()
    covered = chance[match].sum() / max(chance.sum(), 1e-9)
    print(f"The rule selects {int(match.sum())} of {len(X)} players.")
    print("Model estimates (not true labels, and optimistic since the rule was fitted "
          "to them):")
    print(f"  chance that a selected player is a star: {inside:.0%} "
          f"(any player: {chance.mean():.0%})")
    print(f"  share of all stars that the rule catches: {covered:.0%}")

    if checked:
        ovr = np.array([v["OVR+"] for v in checked.values()], dtype=float)
        age = np.array([v["Age-"] for v in checked.values()], dtype=float)
        hits = int((step1.scores(ovr, age, known) >= bar).sum())
        print(f"\nFresh check on {len(checked)} random selected players (true labels):")
        print(f"{'row':>5} {'OVR':>5} {'age':>4} {'star?':>6}")
        for i, o, a in zip(checked, ovr, age):
            star = "yes" if step1.scores(o, a, known) >= bar else "no"
            print(f"{i:>5} {o:>5.0f} {a:>4.0f} {star:>6}")
        print(f"{hits} of {len(checked)} reached the star bar; average OVR {ovr.mean():.1f}, "
              f"average age {age.mean():.1f}.")
        print("This is a small check, so the true hit rate could differ a lot.")
    else:
        print("\nNo labels were left for a fresh check, so the rule is untested.")

    print("\nUse it to decide whom to watch, not whom to sign. 'Future star' is judged "
          "from current rating and age; the data cannot show how a player will develop.")
    print(json.dumps({"rule": [[name, op, cut] for name, op, cut in rule]}))


if __name__ == "__main__":
    main()
