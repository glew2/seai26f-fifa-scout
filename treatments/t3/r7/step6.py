"""Step 6: a hand-applied rule of thumb for spotting a future star. At most 50 labels.

"Future star" follows steps 1 and 4 (an assumption): a young player (age <= 23) whose OVR
is in the top 15% of young players, measured against the median of similar-aged players.
Age and OVR are hidden, so we buy 50 labels, estimate how likely each player is to be a
star, and then search for the simplest rule on free columns that picks those players out.
"""
import json
import math

import numpy as np

import step2
import step4
from oracle import label, spent

BUDGET = 50
N_DIVERSE = 30       # varied players first, to learn what is normal
BATCH = 5            # then likely stars, a few at a time
YOUNG_AGE = 23
TOP_SHARE = 0.15
MAX_CONDITIONS = 3
BEAM = 300           # partial rules kept at each search step
MIN_FLAGGED = 20     # a rule must match enough players to mean something
MIN_IMPROVEMENT = 0.01


def chance_below(z):
    """Normal cumulative probability, element by element."""
    return np.array([0.5 * (1.0 + math.erf(v / math.sqrt(2.0))) for v in z])


def estimate(Z, base, known, age_error, ovr_error):
    """Estimate OVR, age and the chance of being a future star for every player."""
    idx = list(known)
    ovr = np.array([known[i]["OVR+"] for i in idx])
    age = np.array([known[i]["Age-"] for i in idx])
    all_ovr = base + step4.fit_ovr(Z[idx], ovr - base[idx])(Z)
    all_age = step4.fit_age(Z[idx], age)(Z)
    all_ovr[idx] = ovr
    all_age[idx] = age
    peers = np.array([step4.peer_median(a, all_age, all_ovr) for a in all_age])
    gain = all_ovr - peers
    young = all_age <= YOUNG_AGE + 0.5
    threshold = float(np.quantile(gain[young] if young.any() else gain, 1.0 - TOP_SHARE))
    chance = (chance_below((YOUNG_AGE + 0.5 - all_age) / age_error)
              * chance_below((gain - threshold) / ovr_error))
    # Bought players are known for certain.
    for i in idx:
        chance[i] = float(all_age[i] <= YOUNG_AGE and gain[i] >= threshold)
    return all_ovr, all_age, gain, threshold, chance


def conditions(rows, names):
    """All single conditions 'column >= number' or 'column <= number' worth trying."""
    conds, masks, seen = [], [], set()
    for name in names:
        if name in step2.GK_COLS:
            continue
        values = np.array([step2.to_float(r.get(name)) for r in rows])
        cuts = sorted({int(round(float(q)))
                       for q in np.quantile(values, np.linspace(0.05, 0.95, 19))})
        for cut in cuts:
            for op in (">=", "<="):
                mask = values >= cut if op == ">=" else values <= cut
                key = mask.tobytes()
                if MIN_FLAGGED <= mask.sum() < len(rows) and key not in seen:
                    seen.add(key)
                    conds.append((name, op, cut))
                    masks.append(mask)
    return conds, np.array(masks)


def search(masks, chance):
    """Beam search for the rule with the best balance of hit rate and stars caught (F1)."""
    total = chance.sum()
    beam = [((), np.ones(len(chance), dtype=bool))]
    best_score, best_rule = 0.0, ()
    for _ in range(MAX_CONDITIONS):
        found = {}
        for rule, mask in beam:
            joint = masks & mask
            flagged = joint.sum(axis=1)
            hits = joint @ chance
            score = np.where(flagged >= MIN_FLAGGED, 2 * hits / (total + flagged), 0.0)
            for j in np.argsort(-score)[:BEAM]:
                if score[j] > 0 and int(j) not in rule:
                    found[tuple(sorted(rule + (int(j),)))] = float(score[j])
        if not found:
            break
        ranked = sorted(found, key=lambda r: (-found[r], r))[:BEAM]
        # A longer rule is only worth the scout's trouble if it is clearly better.
        if found[ranked[0]] > best_score + MIN_IMPROVEMENT:
            best_score, best_rule = found[ranked[0]], ranked[0]
        beam = [(r, masks[list(r)].all(axis=0)) for r in ranked]
    return list(best_rule)


def main():
    rows, names = step2.load(step2.DATA)
    X, base = step2.features(rows, names)
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std < 1.0] = 1.0
    Z = (X - mean) / std
    n = len(rows)
    budget = min(BUDGET, n)

    known = {i: label(i) for i in step2.choose(Z, min(N_DIVERSE, n))}
    while len(known) < budget:
        chance = estimate(Z, base, known, 3.0, 3.0)[4]
        queue = [int(i) for i in np.argsort(-chance) if int(i) not in known]
        for i in queue[:min(BATCH, budget - len(known))]:
            known[i] = label(i)

    # Leave-one-out errors say how much to trust each estimate.
    idx = list(known)
    ovr_err, age_err = [], []
    for j, i in enumerate(idx):
        train = idx[:j] + idx[j + 1:]
        y_ovr = np.array([known[k]["OVR+"] for k in train])
        y_age = np.array([known[k]["Age-"] for k in train])
        one = Z[i:i + 1]
        guess_ovr = base[i] + step4.fit_ovr(Z[train], y_ovr - base[train])(one)[0]
        guess_age = step4.fit_age(Z[train], y_age)(one)[0]
        ovr_err.append(guess_ovr - known[i]["OVR+"])
        age_err.append(guess_age - known[i]["Age-"])
    ovr_error = max(1.0, float(np.sqrt(np.mean(np.square(ovr_err)))))
    age_error = max(1.0, float(np.sqrt(np.mean(np.square(age_err)))))

    ovr, age, gain, threshold, chance = estimate(Z, base, known, age_error, ovr_error)
    conds, masks = conditions(rows, names)
    chosen = search(masks, chance)
    rule = [list(conds[j]) for j in chosen]
    match = masks[chosen].all(axis=0)

    print(f"Labels bought: {spent()}.")
    print(f"Future star (assumed meaning): age <= {YOUNG_AGE} and OVR at least "
          f"{threshold:+.1f} above the median of similar-aged players.")
    print(f"Estimation error on unlabelled players: about {ovr_error:.1f} OVR points "
          f"and {age_error:.1f} years.")
    print("\nRULE OF THUMB - take a closer look if ALL of these hold:")
    for name, op, cut in rule:
        print(f"  {name} {op} {cut}")

    hit_rate = chance[match].mean()
    caught = chance[match].sum() / max(chance.sum(), 1e-9)
    print(f"\nOn this file the rule matches {int(match.sum())} of {n} players.")
    print(f"Estimated share of matches that are future stars: {hit_rate:.0%} "
          f"(picking at random: {chance.mean():.0%}).")
    print(f"Estimated share of all future stars that the rule catches: {caught:.0%}.")

    tested = [i for i in idx if match[i]]
    stars = [i for i in tested if chance[i] == 1.0]
    print(f"Among bought labels, {len(stars)} of {len(tested)} matching players "
          f"are stars by the definition above.")

    print("\nExamples of matching players:")
    print(f"{'row':>5} {'OVR':>5} {'age':>5}  source")
    for i in sorted(np.flatnonzero(match), key=lambda i: -chance[i])[:8]:
        source = "verified" if int(i) in known else "ESTIMATE"
        print(f"{i:>5} {ovr[i]:>5.0f} {age[i]:>5.0f}  {source}")

    print("\nCaution: the rule was fitted to estimates from few labels and checked on the same "
          "data, so these figures are likely optimistic. It is a first filter, not proof of "
          "future development. Check the real age and rating of anyone it picks.")
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
