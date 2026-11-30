"""Step 6: a simple rule of thumb for spotting a future star.

"Future star" is read as in steps 1 and 4: young (age <= YOUNG_AGE) with an OVR
well above what is typical for that age. The data cannot show who will really
become a star, so this is a stand-in.

We label some random players, then some likely stars, estimate each pool
player's chance of being a star, and search for the rule of at most 3
conditions on free columns that best picks those players out.
"""
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent
from step1 import YOUNG_AGE, age_baseline
from step2 import DATA, read

BUDGET = 50
N_RANDOM = 24
BATCH = 5
GOOD_SURPLUS = 3.0     # same meaning of "well above typical" as step 4
MIN_SHARE = 0.03       # a rule must flag at least this share of players
BEAM = 60
EXTRA_GAIN = 0.01      # a longer rule must be at least this much better
SEED = 1


def buy(i, known):
    try:
        known[i] = label(i)
        return True
    except BudgetSpent:
        return False


def is_star(ovr, age, baseline):
    return (age <= YOUNG_AGE) & (ovr - baseline(age) >= GOOD_SURPLUS)


def chances(X, known, ids, baseline):
    """Chance that each pool player is a star; known players are exact."""
    ovr = np.array([known[i]["OVR+"] for i in ids], dtype=float)
    age = np.array([known[i]["Age-"] for i in ids], dtype=float)
    guesses, residuals = [], []
    for y in (ovr, age):
        forest = RandomForestRegressor(
            n_estimators=150, min_samples_leaf=2, max_features=0.5,
            oob_score=True, random_state=SEED).fit(X[ids], y)
        ridge = make_pipeline(StandardScaler(),
                              RidgeCV(alphas=np.logspace(-1, 3, 25)))
        held = cross_val_predict(ridge, X[ids], y,
                                 cv=KFold(8, shuffle=True, random_state=SEED))
        ridge.fit(X[ids], y)
        guesses.append((forest.predict(X) + ridge.predict(X)) / 2)
        residuals.append(y - (forest.oob_prediction_ + held) / 2)

    rng = np.random.default_rng(SEED)
    pick = rng.integers(len(ids), size=400)   # paired errors stay linked
    o = guesses[0][:, None] + residuals[0][pick] + rng.normal(0, 0.5, len(pick))
    a = guesses[1][:, None] + residuals[1][pick] + rng.normal(0, 0.5, len(pick))
    a = np.clip(np.round(a), age.min(), age.max())
    p = is_star(o, a, baseline).mean(axis=1)
    p[ids] = is_star(ovr, age, baseline)
    return p


def conditions(names, raw):
    """Every candidate condition and which players satisfy it."""
    conds, masks = [], []
    for j, name in enumerate(names):
        values = raw[:, j][~np.isnan(raw[:, j])]
        if len(values) == 0:
            continue
        cuts = np.unique(np.round(np.quantile(values, np.linspace(0.05, 0.95, 19))))
        for t in cuts:
            for op in (">=", "<="):
                mask = raw[:, j] >= t if op == ">=" else raw[:, j] <= t
                if 0 < mask.sum() < len(raw):
                    conds.append((name, op, int(t)))
                    masks.append(mask)
    return conds, np.array(masks)


def search(conds, masks, p):
    """Beam search. Score is F0.5: being right matters more than catching all."""
    total = p.sum()
    least = MIN_SHARE * len(p)
    beam = [((), np.ones(len(p), dtype=bool))]
    best_rule, best_score = (), -1.0
    for _ in range(3):
        found = {}
        for rule, mask in beam:
            both = masks & mask
            n = both.sum(axis=1)
            score = 1.25 * (both @ p) / (n + 0.25 * total + 1e-9)
            score[n < least] = -1
            used = {conds[k][:2] for k in rule}
            added = 0
            for k in np.argsort(-score, kind="stable"):
                if score[k] < 0 or added >= BEAM:
                    break
                if conds[k][:2] in used:
                    continue
                key = tuple(sorted(rule + (int(k),)))
                found[key] = (float(score[k]), both[k])
                added += 1
        if not found:
            break
        ranked = sorted(found.items(), key=lambda kv: -kv[1][0])[:BEAM]
        top_rule, (top_score, _) = ranked[0]
        if top_score > best_score + EXTRA_GAIN:
            best_rule, best_score = top_rule, top_score
        beam = [(rule, mask) for rule, (_, mask) in ranked]
    return list(best_rule)


def follows(rule, masks):
    return np.logical_and.reduce(masks[rule], axis=0)


def main():
    names, raw = read(DATA)
    X = np.where(np.isnan(raw), np.nanmedian(raw, axis=0), raw)
    rng = np.random.default_rng(SEED)
    known = {}

    for i in rng.choice(len(X), N_RANDOM, replace=False):
        buy(int(i), known)
    sample = list(known)
    baseline = age_baseline(known, sample)

    while len(known) < BUDGET:
        p = chances(X, known, list(known), baseline)
        p[list(known)] = -1
        batch = np.argsort(-p, kind="stable")[:min(BATCH, BUDGET - len(known))]
        if not all([buy(int(i), known) for i in batch]):
            break

    ids = list(known)
    truth = {i: bool(is_star(known[i]["OVR+"], known[i]["Age-"], baseline))
             for i in ids}
    p = chances(X, known, ids, baseline)
    conds, masks = conditions(names, raw)
    rule = search(conds, masks, p)
    flagged = follows(rule, masks)

    # Honest check: choose a rule without some labels, then test it on them.
    held_flag, held_star = 0, 0
    folds = KFold(5, shuffle=True, random_state=SEED)
    for train, test in folds.split(ids):
        p_train = chances(X, known, [ids[k] for k in train], baseline)
        trial = follows(search(conds, masks, p_train), masks)
        for k in test:
            if trial[ids[k]]:
                held_flag += 1
                held_star += truth[ids[k]]

    print(f"Labelled {spent()} of {len(X)} players.")
    print(f"Future star (our stand-in) = age <= {YOUNG_AGE} and OVR at least "
          f"{GOOD_SURPLUS:.0f} above typical for that age.\n")
    print("RULE OF THUMB: take a closer look if ALL of these hold:")
    for k in rule:
        name, op, t = conds[k]
        print(f"  {name} {op} {t}")

    stars = [i for i in ids if truth[i]]
    hits = [i for i in ids if flagged[i]]
    right = sum(truth[i] for i in hits)
    print(f"\nThe rule flags {int(flagged.sum())} of {len(X)} players "
          f"({flagged.mean():.0%}).")
    print(f"Estimated share of stars: {p[flagged].mean():.0%} among flagged, "
          f"{p.mean():.0%} among all players (model estimates).")
    print(f"On labelled players: {len(hits)} follow the rule, {right} of them are "
          f"stars; it catches {right} of {len(stars)} labelled stars.")
    print("Those figures are optimistic, as the same labels helped build the rule.")
    print(f"Held-out check: rules built without a player flagged {held_flag} "
          f"labelled players, {held_star} of them stars.")
    print("(Many labels were chosen as likely stars, so these are not pool rates.)")

    random_hits = [i for i in sample if flagged[i]]
    print(f"Random players only: {sum(truth[i] for i in random_hits)} of "
          f"{len(random_hits)} flagged are stars; "
          f"{sum(truth[i] for i in sample)} of {len(sample)} are stars overall.")

    print("\nUse it to decide whom to check, not as proof. It will miss some stars")
    print("and flag some ordinary players. A missing value fails the condition.")
    print("No future ratings are in the data, so real development is untested.")
    print(json.dumps({"rule": [list(conds[k]) for k in rule]}))


if __name__ == "__main__":
    main()
