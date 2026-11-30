"""Step 8: which one stat should a youngster work on to raise his rating most?

OVR depends on a player's playing role, so each youngster gets a role from his
free stats. For each role we learn how much each skill counts towards OVR,
starting from the hand-set weights of step 2 and correcting them with labelled
players similar to the youngsters. The advised stat is the one where the same
amount of improvement (STEP points, capped at 99) adds the most estimated OVR.
"""
import json

import numpy as np
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression

from oracle import label, spent, BudgetSpent
from step2 import DATA, GK_COLS, KEEPER, ROLES, read

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
BUDGET = 50
STEP = 5.0                  # assumed improvement from training one stat
STRENGTHS = [300, 1000, 3000, 10000, 30000]  # trust in the starting weights
OTHER_PENALTY = 5.0         # extra doubt about skills outside the role's list
BOOT = 200
SEED = 1
SUMMARY = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY", "Weak foot", "Skill moves"]


def assign_roles(names, X):
    col = {n: X[:, j] for j, n in enumerate(names)}
    keeper = ((col["Dribbling"] < 35) & (col["Standing Tackle"] < 35)
              & (col["Finishing"] < 35))
    scores = np.column_stack([
        sum(w * col[n] for n, w in weights.items()) / sum(weights.values())
        for weights in ROLES.values()])
    role_names = list(ROLES)
    return ["goalkeeper" if keeper[i] else role_names[int(np.argmax(scores[i]))]
            for i in range(len(X))]


def role_setup(role, names):
    """Skills usable for a role, their starting weights and penalties."""
    if role == "goalkeeper":
        weights = KEEPER
        skills = GK_COLS + ["Reactions"]
    else:
        weights = ROLES[role]
        skills = [n for n in names if n not in SUMMARY and n not in GK_COLS]
    total = sum(weights.values())
    prior = np.array([weights.get(n, 0) / total for n in skills])
    penalty = np.where(prior > 0, 1.0, OTHER_PENALTY)
    return skills, prior, penalty


def fit(A, y, prior, penalty, strength):
    """Non-negative weights, pulled towards the starting weights."""
    mean_a, mean_y = A.mean(axis=0), y.mean()
    root = np.sqrt(strength * penalty)
    rows = np.vstack([A - mean_a, np.diag(root)])
    target = np.concatenate([y - mean_y, root * prior])
    model = LinearRegression(positive=True, fit_intercept=False)
    w = model.fit(rows, target).coef_
    return w, mean_y - mean_a @ w


def choose_strength(data):
    """Pick the trust level with the smallest leave-one-out error."""
    errors = []
    for strength in STRENGTHS:
        err = []
        for A, y, prior, penalty in data:
            for k in range(len(y)):
                keep = np.arange(len(y)) != k
                if keep.sum() >= 2:
                    w, b = fit(A[keep], y[keep], prior, penalty, strength)
                    err.append(abs(A[k] @ w + b - y[k]))
        errors.append(np.mean(err) if err else np.inf)
    best = int(np.argmin(errors))
    return STRENGTHS[best], float(errors[best])


def buy(i, known):
    try:
        known[i] = label(i)
        return True
    except BudgetSpent:
        return False


def choose_labels(names, X, roles):
    """The youngsters, then in turn each one's most similar same-role player."""
    known = {}
    for i in YOUNGSTERS:
        buy(i, known)
    queues = []
    for i in YOUNGSTERS:
        skills, prior, _ = role_setup(roles[i], names)
        cols = [names.index(n) for n in skills]
        importance = prior + 0.01
        same = [j for j in range(len(X)) if roles[j] == roles[i] and j != i]
        dist = [np.sum(importance * (X[j, cols] - X[i, cols]) ** 2) for j in same]
        queues.append([same[k] for k in np.argsort(dist, kind="stable")])
    while len(known) < BUDGET and any(queues):
        for queue in queues:
            while queue and queue[0] in known:
                queue.pop(0)
            if queue and len(known) < BUDGET:
                if not buy(queue.pop(0), known):
                    return known
    return known


def main():
    names, raw = read(DATA)
    X = KNNImputer(n_neighbors=5, keep_empty_features=True).fit_transform(raw)
    roles = assign_roles(names, X)
    known = choose_labels(names, X, roles)

    groups = {}
    for role in sorted({roles[i] for i in YOUNGSTERS}):
        skills, prior, penalty = role_setup(role, names)
        cols = [names.index(n) for n in skills]
        ids = [i for i in known if roles[i] == role]
        A = X[np.ix_(ids, cols)]
        y = np.array([known[i]["OVR+"] for i in ids], dtype=float)
        groups[role] = (skills, cols, A, y, prior, penalty)

    strength, error = choose_strength(
        [(g[2], g[3], g[4], g[5]) for g in groups.values() if len(g[3])])

    rng = np.random.default_rng(SEED)
    weights, boots = {}, {}
    for role, (skills, cols, A, y, prior, penalty) in groups.items():
        if len(y) == 0:
            weights[role], boots[role] = prior, [prior]
            continue
        weights[role] = fit(A, y, prior, penalty, strength)[0]
        boots[role] = []
        for _ in range(BOOT):
            b = rng.integers(len(y), size=len(y))
            boots[role].append(fit(A[b], y[b], prior, penalty, strength)[0])

    print(f"Labelled {spent()} players (the youngsters and similar players).")
    print(f"Typical error of the rating model (leave-one-out): {error:.1f} OVR points.")
    print(f"Advice compares +{STEP:.0f} points in one stat at a time.\n")
    print(" row  age  OVR  role         work on              now  est. gain  "
          "steady  next best")

    advice = {}
    for i in YOUNGSTERS:
        role = roles[i]
        skills, cols = groups[role][0], groups[role][1]
        x = X[i, cols]
        room = np.clip(99 - x, 0, STEP)
        # never advise on a stat that is missing from his report
        seen = ~np.isnan(raw[i, cols])
        gain = np.where(seen, weights[role] * room, -1.0)
        order = np.argsort(-gain, kind="stable")
        first, second = int(order[0]), int(order[1])
        steady = np.mean([int(np.argmax(np.where(seen, w * room, -1.0))) == first
                          for w in boots[role]])
        advice[str(i)] = skills[first]
        age = f"{known[i]['Age-']:.0f}" if i in known else "?"
        ovr = f"{known[i]['OVR+']:.0f}" if i in known else "?"
        print(f"{i:4d} {age:>4s} {ovr:>4s}  {role:12s} {skills[first]:19s} "
              f"{x[first]:4.0f} {gain[first]:+10.1f} {steady:7.0%}  "
              f"{skills[second]} ({gain[second]:+.1f})")

    print("\n'steady' = how often the same stat wins when the labelled players are "
          "resampled.")
    print("Where it is low, or the next best gain is close, either stat is a "
          "reasonable choice.")
    print("The estimates lean on the hand-set role weights from step 2, so 'steady' "
          "does not\ntest whether those weights or the assigned role are right.")
    print(f"We assume {STEP:.0f} points are equally easy to gain in every stat; the "
          "data cannot show\nthat, nor that training causes the estimated rise. "
          "A coach should check this.")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
