"""Step 8: which one stat should a youngster work on to raise his rating the most? At most 50 labels.

OVR is roughly a weighted average of stats, with weights that depend on position.
For each youngster's position we start from our approximate weights (step 2) and correct
them with bought labels: the youngsters themselves plus similar players in the same position.
The advice is the stat where a realistic improvement adds the most OVR points.
"""
import json

import numpy as np

import step2
from oracle import label, spent

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
BUDGET = 50
SEED = 1
TRAIN_POINTS = 5       # assumption: training can add this many points to any one stat
MAX_STAT = 99
NOISE = 2.0            # OVR scatter not explained by a linear rule
LISTED_SD = 0.05       # how far a listed weight may plausibly be from our guess
UNLISTED_SD = 0.015    # unlisted stats are believed to matter little
N_BOOT = 100
POOL = 120             # similar players from which the extra labels are chosen
NOT_STATS = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY", "Weak foot", "Skill moves"]


def fit_weights(S, y, prior, sd):
    """Non-negative weights, pulled towards the prior; the intercept is free."""
    Sc = S - S.mean(axis=0)
    yc = y - y.mean()
    penalty = (NOISE / sd) ** 2
    G = Sc.T @ Sc + np.diag(penalty)
    c = Sc.T @ yc + penalty * prior
    w = prior.copy()
    diag = np.diag(G).copy()
    for _ in range(200):
        largest = 0.0
        for k in range(len(w)):
            new = max(0.0, w[k] + (c[k] - G[k] @ w) / diag[k])
            largest = max(largest, abs(new - w[k]))
            w[k] = new
        if largest < 1e-4:
            break
    return w


def share_labels(counts, total):
    """Give each position labels in proportion to how many youngsters play there."""
    take = {r: 0 for r in counts}
    for _ in range(total):
        r = max(counts, key=lambda k: counts[k] / (take[k] + 1))
        take[r] += 1
    return take


def main():
    rows, names = step2.load(step2.DATA)
    X, _ = step2.features(rows, names)
    role_names = list(step2.ROLES) + ["GK"]
    role_weights = list(step2.ROLES.values()) + [step2.GK_ROLE]
    role = np.argmax(X[:, -len(role_names):], axis=1)
    raw = X[:, :len(names)]
    rng = np.random.default_rng(SEED)

    def candidates(r):
        keeper = role_names[r] == "GK"
        return [c for c in names
                if c not in NOT_STATS and (keeper or c not in step2.GK_COLS)]

    known = {i: label(i) for i in YOUNGSTERS}
    counts = {}
    for i in YOUNGSTERS:
        counts[int(role[i])] = counts.get(int(role[i]), 0) + 1
    take = share_labels(counts, BUDGET - len(known))

    # Extra labels: varied players among those most like the youngsters in each position.
    for r, k in take.items():
        mine = [i for i in YOUNGSTERS if role[i] == r]
        others = np.array([i for i in range(len(rows))
                           if role[i] == r and i not in known], dtype=int)
        k = min(k, len(others))
        if k == 0:
            continue
        cols = [names.index(c) for c in role_weights[r]]
        V = raw[:, cols]
        distance = np.min([((V[others] - V[i]) ** 2).sum(axis=1) for i in mine], axis=0)
        pool = others[np.argsort(distance)[:max(POOL, k)]]
        stats = raw[np.ix_(pool, [names.index(c) for c in candidates(r)])]
        spread = stats.std(axis=0)
        spread[spread < 1.0] = 1.0
        for j in step2.choose((stats - stats.mean(axis=0)) / spread, k):
            i = int(pool[j])
            known[i] = label(i)

    advice, report = {}, {}
    for r in counts:
        stats = candidates(r)
        cols = [names.index(c) for c in stats]
        listed = role_weights[r]
        total = sum(listed.values())
        prior = np.array([listed.get(c, 0) / total for c in stats])
        sd = np.array([LISTED_SD if c in listed else UNLISTED_SD for c in stats])
        train = np.array([i for i in known if role[i] == r])
        S = raw[np.ix_(train, cols)]
        y = np.array([known[int(i)]["OVR+"] for i in train])
        weights = fit_weights(S, y, prior, sd)
        boots = []
        for _ in range(N_BOOT):
            b = rng.integers(0, len(train), len(train))
            boots.append(fit_weights(S[b], y[b], prior, sd))
        boots = np.array(boots)

        for i in (i for i in YOUNGSTERS if role[i] == r):
            now = raw[i, cols]
            room = np.clip(MAX_STAT - now, 0, TRAIN_POINTS)
            gain = weights * room
            first, second = (int(j) for j in np.argsort(-gain)[:2])
            sure = float(np.mean(np.argmax(boots * room, axis=1) == first))
            advice[str(i)] = stats[first]
            report[i] = (role_names[r], known[i]["Age-"], known[i]["OVR+"], stats[first],
                         now[first], gain[first], stats[second], gain[second], sure,
                         len(train))

    print(f"Labels bought: {spent()}.")
    print(f"Assumption: training adds up to {TRAIN_POINTS} points to one stat "
          f"(never above {MAX_STAT}), and the youngster keeps his position.")
    print(f"\n{'row':>4} {'position':<9} {'age':>3} {'OVR':>3}  {'work on':<18} {'now':>3} "
          f"{'OVR gain':>8}  {'next best':<18} {'gain':>5} {'agree':>5} {'labels':>6}")
    for i in YOUNGSTERS:
        pos, age, ovr, best, now, g1, other, g2, sure, used = report[i]
        print(f"{i:>4} {pos:<9} {age:>3.0f} {ovr:>3.0f}  {best:<18} {now:>3.0f} "
              f"{g1:>+8.2f}  {other:<18} {g2:>+5.2f} {sure:>5.0%} {used:>6}")
    print("\n'position' is guessed from the stats. 'agree' = how often the same stat wins when "
          "the labels are resampled; 'labels' = labelled players used for that position.")
    print("These are estimates leaning on our assumed position weights, especially where "
          "labels are few. Where the next best gain is close, either stat is a fair choice. "
          "Training one stat in practice may move others too.")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
