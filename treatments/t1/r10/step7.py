"""Step 7: "Show me the best trade-offs between how good a player is and how
young he is".

Approach (at most 50 labels per run):
  1. Read the free columns for all 1,000 players and standardise them. Add a
     free quality proxy (best face or GK stats) as an extra model feature.
  2. Seed labels:
       - top players by the proxy, who are likely strong;
       - a diverse spread chosen by farthest-point sampling, so the models
         see the whole range of ages and abilities.
  3. Active Pareto search. Fit ridge models for OVR+ and Age-. Give every
     unlabelled player an optimistic point: predicted OVR plus one residual
     sd, and predicted Age minus one residual sd. Score each player by how
     much that point would grow the hypervolume of the current labelled
     front (high OVR, low Age). Buy the best few, then refit. Within a
     batch, each pick is added to the front at its predicted values. This
     spreads the batch along the front instead of piling it in one spot.
  4. The answer is the Pareto front of the labelled players, using true
     goals only. No other player in the sample is both at least as good and
     at least as young, and strictly better on one of the two.
"""
import json
import math

from oracle import label, spent, BudgetSpent
from step1 import (load, standardise, quality_proxy, ridge_fit, predict,
                   farthest_points, zstats, pareto_rank)

BUDGET = 50
N_TOP_SEED = 6
N_DIVERSE_SEED = 12
BATCH = 4
LAM_OVR = 5.0
LAM_AGE = 20.0
OPT_K = 1.0

labels = {}


def buy(i):
    if i in labels:
        return True
    if len(labels) >= BUDGET:
        return False
    try:
        g = label(i)
    except BudgetSpent:
        return False
    labels[i] = (float(g["OVR+"]), float(g["Age-"]))
    return True


def nondominated(pts):
    out = []
    for p in pts:
        dom = any(q[0] >= p[0] and q[1] <= p[1] and (q[0] > p[0] or q[1] < p[1])
                  for q in pts)
        if not dom:
            out.append(p)
    return out


def hypervolume(pts, ref):
    """2-D hypervolume: maximise OVR (x), minimise Age (y). ref = (ro, ra)."""
    ro, ra = ref
    s = sorted(pts, key=lambda p: (p[1], -p[0]))
    cur, hv = ro, 0.0
    for o, a in s:
        if o > cur and a < ra:
            hv += (o - cur) * (ra - a)
            cur = o
    return hv


def main():
    header, free_idx, raw = load()
    n = len(raw)
    Z = standardise(raw)
    proxy = quality_proxy(raw, header, free_idx)
    pm, ps = zstats(proxy)
    X = [Z[i] + [(proxy[i] - pm) / ps] for i in range(n)]
    print(f"Loaded {n} players with {len(free_idx)} free columns.")

    # ---- seed
    top = sorted(range(n), key=lambda i: -proxy[i])[:N_TOP_SEED]
    for i in top:
        buy(i)
    for i in farthest_points(Z, top, N_DIVERSE_SEED, set(labels)):
        buy(i)
    print(f"Seed labels: {len(labels)}")

    # ---- active Pareto search
    rnd = 0
    while len(labels) < BUDGET:
        rnd += 1
        rows = list(labels)
        Xl = [X[i] for i in rows]
        mo = ridge_fit(Xl, [labels[i][0] for i in rows], LAM_OVR)
        ma = ridge_fit(Xl, [labels[i][1] for i in rows], LAM_AGE)
        # Inflate the training residual sd a little (it is optimistic).
        infl = math.sqrt(len(rows) / max(1, len(rows) - 10))
        so, sa = mo[2] * infl, ma[2] * infl

        cands = [i for i in range(n) if i not in labels]
        pred = {i: (predict(mo, X[i]), predict(ma, X[i])) for i in cands}
        allo = [v[0] for v in pred.values()] + [v[0] for v in labels.values()]
        alla = [v[1] for v in pred.values()] + [v[1] for v in labels.values()]
        ref = (min(allo) - so - 1.0, max(alla) + sa + 1.0)

        front = nondominated(list(labels.values()))
        chosen = []
        for _ in range(min(BATCH, BUDGET - len(labels))):
            base = hypervolume(front, ref)
            best, best_gain = None, 0.0
            for i in cands:
                if i in chosen:
                    continue
                o, a = pred[i]
                opt = (o + OPT_K * so, a - OPT_K * sa)
                gain = hypervolume(front + [opt], ref) - base
                if gain > best_gain:
                    best, best_gain = i, gain
            if best is None:
                break
            chosen.append(best)
            front = nondominated(front + [pred[best]])
        if not chosen:
            break
        bought = sum(1 for i in chosen if buy(i))
        print(f"  round {rnd}: labelled {len(labels)} "
              f"(resid sd OVR {mo[2]:.2f}, Age {ma[2]:.2f}; "
              f"front size {len(nondominated(list(labels.values())))})")
        if bought == 0:
            break

    print(f"Oracle spent: {spent()} labels")

    # ---- final answer: Pareto front of the labelled players (true goals)
    fronts = pareto_rank(labels)
    front_rows = sorted((i for i in labels if fronts[i] == 0),
                        key=lambda i: (-labels[i][0], labels[i][1]))

    print("\nBest trade-offs between quality and youth (Pareto front, "
          "best OVR first):")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5}")
    for i in front_rows:
        o, a = labels[i]
        print(f"{i:>5} {o:>6.1f} {a:>5.1f}")
    print("\nEach player above is the best rating seen at his age or younger: "
          "to get a higher OVR you must accept an older player.")

    second = sorted((i for i in labels if fronts[i] == 1),
                    key=lambda i: -labels[i][0])
    if second:
        print("\nNext-best trade-offs (second front): "
              + ", ".join(f"{i} ({labels[i][0]:.0f}, {labels[i][1]:.0f}y)"
                          for i in second))
    print(json.dumps({"front": front_rows}))


if __name__ == "__main__":
    main()
