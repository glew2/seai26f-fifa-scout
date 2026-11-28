import random
import statistics as st
from step1 import load

FEATS = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY", "GK Diving"]


def kmeans(X, k, seed, iters=50):
    rnd = random.Random(seed)
    d = lambda a, b: sum((p - q) ** 2 for p, q in zip(a, b))
    cs = [rnd.choice(X)]
    while len(cs) < k:  # k-means++ init
        w = [min(d(x, c) for c in cs) for x in X]
        cs.append(rnd.choices(X, w)[0])
    for _ in range(iters):
        lab = [min(range(k), key=lambda j: d(x, cs[j])) for x in X]
        new = []
        for j in range(k):
            m = [x for x, l in zip(X, lab) if l == j]
            new.append([st.fmean(c) for c in zip(*m)] if m else cs[j])
        if new == cs:
            break
        cs = new
    return lab, cs, sum(d(x, cs[l]) for x, l in zip(X, lab))


def player_types(rows, k=6):
    cols = [[r[f] for r in rows] for f in FEATS]
    mu = [st.fmean(c) for c in cols]
    sd = [st.pstdev(c) or 1.0 for c in cols]
    X = [[(r[f] - m) / s for f, m, s in zip(FEATS, mu, sd)] for r in rows]
    lab, cs, _ = min((kmeans(X, k, s) for s in range(5)), key=lambda t: t[2])
    return lab, cs


if __name__ == "__main__":
    data = load()
    lab, cs = player_types(data)
    print(f"Player types from {len(data)} players (k-means on {', '.join(FEATS)})")
    for j, c in enumerate(cs):
        mem = [r for r, l in zip(data, lab) if l == j]
        top = sorted(zip(FEATS, c), key=lambda t: -t[1])[:2]
        name = " + ".join(f for f, _ in top)
        print(f"\nType {j}: high {name} | n={len(mem)} "
              f"avg OVR {st.fmean(r['OVR+'] for r in mem):.1f} "
              f"avg Age {st.fmean(r['Age-'] for r in mem):.1f}")
        print("  profile (z): " + ", ".join(f"{f} {v:+.2f}" for f, v in zip(FEATS, c)))
        best = max(mem, key=lambda r: r["OVR+"])
        print(f"  best: OVR {best['OVR+']:.0f} Age {best['Age-']:.0f}")
