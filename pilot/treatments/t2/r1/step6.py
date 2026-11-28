import statistics as st
from step1 import load
from step3 import fit_ridge
from step5 import perm_test

SM = "Skill moves"

if __name__ == "__main__":
    data = load()
    print(f"Skill moves vs overall rating, {len(data)} players\n")
    print("Skill moves |   n | avg OVR | avg Age")
    for lvl in sorted({r[SM] for r in data}):
        g = [r for r in data if r[SM] == lvl]
        print(f"{lvl:11.0f} | {len(g):3d} | {st.fmean(r['OVR+'] for r in g):7.1f} | "
              f"{st.fmean(r['Age-'] for r in g):7.1f}")

    ovr = [r["OVR+"] for r in data]
    sm = [r[SM] for r in data]
    print(f"\nCorrelation skill moves vs OVR: {st.correlation(sm, ovr):+.3f}")

    hi = [r for r in data if r[SM] >= 4]
    obs, mu, sd, p = perm_test(hi, data, "OVR+")
    print(f"Players with 4+ skill moves (n={len(hi)}): avg OVR {obs:.1f} vs random groups "
          f"{mu:.1f} (sd {sd:.2f}), p={p:.4f}")

    sd_sm = st.pstdev(sm)
    for name, feats in [("controlling for age", ["Age-"]),
                        ("controlling for all other stats",
                         [k for k in data[0] if k not in ("OVR+", SM)])]:
        fs = feats + [SM]
        _, w = fit_ridge([[r[f] for f in fs] for r in data], ovr, lam=1.0)
        print(f"Effect of +1 skill move on OVR, {name}: {w[-1] / sd_sm:+.2f} points")

    print("\nVerdict: skill moves go with higher ratings if the raw effect is positive; "
          "if the effect shrinks a lot after controlling for other stats, the link is "
          "mostly because skilful players are also strong in other areas, not because "
          "tricks themselves raise the rating. This is correlation, not proof of cause.")
