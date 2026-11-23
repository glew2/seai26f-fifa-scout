import csv
import numpy as np

PATH = "../../../data/fifa1000.csv"
with open(PATH, newline="") as f:
    r = csv.reader(f)
    header = next(r)
    X = np.array([[float(v) for v in row] for row in r])

ovr = X[:, header.index("OVR+")]
age = X[:, header.index("Age-")]
# Playing attributes only (no goals, no GK columns: outfield scouting).
feat = [j for j, h in enumerate(header) if h not in ("OVR+", "Age-") and not h.startswith("GK")]
Z = (X[:, feat] - X[:, feat].mean(0)) / X[:, feat].std(0)

young = np.where(age <= np.percentile(age, 25))[0]
K, NPERM = 15, 10000
rng = np.random.default_rng(0)


def zs(v):
    return (v - v.mean()) / v.std()


def test(sel_score, eval_score, label):
    """Pick top K young by sel_score; ask whether they're also better on eval_score
    (which wasn't used to pick them) than K random young players would be."""
    s, e = sel_score[young], eval_score[young]
    pick = np.argsort(-s)[:K]
    obs = e[pick].mean()
    rest = np.delete(e, pick)
    null = e[np.argsort(rng.random((NPERM, len(e))), axis=1)[:, :K]].mean(1)
    p = (np.sum(null >= obs) + 1) / (NPERM + 1)
    boot = [rng.choice(e[pick], K).mean() for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    d = (obs - rest.mean()) / e.std()
    print(f"  {label:<26} prospects {obs:+.2f}  rest-of-young {rest.mean():+.2f}  "
          f"d={d:.2f}  95% CI [{lo:+.2f},{hi:+.2f}]  luck-p={p:.4f}")
    return p, s[pick].mean(), obs


print(f"{len(ovr)} players; pool = {len(young)} young (age <= {age[young].max():.0f}); prospects = top {K}")
print("Honest test: choose prospects with one half of the attributes, check them on the OTHER half")
print("(judging them on the same numbers they were picked on would always look impressive).\n")

ps, shrink = [], []
for t in range(5):
    perm = rng.permutation(len(feat))
    A, B = perm[: len(feat) // 2], perm[len(feat) // 2:]
    a, b = zs(Z[:, A].mean(1)), zs(Z[:, B].mean(1))
    print(f"Random split {t + 1}:")
    p1, sel_adv, _ = test(a, b, "held-out attributes")
    test(a, zs(ovr), "held-out OVR")
    _, _, held = test(a, b, "held-out attributes (again)") if False else (0, 0, 0)
    ps.append(p1)
    e = b[young]
    top = np.argsort(-a[young])[:K]
    shrink.append((e[top].mean() - np.delete(e, top).mean()) / (a[young][top].mean() - np.delete(a[young], top).mean()))

print(f"\nMedian luck-p over splits: {np.median(ps):.4f}  (small = not luck)")
print(f"Share of the selection edge that survives on unseen attributes: {np.mean(shrink):.0%} "
      "(the rest is luck / regression to the mean)")
verdict = "REAL: prospects stay clearly better on data not used to pick them." \
    if np.median(ps) < 0.01 else "INCONCLUSIVE: edge could be luck."
print("Verdict:", verdict)

# self-check: permutation p-values are valid probabilities
assert all(0 < p <= 1 for p in ps)
# ponytail: composite = mean z of attribute halves; swap for a CV'd model score if scouts want a sharper pick rule.
