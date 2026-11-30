"""Step 4: flag streaming scouting reports worth a closer look, one at a time."""
import json
import os

from oracle import label, spent
from step1 import load, features, ridge_fit, BUDGET
from step2 import loo_error

STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
TOP = 0.10  # flag reports that would rank in the pool's top 10% of young talent
LAMS = (0.1, 1.0, 3.0, 10.0)


def mean_sd(vals):
    m = sum(vals) / len(vals)
    return m, (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0


def scaler(rows):
    stats = [mean_sd(list(c)) for c in zip(*rows)]
    return lambda f: [(v - m) / sd for v, (m, sd) in zip(f, stats)]


def stream_flags():
    _, pool = load()
    raw = [features(r) for r in pool]
    z = scaler(raw)  # fitted on the pool only, so no peeking at future reports
    Fp = [z(f) for f in raw]

    # Label a spread of players along overall skill (as in step 2)
    order = sorted(range(len(pool)), key=lambda i: Fp[i][0] + Fp[i][1])
    step = len(order) / BUDGET
    ids = sorted({order[int(step * (j + 0.5))] for j in range(BUDGET)})
    labs = {i: label(i) for i in ids}
    X = [Fp[i] for i in ids]

    models = {}
    for g in ("OVR+", "Age-"):
        y = [labs[i][g] for i in ids]
        lam = min(LAMS, key=lambda l: loo_error(X, y, l))
        models[g] = ridge_fit(X, y, lam)

    mo, so = mean_sd([models["OVR+"](f) for f in Fp])
    ma, sa = mean_sd([models["Age-"](f) for f in Fp])

    def score(f):
        return (models["OVR+"](f) - mo) / so - (models["Age-"](f) - ma) / sa

    ref = sorted(score(f) for f in Fp)
    cut = ref[int(len(ref) * (1 - TOP))]

    _, stream = load(STREAM)
    flagged = []
    for k, r in enumerate(stream):  # decide on each report as it arrives
        f = z(features(r))
        if score(f) >= cut:
            flagged.append(k)
            print(f"report {k:>3}: FLAG  (pred OVR {models['OVR+'](f):5.1f}, "
                  f"pred age {models['Age-'](f):4.1f})")
    return flagged, cut, len(stream)


if __name__ == "__main__":
    flagged, cut, n = stream_flags()
    print(f"Labelled {spent()} pool players; score cutoff = {cut:.2f}")
    print(f"Flagged {len(flagged)} of {n} streamed reports for a closer look.")
    print(json.dumps({"flagged": flagged}))
