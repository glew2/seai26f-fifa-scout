"""Step 4: as new reports arrive one at a time, say at once whether a player merits a closer look.

"Worth a closer look" follows step 1: a young player (age <= YOUNG_AGE) whose OVR is well
above what is typical for players of similar age. New players cannot be labelled, so both
their OVR and age are estimated from their stats by models trained on 50 labelled players
from scout1000.csv. The rule is fixed before the first report is read.
"""
import csv
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV

import step2
from oracle import label, spent

STREAM = "../../../data/stream_reports.csv"
BUDGET = 50
SEED = 1
YOUNG_AGE = 23       # same assumption as step 1; the scout can change it
AGE_SLACK = 0.5      # ages are estimates, so allow a little over the limit
TOP_SHARE = 0.15     # flag players who would be in the top 15% of young players
MIN_PEERS = 40


def fit_ovr(Z, resid):
    """Same model pair as step 2, fitted once so that each new report is answered quickly."""
    ridge = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(Z, resid)
    kernel = (ConstantKernel(0.1) * DotProduct(1.0)
              + ConstantKernel(1.0) * Matern(length_scale=10.0, nu=1.5)
              + WhiteKernel(0.1))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=SEED)
    gp.fit(Z, resid)
    return lambda T: 0.5 * ridge.predict(T) + 0.5 * gp.predict(T)


def fit_age(Z, age):
    trees = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=2,
                                max_features=0.5, random_state=SEED).fit(Z, age)
    ridge = RidgeCV(alphas=np.logspace(0, 3, 20)).fit(Z, age)
    return lambda T: 0.5 * trees.predict(T) + 0.5 * ridge.predict(T)


def peer_median(a, ref_age, ref_ovr):
    """Median OVR of reference players of similar age."""
    width = 1.0
    peers = np.abs(ref_age - a) <= width
    while peers.sum() < min(MIN_PEERS, len(ref_age)):
        width += 0.5
        peers = np.abs(ref_age - a) <= width
    return float(np.median(ref_ovr[peers]))


def main():
    rows, names = step2.load(step2.DATA)
    X, base = step2.features(rows, names)
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std < 1.0] = 1.0
    Z = (X - mean) / std

    idx = step2.choose(Z, min(BUDGET, len(rows)))
    bought = [label(i) for i in idx]
    ovr = np.array([b["OVR+"] for b in bought])
    age = np.array([b["Age-"] for b in bought])
    resid = ovr - base[idx]

    # Leave-one-out check, so the scout knows how rough the estimates are.
    ovr_err, age_err = [], []
    for j in range(len(idx)):
        keep = np.arange(len(idx)) != j
        one = Z[idx[j]:idx[j] + 1]
        ovr_err.append(abs(base[idx[j]] + fit_ovr(Z[idx][keep], resid[keep])(one)[0] - ovr[j]))
        age_err.append(abs(fit_age(Z[idx][keep], age[keep])(one)[0] - age[j]))

    ovr_model = fit_ovr(Z[idx], resid)
    age_model = fit_age(Z[idx], age)

    # Reference population: model estimates for all of scout1000, like the new reports get.
    ref_ovr = base + ovr_model(Z)
    ref_age = age_model(Z)
    ref_gain = np.array([o - peer_median(a, ref_age, ref_ovr)
                         for o, a in zip(ref_ovr, ref_age)])
    young = ref_age <= YOUNG_AGE + AGE_SLACK
    pool = ref_gain[young] if young.any() else ref_gain
    threshold = float(np.quantile(pool, 1.0 - TOP_SHARE))

    print(f"Labels bought: {spent()}.")
    print(f"Typical estimation error (leave-one-out): OVR {np.mean(ovr_err):.1f} points, "
          f"age {np.mean(age_err):.1f} years.")
    print(f"Rule: estimated age <= {YOUNG_AGE + AGE_SLACK:.1f} and estimated OVR at least "
          f"{threshold:+.1f} above the median of similar-aged players.")
    print(f"{'row':>4} {'OVR~':>5} {'age~':>5} {'above':>6}  decision", flush=True)

    flagged = []
    with open(STREAM, newline="", encoding="utf-8-sig") as f:
        for number, report in enumerate(csv.DictReader(f)):
            x, b = step2.features([report], names)
            z = (x - mean) / std
            o = float(np.clip(b[0] + ovr_model(z)[0], 40, 99))
            a = float(age_model(z)[0])
            gain = o - peer_median(a, ref_age, ref_ovr)
            if a <= YOUNG_AGE + AGE_SLACK and gain >= threshold:
                flagged.append(number)
                close = gain - threshold < 1.0 or a > YOUNG_AGE - 0.5
                decision = "LOOK (borderline)" if close else "LOOK"
            else:
                decision = "pass"
            print(f"{number:>4} {o:>5.1f} {a:>5.1f} {gain:>+6.1f}  {decision}", flush=True)

    print(f"Flagged {len(flagged)} reports for a closer look.")
    print("These are screening guesses, not verified ratings or ages. Check the real age first, "
          "since it is the harder of the two to estimate from stats.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
