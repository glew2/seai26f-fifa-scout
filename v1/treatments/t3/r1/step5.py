"""Step 5: Why are the low-rated players low-rated?

Approach:
  1. Load the 1,000 players. Call the bottom 25% by OVR+ "low-rated".
  2. Goalkeepers and outfield players are rated on different skills, so
     split them (same goalkeeper test as step 3) and handle each group on
     its own. A group that is too small uses a model fit on everyone.
  3. In each group, fit a ridge regression of OVR+ on every other column
     (standardized), so each stat gets a weight in OVR points per SD.
     Cross-validated error is printed to show the model is trustworthy.
  4. For each low-rated player, a stat's "blame" is how many OVR points it
     costs him: weight * (his value - typical value of the non-low players
     in his group). Positive blame means the stat pulls his rating down.
  5. Average blame over all low-rated players and rank the stats.
     The top 3 are the stats most to blame, worst first.
"""
import csv
import json
import os

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
LOW_PERCENTILE = 25
SEED = 0
MIN_GROUP = 40
TOP_N = 3
GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
FIELD_COLS = ["Finishing", "Short Passing", "Dribbling", "Ball Control"]


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        v = float(x)
    except ValueError:
        return np.nan
    return v if np.isfinite(v) else np.nan


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if r and any(c.strip() for c in r):
                vals = [to_float(x) for x in r] + [np.nan] * max(0, len(header) - len(r))
                rows.append(vals[:len(header)])
    return header, np.array(rows, dtype=float)


def make_model():
    return make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                         RidgeCV(alphas=np.logspace(-3, 3, 25)))


def fit_group(X, y, name):
    model = make_model()
    k = min(5, len(y))
    oof = cross_val_predict(model, X, y, cv=KFold(k, shuffle=True, random_state=SEED))
    mae = float(np.mean(np.abs(oof - y)))
    model.fit(X, y)
    print(f"  {name:<10} n={len(y):>4}  ridge cross-validated MAE {mae:.2f} OVR points")
    return model


def standardized(model, X):
    imp, sc = model.named_steps["simpleimputer"], model.named_steps["standardscaler"]
    return sc.transform(imp.transform(X))


def main():
    header, D = load(DATA)
    col = {h: i for i, h in enumerate(header)}
    D = D[~np.isnan(D[:, col[TARGET]])]
    feats = [h for h in header if h != TARGET]
    X = D[:, [col[h] for h in feats]]
    y = D[:, col[TARGET]]
    n = len(y)

    cut = float(np.percentile(y, LOW_PERCENTILE))
    low = y <= cut

    with np.errstate(invalid="ignore"):
        gk_score = np.nanmean(D[:, [col[c] for c in GK_COLS]], axis=1)
        field_score = np.nanmean(D[:, [col[c] for c in FIELD_COLS]], axis=1)
    is_gk = np.nan_to_num(gk_score, nan=0) > np.nan_to_num(field_score, nan=0) + 20

    print(f"Loaded {n} players from {DATA}")
    print(f"Low-rated = bottom {LOW_PERCENTILE}% (OVR <= {cut:.0f}): {int(low.sum())} players "
          f"(typical others: mean OVR {y[~low].mean():.1f})")
    print(f"Goalkeepers detected: {int(is_gk.sum())} ({int((is_gk & low).sum())} low-rated)")
    print()
    print("Models of OVR from stats:")

    groups = [("outfield", ~is_gk), ("goalkeeper", is_gk)]
    all_model = None
    blame = np.zeros((n, len(feats)))
    covered = np.zeros(n, dtype=bool)
    for name, m in groups:
        if not (m & low).any():
            continue
        if m.sum() >= MIN_GROUP and (m & ~low).sum() >= 10:
            model, ref_mask = fit_group(X[m], y[m], name), m & ~low
        else:
            if all_model is None:
                all_model = fit_group(X, y, "all")
            model, ref_mask = all_model, ~low
            print(f"  {name}: too few players, using the all-players model")
        beta = model.named_steps["ridgecv"].coef_
        Z = standardized(model, X)
        ref = Z[ref_mask].mean(axis=0)
        idx = np.where(m & low)[0]
        blame[idx] = -beta * (Z[idx] - ref)   # positive = OVR points lost
        covered[idx] = True
    print()

    lows = np.where(low & covered)[0]
    mean_blame = blame[lows].mean(axis=0)
    share_hurt = (blame[lows] > 0).mean(axis=0) * 100

    # Context: raw gap of low-rated vs others, in SD units.
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(X, axis=0)
        sd[~(sd > 0)] = 1.0
        gap = (np.nanmean(X[low], axis=0) - np.nanmean(X[~low], axis=0)) / sd

    order = sorted(range(len(feats)), key=lambda j: (-mean_blame[j], feats[j]))
    total_gap = float((y[~low].mean() - y[low].mean()))
    print(f"Low-rated players sit {total_gap:.1f} OVR points below the others.")
    print("Stats that cost low-rated players the most OVR points (average over low-rated):")
    print(f"{'rank':>4} {'stat':>20} {'pts lost':>9} {'% hurt':>7} {'gap (SD)':>9}")
    for r, j in enumerate(order[:10], 1):
        print(f"{r:>4} {feats[j]:>20} {mean_blame[j]:>9.2f} {share_hurt[j]:>6.1f}% {gap[j]:>+9.2f}")
    print(f"Sum of all stat blames: {mean_blame.sum():.1f} OVR points")
    print()

    top = [feats[j] for j in order[:TOP_N]]
    print("Answer: low-rated players are low-rated mainly because of weak "
          + ", ".join(top[:-1]) + f" and {top[-1]}.")
    print()
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
