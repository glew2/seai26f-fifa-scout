"""Step 8: Which one stat should this youngster work on to raise his rating most?

Approach
--------
1. Learn how OVR+ depends on a player's detailed attributes using gradient
   boosting, as in steps 2 and 5. The six summary scores (PAC, SHO, PAS, DRI,
   DEF, PHY) are left out of the model on purpose. They are built from the
   detailed attributes, and nobody trains "SHO" directly. A player trains
   Finishing or Shot Power. Leaving the summaries out lets a gain in a
   detailed stat show its full effect on OVR.
   The model is checked with 5-fold cross-validation before it is trusted.
2. Trainable stats are the detailed attributes. Age, OVR+, the summary
   scores, Weak foot and Skill moves (1-5 star scales) are not candidates.
   Goalkeeping stats are candidates only for goalkeepers. A goalkeeper is a
   player whose mean GK stats are well above his mean outfield skills (as in
   step 3).
3. "What if" test. For each youngster and each candidate stat, raise only
   that stat by the same training effort, +DELTA points (capped at 99). The
   model predicts the new OVR. To avoid jumpy answers from tree step
   edges, the gain is averaged over raises of 1..DELTA points. It is also
   averaged over N_MODELS models trained on bootstrap resamples.
4. The advice is the stat with the largest expected OVR gain. Ties go to
   the stat with the lower current value (more room to grow).
"""

import csv
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
SUMMARY = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
NOT_TRAINABLE = {TARGET, AGE, "Weak foot", "Skill moves"} | set(SUMMARY)
DELTA = 10
STAT_MAX = 99.0
N_MODELS = 5
SEED = 0
TOP_SHOW = 3


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[to_float(x) for x in r] for r in reader if r and any(c.strip() for c in r)]
    return header, np.array(rows, dtype=float).reshape(-1, len(header))


def make_model(seed):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                         max_leaf_nodes=15, l2_regularization=1.0,
                                         random_state=seed)


def main():
    header, data = load_csv(DATA_PATH)
    col = {h: i for i, h in enumerate(header)}
    feats = [h for h in header if h != TARGET and h not in SUMMARY]
    fidx = {f: j for j, f in enumerate(feats)}
    X_all = data[:, [col[h] for h in feats]]
    y_all = data[:, col[TARGET]]
    keep = ~np.isnan(y_all)
    X, y = X_all[keep], y_all[keep]
    print(f"Loaded {len(data)} players; model uses {len(feats)} detailed columns "
          f"(summary scores {', '.join(SUMMARY)} left out).")

    # Model check.
    oof = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
        oof[te] = make_model(SEED).fit(X[tr], y[tr]).predict(X[te])
    print(f"Model check: 5-fold CV MAE = {np.mean(np.abs(oof - y)):.2f} OVR points.")

    # Bootstrap ensemble.
    rng = np.random.default_rng(SEED)
    models = []
    for b in range(N_MODELS):
        idx = rng.integers(0, len(y), len(y))
        models.append(make_model(SEED + b).fit(X[idx], y[idx]))

    def predict(M):
        return np.mean([m.predict(M) for m in models], axis=0)

    # Goalkeeper detection (as in step 3).
    gk_cols = [c for c in feats if c.startswith("GK ")]
    out_cols = [c for c in ["Finishing", "Short Passing", "Dribbling", "Ball Control",
                            "Standing Tackle", "Crossing"] if c in fidx]

    def is_goalkeeper(x):
        if not gk_cols or not out_cols:
            return False
        g = np.nanmean([x[fidx[c]] for c in gk_cols])
        o = np.nanmean([x[fidx[c]] for c in out_cols])
        return bool(g > o + 20)

    advice = {}
    print(f"\nExpected OVR gain from +{DELTA} points of training in one stat "
          f"(averaged over +1..+{DELTA} and {N_MODELS} models):")
    for r in YOUNGSTERS:
        if r >= len(data):
            print(f"Row {r} not found; skipped.")
            continue
        x = X_all[r]
        gk = is_goalkeeper(x)
        cands = [f for f in feats if f not in NOT_TRAINABLE
                 and (gk or not f.startswith("GK "))
                 and not np.isnan(x[fidx[f]]) and x[fidx[f]] < STAT_MAX]
        base = float(predict(x.reshape(1, -1))[0])
        # Build every what-if row at once.
        rows, owner = [], []
        for f in cands:
            j = fidx[f]
            for d in range(1, DELTA + 1):
                xc = x.copy()
                xc[j] = min(STAT_MAX, x[j] + d)
                rows.append(xc)
                owner.append(f)
        preds = predict(np.array(rows))
        owner = np.array(owner)
        gains = {f: float(np.mean(preds[owner == f]) - base) for f in cands}
        order = sorted(cands, key=lambda f: (-gains[f], x[fidx[f]], f))
        best = order[0]
        advice[str(r)] = best

        age = data[r, col[AGE]]
        ovr = data[r, col[TARGET]]
        print(f"\nRow {r}: age {age:.0f}, OVR {ovr:.0f} (model {base:.1f})"
              f"{', goalkeeper' if gk else ''}")
        for k, f in enumerate(order[:TOP_SHOW], 1):
            print(f"  {k}. {f:<20} now {x[fidx[f]]:>5.1f}  expected gain {gains[f]:+.2f}")
        print(f"  -> Work on {best}.")

    print("\nAnswer: for each youngster, the single stat whose improvement the model "
          "expects to lift his OVR the most:")
    for r, f in advice.items():
        print(f"  row {r}: {f}")

    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
