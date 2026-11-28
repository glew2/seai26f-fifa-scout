"""Step 8: Which one stat should this youngster work on to raise his rating the most?

Approach:
  1. Load the 1,000 players. The youngsters are fifa1000.csv rows
     8, 263, 311, 398, 433, 443, 466, 477, 501, 899.
  2. Only the detailed skill columns count as stats a player can train,
     such as Finishing, Short Passing and Stamina. Left out:
       - OVR+, the target.
       - Age-, which cannot be trained. It is still used as a control.
       - Weak foot and Skill moves, which are 1-5 star scales, not 0-99 stats.
       - PAC, SHO, PAS, DRI, DEF and PHY. These are summaries of the detailed
         stats, and for goalkeepers they hold goalkeeping values.
  3. Different kinds of player are rated on different skills. So each
     youngster gets his own model, fitted on the K players most like him:
       - same group (goalkeeper or outfield, using the same test as step 3),
       - nearest by standardized detailed stats.
     The model is a ridge regression of OVR+ on the stats plus age.
     Its weights say how many OVR points one extra stat point is worth
     for players of his type.
  4. Training gain for a stat = weight * (points he can still add). He adds
     up to STEP points, and no stat can go above 99. The stat with the
     biggest gain is the advice. Ties go to the stat that is weaker for
     him, then to the stat name.
  5. As a check, the same calculation is shown with one model per group
     (all outfield players, or all goalkeepers).
"""
import csv
import json
import os

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUTH_ROWS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
NOT_TRAINABLE = {TARGET, AGE, "Weak foot", "Skill moves", "PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}
STEP = 5          # stat points a player can realistically add
MAX_STAT = 99
K_NEIGHBORS = 200
SEED = 0
GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
FIELD_COLS = ["Finishing", "Short Passing", "Dribbling", "Ball Control"]
ALPHAS = np.logspace(-2, 4, 31)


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
    return make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), RidgeCV(alphas=ALPHAS))


def raw_weights(model):
    """OVR points per raw stat point."""
    sc = model.named_steps["standardscaler"]
    beta = model.named_steps["ridgecv"].coef_
    scale = np.where(sc.scale_ > 0, sc.scale_, 1.0)
    return beta / scale


def gains_for(w_stats, x_stats):
    """Gain from adding up to STEP points to each stat, with no stat above 99."""
    room = np.clip(MAX_STAT - np.nan_to_num(x_stats, nan=MAX_STAT - STEP), 0, STEP)
    return w_stats * room, room


def pick(gains, x_stats, stats):
    vals = np.nan_to_num(x_stats, nan=0.0)
    order = sorted(range(len(stats)), key=lambda j: (-round(gains[j], 9), vals[j], stats[j]))
    return order


def main():
    header, D = load(DATA)
    col = {h: i for i, h in enumerate(header)}
    n_all = D.shape[0]
    ovr = D[:, col[TARGET]]
    valid = ~np.isnan(ovr)

    stats = [h for h in header if h not in NOT_TRAINABLE]
    feats = stats + [AGE]
    X = D[:, [col[h] for h in feats]]
    S = D[:, [col[h] for h in stats]]
    age = D[:, col[AGE]]

    with np.errstate(invalid="ignore"):
        gk_score = np.nanmean(D[:, [col[c] for c in GK_COLS]], axis=1)
        field_score = np.nanmean(D[:, [col[c] for c in FIELD_COLS]], axis=1)
    is_gk = np.nan_to_num(gk_score, nan=0) > np.nan_to_num(field_score, nan=0) + 20

    # Standardized stats for the similarity search (impute with column means).
    mu = np.nanmean(S[valid], axis=0)
    sd = np.nanstd(S[valid], axis=0)
    sd[~(sd > 0)] = 1.0
    Z = (np.where(np.isnan(S), mu, S) - mu) / sd

    print(f"Loaded {n_all} players from {DATA}")
    print(f"Trainable stats considered: {len(stats)} (training adds up to {STEP} points, "
          f"no stat above {MAX_STAT})")
    print(f"Goalkeepers detected: {int(is_gk.sum())}")
    print()

    # Group-wide models, used as a check.
    group_models = {}
    print("Group-wide models of OVR from stats + age (cross-validated MAE):")
    for name, m in (("outfield", ~is_gk & valid), ("goalkeeper", is_gk & valid)):
        if m.sum() < 30:
            continue
        model = make_model()
        oof = cross_val_predict(model, X[m], ovr[m], cv=KFold(5, shuffle=True, random_state=SEED))
        mae = float(np.mean(np.abs(oof - ovr[m])))
        model.fit(X[m], ovr[m])
        group_models[name] = model
        print(f"  {name:<10} n={int(m.sum()):>4}  MAE {mae:.2f} OVR points")
    if "goalkeeper" not in group_models:
        group_models["goalkeeper"] = group_models["outfield"]
    print()

    advice = {}
    agree = 0
    for r in YOUTH_ROWS:
        if r >= n_all:
            print(f"Row {r}: not in the data, skipped.")
            continue
        grp_name = "goalkeeper" if is_gk[r] else "outfield"
        same = valid & (is_gk == is_gk[r])
        if same.sum() < 50:
            same = valid.copy()
        cand = np.where(same)[0]
        cand = cand[cand != r]
        d = np.sqrt(((Z[cand] - Z[r]) ** 2).sum(axis=1))
        nb = cand[np.argsort(d, kind="mergesort")[:K_NEIGHBORS]]

        local = make_model().fit(X[nb], ovr[nb])
        w_local = raw_weights(local)[:len(stats)]
        g_local, room = gains_for(w_local, S[r])
        order = pick(g_local, S[r], stats)
        best = order[0]

        w_grp = raw_weights(group_models[grp_name])[:len(stats)]
        g_grp, _ = gains_for(w_grp, S[r])
        best_grp = pick(g_grp, S[r], stats)[0]
        agree += int(best_grp == best)

        o = f"{ovr[r]:.0f}" if not np.isnan(ovr[r]) else "?"
        a = f"{age[r]:.0f}" if not np.isnan(age[r]) else "?"
        print(f"Row {r}: age {a}, OVR {o}, {grp_name}; model fit on his {len(nb)} most similar players")
        print(f"  {'stat':>20} {'now':>5} {'+pts':>5} {'OVR per pt':>11} {'OVR gain':>9}")
        for j in order[:3]:
            v = S[r, j]
            vs = f"{v:.0f}" if not np.isnan(v) else "?"
            print(f"  {stats[j]:>20} {vs:>5} {room[j]:>5.0f} {w_local[j]:>11.3f} {g_local[j]:>+9.2f}")
        print(f"  -> work on {stats[best]} (group-wide model says {stats[best_grp]}, "
              f"gain {g_grp[best_grp]:+.2f})")
        print()
        advice[str(r)] = stats[best]

    print(f"Personal and group-wide models agree for {agree} of {len(advice)} youngsters.")
    print("Answer: for each youngster, the stat below gives the biggest rating gain per "
          f"{STEP} points of training:")
    for k, v in advice.items():
        print(f"  row {k}: {v}")
    print()
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
