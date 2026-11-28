"""Step 10: Does our scouting method beat just picking players at random?

Approach:
  1. Load the 1,000 players. Rows missing OVR+ or Age- are left out.
  2. The goal (as in steps 1, 4 and 6) is to find young players (age <= 23)
     whose rating is unusually high for their age. A player's true quality
     is his age-adjusted surprise z-score (quadratic OVR-on-age fit). A
     "future star" is a young player whose z is in the top 10%.
  3. Our scouting method must not peek at the answer. It judges each
     player only from his reported stats:
       - A ridge regression guesses OVR from every other column. It is
         cross-validated (5 folds), so each player's guess comes from a
         model that never saw his own OVR.
       - Predicted surprise = (guessed OVR - expected OVR for his age) / sd.
       - Pick the 10 young players with the highest predicted surprise.
         Ties go to the younger player, then the lower row number.
  4. Score the picks by their TRUE surprise z and by how many are true
     future stars. Compare with 20,000 random picks of 10 young players
     (and, for context, 10 players from everyone). The p-value is the
     share of random picks that do at least as well as ours.
  5. Verdict "yes" if our picks beat random young picks on mean true z
     with p < 0.05 and also catch more future stars than random on average.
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
AGE = "Age-"
YOUNG_MAX_AGE = 23
STAR_PERCENTILE = 90
TOP_N = 10
N_RANDOM = 20000
ALPHA = 0.05
SEED = 0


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


def random_picks(pool, n_draws, k, rng):
    """n_draws random picks of k distinct players from pool (indices)."""
    keys = rng.random((n_draws, len(pool)))
    sel = np.argpartition(keys, k, axis=1)[:, :k]
    return pool[sel]


def main():
    rng = np.random.default_rng(SEED)
    header, D = load(DATA)
    col = {h: i for i, h in enumerate(header)}
    ovr_all = D[:, col[TARGET]]
    age_all = D[:, col[AGE]]
    valid = ~np.isnan(ovr_all) & ~np.isnan(age_all)
    rows = np.where(valid)[0]
    D = D[valid]
    ovr, age = ovr_all[valid], age_all[valid]

    # True quality: age-adjusted surprise (as in steps 1, 4, 6).
    coefs = np.polyfit(age, ovr, deg=2)
    expected = np.polyval(coefs, age)
    resid = ovr - expected
    sd = resid.std() or 1.0
    z_true = resid / sd
    young = age <= YOUNG_MAX_AGE
    young_idx = np.where(young)[0]
    bar = float(np.percentile(z_true[young], STAR_PERCENTILE))
    star = young & (z_true >= bar)

    print(f"Loaded {len(rows)} players with OVR and age from {DATA}")
    print(f"Young players (age <= {YOUNG_MAX_AGE}): {len(young_idx)}; "
          f"future stars (true z >= {bar:.2f}): {int(star.sum())}")
    print()

    # Scouting method: judge from stats only (out-of-fold OVR guesses).
    feats = [h for h in header if h != TARGET]
    X = D[:, [col[h] for h in feats]]
    model = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                          RidgeCV(alphas=np.logspace(-3, 3, 25)))
    guess = cross_val_predict(model, X, ovr, cv=KFold(5, shuffle=True, random_state=SEED))
    mae = float(np.mean(np.abs(guess - ovr)))
    z_pred = (guess - expected) / sd
    print(f"Method: ridge guesses OVR from stats only (cross-validated MAE {mae:.2f} OVR points),")
    print(f"        then picks the {TOP_N} young players with the highest predicted surprise.")
    print()

    order = sorted(young_idx, key=lambda i: (-z_pred[i], age[i], rows[i]))
    picks_local = np.array(order[:TOP_N])
    picks = [int(rows[i]) for i in picks_local]

    print("Our picks:")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'guess':>6} {'pred z':>7} {'true z':>7} {'star?':>6}")
    for i in picks_local:
        print(f"{int(rows[i]):>5} {int(age[i]):>4} {int(ovr[i]):>4} {guess[i]:>6.1f} "
              f"{z_pred[i]:>7.2f} {z_true[i]:>7.2f} {('yes' if star[i] else 'no'):>6}")
    print()

    our_z = float(z_true[picks_local].mean())
    our_stars = int(star[picks_local].sum())
    our_ovr = float(ovr[picks_local].mean())
    our_age = float(age[picks_local].mean())

    # Random baselines.
    print(f"Random baselines ({N_RANDOM} random picks of {TOP_N}):")
    print(f"{'picks':>22} {'mean true z':>12} {'stars':>6} {'mean OVR':>9} {'mean age':>9}")
    print(f"{'our method':>22} {our_z:>12.2f} {our_stars:>6} {our_ovr:>9.1f} {our_age:>9.1f}")
    results = {}
    for name, pool in (("random young players", young_idx),
                       ("random any players", np.arange(len(rows)))):
        R = random_picks(pool, N_RANDOM, TOP_N, rng)
        rz = z_true[R].mean(axis=1)
        rs = star[R].sum(axis=1)
        p_z = (np.sum(rz >= our_z) + 1) / (N_RANDOM + 1)
        p_s = (np.sum(rs >= our_stars) + 1) / (N_RANDOM + 1)
        results[name] = (float(rz.mean()), float(rs.mean()), float(p_z), float(p_s))
        print(f"{name:>22} {rz.mean():>12.2f} {rs.mean():>6.2f} "
              f"{ovr[R].mean():>9.1f} {age[R].mean():>9.1f}")
    print()
    for name, (mz, ms, pz, ps) in results.items():
        print(f"vs {name}: mean true z {our_z:+.2f} vs {mz:+.2f} (p = {pz:.4f}); "
              f"stars {our_stars} vs {ms:.2f} expected (p = {ps:.4f})")
    print()

    mz, ms, pz, ps = results["random young players"]
    verdict = "yes" if (our_z > mz and pz < ALPHA and our_stars > ms) else "no"
    if verdict == "yes":
        print(f"Answer: Yes. Judging only from their stats, our method's {TOP_N} picks are far "
              f"better for their age than random young players (p = {pz:.4f}) and include "
              f"{our_stars} future stars versus {ms:.1f} for a random pick.")
    else:
        print("Answer: No. Our method's picks are not clearly better than random young players.")
    print()
    print(json.dumps({"verdict": verdict, "picks": picks}))


if __name__ == "__main__":
    main()
