"""Step 4: Flag promising players as scouting reports arrive, one at a time.

Approach:
  1. Learn from the 1,000 known players (fifa1000.csv):
       a. The usual OVR for each age (quadratic fit, as in step 1).
       b. A stats-based OVR estimate (ridge regression on every other
          column), used to fill in or sanity-check the OVR on a report.
       c. A bar for "unusually good": the 90th percentile of the age-adjusted
          surprise z-score among young players (age <= 23).
  2. Read stream_reports.csv one row at a time, in file order. For each
     report, decide right away using only fifa1000.csv and the earlier reports:
       - Missing or out-of-range OVR is replaced by the stats-based estimate.
         An OVR far from that estimate is treated as a likely typo and
         replaced too.
       - A report with no usable age cannot be judged on youth, so it
         is not flagged.
       - An exact repeat of an earlier report is not flagged a second time.
       - Flag the player if he is young (age <= 23) and his surprise
         z-score clears the bar.
       - After deciding, valid reports are added to the age curve so it
         keeps up with the incoming data. The bar stays fixed so earlier
         and later reports are judged by the same standard.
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
STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
TARGET = "OVR+"
AGE = "Age-"
YOUNG_MAX_AGE = 23
BAR_PERCENTILE = 90
SEED = 0
OVR_RANGE = (30, 99)
AGE_RANGE = (14, 45)


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        v = float(x)
    except ValueError:
        return np.nan
    return v if np.isfinite(v) else np.nan


def read_header_and_rows(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        for r in reader:
            if r and any(c.strip() for c in r):
                yield header, r


def load(path):
    rows, header = [], None
    for header, r in read_header_and_rows(path):
        vals = [to_float(x) for x in r] + [np.nan] * max(0, len(header) - len(r))
        rows.append(vals[:len(header)])
    return header, np.array(rows, dtype=float)


def fit_age_curve(age, ovr):
    coefs = np.polyfit(age, ovr, deg=2)
    resid = ovr - np.polyval(coefs, age)
    sd = resid.std() or 1.0
    return coefs, sd


def main():
    header, ref = load(DATA)
    col = {h: i for i, h in enumerate(header)}
    feats = [h for h in header if h != TARGET]

    ok = ~np.isnan(ref[:, col[TARGET]])
    X = ref[ok][:, [col[h] for h in feats]]
    y = ref[ok, col[TARGET]]

    # Stats-based OVR estimate.
    model = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                          RidgeCV(alphas=np.logspace(-3, 3, 25)))
    oof = cross_val_predict(model, X, y, cv=KFold(5, shuffle=True, random_state=SEED))
    mae = float(np.mean(np.abs(oof - y)))
    model.fit(X, y)
    typo_gap = max(8.0, 5 * mae)

    # Age curve and the bar for "unusually good young player".
    ref_age = ref[ok, col[AGE]]
    good = ~np.isnan(ref_age)
    curve_age = list(ref_age[good])
    curve_ovr = list(y[good])
    coefs, sd = fit_age_curve(np.array(curve_age), np.array(curve_ovr))
    z_ref = (y[good] - np.polyval(coefs, ref_age[good])) / sd
    young_ref = ref_age[good] <= YOUNG_MAX_AGE
    bar = float(np.percentile(z_ref[young_ref], BAR_PERCENTILE))

    print(f"Loaded {X.shape[0]} reference players from {DATA}")
    print(f"Stats-based OVR estimate: ridge, cross-validated MAE {mae:.2f} OVR points")
    print(f"Flag rule: age <= {YOUNG_MAX_AGE} and age-adjusted surprise z >= {bar:.2f} "
          f"(top {100 - BAR_PERCENTILE}% of young reference players)")
    print()
    print(f"Processing reports from {STREAM} one at a time:")
    print(f"{'row':>5} {'age':>5} {'OVR':>6} {'used':>6} {'expected':>8} {'z':>6}  decision")

    flagged = []
    seen = set()
    n = 0
    s_col = None
    for s_header, raw in read_header_and_rows(STREAM):
        if s_col is None:
            s_col = {h: i for i, h in enumerate(s_header)}
        i = n
        n += 1
        vals = [to_float(x) for x in raw]

        def get(h):
            j = s_col.get(h)
            return vals[j] if j is not None and j < len(vals) else np.nan

        feat_vec = np.array([[get(h) for h in feats]])
        ovr_raw = get(TARGET)
        age = get(AGE)
        note = ""

        key = tuple(round(v, 4) if not np.isnan(v) else None for v in vals)
        if key in seen:
            print(f"{i:>5} {'':>5} {'':>6} {'':>6} {'':>8} {'':>6}  skip (repeat of earlier report)")
            continue
        seen.add(key)

        est = float(model.predict(feat_vec)[0])
        ovr = ovr_raw
        if np.isnan(ovr) or not (OVR_RANGE[0] <= ovr <= OVR_RANGE[1]):
            ovr, note = est, "OVR estimated from stats"
        elif abs(ovr - est) > typo_gap:
            ovr, note = est, f"OVR {ovr_raw:.0f} looks wrong, used stats estimate"

        if np.isnan(age) or not (AGE_RANGE[0] <= age <= AGE_RANGE[1]):
            print(f"{i:>5} {'?':>5} {ovr_raw:>6.0f} {ovr:>6.1f} {'':>8} {'':>6}  no (age unknown)")
            continue

        expected = float(np.polyval(coefs, age))
        z = (ovr - expected) / sd
        flag = age <= YOUNG_MAX_AGE and z >= bar
        if flag:
            flagged.append(i)
        decision = "FLAG" if flag else "no"
        if note:
            decision += f" ({note})"
        shown_raw = f"{ovr_raw:.0f}" if not np.isnan(ovr_raw) else "?"
        print(f"{i:>5} {age:>5.0f} {shown_raw:>6} {ovr:>6.1f} {expected:>8.1f} {z:>6.2f}  {decision}")

        # Learn from the report after deciding (only trustworthy ones).
        if not note:
            curve_age.append(age)
            curve_ovr.append(ovr)
            coefs, sd = fit_age_curve(np.array(curve_age), np.array(curve_ovr))

    print()
    print(f"Reports processed: {n}, flagged for a closer look: {len(flagged)}")
    print(f"Flagged rows: {flagged}")
    print()
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
