"""Step 4: "As new scouting reports come in one at a time, tell me right away
if each player is worth a closer look".

How each report is judged (online, one at a time, in file order):
  * Reference pool = the 1,000 players in fifa1000.csv plus every valid report
    already seen. Nothing from later reports is ever used.
  * The age curve from step 1 is refit on the current pool before every decision:
    OVR ~ quadratic(Age), least squares. A report's "surprise" is
    z = (OVR - expected OVR for his age) / residual sd of the pool.
  * A report is flagged as worth a closer look if ANY of these holds:
      (a) Young prospect: age <= youth cut-off and z >= 1.0.
          The cut-off is age 23, or the youngest 25% of the pool if that is stricter.
      (b) Exceptional for his age (any age): z >= 2.0.
      (c) Elite right now: OVR at or above the pool's 99th percentile.
  * Messy reports:
      - Missing or impossible OVR (not in 1..99): it is estimated from the other
        stats with a ridge model trained on fifa1000.csv only. Estimated players
        are judged on the estimate, but are NOT added to the reference pool.
      - Missing or impossible age (not in 14..50): rules (a) and (b) cannot be
        applied, so only rule (c) is used.
      - Other missing stat cells are filled with fifa1000 medians (used only
        for the OVR estimate).
"""
import csv
import json
import os
import time

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
STREAM_PATH = os.path.join("..", "..", "..", "data", "stream_reports.csv")
YOUNG_MAX_AGE = 23
Z_YOUNG = 1.0
Z_ANY = 2.0
ELITE_PCT = 99


def to_float(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or not any(c.strip() for c in r):
                continue
            vals = [to_float(v.strip()) for v in r[:len(header)]]
            vals += [np.nan] * (len(header) - len(vals))
            rows.append(vals)
    return header, np.array(rows, dtype=float).reshape(-1, len(header))


def main():
    t0 = time.time()
    header, D = load(DATA_PATH)
    col = {n: i for i, n in enumerate(header)}
    feats = [n for n in header if n != "OVR+"]

    ovr_all = D[:, col["OVR+"]]
    age_all = D[:, col["Age-"]]
    ok = ~np.isnan(ovr_all) & ~np.isnan(age_all)
    pool_ovr = list(ovr_all[ok])
    pool_age = list(age_all[ok])

    # OVR estimator for reports with a missing or impossible rating (fifa1000 only).
    Xb = D[:, [col[n] for n in feats]]
    med = np.nanmedian(Xb, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xb = np.where(np.isnan(Xb), med, Xb)
    yb = ovr_all
    tr = ~np.isnan(yb)
    est = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
    est.fit(Xb[tr], yb[tr])
    ovr_lo, ovr_hi = np.nanmin(yb), np.nanmax(yb)

    shead, S = load(STREAM_PATH)
    scol = {n: i for i, n in enumerate(shead)}

    def cell(row, name):
        return row[scol[name]] if name in scol else np.nan

    print(f"Reference: {len(pool_ovr)} players from {DATA_PATH}")
    print(f"Stream: {len(S)} reports from {STREAM_PATH}, judged one at a time")
    print(f"Rules: young (age <= cut) & z >= {Z_YOUNG}  |  z >= {Z_ANY}  |  "
          f"OVR >= pool p{ELITE_PCT}")
    print()
    print(f"{'row':>4} {'age':>4} {'OVR':>6} {'expOVR':>7} {'z':>6} {'ageCut':>6} "
          f"{'elite':>5}  decision")

    flagged = []
    counts = {"young": 0, "z": 0, "elite": 0, "estimated": 0, "no_age": 0}
    for i, row in enumerate(S):
        po = np.array(pool_ovr)
        pa = np.array(pool_age)
        coefs = np.polyfit(pa, po, deg=2)
        sd = (po - np.polyval(coefs, pa)).std(ddof=1) or 1.0
        age_cut = min(YOUNG_MAX_AGE, np.percentile(pa, 25))
        elite_cut = np.percentile(po, ELITE_PCT)

        ovr = cell(row, "OVR+")
        age = cell(row, "Age-")
        estimated = False
        if np.isnan(ovr) or not (1 <= ovr <= 99):
            x = np.array([cell(row, n) for n in feats])
            x = np.where(np.isnan(x), med, x)
            ovr = float(np.clip(est.predict(x[None, :])[0], ovr_lo, ovr_hi))
            estimated = True
            counts["estimated"] += 1
        age_ok = not np.isnan(age) and 14 <= age <= 50
        if not age_ok:
            counts["no_age"] += 1

        reasons = []
        z = np.nan
        exp = np.nan
        if age_ok:
            exp = float(np.polyval(coefs, age))
            z = (ovr - exp) / sd
            if age <= age_cut and z >= Z_YOUNG:
                reasons.append("young prospect")
                counts["young"] += 1
            if z >= Z_ANY:
                reasons.append("exceptional for age")
                counts["z"] += 1
        if ovr >= elite_cut:
            reasons.append("elite rating")
            counts["elite"] += 1

        if reasons:
            flagged.append(i)
        decision = ("LOOK: " + ", ".join(reasons)) if reasons else "pass"
        if estimated:
            decision += " [OVR estimated]"
        if not age_ok:
            decision += " [age unusable]"
        age_s = f"{age:>4.0f}" if age_ok else "   ?"
        exp_s = f"{exp:>7.1f}" if age_ok else "      -"
        z_s = f"{z:>6.2f}" if age_ok else "     -"
        print(f"{i:>4} {age_s} {ovr:>6.1f} {exp_s} {z_s} {age_cut:>6g} {elite_cut:>5.0f}  {decision}")

        # Learn from this report (only if its rating and age are real).
        if not estimated and age_ok:
            pool_ovr.append(ovr)
            pool_age.append(age)

    print()
    print(f"Flagged {len(flagged)} of {len(S)} reports "
          f"(young prospect: {counts['young']}, exceptional for age: {counts['z']}, "
          f"elite: {counts['elite']}; OVR estimated: {counts['estimated']}, "
          f"age unusable: {counts['no_age']})")
    print(f"(done in {time.time() - t0:.1f}s)")
    print()
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
