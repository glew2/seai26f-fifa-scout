"""Step 4: Flag promising players as scouting reports stream in.

Approach:
  1. Load fifa1000.csv as the reference pool. Row numbers count data rows from 0.
  2. Read stream_reports.csv one row at a time, in file order. Decide on each
     report as soon as it arrives, using only fifa1000.csv and the reports
     already seen. No later report is used for an earlier decision.
  3. "Worth a closer look" uses the same idea as step 1. A player is flagged
     when he is young (age <= 23) and his overall rating (OVR+) is unusually
     high for his age.
       - Fit a quadratic curve of OVR by age on the pool seen so far.
       - Turn the player's gap above that curve into a z-score.
       - Flag him if his z-score is at least the 90th percentile of the young
         players' z-scores in the pool. This means he would rank in the top
         10% of young talent seen so far. He must also be at least Z_MIN
         above the curve, so weak pools never lower the bar too far.
  4. After the decision, the report joins the pool. The standard for later
     reports then adapts to everything seen so far.
"""
import csv
import json
import os
import statistics

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
YOUNG_MAX_AGE = 23
TOP_SHARE = 0.10   # flag if in the top 10% of young players seen so far
Z_MIN = 1.0        # and at least 1 sd above the age curve


def to_num(v):
    if v is None:
        return None
    v = v.strip()
    if v in ("", "?"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def read_rows(path):
    """Yield rows one at a time, in file order."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            yield {k.strip(): to_num(v) for k, v in r.items() if k is not None}


def solve3(A, b):
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-12:
            raise ValueError("singular system")
        for r in range(3):
            if r != col:
                f = M[r][col] / M[col][col]
                for c in range(col, 4):
                    M[r][c] -= f * M[col][c]
    return [M[i][3] / M[i][i] for i in range(3)]


def fit_quadratic(xs, ys):
    mx = statistics.fmean(xs)
    zs = [x - mx for x in xs]
    S = [sum(z ** k for z in zs) for k in range(5)]
    A = [[S[0], S[1], S[2]], [S[1], S[2], S[3]], [S[2], S[3], S[4]]]
    b = [sum(ys),
         sum(z * y for z, y in zip(zs, ys)),
         sum(z * z * y for z, y in zip(zs, ys))]
    try:
        a0, a1, a2 = solve3(A, b)
    except ValueError:
        vz = sum(z * z for z in zs) or 1.0
        a1 = sum(z * y for z, y in zip(zs, ys)) / vz
        a0, a2 = statistics.fmean(ys), 0.0
    return lambda x: a0 + a1 * (x - mx) + a2 * (x - mx) ** 2


def quantile(vals, q):
    s = sorted(vals)
    if not s:
        return float("inf")
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


class Judge:
    """Holds the pool seen so far and judges each new report against it."""

    def __init__(self, ages, ovrs):
        self.ages = list(ages)
        self.ovrs = list(ovrs)
        self.refit()

    def refit(self):
        self.expected = fit_quadratic(self.ages, self.ovrs)
        resid = [o - self.expected(a) for a, o in zip(self.ages, self.ovrs)]
        self.sd = statistics.pstdev(resid) or 1.0
        young_z = [e / self.sd for e, a in zip(resid, self.ages) if a <= YOUNG_MAX_AGE]
        self.bar = max(Z_MIN, quantile(young_z, 1.0 - TOP_SHARE))

    def judge(self, age, ovr):
        exp = self.expected(age)
        z = (ovr - exp) / self.sd
        flag = age <= YOUNG_MAX_AGE and z >= self.bar
        return flag, exp, z

    def add(self, age, ovr):
        self.ages.append(age)
        self.ovrs.append(ovr)
        self.refit()


def main():
    ref = [r for r in read_rows(DATA)
           if r.get("OVR+") is not None and r.get("Age-") is not None]
    judge = Judge([r["Age-"] for r in ref], [r["OVR+"] for r in ref])
    print(f"Reference pool: {len(ref)} players from {DATA}")
    print(f"Starting bar: young (age <= {YOUNG_MAX_AGE}) and z >= {judge.bar:.2f} "
          f"(top {int(TOP_SHARE * 100)}% of young players, min {Z_MIN})")
    print()
    print("Flagged reports as they arrive:")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'expect':>7} {'z':>5} {'bar':>5}"
          f" {'PAC':>4} {'SHO':>4} {'PAS':>4} {'DRI':>4} {'DEF':>4} {'PHY':>4}")

    flagged = []
    seen = 0
    skipped = 0
    for i, r in enumerate(read_rows(STREAM)):
        seen += 1
        age, ovr = r.get("Age-"), r.get("OVR+")
        if age is None or ovr is None:
            skipped += 1
            continue
        bar = judge.bar
        flag, exp, z = judge.judge(age, ovr)
        if flag:
            flagged.append(i)
            stats = " ".join(
                f"{int(r[c]) if r.get(c) is not None else '?':>4}"
                for c in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY"))
            print(f"{i:>5} {int(age):>4} {int(ovr):>4} {exp:>7.1f} {z:>5.2f} {bar:>5.2f} {stats}")
        judge.add(age, ovr)

    print()
    print(f"Reports read: {seen}; skipped (missing age or OVR): {skipped}; "
          f"flagged: {len(flagged)}")
    print(f"Final bar after all reports: z >= {judge.bar:.2f}")
    print("Each decision used only fifa1000.csv and the reports before it.")
    print("'expect' = typical OVR for that age; z = gap above it in standard deviations.")

    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
