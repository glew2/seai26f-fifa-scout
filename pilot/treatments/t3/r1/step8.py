import csv
import numpy as np

PATH = "../../../data/fifa1000.csv"
YOUNG_AGE, TOP_N, N_REF = 23, 10, 800

with open(PATH, newline="") as f:
    header = next(csv.reader(f))
X = np.genfromtxt(PATH, delimiter=",", skip_header=1)
iO, iA = header.index("OVR+"), header.index("Age-")


class Watcher:
    """Shortlist = top young players by age-adjusted OVR (step 1 idea). Each new report is checked instantly.
    'Beats everyone' two ways:
      DOMINATES: at least as good AND at least as young as every shortlisted player, strictly better vs each one.
      OUTRATES:  higher age-adjusted OVR than every shortlisted player (a fairer view when ages differ)."""

    def __init__(self, ref):
        o, a = ref[:, iO], ref[:, iA]
        self.lo, self.hi = a.min(), a.max()
        self.coef = np.polyfit(a, o, 2)
        young = np.where(a <= YOUNG_AGE)[0]
        r = self.resid(o, a)
        top = young[np.argsort(-r[young])[:TOP_N]]
        self.so, self.sa, self.sr = o[top], a[top], r[top]

    def resid(self, o, a):
        return o - np.polyval(self.coef, np.clip(a, self.lo, self.hi))

    def check(self, row):
        o, a = row[iO], row[iA]
        dom = bool(np.all((o >= self.so) & (a <= self.sa) & ((o > self.so) | (a < self.sa))))
        out = bool(self.resid(o, a) > self.sr.max())
        beaten = int(np.sum(((o >= self.so) & (a <= self.sa)) | (self.resid(o, a) > self.sr)))
        return dom, out, beaten


if __name__ == "__main__":
    w = Watcher(X[:N_REF])
    print(f"Shortlist ({TOP_N}): " + ", ".join(f"OVR {o:.0f}/age {a:.0f}" for o, a in zip(w.so, w.sa)))
    stream, alerts = X[N_REF:], 0
    for n, row in enumerate(stream, start=N_REF):
        dom, out, _ = w.check(row)
        if dom or out:
            alerts += 1
            print(f"report {n}: ALERT - OVR {row[iO]:.0f}, age {row[iA]:.0f}: "
                  + ("beats everyone outright (better and younger)" if dom
                     else "highest age-adjusted rating of anyone on the shortlist"))
    print(f"\n{len(stream)} reports screened one by one, {alerts} alerts")

    # Demo that the alert fires: a made-up report better and younger than the whole shortlist.
    fake = X[0].copy()
    fake[iO], fake[iA] = w.so.max() + 1, w.sa.min() - 1
    dom, out, _ = w.check(fake)
    print(f"synthetic star (OVR {fake[iO]:.0f}, age {fake[iA]:.0f}): dominates={dom}, outrates={out}")
    assert dom and out
    dom, out, _ = w.check(X[0])
    print(f"sample report 0: dominates={dom}, outrates={out}")
