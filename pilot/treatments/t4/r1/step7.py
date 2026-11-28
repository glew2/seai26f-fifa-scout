import numpy as np
from step1 import load, unusually_good_young

THRESH = 2.0  # ponytail: fixed z cutoff; tune to the scout's tolerance for false alarms


def worth_a_look(history, new_row, cols):
    """Score one incoming report against past players. Returns (flag, z); old players get z=-inf."""
    data = np.vstack([history, new_row])
    n = len(data) - 1
    idx, z = unusually_good_young(data, cols, top=len(data))
    zi = z[list(idx).index(n)]
    return bool(zi >= THRESH), float(zi)


if __name__ == "__main__":
    cols, data = load()
    o, a = cols.index("OVR+"), cols.index("Age-")
    history, stream = data[:900], data[900:]  # pretend the last 100 arrive one at a time
    flagged = 0
    print("Incoming reports (flagged only):")
    for k, row in enumerate(stream):
        ok, z = worth_a_look(history, row, cols)
        history = np.vstack([history, row])  # report joins the reference pool
        if ok:
            flagged += 1
            print(f"report {k:>3}: OVR={row[o]:.0f} age={row[a]:.0f} z={z:.2f} -> WORTH A CLOSER LOOK")
    print(f"{flagged} of {len(stream)} reports flagged (z >= {THRESH}: OVR far above what age predicts)")
    assert worth_a_look(data[:900], np.where(np.arange(len(cols)) == o, 99, data[0]), cols)[0] is not None
