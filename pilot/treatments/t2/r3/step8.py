from step1 import load, goal_indices, pareto_front
from step7 import key, dominates

N_NEW = 200  # the last N_NEW players are replayed as incoming scouting reports


def main():
    header, rows = load()
    goals = goal_indices(header)
    ovr, age = header.index("OVR+"), header.index("Age-")
    cut = len(rows) - N_NEW

    # Shortlist = current young-talent Pareto front of the known players
    short = [key(rows[i], goals) for i in pareto_front(rows[:cut], goals)]
    print(f"Shortlist: {len(short)} players. Watching {N_NEW} incoming reports for one "
          "that beats everyone on it (better rated AND younger than all of them).\n")

    alerts = 0
    best = (0, None)
    for n in range(cut, len(rows)):
        k = key(rows[n], goals)
        beaten = sum(dominates(k, f) for f in short)
        if beaten > best[0]:
            best = (beaten, n)
        if beaten == len(short):
            alerts += 1
            print(f"ALERT row {n}: OVR {rows[n][ovr]:.0f}, age {rows[n][age]:.0f} "
                  f"beats all {len(short)} shortlisted players!")
        if not any(dominates(f, k) for f in short):
            # joins the shortlist; remove anyone it beats
            short = [f for f in short if not dominates(k, f)] + [k]

    print(f"\n{alerts} report(s) beat the entire shortlist.")
    if best[1] is not None:
        r = rows[best[1]]
        print(f"Closest: row {best[1]} (OVR {r[ovr]:.0f}, age {r[age]:.0f}) beat "
              f"{best[0]} shortlisted players at the time it arrived.")
    print(f"Shortlist size at end: {len(short)}")


if __name__ == "__main__":
    main()
