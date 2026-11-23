from step1 import load, pareto_front


def beats(p, q):
    """p dominates q: at least as good on OVR and Age, strictly better on one."""
    return (p["OVR+"] >= q["OVR+"] and p["Age-"] <= q["Age-"]
            and (p["OVR+"] > q["OVR+"] or p["Age-"] < q["Age-"]))


def check(p, shortlist):
    """Return (beats everyone?, number of shortlist players beaten)."""
    n = sum(beats(p, q) for q in shortlist)
    return n == len(shortlist), n


if __name__ == "__main__":
    data = load()
    ref, incoming = data[:900], data[900:920]
    incoming.append({**data[0], "OVR+": 95, "Age-": 16})  # hypothetical standout
    shortlist = pareto_front(ref)  # the scout's shortlist: best OVR/age frontier
    print(f"Shortlist: {len(shortlist)} players "
          f"(best OVR {max(r['OVR+'] for r in shortlist):.0f}, "
          f"youngest {min(r['Age-'] for r in shortlist):.0f})\n")
    alerts = 0
    for i, p in enumerate(incoming, 1):
        top, n = check(p, shortlist)
        alerts += top
        print(f"Report {i:2d}: OVR {p['OVR+']:.0f} Age {p['Age-']:.0f} "
              f"beats {n}/{len(shortlist)} on shortlist"
              + (" -> ALERT: beats everyone on your shortlist!" if top else ""))
        shortlist = pareto_front(shortlist + [p])  # shortlist updates as reports arrive
    print(f"\n{alerts} alert(s) out of {len(incoming)} reports.")
