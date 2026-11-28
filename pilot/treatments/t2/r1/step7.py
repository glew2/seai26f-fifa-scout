from step1 import load, pareto_front, unusual_young
from step2 import player_types
from step4 import classify, describe


def review(p, ref, cs):
    """Judge one incoming player against everyone seen so far."""
    pool = ref + [p]
    hit = next((z for z, r in unusual_young(pool) if r is p), None)
    on_front = any(r is p for r in pareto_front(pool))
    j, _ = classify(p, ref, cs)
    reasons = []
    if hit is not None:
        reasons.append(f"rating far above age norm (z={hit:.2f})")
    if on_front:
        reasons.append("on the best OVR/age frontier")
    return bool(reasons), reasons, j


if __name__ == "__main__":
    data = load()
    ref, incoming = data[:900], data[900:915]
    # a hypothetical standout young player
    incoming.append({**data[0], "OVR+": 88, "Age-": 18})
    _, cs = player_types(ref)
    print(f"Reference pool: {len(ref)} players; streaming {len(incoming)} new reports\n")
    flagged = 0
    for i, p in enumerate(incoming, 1):
        ok, why, j = review(p, ref, cs)
        flagged += ok
        verdict = "LOOK CLOSER" if ok else "pass"
        print(f"Report {i:2d}: OVR {p['OVR+']:.0f} Age {p['Age-']:.0f} "
              f"Type {j} (high {describe(cs[j])}) -> {verdict}"
              + (f": {'; '.join(why)}" if ok else ""))
        ref.append(p)  # the pool grows as reports arrive
    print(f"\n{flagged} of {len(incoming)} players flagged for a closer look.")
