import math
import random
import statistics

from step1 import load, DATA_PATH
from step2 import (CORE, EXTRA, GK_COLS, K_RANGE, RESTARTS, SEED,
                   build_features, kmeans, silhouette, label_clusters, d2)


def fit_typer(header, rows):
    """Cluster the known players (same method as step 2) and keep what is
    needed to place a brand-new player into one of the types."""
    names, raw, z = build_features(header, rows)
    cols = list(zip(*raw))
    mu = [statistics.fmean(c) for c in cols]
    sd = [statistics.pstdev(c) or 1.0 for c in cols]

    rng = random.Random(SEED)
    best = None
    for k in K_RANGE:
        run = min((kmeans(z, k, rng) for _ in range(RESTARTS)), key=lambda t: t[2])
        sil = silhouette(z, run[0], random.Random(SEED))
        adj = sil + (0.02 if k >= 5 else 0.0)
        if best is None or adj > best[0]:
            best = (adj, k, run, sil)
    _, k, (labels, centers, _), sil = best
    cname = label_clusters(names, centers)
    counts = [labels.count(c) for c in range(k)]
    return {"names": names, "mu": mu, "sd": sd, "centers": centers,
            "cname": cname, "k": k, "sil": sil, "labels": labels,
            "counts": counts, "header": header}


def feature_vector(model, player):
    """player: dict {column name: value} or a full CSV-order row (list)."""
    if not isinstance(player, dict):
        player = {h: v for h, v in zip(model["header"], player)}
    need = CORE + EXTRA + GK_COLS
    missing = [c for c in need if c not in player]
    if missing:
        raise ValueError("Missing stats: " + ", ".join(missing))
    v = [float(player[c]) for c in CORE + EXTRA]
    v.append(statistics.fmean(float(player[c]) for c in GK_COLS))
    return v


def classify(model, player, top_traits=3):
    """Return the player's type, runner-up type, confidence and key traits."""
    v = feature_vector(model, player)
    z = [(x - m) / s for x, m, s in zip(v, model["mu"], model["sd"])]
    dists = sorted((math.sqrt(d2(z, ctr)), c) for c, ctr in enumerate(model["centers"]))
    d1, c1 = dists[0]
    d2_, c2 = dists[1]
    confidence = (d2_ - d1) / (d2_ + d1) if (d2_ + d1) else 0.0
    order = sorted(range(len(z)), key=lambda j: -z[j])
    traits = [(model["names"][j], v[j]) for j in order[:top_traits]]
    return {"type": model["cname"][c1], "cluster": c1,
            "runner_up": model["cname"][c2],
            "confidence": confidence, "distance": d1, "traits": traits}


def show(tag, res):
    tr = ", ".join(f"{n} {v:.0f}" for n, v in res["traits"])
    print(f"  {tag}: {res['type']}  (runner-up: {res['runner_up']}, "
          f"confidence {res['confidence']:.2f})")
    print(f"      standout stats: {tr}")


def main():
    header, rows = load(DATA_PATH)
    model = fit_typer(header, rows)
    print(f"Fitted {model['k']} player types on {len(rows)} players "
          f"(silhouette {model['sil']:.3f})")
    for c in sorted(range(model["k"]), key=lambda c: -model["counts"][c]):
        print(f"  - {model['cname'][c]}: {model['counts'][c]} players")

    print()
    print("=== Classifying players from the data (CSV row numbers) ===")
    rng = random.Random(3)
    sample = rng.sample(range(len(rows)), 8)
    agree = 0
    for i in sample:
        res = classify(model, rows[i])
        agree += res["cluster"] == model["labels"][i]
        show(f"Row {i + 2} (age {rows[i][header.index('Age-')]:.0f}, "
             f"OVR {rows[i][header.index('OVR+')]:.0f})", res)
    print(f"  Matches the stored grouping for {agree}/{len(sample)} sampled players")

    print()
    print("=== New players (stats typed in by the scout) ===")
    base = {c: 50 for c in CORE + EXTRA + GK_COLS}
    striker = dict(base, PAC=80, SHO=85, PAS=60, DRI=75, DEF=30, PHY=70,
                   Finishing=87, Crossing=50, Vision=60, Interceptions=25,
                   **{"Heading Accuracy": 70, "Stamina": 70},
                   **{c: 10 for c in GK_COLS})
    keeper = dict(base, PAC=45, SHO=20, PAS=40, DRI=35, DEF=25, PHY=65,
                  Finishing=10, Crossing=12, Vision=40, Interceptions=15,
                  **{"Heading Accuracy": 15, "Stamina": 40},
                  **{c: 80 for c in GK_COLS})
    stopper = dict(base, PAC=55, SHO=35, PAS=55, DRI=48, DEF=82, PHY=80,
                   Finishing=25, Crossing=40, Vision=50, Interceptions=82,
                   **{"Heading Accuracy": 78, "Stamina": 75},
                   **{c: 8 for c in GK_COLS})
    for tag, p in [("Attacker profile", striker), ("Goalkeeper profile", keeper),
                   ("Defender profile", stopper)]:
        show(tag, classify(model, p))

    print()
    print("Use classify(model, player) with a dict of stats "
          "(PAC, SHO, PAS, DRI, DEF, PHY, Heading Accuracy, Crossing, Vision, "
          "Interceptions, Finishing, Stamina, GK Diving/Handling/Kicking/"
          "Positioning/Reflexes) or a full CSV-order row.")


if __name__ == "__main__":
    main()
