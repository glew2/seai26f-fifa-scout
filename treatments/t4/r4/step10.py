"""Step 10: does our scouting method beat picking players at random? (at most 50 labels in total)"""
import json
import numpy as np
from oracle import spent
from step1 import load, get_labels, score, scout

N_RANDOM = 10  # labels spent on a random control group; the scouting method gets the other 40

if __name__ == "__main__":
    header, X, goals = load()
    rng = np.random.default_rng(0)

    # Control group: what the scout gets by picking 10 players at random.
    rand_rows = [int(r) for r in rng.choice(len(X), N_RANDOM, replace=False)]
    known = get_labels(rand_rows, {})

    # Our method (step 1) with the remaining budget. Re-asking a random row is free.
    picks = [int(r) for r, *_ in scout(X)]
    known = get_labels(picks, known)  # already labelled, so free; gives us their labels here

    # Score both groups on one shared scale (high OVR+, low Age-).
    y_m = np.array([[known[r]["OVR+"], known[r]["Age-"]] for r in picks])
    y_r = np.array([[known[r]["OVR+"], known[r]["Age-"]] for r in rand_rows])
    ref = np.vstack([y_m, y_r]).T
    s_m, s_r = score(y_m[:, 0], y_m[:, 1], ref), score(y_r[:, 0], y_r[:, 1], ref)

    # One-sided permutation test: are the method's picks better than random picks?
    diff = s_m.mean() - s_r.mean()
    allv = np.concatenate([s_m, s_r])
    perm = np.array([(p[:len(s_m)].mean() - p[len(s_m):].mean())
                     for p in (rng.permutation(allv) for _ in range(10000))])
    p = (np.sum(perm >= diff) + 1) / (len(perm) + 1)

    print(f"Labels used: {spent()} ({N_RANDOM} random control, rest by the scouting method)")
    print(f"Method's 10 picks:  mean OVR {y_m[:, 0].mean():5.1f}  mean Age {y_m[:, 1].mean():4.1f}  "
          f"mean score {s_m.mean():+.2f}")
    print(f"10 random players:  mean OVR {y_r[:, 0].mean():5.1f}  mean Age {y_r[:, 1].mean():4.1f}  "
          f"mean score {s_r.mean():+.2f}")
    print(f"Score advantage {diff:+.2f}, one-sided permutation p = {p:.4f}")
    verdict = "yes" if diff > 0 and p < 0.05 else "no"
    print("Answer:", "Yes, our method picks clearly better young players than random picking."
          if verdict == "yes" else "No clear evidence that our method beats random picking.")
    print(json.dumps({"verdict": verdict, "picks": picks}))
