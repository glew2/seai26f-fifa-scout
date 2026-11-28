"""Step 5: why are the low-rated players low-rated? Blame the stats that pull their OVR+ down (<= 50 labels)."""
import json
import numpy as np
from sklearn.linear_model import RidgeCV
from oracle import label, spent
from step1 import load, BUDGET
from step2 import pick_diverse

LOW = 1 / 3  # "low-rated" = bottom third of labelled OVR+

if __name__ == "__main__":
    _, names, X = load()
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    idx = pick_diverse(Z, BUDGET)
    y = np.array([label(i)["OVR+"] for i in idx])
    print(f"Loaded {len(X)} players; labels bought: {spent()}")

    # Model OVR+ from the free stats, then ask: which stats cost the low-rated players the most points?
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Z[idx], y)
    low = y <= np.quantile(y, LOW)
    gap = Z[idx][low].mean(0) - Z[idx].mean(0)  # how far low-rated players sit from typical, in SDs
    blame = ridge.coef_ * gap                    # OVR+ points lost through each stat (negative = to blame)
    print(f"Low-rated: OVR+ <= {np.quantile(y, LOW):.1f} (n={low.sum()}), "
          f"mean OVR {y[low].mean():.1f} vs {y.mean():.1f} overall")

    order = np.argsort(blame)
    print("Stats most to blame (OVR+ points lost, gap in SDs vs typical player):")
    for j in order[:8]:
        print(f"  {names[j]:20s} {blame[j]:6.2f} pts   gap {gap[j]:+.2f} SD")
    top3 = [names[j] for j in order[:3]]
    print("Answer: low-rated players are held back mostly by weak " + ", ".join(top3) + ".")
    print(json.dumps({"stats": top3}))
