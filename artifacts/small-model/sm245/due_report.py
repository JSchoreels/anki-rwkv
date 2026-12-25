"""Compare each new model with the one it replaces on the due-count check: worst moment and mean change per history. Aggregates only."""
import glob, json, sys
import numpy as np
R = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/h*.json"))]; print(len(R), "histories")
W = ("idle_recall", "idle_due", "answer_recall", "answer_due", "timed_batch_recall", "timed_batch_due", "grade_now_batch_recall", "grade_now_batch_due")
for new, old in (("sm242io", "sm113"), ("sm243io", "sm130io")):
    print(f"== {new} against {old}")
    for w in W:
        a, b = (np.array([r["models"][m]["summary"][w] for r in R]) for m in (new, old)); d = a - b; q = np.random.default_rng(0).integers(0, len(R), (10000, len(R)))
        print(f"  {w:24} median {np.median(a):6.2f} vs {np.median(b):6.2f} | mean {a.mean():6.2f} vs {b.mean():6.2f}, difference {d.mean():+.2f} [{np.percentile(d[q].mean(1), 2.5):+.2f}, {np.percentile(d[q].mean(1), 97.5):+.2f}] | higher in {(d > 0).sum()}/{len(R)} | worst {a.max():.2f} vs {b.max():.2f}")
    for m in (new, old): print(f"  {m}: over a limit in", {k: sum(k in r["models"][m]["failed"] for r in R) for k in W[:4]})
