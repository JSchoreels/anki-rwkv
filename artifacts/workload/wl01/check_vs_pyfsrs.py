"""WL01 check: the vectorised FSRS-6 replay in wl01.py equals py-fsrs 6.3.4 Scheduler on real card histories,
and the vectorised fit reaches a log loss no worse than py-fsrs Optimizer (optional, --optimizer).
Usage: PYTHONPATH=<pylibs/fsrs> python check_vs_pyfsrs.py --data <dataset> --users 1 10 100 [--optimizer]
"""
import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import wl01  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--users", type=int, nargs="+", required=True)
    ap.add_argument("--cards", type=int, default=300)
    ap.add_argument("--optimizer", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import fsrs
    report = {"fsrs_version": getattr(fsrs, "__version__", "6.3.4"), "users": []}
    for user in a.users:
        u = wl01.load_user(a.data, user)
        rng = np.random.default_rng(user)
        cards = np.sort(rng.choice(u["graduated"].size, min(a.cards, u["graduated"].size), replace=False))
        us = wl01.subset(u, cards)
        w_fit, ll_fit, n_lab = wl01.fit_fsrs(us, np.arange(cards.size), seed=user)
        rec = {"user": user, "cards": int(cards.size), "rows": int(us["cid"].size)}
        for label, w in (("default", wl01.DEFAULT_W), ("fitted", w_fit)):
            S, D, Rp = wl01.replay(w, us)
            sch = fsrs.Scheduler(parameters=tuple(float(x) for x in w), learning_steps=(), relearning_steps=(),
                                 enable_fuzzing=False, maximum_interval=36500)
            base = datetime(2020, 1, 1, tzinfo=timezone.utc)
            ds, dd, dr = [], [], []
            for c in range(cards.size):
                card = fsrs.Card(card_id=c + 1)
                for i in range(us["start"][c], us["start"][c] + us["length"][c]):
                    when = base + timedelta(days=int(us["day"][i]), seconds=int(i - us["start"][c]))
                    if i > us["start"][c]:
                        dr.append(abs(sch.get_card_retrievability(card, when) - Rp[i]))
                    card, _ = sch.review_card(card, fsrs.Rating(int(us["rating"][i])), review_datetime=when)
                    ds.append(abs(card.stability - S[i]) / max(card.stability, 1e-9))
                    dd.append(abs(card.difficulty - D[i]))
            rec[label] = {"max_rel_dS": float(max(ds)), "max_dD": float(max(dd)), "max_dR": float(max(dr))}
        lab = (us["delta"] >= 1)
        S, D, Rp = wl01.replay(w_fit, us)
        y = (us["rating"][lab] > 1).astype(float)
        rec["ll_vectorised_fit"] = wl01.logloss(Rp[lab], y)
        rec["ll_default"] = wl01.logloss(wl01.replay(wl01.DEFAULT_W, us)[2][lab], y)
        if a.optimizer:
            logs = []
            base = datetime(2020, 1, 1, tzinfo=timezone.utc)
            for c in range(cards.size):
                for i in range(us["start"][c], us["start"][c] + us["length"][c]):
                    when = base + timedelta(days=int(us["day"][i]), seconds=int(i - us["start"][c]))
                    logs.append(fsrs.ReviewLog(card_id=c + 1, rating=fsrs.Rating(int(us["rating"][i])),
                                               review_datetime=when, review_duration=None))
            w_opt = np.array(fsrs.Optimizer(logs).compute_optimal_parameters())
            rec["ll_pyfsrs_optimizer"] = wl01.logloss(wl01.replay(w_opt, us)[2][lab], y)
        report["users"].append(rec)
        print(json.dumps(rec), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
