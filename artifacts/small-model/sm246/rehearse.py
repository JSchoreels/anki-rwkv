"""CPU rehearsal: evaluator and report on the smallest users, with stand-in models for the trained arms. SM246_OUT must point to a scratch folder."""
import os, sys, shutil
assert "smoke" in os.environ["SM246_OUT"]; sys.argv = ["evaluate.py", "app", "--cpu"]
import evaluate as E
full = E.users; pub, don = [[x for x in full() if x[0] == p and 300 < x[3] < top][:n] for p, n, top in (("public", 11, 5600), ("donated", 26, 2600))] if __name__ == "__main__" else ((), ())
E.users = lambda: list(pub) + list(don)
if __name__ == "__main__":
    allu = full(); print({p: (sum(x[0] == p for x in allu), sum(x[3] for x in allu if x[0] == p)) for p in ("public", "donated")}, "rehearsal users", len(pub), len(don))
    for s, a, b in (("app", None, None), ("s2025", "tiny-app", "tiny-new"), ("s2026", "tiny-new", "small-new")):
        if a: E.MODELS[s] = {"public" + s[1:]: E.MODELS["app"][a], "donated" + s[1:]: E.MODELS["app"][b]}
        sys.argv[1] = s; E.main()
