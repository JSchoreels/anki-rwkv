"""SM243-GAPS (design-gaps.md). previous | wide = GPU steps (queue themselves); block <arm> <n> = inside a ticket; report = read-out."""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "sm234-read"))
import run_read as R
G = H / "gpu"; C = H / "clock-app"; T24 = "w8+lr2.16.4q8x8"; W = R.W; WNEW, WAPP = .74, .69; DUMP = H.parents[2] / "work/sm243-wide-dump"; ROWS = G / "rows-wide.jsonl"
SRC = {t: W / f"sm130/artifacts/small-model/sm130-{t}-dec2ep32k-p2/expertium/E89-F65e-F77a/master.pth" for t in ("io", "th")}
NEW = R.RS / "sm243-mix-p2" / R.END
R.S, R.G = H, G
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
mode = sys.argv[1]


def queue(purpose, args, minutes):
    with open(G / "gaps.out", "a") as f:
        rc = subprocess.call([R.PY, str(R.ROOT / "scripts/r01_queue.py"), "run", "--owner", "sm243", "--purpose", purpose, "--claim", "gpu", "--claim", "cpu-heavy", "--expected-minutes", str(minutes), "--launched-by", "detached gaps.py", "--",
            R.PY, "-B", "-X", "utf8", str(Path(__file__).resolve()), *args], cwd=R.ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    R.log(f"GAPS {' '.join(args)} exit {rc}"); return rc


def scorer(arm):
    """The reviewed previous-answer scorer in its 92-input mode, pointed at one of today's Tiny models."""
    s = (H.parent / "sm234-read/clock/score.py").read_text(encoding="utf-8")

    def sub(a, b, n=1):
        nonlocal s
        assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
    sub("arm='mix'\nassert not old\n", f"arm='{arm}'\nassert old\n")
    sub("variant='w8+lr2.16.4q6x8'", f"variant='{T24}'")
    sub("sm234-mix-p2/expertium/E89-F65e-F77a/master.pth'", "sm234-mix-p2/expertium/E89-F65e-F77a/master.pth';target=Path(r'%s')" % SRC[arm])
    i, j = s.index("assert sha(master)=="), s.index("\n", s.index("assert sha(master)==")); s = s[:i] + f"assert sha(target)=='{sha(SRC[arm])}'" + s[j:]
    i, j = s.index("rows=[json.loads(l) for l in git("), s.index("assert len(ref)==723")
    s = s[:i] + f"ref={{r['user_id']:r['benchmark'] for r in map(json.loads,open(r'{G / 'rows-pair.jsonl'}',encoding='utf8')) if r.get('label')=='{arm}/'+variant+'@e2s-query' and 'benchmark' in r}}\nown=ref\n" + s[j:]
    i, j = s.index("if old:\n master=wt"), s.index("os.environ['SM230_RUN']"); s = s[:i] + "master=target\n" + s[j:]
    sub(" if not old:\n  before=metrics", " if True:\n  before=metrics")
    sub("<=2e-6 for k in ('instant',)", "<=5e-5 for k in ('instant',)")
    sub("f'io-lo=expertium:w64:{master}'", "f'io-lo=expertium:%s:{master}'" % R.TINY)
    sub("['quant']=='q6'", "['quant']=='q8'")
    return s


if mode == "prepare" or mode == "previous":
    (C / "gpu").mkdir(parents=True, exist_ok=True); (C / "prefix.py").write_bytes((H.parent / "sm234-read/clock/prefix.py").read_bytes())
    for a in SRC: s = scorer(a); compile(s, a, "exec"); (C / f"score_{a}.py").write_text(s, encoding="utf-8", newline="\n")
    if mode == "prepare": print("prepared"); sys.exit(0)
    for a in SRC:
        if queue(f"Tiny pair used by the app at the previous answer: {a} (SM243-GAPS)", ["block", a], 65): sys.exit(1)
elif mode == "block":
    a = sys.argv[2]; t0 = time.time(); g = C / "gpu"
    for b in range(23):
        if (g / f"{a}-{b}-passed.json").exists(): continue
        if (H / "STOP").exists() or time.time() - t0 > 100 * 60: sys.exit("stop file or budget")
        for x in ("users.json", "raw.jsonl"): (g / f"{a}-{b}-{x}").unlink(missing_ok=True)
        rc = subprocess.call([R.PY, "-B", "-X", "utf8", str(C / f"score_{a}.py"), "sweep", str(b), "prior"], cwd=R.ROOT)
        if rc: sys.exit(rc)
elif mode == "wide":
    DUMP.mkdir(parents=True, exist_ok=True); R.DUMP = DUMP; R.CAP_MIN = R.used() + 75; call = subprocess.call; import torch
    w = torch.load(NEW, map_location="cpu", weights_only=True); w["features2card.0.weight"][:, [22, 24, 25, 26, 27, 28, 29]] = 0; torch.save(w, G / "new-masked.pth")

    def patched(cmd, **kw):
        cmd = list(cmd); cmd[cmd.index("--pool") + 1] = "1500"; cmd[cmd.index("--owner") + 1] = "sm243"; cmd[cmd.index("--purpose") + 1] = f"New Tiny pair on the larger set: {tag} (SM243-GAPS)"
        if tag != "new": kw["env"] = {a: b for a, b in kw["env"].items() if a != "SM179_INPUTS"}
        return call(cmd, **kw)
    R.subprocess.call = patched
    for tag, p in (("new", G / "new-masked.pth"), *SRC.items()):
        R.MODELS[tag] = (R.TINY, p); key = f"{tag}/{T24}@e2s-query"
        for cap in (0.8, 0.92, 0.92):
            n = len(R.load(ROWS).get(key, {}))
            if n >= 761: break
            R.score(tag, T24, R.Path(H.parent / "sm234-read/users-decisive.json"), ROWS, 22 if n == 0 else 3, cap)
        R.log(f"GAPS wide {key}: {len(R.load(ROWS).get(key, {}))} of 761 users")
elif mode == "report":
    logit = lambda p: np.log((p := np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)) / (1 - p)); bins = lambda p, y: np.bincount(np.minimum((p * 10).astype(int), 9), p - y, 10)

    def pair(y, new, io, th):
        o = [len(y)]; B = []
        for a, w in ((new, WNEW), (io, WAPP)): m = w * logit(a) + (1 - w) * logit(th); o.append((np.logaddexp(0, m) - y * m).sum()); B.append(bins(1 / (1 + np.exp(-m)), y))
        return o, B

    def show(name, X):
        a = np.array([x[0] for x in X], float); idx = np.random.default_rng(0).integers(0, len(a), (10000, len(a))); d = 100 * (a[idx, 1].sum(1) / a[idx, 2].sum(1) - 1); e = abs(sum(np.array(x[1]) for x in X)).sum(1) / a[:, 0].sum()
        r = dict(users=len(a), change=[round(float(v), 4) for v in (100 * (a[:, 1].sum() / a[:, 2].sum() - 1), *np.percentile(d, [2.5, 97.5]))], better=int((a[:, 1] < a[:, 2]).sum()), ece_new_app=e.round(6).tolist()); print(name, r); return r
    res = {}; X = {"previous": [], "controlled": []}
    for i in range(723):
        n, io, th = np.load(H / f"score/{i:04d}-SM243-MIX.npz"), np.load(C / f"gpu/io-{i}.npz"), np.load(C / f"gpu/th-{i}.npz")
        y = (n["grades"] > 1).astype(float); assert all(np.array_equal(z["keys"], n["keys"]) and np.array_equal(z["y"], y) for z in (io, th))
        for c, k in (("previous", "boundary"), ("controlled", "live")): X[c].append(pair(y, n[c], io[k], th[k]))
    for c in X: res[c] = show(c, X[c])
    if ROWS.exists():
        rows = R.load(ROWS); us = sorted(set.intersection(*(set(rows[f"{t}/{T24}@e2s-query"]) for t in ("new", "io", "th")))); assert len(us) == 761; Y = []
        for u in us:
            z = [np.load(DUMP / f"{u}_{t}_{T24}@e2s-query.npz") for t in ("new", "io", "th")]; assert all(np.array_equal(q["review_th"], z[0]["review_th"]) and np.array_equal(q["y"], z[0]["y"]) for q in z); Y.append(pair(z[0]["y"], *(q["p_instant"] for q in z)))
        res["wide"] = show("wide", Y); w = res["wide"]; res["passed_wide"] = w["change"][0] <= -.05 and w["change"][2] < 0 and w["ece_new_app"][0] - w["ece_new_app"][1] <= 5e-4
    p = res["previous"]["change"]; res["passed_previous"] = p[0] <= 0 and p[2] <= .02; print({k: v for k, v in res.items() if k.startswith("passed")}); (G / "readout-gaps.json").write_text(json.dumps(res, indent=1))
