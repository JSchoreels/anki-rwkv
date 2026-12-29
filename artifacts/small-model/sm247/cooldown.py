"""SM247 long cooldown: the release recipe (two passes, 32,768-review stretches, one lane, Muon, learning rate 7e-4 to 0 as one_minus_sin over both passes) on the donations, WITHOUT a teacher.
  cooldown.py windows                 donors whose batches would hold no usable review at this window size -> LOCAL/trims32k.json
  cooldown.py dry <size> <epoch>      write the first folder in a scratch place and compare it with the release recipe
  cooldown.py run <size> <epoch>      both passes from that epoch, then the stopping, test and public scores. Only after Jonathan's go. Resumable; stop between tickets: gpu/STOP-COOL"""
import copy, json, random, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
S = Path(__file__).resolve().parent; REL = Path("C:/Users/jonat/workspace/wt/sm130/artifacts/small-model/sm130-th-dec2ep32k-p1"); DROP = ("distillation",)


def load(size):
    src = (S / "chain.py").read_text(encoding="utf-8"); src = src[:src.index('log("start")')].replace('(G / "STOP").exists()', '(G / "STOP-COOL").exists()'); a, sys.argv = sys.argv, ["chain.py", size]; c = {"__file__": str(S / "chain.py"), "__name__": "chain"}; exec(compile(src, "chain.py", "exec"), c); sys.argv = a; return c


def scan(job):
    sys.path.insert(0, "C:/Users/jonat/workspace/wt/sm174-run"); from scripts.sm72_label_windows import scan as f
    u, n, data = job; end = n
    for _ in range(4):
        if end <= 0: break
        r = f((u, n, 0, end, data, 32768, 1))
        if r.get("errors"): return u, 0
        if "trim_to" not in r: return u, end
        end = r["trim_to"]
    return u, 0


def folder(c, size, n, epoch, start, offset, out=None):
    J = c["J"]; out = out or c["OUT"] / f"c{epoch}-{n}"
    if out.exists(): return out
    g = J(c["L"] / "groups.json"); trim = {int(k): v for k, v in J(c["L"] / "trims32k.json").items()}; us = [u for u in g["train"] if trim.get(u) != 0]; random.Random(247_200 + n).shuffle(us); p, d = J(c["TMPL"] / "protocol.json"), J(REL / "decay.json"); f = p["full_run"]
    p.update(dataset_path=str(c["DATA"]), dataset_revision="mit-donors-20261226", evaluation_rows=[], label_window_trims=[], rows=[dict(user_id=u, available_reviews=g["rows"][str(u)], train_range=[0, trim.get(u, g["rows"][str(u)])], validation_range=[0, g["rows"][str(u)]]) for u in us]); R = sum(r["train_range"][1] for r in p["rows"])
    f.update(epoch=epoch + n, control_dir=(out / "control").relative_to(c["RUN"]).as_posix(), update_offset=offset, benchmark_db="none", init_master=(start / "master.pth").as_posix(), optimizer_state="fresh" if n == 1 else "continued from pass 1", lr_schedule=dict(decay_start=0.0, decay_end=1.0, shape="one_minus_sin", final=0.0), lr_resume=dict(total_reviews=2 * R, reviews_offset=(n - 1) * R, segment=True))
    if n == 2: f["init_optimizer"] = (start / "optimizer.pth").as_posix()
    o = copy.deepcopy(d["options"]); [o.pop(k, None) for k in DROP]; o.update(architecture=c["ARCH"])
    d = dict(model=d["model"], track=d["track"], options=o, kind=f"sm247 long cooldown, pass {n} of 2", epoch=epoch + n, arm=f"mit-{size}", architecture=c["ARCH"], training_users=len(us), training_reviews=R, start=str(start), start_master_sha256=c["hashlib"].sha256((start / "master.pth").read_bytes()).hexdigest(), lr="7e-4 to 0 over both passes, one_minus_sin", note=f"MIT {size.title()} (SM247): donations only, no teacher")
    tmp = out.with_name(out.name + ".tmp"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); [(tmp / a).write_text(json.dumps(b, indent=1)) for a, b in (("protocol.json", p), ("decay.json", d))]; __import__("steady").move(tmp, out); return out


def go(size, epoch):
    import hashlib; c = load(size); c["hashlib"] = hashlib; J, log = c["J"], c["log"]; case = c["OUT"] / f"e{epoch}" / c["END"]; offset = J(case / "result.json")["update_offset_end"]; c["SPEED"] = dict(tiny=64_000, small=28_700)[size]; log(f"long cooldown from epoch {epoch}")
    for n in (1, 2):
        out = folder(c, size, n, epoch, case, offset); res = out / c["END"] / "result.json"; R = J(out / "decay.json")["training_reviews"]
        if not (res.exists() and J(res).get("status") == "complete" and not J(res).get("smoke_only")): c["ticket"](f"MIT {size.title()} long cooldown: pass {n} of 2", round(R / c["SPEED"] / 60) + 5, f"cooldown-{size}.out", [c["PY"], "-X", "utf8", str(c["RUN"] / "scripts/expertium_decay.py"), "run", "--out", str(out)], dict(RWKV_DELETED_CARDS="neighbour"), ("gpu", "training-source"))
        r = J(res); assert r["status"] == "complete" and r["review_presentations"] == R and r["progress_users"] == J(out / "decay.json")["training_users"]; case, offset = out / c["END"], r["update_offset_end"]; log(f"cooldown pass {n}: {r['training_seconds'] / 60:.0f} min, {r['reviews_per_second']:.0f} reviews/s")
    tag = f"mit-{size}-e{epoch}-cool"
    for g, m in (("stop", 6), ("test", 10), ("public", 12)): log(f"{g}: {c['score'](g, m, **{tag: case / 'master.pth'})[tag]}")
    log(f"COOLDOWN DONE {size}")


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "windows":
        c = load("tiny"); g = c["J"](c["L"] / "groups.json")
        with ProcessPoolExecutor(4) as ex: R = list(ex.map(scan, [(u, g["rows"][str(u)], str(c["DATA"])) for u in g["train"]], chunksize=16))
        t = {str(u): e for u, e in R if e != g["rows"][str(u)]}; (c["L"] / "trims32k.json").write_text(json.dumps(t)); print(json.dumps(dict(donors=len(R), cut=sum(v > 0 for v in t.values()), left_out=sum(v == 0 for v in t.values()), reviews=sum(e for _, e in R))))
    elif m == "dry":
        import hashlib; size, e = sys.argv[2], int(sys.argv[3]); c = load(size); c["hashlib"] = hashlib; case = c["OUT"] / f"e{e}" / c["END"]; o = folder(c, size, 1, e, case, c["J"](case / "result.json")["update_offset_end"], c["RUN"] / f"artifacts/small-model/sm247-cool-dry-{size}"); a, b = c["J"](o / "decay.json"), c["J"](REL / "decay.json"); print("options that differ from the release cooldown:", {k: "(removed)" if k not in a["options"] else a["options"][k] for k in b["options"] if a["options"].get(k) != b["options"][k]}); print({k: v for k, v in c["J"](o / "protocol.json")["full_run"].items() if k != "evaluation_set"}); print(o)
    else: go(sys.argv[2], int(sys.argv[3]))
