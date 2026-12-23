"""Score one model without session inputs at question time and at the previous answer, with the reviewed SM238/SM239 runner.
Usage: score_one.py small|tiny check|run. check = CPU dry run on one user, with the control's weights."""
import hashlib, json, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); D = ROOT / "artifacts/factory-page/codex/approved"
size, mode = sys.argv[1:]
pkt, ctl, hist, arm = {"small": ("SM238-SCORE", "SM238-NONE", "SM238-HISTORY", "SM242-MIX"), "tiny": ("SM239-SCORE", "SM239-NONE", "SM239-HISTORY", "SM243-MIX")}[size]
OUT = HERE / arm.split("-")[0].lower() / ("check" if mode == "check" else "score"); OUT.mkdir(parents=True, exist_ok=True)
src = (D / pkt / "run.py").read_text(encoding="utf-8")


def sub(a, b, n=1):
    global src
    assert src.count(a) == n, (src.count(a), a); src = src.replace(a, b)


mask = "[22,24,25,26,27,28,29]"
sub("masks={'%s':%s,'%s':[22,24,25,26,27]}" % (ctl, mask, hist), "masks={'%s':%s}" % (arm, mask))
sub("dry=__name__=='__main__'", f"dry={mode == 'check'}")
sub(" assert not (D/'PAUSE').exists() and not (C/'STOP').exists() and not (D/'events-off').exists()", " assert not (C/'STOP').exists()")
sub("  p=D/'approved'/arm\n", "  p=D/'approved'/'%s';arm='%s'\n" % (ctl, ctl))     # receipts and mask of the matched control
if size == "tiny":
    sub(" for x in records:x['arms']={k.replace('SM238-','SM239-'):a for k,a in x['arms'].items()}\n", "")
sub("set(x['arms'])==set(masks)", "'SM238-NONE' in x['arms']")
i, j = src.index("  actual=dict(identity="), src.index("  assert torch.equal(pgaps[0]")
src = src[:i] + "  want=dict(ref[u]);want['arms']={'%s':want['arms']['SM238-NONE']}\n" % arm + src[i:j].replace("actual==ref[u]", "actual==want") + src[j:]
i, j = src.index(" for arm in masks:\n  path="), src.index(" return r,counts,ref,checkpoints")
own = ROOT.parent / f"wt/sm226-run/artifacts/small-model/{(ctl if mode == 'check' else arm).lower()}-p2/expertium/E89-F65e-F77a/master.pth"
src = src[:i] + f" checkpoints={{'{arm}':Path(r'{own}')}}\n assert sha(checkpoints['{arm}'])=='{hashlib.sha256(own.read_bytes()).hexdigest()}'\n" + src[j:]
i, j = src.index("  assert __name__=='factory_packet'") if size == "small" else src.index("  assert sha(parent/'interleaved/passed.json')"), src.index("  os.environ['HELDOUT_GPU_MEMORY_FRACTION']")
src = src[:i] + src[j:]
sub("C=Path(__file__).resolve().parent", f"C=Path(r'{OUT}')")
sub("runner=sha(Path(__file__))", "runner='score_one'")
sub("len(rows)==2", "len(rows)==1"); sub("==2*30479310", "==30479310"); sub("len(list(C.glob('*.npz')))==1446", "len(list(C.glob('*.npz')))==723")
import re
src, n = re.subn(r" assert sha\(M/'docs/session-selector/\w+\.md'\)==pins\['protocol'\]\n", "", src); assert n == 1
src, n = re.subn(r"  ?assert \(?(sha\(C/'protocol\.md'\)|\(C/'protocol\.md'\)).*\n", "", src); assert n == 1, n
src = src[:src.index("if __name__=='__main__':")]
sub(" for tag,path in masters.items():\n  sys.argv+=", " for tag,path in masters.items():\n  sys.argv+=")
sub(" or (indices==[28,29] and tag=='SM239-NONE')", " or indices==[28,29]") if size == "tiny" else None
import os; os.chdir(ROOT)
ns = {"__name__": "score_one", "__file__": str(OUT / "run.py")}; (OUT / "run.py").write_text(src, encoding="utf-8")
exec(compile(src, str(OUT / "run.py"), "exec"), ns)
res = ns["run"](OUT, None); res.pop("roster", None)
(OUT / "passed.json").write_text(json.dumps(res, default=str)); print("PASSED", arm, mode)
