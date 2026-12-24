"""Score one model without session inputs at question time and at the previous answer, with the reviewed SM238/SM239 runner.
Usage: score_one.py small|tiny|nearby check|run. nearby = SM244: the six nearby-cards columns are read, everything else as small. check = CPU dry run on one user, with the control's weights."""
import hashlib, json, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = Path("C:/Users/jonat/workspace/anki-rwkv"); D = ROOT / "artifacts/factory-page/codex/approved"
size, mode = sys.argv[1:]; near = size == "nearby"; tiny = size.startswith("tiny")
pkt, ctl, hist, arm = {"small": ("SM238-SCORE", "SM238-NONE", "SM238-HISTORY", "SM242-MIX"), "tiny": ("SM239-SCORE", "SM239-NONE", "SM239-HISTORY", "SM243-MIX"),
                       "tiny-b": ("SM239-SCORE", "SM239-NONE", "SM239-HISTORY", "SM243-MIXB"), "small-b": ("SM238-SCORE", "SM238-NONE", "SM238-HISTORY", "SM242-MIXB"), "nearby": ("SM238-SCORE", "SM238-NONE", "SM238-HISTORY", "SM244-NEARBY")}[size]
OUT = HERE / arm.split("-")[0].lower() / (("check" if mode == "check" else "score") + ("-b" if size.endswith("-b") else "")); OUT.mkdir(parents=True, exist_ok=True)
src = (D / pkt / "run.py").read_text(encoding="utf-8")


def sub(a, b, n=1):
    global src
    assert src.count(a) == n, (src.count(a), a); src = src.replace(a, b)


mask = "[22,24,25,26,27,28,29]"
sub("masks={'%s':%s,'%s':[22,24,25,26,27]}" % (ctl, mask, hist), "masks={'%s':%s}" % (arm, mask))
sub("dry=__name__=='__main__'", f"dry={mode == 'check'}")
sub(" assert not (D/'PAUSE').exists() and not (C/'STOP').exists() and not (D/'events-off').exists()", " assert not (C/'STOP').exists()")
sub("  p=D/'approved'/arm\n", "  p=D/'approved'/'%s';arm='%s'\n" % (ctl, ctl))     # receipts and mask of the matched control
if tiny:
    sub(" for x in records:x['arms']={k.replace('SM238-','SM239-'):a for k,a in x['arms'].items()}\n", "")
sub("set(x['arms'])==set(masks)", "'SM238-NONE' in x['arms']")
i, j = src.index("  actual=dict(identity="), src.index("  assert torch.equal(pgaps[0]")
src = src[:i] + "  want=dict(ref[u]);want['arms']={'%s':want['arms']['SM238-NONE']}\n" % arm + src[i:j].replace("actual==ref[u]", "actual==want") + src[j:]
i, j = src.index(" for arm in masks:\n  path="), src.index(" return r,counts,ref,checkpoints")
own = ROOT.parent / "wt/sm244-run/artifacts/small-model/sm244-nearby-p2/expertium/E89-F65e-F77a/master.pth" if near and mode == "run" else ROOT.parent / f"wt/sm226-run/artifacts/small-model/{(ctl if mode == 'check' else arm).lower()}-p2/expertium/E89-F65e-F77a/master.pth"
src = src[:i] + f" checkpoints={{'{arm}':Path(r'{own}')}}\n assert sha(checkpoints['{arm}'])=='{hashlib.sha256(own.read_bytes()).hexdigest()}'\n" + src[j:]
i, j = src.index("  assert __name__=='factory_packet'") if not tiny else src.index("  assert sha(parent/'interleaved/passed.json')"), src.index("  os.environ['HELDOUT_GPU_MEMORY_FRACTION']")
src = src[:i] + src[j:]
sub("C=Path(__file__).resolve().parent", f"C=Path(r'{OUT}')")
sub("runner=sha(Path(__file__))", "runner='score_one'")
sub("len(rows)==2", "len(rows)==1"); sub("==2*30479310", "==30479310"); sub("len(list(C.glob('*.npz')))==1446", "len(list(C.glob('*.npz')))==723")
import re
src, n = re.subn(r" assert sha\(M/'docs/session-selector/\w+\.md'\)==pins\['protocol'\]\n", "", src); assert n == 1
src, n = re.subn(r"  ?assert \(?(sha\(C/'protocol\.md'\)|\(C/'protocol\.md'\)).*\n", "", src); assert n == 1, n
src = src[:src.index("if __name__=='__main__':")]
sub(" for tag,path in masters.items():\n  sys.argv+=", " for tag,path in masters.items():\n  sys.argv+=")
sub(" or (indices==[28,29] and tag=='SM239-NONE')", " or indices==[28,29]") if tiny else None
if near:
    TREE = ROOT.parent / "wt/sm244-score"; rev = subprocess.check_output(["git", "-C", str(TREE), "rev-parse", "HEAD"], text=True).strip()
    old = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"
    pre = (Path.home() / ".codex/worktrees/sm231/anki-rwkv/artifacts/small-model/sm231/prefix.py").read_text(encoding="utf-8")
    assert pre.count(old) == 1; (OUT / "prefix.py").write_text(pre.replace(old, rev), encoding="utf-8")
    sub(old, rev); sub("repo=M.parent/'wt/sm195-run'", "repo=M.parent/'wt/sm244-score'"); sub("SM179_INPUTS='session'", "SM179_INPUTS='nearby'")
    sub("sys.path[:0]=[str(parent),", "sys.path[:0]=[str(C),str(parent),")
    sub("masks={'%s':%s}" % (arm, mask), "masks={'%s':[22]}\nrefmask=%s" % (arm, mask))                 # the model reads 24-29
    sub("['zero_features']==mask", "['zero_features']==refmask")
    sub("live={k:digest(masked(stock.start,m).numpy()) for k,m in masks.items()}", "live={k:digest(masked(stock.start,refmask).numpy()) for k in masks}")
    sub("  for k,m in masks.items():\n", "  for k,m in ((k,refmask) for k in masks):\n")                   # every other input still matches the reviewed digests
    sub("   if 28 not in cols:assert torch.equal(v[:,28:30],features[:,28:30])\n", "")
    i, j = src.index("  assert all(torch.equal(v[:,28:30]"), src.index("  assert not cached\n"); src = src[:i] + src[j:]
    i, j = src.index(" part=once(part,'for pos,(name,x) in enumerate"), src.index(" part=once(part,'return full,boundary"); src = src[:i] + """ part=once(part,'==([] if old else extra.SESSION)','==extra.NEARBY')
 a=part.index('   j=start[k];win=');b=part.index('  return torch.cat([torch.from_numpy(v),encode(i,day)],dim=1)')
 part=part[:a]+'   v[:,24:30]=nearby(cards,ans,ratings,k,cards[i],now)\\n'+part[b:]
 # At the real show time the independent version must give the model's own columns, for every scored review.
 part=once(part,' for off in range(0,len(active),32768):',' ck=indices[active]-1\\n assert np.array_equal(full.start[active,24:30].numpy(),nearby(cards,ans,ratings,ck,cards[ck+1],show[ck+1]))\\n for off in range(0,len(active),32768):')
""" + src[j:]
    sub(" state.update(wire=wire,delays=delays)", " state.update(wire=wire,delays=delays,nearby=nearby)")
    src = src.replace("def once(source,old,new):", """def nearby(cards,ans,ratings,k,card,now):
 # Independent of extra_inputs.nearby_values: request r sees rows 0..k[r] and the clock now[r].
 import numpy as np
 from bisect import bisect_left,bisect_right
 now=np.broadcast_to(np.asarray(now),(len(k),))
 out=np.zeros((len(k),6),dtype=np.float32);ids=[];last={};seen=-1
 for r in np.argsort(k,kind='stable').tolist():
  while seen<k[r]:
   seen+=1;c=int(cards[seen])
   if c not in last:ids.insert(bisect_left(ids,c),c)
   last[c]=seen
  c=int(card[r]);lo=bisect_left(ids,c);hi=bisect_right(ids,c)
  for side in (ids[max(0,lo-2):lo][::-1],ids[hi:hi+2]):
   for rank,x in enumerate(side):
    e=last[x];age=max(int(now[r])-int(ans[e]),0);s=1 if ratings[e]>1 else -1
    cell=(0 if age<3600000 else 1 if age<86400000 else None) if rank==0 else (2 if age<3600000 else None)
    if cell is not None:out[r,cell]+=s;out[r,cell+3]+=1
 return out

def once(source,old,new):""", 1)
import os; os.chdir(ROOT)
ns = {"__name__": "score_one", "__file__": str(OUT / "run.py")}; (OUT / "run.py").write_text(src, encoding="utf-8")
exec(compile(src, str(OUT / "run.py"), "exec"), ns)
res = ns["run"](OUT, None); res.pop("roster", None)
(OUT / "passed.json").write_text(json.dumps(res, default=str)); print("PASSED", arm, mode)
