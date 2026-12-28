"""SM248: a tree's own trainer smoke test, keeping its result.json (the smoke mode deletes its scratch copy on success).
  smoke_keep.py <expertium_decay.py> <prepared folder> <result file to write>"""
import runpy, shutil, sys
from pathlib import Path
script, out, target = (Path(a) for a in sys.argv[1:4]); target.unlink(missing_ok=True); remove = shutil.rmtree


def keep(path, *a, **k):
    p = Path(path)
    if p.parent.name == "smoke" and p.name.startswith(out.name + "-"):
        [shutil.copy(r, target) for r in p.rglob("result.json")]
    return remove(path, *a, **k)


shutil.rmtree = keep; sys.path.insert(0, str(script.parent)); sys.argv = [str(script), "smoke", "--out", str(out)]; runpy.run_path(str(script), run_name="__main__")
