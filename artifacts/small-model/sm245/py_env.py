"""Build what the fork's Python RWKV tests need (rsbridge, protobuf modules, hooks, forms) from the worktree. Reuses the tools of an earlier build."""
import os, shutil, subprocess as sp, sys
from pathlib import Path
F = Path("C:/Users/jonat/workspace/wt/fork-sm245"); O = Path("C:/Users/jonat/workspace/wt/anki-tiny/out"); PY = Path.home() / "AppData/Roaming/uv/python/cpython-3.13.18-windows-x86_64-none/python.exe"
s = (Path(__file__).with_name("rust_tests.py")).read_text(encoding="utf-8"); g = {"__name__": "x"}; exec(compile(s[:s.index("flt = sys.argv")], "env", "exec"), g); e, rust = g["e"], g["rust"]
A = F / "out/pylib/anki"; Q = F / "out/qt/_aqt"; A.mkdir(parents=True, exist_ok=True); Q.mkdir(parents=True, exist_ok=True)
r = sp.run([rust / "cargo.exe", "build", "--locked", "--release", "-p", "rsbridge", "-j", "8"], cwd=F, env=dict(e, PYO3_NO_PYTHON="1"), capture_output=True, text=True, encoding="utf-8", errors="replace")
print("rsbridge", r.returncode, r.stderr[-600:] if r.returncode else "")
if r.returncode: sys.exit(1)
d = next(p for p in (F / "out/rust-test/release").glob("*rsbridge*.dll")); shutil.copy2(d, A / "_rsbridge.pyd")
shutil.copy2(F / "out/gen/_fluent.py", A / "_fluent.py"); (A / "buildinfo.py").write_text("version = \"26.11b1+fsrs7\"\nartifact_version = \"26.11b1+fsrs7\"\nbuildhash = \"\"\n")
protos = sorted(str(p.relative_to(F / "proto")) for p in (F / "proto/anki").glob("*.proto")); print("protos", len(protos), sp.run([O / "extracted/protoc/bin/protoc.exe", "-I.", "--python_out=../out/pylib", *[p.replace(chr(92), "/") for p in protos]], cwd=F / "proto").returncode)
env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (O / "pyenv/Lib/site-packages", F / "pylib", F / "out/pylib", F / "out/qt", F / "qt", F / "qt/tools"))), PYTHONUTF8="1")
print("hooks", sp.run([PY, "pylib/tools/genhooks.py", str(A / "hooks_gen.py")], cwd=F, env=env).returncode, sp.run([PY, "qt/tools/genhooks_gui.py", str(Q / "hooks.py")], cwd=F, env=env).returncode)
for n in ("colors.py", "props.py", "py.typed"): shutil.copy2(O / "qt/_aqt" / n, Q / n)
if not (Q / "data").exists(): shutil.copytree(O / "qt/_aqt/data", Q / "data")
(Q / "forms").mkdir(exist_ok=True); print("forms", sp.run([PY, "qt/tools/build_ui.py", str(Q / "forms/x")], cwd=F, env=env).returncode, len(list((Q / "forms").glob("*.py"))))
