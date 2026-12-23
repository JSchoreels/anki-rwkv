"""Build the isolated copy in release mode, then run bench.rs with one thread and with the default thread count."""
import hashlib, json, os, shutil, subprocess as sp, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent
Z = Path("C:/Users/jonat/workspace/anki-rwkv/artifacts/stable-due-count/126-check")
B = Z / "rel1"; B.mkdir(exist_ok=True); src = B / "s"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
pre = json.loads((Z / "preflight.json").read_bytes())
e = {k.upper(): v for k, v in os.environ.items()}
vc = Path(e["PROGRAMFILES(X86)"]) / "Microsoft Visual Studio/2022/BuildTools/Common7/Tools/VsDevCmd.bat"
for line in sp.check_output(f'cmd.exe /d /s /c "call "{vc}" -no_logo -arch=x64 -host_arch=x64 >nul && set"', text=True, errors="replace").splitlines():
    k, s, v = line.partition("=")
    if k.upper() in ("PATH", "LIB", "LIBPATH", "INCLUDE", "VCINSTALLDIR", "VCTOOLSINSTALLDIR", "WINDOWSSDKDIR", "WINDOWSSDKVERSION", "VSINSTALLDIR", "VSCMD_ARG_TGT_ARCH"):
        e[k.upper()] = v
rust = Path.home() / ".rustup/toolchains/1.99.0-x86_64-pc-windows-msvc/bin"
if not (B / "report.json").exists():
    if not src.exists(): shutil.copytree(Z / "src", src)
    r = src / "rslib/src/rwkv"
    for x in json.loads((Z / "pinned-tree.json").read_bytes()):
        if x["type"] == "blob" and x["path"] != "rslib/src/rwkv/mod.rs":
            d = (src / x["path"]).read_bytes()
            assert hashlib.sha1(b"blob " + str(len(d)).encode() + b"\0" + d).hexdigest() == x["sha"], x["path"]
    shutil.copyfile(H / "bench.rs", r / "scratch_test.rs")
    (r / "mod.rs").write_bytes((Z / "src/rslib/src/rwkv/mod.rs").read_bytes() + b"\n#[cfg(test)] mod scratch_test;\n")
for k in list(e):
    if k in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "EXTRA_FTL_ROOT", "STRINGS_JSON") or k.startswith("ANKI_"): e.pop(k)
tmp = B / "tmp"; tmp.mkdir(exist_ok=True)
e.update(PATH=str(rust) + os.pathsep + e["PATH"], RUSTC=str(rust / "rustc.exe"), PROTOC=pre["exe"], PROTOC_BINARY=pre["exe"], DESCRIPTORS_BIN=str(B / "descriptors.bin"),
         STRINGS_PY=str(B / "_fluent.py"), STRINGS_TS=str(B / "ftl.ts"), CARGO_NET_OFFLINE="true", CARGO_TARGET_DIR=str(B / "t"), CARGO_INCREMENTAL="0", TEMP=str(tmp), TMP=str(tmp), CUDA_VISIBLE_DEVICES="", CARGO_TERM_COLOR="never")
if not (B / "report.json").exists():
    t = time.time()
    with (B / "messages.jsonl").open("wb") as f, (B / "cargo.log").open("wb") as g:
        rc = sp.run([rust / "cargo.exe", "test", "--release", "--locked", "--offline", "-p", "anki", "--lib", "--no-run", "--jobs", "12", "--message-format=json-render-diagnostics"], cwd=src, env=e, stdout=f, stderr=g).returncode
    if rc: sys.exit(f"BUILD FAILED {rc}")
    rec = [json.loads(l) for l in (B / "messages.jsonl").read_bytes().splitlines()]
    art, = [r for r in rec if r["reason"] == "compiler-artifact" and r["target"]["name"] == "anki" and r["profile"]["test"] and r["executable"]]
    assert art["profile"]["opt_level"] == "3" and "rwkv-sm40" in art["features"]
    (B / "report.json").write_text(json.dumps(dict(source=pre["sources"], bench=sha(H / "bench.rs"), binary=art["executable"], sha=sha(Path(art["executable"])), build_seconds=time.time() - t)))
rep = json.loads((B / "report.json").read_text()); assert rep["bench"] == sha(H / "bench.rs"), "bench.rs changed: remove rel1/report.json"
for name, n in (("one", "1"), ("default", None)):
    out = H / f"result-{name}.json"
    if out.exists(): continue
    env = dict(e, FACTORY_OUTPUT=str(out)); env.pop("RAYON_NUM_THREADS", None)
    if n: env["RAYON_NUM_THREADS"] = n
    with (B / f"test-{name}.log").open("wb") as f:
        rc = sp.run([rep["binary"], "--exact", "rwkv::scratch_test::due_release", "--ignored", "--test-threads=1", "--nocapture"], cwd=B, env=env, stdout=f, stderr=sp.STDOUT, timeout=1200).returncode
    if rc: sys.exit(f"TEST {name} FAILED {rc}")
print("DUE-RELEASE DONE")
