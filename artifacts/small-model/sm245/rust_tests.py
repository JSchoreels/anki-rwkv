"""Rust rwkv tests of the fork worktree in both feature sets. usage: rust_tests.py [filter]"""
import os, re, subprocess as sp, sys
from pathlib import Path
F = Path("C:/Users/jonat/workspace/wt/fork-sm245"); rust = Path.home() / ".rustup/toolchains/1.99.0-x86_64-pc-windows-msvc/bin"
import json; pre = json.loads(Path("C:/Users/jonat/workspace/anki-rwkv/artifacts/stable-due-count/126-check/preflight.json").read_bytes())
e = {k.upper(): v for k, v in os.environ.items() if not k.upper().startswith("ANKI_")}
vc = Path(e["PROGRAMFILES(X86)"]) / "Microsoft Visual Studio/2022/BuildTools/Common7/Tools/VsDevCmd.bat"
for l in sp.check_output(f'cmd.exe /d /s /c "call "{vc}" -no_logo -arch=x64 -host_arch=x64 >nul && set"', text=True, errors="replace").splitlines():
    k, s, v = l.partition("=")
    if k.upper() in ("PATH", "LIB", "LIBPATH", "INCLUDE", "VCINSTALLDIR", "VCTOOLSINSTALLDIR", "WINDOWSSDKDIR", "WINDOWSSDKVERSION", "VSINSTALLDIR"): e[k.upper()] = v
o = F / "out/gen"; o.mkdir(parents=True, exist_ok=True)
e.update(PATH=str(rust) + os.pathsep + e["PATH"], RUSTC=str(rust / "rustc.exe"), PROTOC=pre["exe"], PROTOC_BINARY=pre["exe"], DESCRIPTORS_BIN=str(o / "descriptors.bin"), STRINGS_PY=str(o / "_fluent.py"), STRINGS_TS=str(o / "ftl.ts"), CARGO_TARGET_DIR=str(F / "out/rust-test"), CARGO_TERM_COLOR="never", CUDA_VISIBLE_DEVICES="")
flt = sys.argv[1] if len(sys.argv) > 1 else "rwkv::"; bad = 0
for name, extra in (("default", []), ("no-default", ["--no-default-features"])):
    r = sp.run([rust / "cargo.exe", "test", "--locked", "-p", "anki", "--lib", "-j", "8", *extra, "--", flt, "--test-threads=6"], cwd=F, env=e, capture_output=True, text=True, encoding="utf-8", errors="replace")
    t = r.stdout + r.stderr; (F / f"out/rust-{name}.log").write_text(t, encoding="utf-8"); bad |= r.returncode
    print(f"== {name}: exit {r.returncode}", *(l for l in t.splitlines() if re.match(r"test result|error|test .*FAILED", l))[:25], sep="\n", flush=True) if False else print(f"== {name}: exit {r.returncode}\n" + "\n".join([l for l in t.splitlines() if re.match(r"test result|error|warning: unused|test .*FAILED", l)][:25]), flush=True)
sys.exit(bad)
