#!/usr/bin/env python
"""Canonical hand-written files of the RWKV release packages (NumPy reference, test-vector checkers, provenance
scripts, weights notice). Generated files (weights, master.pth, architecture.json, manifest.json, parity.json, the
.npz test vectors, INTEGRATION.md, SHA256SUMS) are not here: the build scripts make them.

A package's hand-written files are the union of layers; a later layer wins on the same path:

    common/                    reference/run_reference.py, weights_io.py, answer_time_numpy.py,
                               testvectors/check_testvectors.py, check_time_vectors.py
    big/  or  w64/             reference/small_model_numpy.py, small_model_recurrent.py (Big "fork" architecture,
                               or the w64 small models incl. the six-layer Tiny)
    makers/<family>-<arch>/    testvectors/make_testvectors.py (provenance only: needs the training repo)
    WEIGHTS-NOTICE.md          shipped verbatim in every package and as a release asset

Every file is stored byte for byte (.gitattributes: release/package/** -text), so a copy is identical to what ships.

    python release/package/sources.py list [--profile P]
    python release/package/sources.py install --profile P <package dir>   # copy the files into a package folder
    python release/package/sources.py check --profile P <package dir>     # exit 1 if a present file differs
"""
from argparse import ArgumentParser
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTICE = HERE / "WEIGHTS-NOTICE.md"

PROFILES = {
    # family release rwkv-family-2026-11-28 (built by artifacts/small-model/sm166/build_release.py)
    "2026-11-28-big": ["common", "big", "makers/2026-11-28-big"],
    "2026-11-28-w64": ["common", "w64", "makers/2026-11-28-w64"],
    # next family (session inputs, 98 inputs; release candidate in <workspace>/rc-next-family)
    "next-big": ["common", "big", "makers/next-family"],
    "next-w64": ["common", "w64", "makers/next-family"],
}


def files(profile):
    """{package-relative path: source file} for one profile."""
    out = {}
    for layer in PROFILES[profile]:
        root = HERE / layer
        for f in sorted(root.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                out[f.relative_to(root).as_posix()] = f
    out["WEIGHTS-NOTICE.md"] = NOTICE
    return dict(sorted(out.items()))


def install(profile, package):
    """Copy the profile's files into `package` (byte for byte); returns the package-relative paths."""
    package = Path(package)
    for rel, src in files(profile).items():
        dst = package / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    return list(files(profile))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(profile, package):
    """Compare a package folder with the canonical files: (differ, missing) lists of package-relative paths."""
    differ, missing = [], []
    for rel, src in files(profile).items():
        dst = Path(package) / rel
        if not dst.is_file():
            missing.append(rel)
        elif _sha(dst) != _sha(src):
            differ.append(rel)
    return differ, missing


def main():
    ap = ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=["list", "install", "check"])
    ap.add_argument("package", nargs="?")
    ap.add_argument("--profile", choices=sorted(PROFILES))
    args = ap.parse_args()
    profiles = [args.profile] if args.profile else sorted(PROFILES)
    if args.action == "list":
        for p in profiles:
            print(f"{p}:")
            for rel, src in files(p).items():
                print(f"  {rel:40s} {_sha(src)[:16]}  {src.relative_to(HERE).as_posix()}")
        return 0
    if not args.profile or not args.package:
        ap.error(f"{args.action} needs --profile and a package folder")
    if args.action == "install":
        for rel in install(args.profile, args.package):
            print(f"installed {rel}")
        return 0
    differ, missing = check(args.profile, args.package)
    for rel in differ:
        print(f"DIFFERS {rel}")
    for rel in missing:
        print(f"missing {rel}")
    print(f"RESULT: {'PASS' if not differ else 'FAIL'} ({len(files(args.profile)) - len(differ) - len(missing)} "
          f"identical, {len(differ)} differ, {len(missing)} not in the package)")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
