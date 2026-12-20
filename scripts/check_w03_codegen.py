"""Capture offline sm_120 Tiny recurrence instructions for operand review. No driver."""
import ast
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import sysconfig
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from check_w03_abi import KERNELS, PINS
from check_w03_index import sources
from check_w03_route import read

NV = "rwkv/model/nvrtc.py"
TILE = "scripts/gpu_row_tiles.py"
EXTRA = {
    "rwkv/model/csrc/cuda/rwkv7_cuda_utils.h": "71616d7e42c25cac33b7dc4008dee42882ab4113f3733cad1b3ccee5323fff09",
    "rwkv/model/csrc/cuda/rwkv7_cuda.cu": "aa100323f461dced984973a4ab38d041a6507faeb4e76edb6a5463b9db919fa4",
    "scripts/kernels/rwkv_row_tiles_exact.cu": "484733d3b50c5843a0d66378a8247eccf68f507fb9ee82bed9977f969ede6251",
}
TARGET = ("-ftz=true", "-arch=sm_120", "--device-as-default-execution-space")


def digest(data):
    return sha256(data).hexdigest()


def tools():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.name != "nt":
        raise RuntimeError("Isolated Windows CPU worker required")
    if any(os.getenv(k) for k in ("CUPY_NVRTC_USE_PCH", "CUPY_COMPILE_WITH_PTX",
                                  "CUPY_CUDA_COMPILE_WITH_DEBUG", "NVRTC_EXTRA_FLAGS")):
        raise RuntimeError("Unknown compiler overrides")
    toolkit = Path(os.environ["CUDA_PATH"]).resolve()
    assert toolkit == Path(os.environ["ProgramFiles"]) / "NVIDIA GPU Computing Toolkit/CUDA/v13.4"
    binary = toolkit / "bin"
    lib = Path(sysconfig.get_paths()["purelib"])
    runtime = lib / "nvidia/cuda_runtime/include"
    nvrtc = binary / "x64/nvrtc64_130_0.dll"
    dump = binary / "cuobjdump.exe"
    pins = {
        nvrtc: "bbc235709274cacd9e7d0fff4892d24ba4256c4bb2543288299d60454b6515f2",
        nvrtc.parent / "nvrtc-builtins64_134.dll": "b49089ced9cde0b6400aeb009b68aff3030fb76b99abc13e9be515a40648f64e",
        dump: "db89b939a19ba2910cb639116bd71d01f42173d8e6479fd988395effe2e40df5",
        binary / "nvdisasm.exe": "71c5c94eecde05c2fa7c9bfe2a96bb1ef2627bc631c4193143ffca9ca2ff9a6c",
        runtime / "cuda_bf16.h": "694545f099c6610687d2e4b5c0bdb4cbc640083f5954e2072f610c9b240d711e",
        toolkit / "include/nv/target": "3d2a36a0a837d6012962036e33e75701786f99e7956c93554b7c78d56f9d6abd",
        lib / "cupy/cuda/compiler.py": "c8ab1a5e69110eecedda088af158d9194afe61fe92ea4ca664691d96f0297ba3",
    }
    for path, pin in pins.items():
        assert path.resolve() == path and digest(path.read_bytes()) == pin, path.name
    flags = ("--std=c++17", f"--include-path={runtime}", f"--include-path={toolkit / 'include'}")
    return nvrtc, dump, flags


def programs(root):
    texts = {path: read(path) for path in (NV, TILE, *EXTRA)}
    for path, text in texts.items():
        assert digest(text.encode()) == (PINS | EXTRA)[path]
    for path in EXTRA:
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(texts[path].encode())

    def extract(path, names, **extra):
        env = dict(__file__=str(root / path), Path=Path, ROOT=root, torch=stub,
                   os=os, sysconfig=sysconfig, **extra)
        for node in ast.parse(texts[path]).body:
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in names:
                env[ast.unparse(node.targets[0])] = ast.literal_eval(node.value)
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), env)
        assert names <= env.keys()
        return env

    stub = SimpleNamespace(float32="float", bfloat16="bf16")
    g = extract(NV, {"kernel_source", "head_source", "state_source", "STATE_REWRITES",
                     "_compile_options", "state_kernel_source"})
    t = extract(TILE, {"source_options", "head16_source", "HEAD16_REWRITES", "STATE_REWRITES",
                       "state_source"}, nvrtc=SimpleNamespace(kernel_source=g["kernel_source"]))
    generic, tiled = sources()
    assert (digest(generic.encode()), digest(tiled.encode())) == KERNELS
    flags = tuple(g["_compile_options"]("bf16"))
    for state in (True, False):
        plain = g["state_kernel_source" if state else "kernel_source"]("bf16", 16)
        exact, opts = t["source_options"]("bf16", exact=True, head=16, state=state)
        assert opts == flags
        if state:
            assert plain.endswith(generic) and exact.endswith(tiled)
        role = "forward" if state else "backward"
        for label, src, prefix, params in (
                ("generic", plain, "rwkv::rwkv7_wkv_", "32"),
                ("four", exact, "rwkv_exact::", "32, 4")):
            ops = ["forward"] if state and label == "generic" else ["forward", "backward"]
            names = {op: f"{prefix}{op}_kernel<{params}, __nv_bfloat16>" for op in ops}
            yield label + "-" + role, src, flags, names, role


def compile_unit(lib, source, flags, names):
    """Call only the NVRTC compilation API. Never load the resulting image."""
    handle = ct.c_void_p()

    def call(name, *args):
        rc = getattr(lib, "nvrtc" + name)(*args)
        if rc:
            raise RuntimeError(f"NVRTC {name} failed ({rc})")

    major, minor = ct.c_int(), ct.c_int()
    call("Version", ct.byref(major), ct.byref(minor))
    assert (major.value, minor.value) == (13, 4)
    call("CreateProgram", ct.byref(handle), source.encode(), b"tiny.cu", 0, None, None)
    try:
        expressions = {op: v.encode() for op, v in names.items()}
        for name in expressions.values():
            call("AddNameExpression", handle, name)
        args = (ct.c_char_p * len(flags))(*(f.encode() for f in flags))
        try:
            call("CompileProgram", handle, len(args), args)
        except RuntimeError:
            size = ct.c_size_t()
            call("GetProgramLogSize", handle, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            call("GetProgramLog", handle, log)
            print(log.value.decode(errors="replace")[:2000])
            raise
        lowered = {}
        for op, name in expressions.items():
            value = ct.c_char_p()
            call("GetLoweredName", handle, name, ct.byref(value))
            lowered[op] = value.value.decode()
        size = ct.c_size_t()
        call("GetCUBINSize", handle, ct.byref(size))
        assert 0 < size.value < 32_000_000
        cubin = ct.create_string_buffer(size.value)
        call("GetCUBIN", handle, cubin)
        return cubin.raw, lowered
    finally:
        call("DestroyProgram", ct.byref(handle))


def check(folder):
    import psutil

    def no_driver():
        assert not any(Path(m.path).name.lower() in {"nvcuda.dll", "cuda.dll"}
                       for m in psutil.Process().memory_maps())

    no_driver()
    nvrtc, dump, flags = tools()
    results = {}
    folder.mkdir()
    with TemporaryDirectory(dir=folder) as temp, os.add_dll_directory(str(nvrtc.parent)):
        lib = ct.WinDLL(str(nvrtc))
        for key, source, options, names, role in programs(Path(temp)):
            assert options == flags
            image, symbols = compile_unit(lib, source, flags + TARGET, names)
            file = folder / (key + ".cubin")
            file.write_bytes(image)
            raw = subprocess.check_output([str(dump), "--dump-sass", str(file)], cwd=folder,
                                          timeout=40, creationflags=subprocess.CREATE_NO_WINDOW)
            file.with_suffix(".sass").write_bytes(raw)
            text = raw.decode()
            chunks = re.split(r"Function\s*:\s*(\S+)", text)
            assert "sm_120" in text and chunks[1::2].count(symbols[role]) == 1
            body = dict(zip(chunks[1::2], chunks[2::2], strict=True))[symbols[role]]
            counts = {op: len(re.findall(r"\b" + op + r"\b", body))
                      for op in ("FFMA", "FADD", "FMUL", "SHFL")}
            assert all(counts.values())
            results[key] = dict(source=digest(source.encode()), image=digest(image),
                                sass=digest(raw), symbol=symbols[role], counts=counts)
            no_driver()
    assert tools() == (nvrtc, dump, flags)
    return dict(units=results, target=TARGET, compiler="NVRTC 13.4", parity=None, device=False)
