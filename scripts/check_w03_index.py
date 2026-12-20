"""Static Tiny recurrence indexing contracts and synthetic CPU address checks."""
import ast
import re
from hashlib import sha256

from check_w03_route import PIN, read


def require(ok):
    if not ok:
        raise ValueError("unexpected indexing contract")


def transforms(path, names):
    # Extract the pinned string transforms only. Never import the CUDA backend.
    tree = ast.parse(read(path))
    env = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in names:
            env[ast.unparse(node.targets[0])] = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), env)
    require(names <= env.keys())
    return env


def sources():
    base = "rwkv/model/csrc/cuda/"
    helpers = read(base + "rwkv7_cuda_utils.h")
    require("return ((((int64_t) b * T + t) * H + h) * K + k) * K2 + k2;" in helpers)
    require("return (((int64_t) b * T + t) * H + h) * K + k;" in helpers)
    generic = transforms("rwkv/model/nvrtc.py", {"head_source", "STATE_REWRITES", "state_source"})
    text = read(base + "rwkv7_cuda.cu")
    start = text.index("namespace rwkv {")
    end = text.index("template <int CHUNK_LEN=32, typename F>\nstd::tuple", start)
    head = generic["head_source"](text[start:end].replace("std::min(", "nvrtc_min("), 16)
    path = "scripts/gpu_row_tiles.py"
    require("(head, head // launch_rows)" in read(path))
    tiled = transforms(path, {"head16_source", "HEAD16_REWRITES", "STATE_REWRITES", "state_source"})
    exact = tiled["head16_source"](read("scripts/kernels/rwkv_row_tiles_exact.cu"))
    return generic["state_source"](head + "\n}"), tiled["state_source"](exact, 16)


def contract(text, rows):
    widths = re.findall(r"__shfl(?:_down)?_sync\(FULL_MASK, [^;]*?, (\d+)\)", text)
    require(len(widths) == text.count("__shfl") == (13 if rows == 1 else 4))
    require(set(widths) == {"16"} and "int offset = 8; offset > 0; offset /= 2" in text)
    if rows == 1:
        require(text.count("const int K = 16;") == 2)
        require(text.count("x = threadIdx.y;") == text.count("y = threadIdx.x;") == 2)
        require("state_final_BHKK[get_index4(b, 0, h, x, y, 1, H, K, K)]" in text)
        require("state_loc = get_index4(b, 0, h, x, y, L, H, K, K)" in text)
        require("state_loc += H * K * K;" in text and "t % CHUNK_LEN == 0" in text)
        require("if (t >= T) break;" in text)
        require("nvrtc_min(T - 1, (l + 1) * CHUNK_LEN - 1)" in text)
    else:
        require(text.count("const int WARPS = 16 / ROWS;") == 2)
        require("const int x = threadIdx.y + q * WARPS;" in text)
        require("state_final[get_index4(b, 0, h, threadIdx.y + q * WARPS, y, 1, H, 16, 16)]" in text)
        require("checkpoints[get_index4(b, t / TILE, h, x, y, L, H, 16, 16)]" in text)
        require("t % TILE == 0" in text and "c < TILE && l * TILE + c < T" in text)
        require("nvrtc_min(T - 1, (l + 1) * TILE - 1)" in text)
        require(text.count(" * 17 + ") == 10)
    return int(widths[0])


def indices(rows, width, n):
    import numpy as np

    # Compare both launch mappings to independent C-order views.
    warps = 16 // rows
    q, ty, tx = np.indices((rows, warps, 16))
    x = ty + q * warps
    require(np.array_equal(np.sort((x * 16 + tx).ravel()), np.arange(256)))
    # Track the exact dependencies of lane zero in each shuffle subgroup.
    for first in range(0, warps * 16, 32):
        owners = [{first + i} for i in range(32)]
        for offset in (8, 4, 2, 1):
            owners = [s | owners[i+offset] if i % width + offset < width else s
                      for i, s in enumerate(owners)]
        for lane in range(32):
            start = lane // width * width
            base = first + lane // 16 * 16
            require(owners[start] == set(range(base, base+16)))

    tiles = (n+31)//32
    # Compare the forward checkpoint condition and backward window bounds.
    boundaries = [t for t in range(n) if t % 32 == 0]
    require(len(boundaries) == tiles)
    reverse = [t for l in reversed(range(tiles))
               for t in range(min(n-1, (l+1)*32-1), l*32-1, -1)]
    require(reverse == list(reversed(range(n))))
    for count in (1, tiles):
        table = np.arange(2*count*4*256).reshape(2, count, 4, 16, 16)
        l = np.arange(count)[:, None, None, None]
        for b in range(2):
            for h in range(4):
                first = ((b*count*4 + h)*16 + x)*16 + tx
                actual = (first + l*4*256 if rows == 1 else
                          (((b*count+l)*4+h)*16+x)*16+tx)
                require(np.array_equal(actual, table[b, l, h, x, tx]))
    return tiles * 2048


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    result = []
    for rows, text in zip((1, 4), sources(), strict=True):
        width = contract(text, rows)
        counts = [indices(rows, width, n) for n in (31, 32, 33, 65516)]
        errors = [("offset, 16)", "offset, 32)")]
        if rows == 1:
            errors.extend([("H * K * K;", "H * K;"), ("if (t >= T) break;", "if (t > T) break;")])
        else:
            errors.extend([(" * 17 + ", " * 16 + "), ("l * TILE + c < T", "l * TILE + c <= T")])
        for old, new in errors:
            require(old in text)
            try:
                contract(text.replace(old, new), rows)
            except ValueError:
                continue
            raise AssertionError("missed source mutation")
        result.append(dict(rows=rows, checkpoints=counts, faults=len(errors),
                           source=sha256(text.encode()).hexdigest()))
    return dict(pin=PIN, routes=result)
