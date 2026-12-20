"""Synthetic CPU contract for Tiny eight-bit state. No model or training data."""
from dataclasses import dataclass, replace
from pathlib import Path
import os
import subprocess
import sys

REV = "7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090"


def verify_tree(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    assert git("rev-parse", "HEAD") == REV
    assert not git("status", "--porcelain", "--", "scripts")


@dataclass(frozen=True)
class Snapshot:
    owner: str
    generation: int
    count: int
    rank: int
    matrix: bytes
    left: bytes
    shift: bytes
    precision: str = "w8+lr2.16.4q8x8"


def check(root):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    verify_tree(root)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    sys.path.insert(0, str(root))
    import torch
    from scripts import state_lowrank as low
    from scripts import small_model_wkv as wkv

    torch.set_num_threads(1)
    for module in (low, wkv):
        assert Path(module.__file__).resolve().is_relative_to(root)
    codec = low.LowRankCodec("2.16.4", "q8")
    codec.set_ref(264, 264)
    assert (codec.qmax, codec.shift_width, codec.shift_bits) == (127, 8, 264)
    assert not torch.cuda.is_initialized()

    def raw(tensor):
        assert torch.isfinite(tensor).all()
        return tensor.contiguous().numpy().tobytes()

    def thaw(blob, width):
        return torch.frombuffer(bytearray(blob), dtype=torch.float32).reshape(1, 1, 32, width)

    def advance(r, k, v, w, a, kd, state):
        # Invented additive update, deliberately independent of any trained model.
        successor = state * 0.875 + v.unsqueeze(-1) * k.unsqueeze(-2)
        return successor.sum(-1), successor

    def shift(v):
        scale = wkv.round_scale_f16(v.abs().amax(-1, keepdim=True) / 127)
        assert scale.item() > 0
        codes = (v / scale).round().clamp(-127, 127).to(torch.int8)
        restored = codes.float() * scale
        assert torch.equal(restored, low.quant_vectors(v, -1, 127))
        return scale.half().numpy().tobytes() + codes.numpy().tobytes()

    def rank(count):
        return 0 if not count else 1 if count == 1 else 2 if count < 16 else 4

    def restore(snapshot, trusted):
        if snapshot != trusted:
            raise ValueError("Unexpected precision, owner, generation or content")
        return thaw(snapshot.matrix, 32), thaw(snapshot.left, 4)

    class Recorder:
        """Save the no-probe loop's actual stores as the independent reference."""
        rmax = codec.rmax

        def encode(self, nxt, left, values, n, rows_quant):
            matrix, factors = codec.encode(nxt, left, values, n, rows_quant)
            count = n.item()
            assert count == len(reference)
            reference.append(Snapshot(owner, 19, count, rank(count), raw(matrix),
                                      raw(factors), shift(values)))
            return matrix, factors

    streams = queries = splits = rejected = writes = 0
    for owner, length in (("card-A", 17), ("card-B", 17), ("shared-note", 34)):
        streams += 1
        gen = torch.Generator().manual_seed(410 + streams)
        # Three queries with distinct values before each real update.
        k, v = [torch.randn((1, 4 * length, 1, 32), generator=gen) for _ in range(2)]
        skip = (torch.arange(4 * length) % 4 != 3).unsqueeze(0)
        observed = low.lowrank_loop(codec, k, k, v, k, k, k, skip, advance, None)
        answers = k[:, 3::4]
        reference = [Snapshot(owner, 19, 0, 0, bytes(32*32*4), bytes(32*4*4), b"")]
        clean = low.lowrank_loop(Recorder(), answers, answers, v[:, 3::4], answers,
                                 answers, answers, skip[:, 3::4], advance, None)
        assert torch.equal(observed[:, 3::4], clean)
        state, left = torch.zeros(1, 1, 32, 32), torch.zeros(1, 1, 32, 4)
        snapshot = Snapshot(owner, 19, 0, 0, raw(state), raw(left), b"")
        for i in range(length):
            if i in (0, 1, 2, 15, 16):
                faults = (replace(snapshot, precision="w8+lr2.16.4q6x8"),
                          replace(snapshot, generation=18), replace(snapshot, owner="other"),
                          replace(snapshot, count=i+1), replace(snapshot, left=b""),
                          replace(snapshot, shift=snapshot.shift+b"x"))
                for bad in faults:
                    try:
                        restore(bad, reference[i])
                    except ValueError:
                        rejected += 1
                    else:
                        raise AssertionError("Corruption accepted")
                state, left = restore(snapshot, reference[i])
                splits += 1
            for t in range(4*i, 4*i+4):
                out, nxt = advance(None, k[:, t], v[:, t], None, None, None, state)
                assert torch.equal(out, observed[:, t])
                if t % 4 != 3:
                    assert snapshot.count == i and snapshot.rank == rank(i)
                    assert snapshot.matrix == raw(state) and snapshot.left == raw(left)
                    queries += 1
                    continue
                count = torch.tensor([i+1])
                assert min(codec.kind_of(count).item(), i+1) == rank(i+1)
                state, left = codec.encode(nxt, left, v[:, t], count, None)
                assert torch.count_nonzero(left[..., rank(i+1):]).item() == 0
                snapshot = Snapshot(owner, 19, i+1, rank(i+1), raw(state), raw(left),
                                    shift(v[:, t]))
                assert snapshot == reference[i+1]
                writes += 1
    assert not torch.cuda.is_initialized()
    verify_tree(root)
    return dict(streams=streams, writes=writes, queries=queries, splits=splits,
                rejected=rejected, revision=REV)
