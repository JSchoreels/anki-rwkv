"""Synthetic checks of push_datasets.assign (donor numbers, held-out roles, removals). No donation file is read."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import push_datasets as P  # noqa: E402
ID = "aaaaaaaa-0000-0000-0000-00000000000"


def g(*names): return dict(names=list(names), ckeys=[f"{n}:0" for n in names], paths=list(names), subs=[0] * len(names), members=list(range(len(names))))


def reg(**users): return dict(users={k[1:]: dict(names=n, role=r, sig="", rows=1, since="") for k, (n, r) in users.items()}, next=100, empty={})


def run(groups, r, waiting=(), held=()): u, gone, wait, nxt = P.assign(groups, r, set(waiting), list(held)); return {k: (sorted(v["names"]), v["role"]) for k, v in u.items()}, gone, wait, nxt


R = reg(u1=(["a"], "train"), u2=(["b", "b2"], "train"), u3=(["t"], "test")); H = [dict(user=3, group="test", files=["t"], collection_ids=[ID + "1"])]
u, gone, wait, nxt = run([g("a", "a2"), g("b", "b2"), g("t"), g("n")], R, held=H); assert u == {1: (["a", "a2"], "train"), 2: (["b", "b2"], "train"), 3: (["t"], "test"), 100: (["n"], "new")} and not gone and nxt == 101, u      # numbers stay, a new donor gets the next one
u, gone, *_ = run([g("a", "b", "b2"), g("t")], R, held=H); assert u[2] == (["a", "b", "b2"], "train") and gone == [1], (u, gone)                                      # a merge keeps the number with most files
u, gone, *_ = run([g("a"), g("b", "b2", "t")], R, held=H); assert u[3] == (["b", "b2", "t"], "test") and gone == [2], (u, gone)                                      # merged with a held-out donor: held out
u, *_ = run([g("a"), g("b", "b2"), g("t"), g(f"anki-{ID}1-x.colpkg")], R, held=H); assert u[100][1] == "test", u                                                     # a later upload of a held-out donor, not grouped with them
u, gone, *_ = run([g("a"), g("t")], R, held=H); assert gone == [2] and 2 not in u, gone                                                                              # withdrawn
u, gone, wait, _ = run([g("a"), g("t")], R, waiting=["b"], held=H); assert not gone and wait == {2}, (gone, wait)                                                   # a file is still being read: not removed
u, gone, wait, _ = run([g("a"), g("b2", "z"), g("t")], R, waiting=["b"], held=H); assert set(u) == {1, 3} and not gone, (u, gone)                                   # nor given a second number
u, gone, *_ = run([g("b"), g("b2", "y"), g("a"), g("t")], R, held=H); assert {tuple(v[0]) for v in u.values()} == {("a",), ("b",), ("b2", "y"), ("t",)} and not gone, u   # a split keeps one number and adds one
u, *_ = run([g("a"), g("b", "b2"), g("t"), {**g("n"), "near": {"t"}}, {**g("m"), "near": {"a"}}], R, held=H); assert u[100][1] == "left_out" and u[101][1] == "new", u   # another donor who shares reviews with a held-out one: not for training
assert P.assign([g("a")], R, set(), [])[0][1]["sig"] != P.assign([g("a", "a2")], R, set(), [])[0][1]["sig"]; import numpy as np  # noqa: E402
a = np.arange(0, 3000, 3); b = np.r_[a[100:130], a[200:210], 1, 2]; b.sort(); assert P.runs(a, b).tolist() == list(range(100, 130))                                    # a run of 30 counts, a run of 10 does not
assert len(P.runs(a, a[::2])) == 0 and len(P.runs(a, a[:19])) == 0 and len(P.runs(a, np.r_[a[:20], 10**9])) == 20 and len(P.runs(a[:5], a)) == 0                       # scattered matches never count
c = lambda v: (lambda: np.asarray(v)); s = np.arange(1, 61) * 1000; o = np.arange(1, 61)                                                                               # whole seconds: only the same card counts
assert len(P.true_copies(s, c(o), s, c(o + 100))) == 0 and len(P.true_copies(s, c(o), s, c(o))) == 60 and len(P.true_copies(s + 7, c(o), s + 7, c(o + 100))) == 60 and len(P.true_copies(s, c(o[:5]), s, c(o))) == 60
import time  # noqa: E402
O = {"1": dict(role="new", rows=5), "2": dict(role="test", rows=3)}; N = {k: dict(v) for k, v in O.items()}; assert P.same(N, O, {1, 2}) and not P.same(N, O, {1}) and not P.same(N, O, {1, 2, 3})   # nothing new: no upload, unless the online set differs
N["1"]["role"] = "left_out"; assert not P.same(N, O, {1, 2}) and O["1"]["role"] == "new"                                                                                # a changed role alone is uploaded
T = lambda s: time.strptime(s, "%Y-%m-%d %H:%M"); assert [P.public_due(T(s), t) for s, t in (("2027-01-03 03:30", ""), ("2027-01-03 04:30", ""), ("2027-01-03 05:30", "2027-01-03"), ("2027-01-10 09:30", "2027-01-03"), ("2027-01-04 04:30", ""))] == [False, True, False, True, False]   # public: once, on Sundays
print("check_push_datasets: PASS")
