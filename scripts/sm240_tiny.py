"""Paired Tiny lapse memory screen (SM240). Factory packet, no CLI launch path."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path.cwd().resolve()
TREE = ROOT.parent / "wt/sm226-run"
REV = "5bacb65424d4a5b2c7995c5e2138ad1836fb797c"
SOURCE = "f07f68d9db24d3f13aefeaac5f7ff32116e1abebe886a4b4ad723a61185cda69"
TINY = "w64-c1-d2p1u1"
SEED = 2026
TRAIN, TEST, LENGTH, WARMUP = 768, 128, 16384, 1000
SPLIT = "0e41a6ae9d136d7884758477b166aa94734f473d8aeace2aa308ae4075e6bb29"
ARMS = {"A": (), "B": (0, 1, 2), "C": (3,), "D": (4, 5, 6)}
MASK = np.array([[j in cols for j in range(7)] for cols in ARMS.values()], np.float32)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def roster():
    # The source protocol authenticates the training membership. Never load a model from it.
    raw = (ROOT / "scripts/factory_live_train.py").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SOURCE, "changed training view helper")
    helper = {"__name__": "sm240_view"}
    exec(compile(raw, "factory_live_train.py", "exec"), helper)
    helper["source"](TREE, REV)
    path = helper["MODELS"] / "sm226-mix-p1/protocol.json"
    protocol = helper["load"](helper["pinned"](path,
        "afb01a75290def1f85f4fb49781f8067b9c88af27f45658761b396f6476b0e78"))
    module = helper["pinned"](ROOT / "scripts/training_exclusion.py",
        "eb61b1970a2071cdb2b82b9edf35e35a89f430dd03627cca9c6277ad6c7114a9")
    rule = {"__file__": str(module), "__name__": "sm240_rule"}
    exec(compile(module.read_bytes(), str(module), "exec"), rule)
    base, times = helper["BASE"], helper["TIMES"]
    require(rule["check_protocol"](protocol, require_public=True)
            and Path(protocol["dataset_path"]) == base and not protocol["evaluation_rows"]
            and not protocol["full_run"]["evaluate"], "training tier only")
    rule["verify_view"](times, times.name + "+dq08-v2")
    rows = protocol["rows"]
    require(len(rows) == len({r["user_id"] for r in rows}) == 8000, "training roster")
    users = [r["user_id"] for r in rows if r["train_range"][0] == 0
             and LENGTH <= r["train_range"][1] <= r["available_reviews"]]
    users.sort(key=lambda u: hashlib.sha256(f"SM240/{SEED}/{u}".encode()).digest())
    require(len(users) >= TRAIN + TEST, "insufficient histories")
    train, test = users[:TRAIN], users[TRAIN:TRAIN + TEST]
    require(digest([train, test]) == SPLIT, "changed pilot split")
    return base, times, train, test


def setup():
    # Use a dedicated interpreter. Never mutate the pinned worktree or register CUDA on CPU.
    require(__debug__ and not any(k in sys.modules for k in ("rwkv", "expertium")), "dirty process")
    for key in list(os.environ):
        if key.startswith(("SM179_", "GPU_", "EXPERTIUM_", "RWKV_")):
            del os.environ[key]
    os.environ.update(RWKV_NO_JIT="1", SM179_INPUTS="session", RWKV_DELETED_CARDS="neighbour")
    sys.path.insert(0, str(TREE))
    import torch
    from rwkv import data_processing, extra_inputs
    from expertium import variants
    for module in (variants, data_processing, extra_inputs):
        require(Path(module.__file__).resolve().is_relative_to(TREE.resolve()), "unexpected imports")
    torch.set_num_threads(1)
    return torch


class History:
    """One user only. Read before write, including when a card triggers the bit."""
    def __init__(self):
        self.cards = {}
        self.notes = {}

    def transform(self, card, note, state, days, rating):
        out = np.empty((len(card), 7), np.float32)
        for i, (c, n, s, d, r) in enumerate(zip(card, note, state, days, rating, strict=True)):
            if r not in (1, 2, 3, 4) or n is None or c is None:
                raise ValueError("invalid event")
            previous, failed, owner = self.cards.get(c, (0, 0, n))
            if owner != n:
                raise ValueError("card mapped to multiple notes")
            total, lapses, flagged = self.notes.get(n, (0, 0, False))
            others, bad = total - previous, lapses - failed
            out[i] = (math.log1p(previous), math.log1p(failed), failed / max(previous, 1),
                      flagged, math.log1p(others), math.log1p(bad), bad / max(others, 1))
            counts = int(s == 2 and d > 0)
            lapse = int(counts and r == 1)
            self.cards[c] = (previous + counts, failed + lapse, n)
            self.notes[n] = (total + counts, lapses + lapse, flagged or failed + lapse >= 8)
        return out


def dense_ids(frame):
    # The stock builder converts ids to int32. A truncated placeholder or raw id
    # must never turn two cards into siblings. Encode each stream in first-use order.
    import pandas as pd
    for col in ("card_id", "note_id", "deck_id", "preset_id"):
        require(frame[col].notna().all(), "missing ID")
        frame[col] = pd.factorize(frame[col], sort=False)[0]


def prefix_codes(sample, seed):
    """IDs and calendar phases must be invariant to new identities in a suffix."""
    import torch
    from rwkv.config import DAY_OFFSET_ENCODE_PERIODS, ID_ENCODE_DIMS, ID_SPLIT, RWKV_SUBMODULES
    codes = []
    for j, key in enumerate(RWKV_SUBMODULES):
        if key == "user_id":
            continue
        ids = sample.ids[key].long()
        gen = torch.Generator().manual_seed(seed * 32 + j)
        table = torch.randint(ID_SPLIT, (int(ids.max()) + 1, ID_ENCODE_DIMS[key]), generator=gen)
        codes.append(table[ids].float() - (ID_SPLIT - 1) / 2)
    calendar = torch.Generator().manual_seed(seed * 32 + 10)
    for period in DAY_OFFSET_ENCODE_PERIODS:
        phase = torch.randint(period, (1,), generator=calendar)
        for days in (sample.day_offsets, sample.day_offsets_first):
            angle = (2 * np.pi / period) * ((phase + days) % period)
            codes.append(torch.stack([angle.sin(), angle.cos()], dim=1))
    return torch.cat(codes, dim=1)


def pack(frame, uid, seed):
    import torch
    from rwkv.data_processing import create_sample
    from rwkv.prepare_batch import prepare
    require(frame["review_th"].tolist() == list(range(1, len(frame) + 1)), "incomplete prefix")
    dense_ids(frame)
    extra = History().transform(*(frame[x].tolist() for x in
                                  ("card_id", "note_id", "state", "elapsed_days", "rating")))
    sample = create_sample(uid, frame, [], torch.float32, "cpu")
    batch = prepare([sample], seed=seed)
    require(batch.start.shape == (sample.length, 98) and torch.isfinite(batch.start).all(), "input schema")
    batch.start[:, 30:] = prefix_codes(sample, seed)
    # This pilot never consumes future Curve labels. Erase them even on update rows.
    query = batch.labels[0, :, 6].bool()
    batch.labels[0, ~query] = 0
    idx = sample.review_ths.long() - 1
    expected = torch.tensor(frame["is_first_review"].to_numpy() == 0).nonzero().flatten()
    require(torch.equal(idx[query], expected) and torch.equal(idx[~query], torch.arange(len(frame)))
            and torch.equal(query, sample.skips) and query.any(), "query order")
    grades = torch.tensor(frame["rating"].to_numpy(), dtype=torch.long)[expected]
    require(torch.equal(batch.labels[0, query, 3].long(), grades)
            and torch.equal(batch.labels[0, query, 2].bool(), grades > 1)
            and torch.equal(batch.label_review_th[0, query].long(), expected + 1), "query labels")
    require(((grades >= 1) & (grades <= 4)).all(), "invalid target")
    return batch, torch.from_numpy(extra)[idx], expected.numpy(), grades.numpy()


def make_models(device):
    import torch
    from expertium.variants import build
    torch.manual_seed(SEED)
    model = build(TINY)
    require(model.zero_features == [22] and model.features2card[0].in_features == 98, "wrong Tiny")
    require(sum(p.numel() for p in model.parameters()) == 185825, "Tiny parameter count")
    stock = copy.deepcopy(model).eval().to(device)
    layer = model.features2card[0]
    expanded = torch.nn.Linear(105, layer.out_features)
    with torch.no_grad():
        expanded.weight.zero_()
        expanded.weight[:, :98].copy_(layer.weight)
        expanded.bias.copy_(layer.bias)
    model.features2card[0] = expanded
    models = [copy.deepcopy(model).to(device) for _ in ARMS]
    return stock, models


def predict(model, batch, extra=None, arm=None):
    import torch
    start = batch.start
    if extra is not None:
        start = torch.cat((start, extra * extra.new_tensor(MASK[arm])), 1)
    result = model.forward_batch_variant(start, batch.sub_gather, batch.sub_gather_lens,
                                         batch.time_shift_selects, batch.skips, batch.num_data)
    return result[3][0, batch.labels[0, :, 6].bool()]


def losses(logits, grade):
    import torch
    f = torch.nn.functional
    recall = (1 - logits.softmax(-1)[:, 0]).clamp(1e-5, 1 - 1e-5)
    y = (grade > 1).float()
    binary = f.binary_cross_entropy(recall, y, reduction="none")
    four = f.cross_entropy(logits, grade - 1, reduction="none")
    conditional = f.cross_entropy(logits[:, 1:], (grade - 2).clamp(min=0), reduction="none")
    return binary, four, conditional, recall


def step(model, batch, extra, grade, arm, optimizer, seed):
    import torch
    model.train()
    torch.manual_seed(seed)
    optimizer.zero_grad(set_to_none=True)
    logits = predict(model, batch, extra, arm)
    b, g, _, _ = losses(logits, grade)
    loss = (0.8 * b + 0.2 * g).mean()
    require(torch.isfinite(loss), "nonfinite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()), float(norm)


def compare_start(stock, models, batch, extra):
    import torch
    with torch.no_grad():
        # A check on output logits alone is vacuous at initialization because
        # Tiny's last layer is all zeros. Also check the live projection itself.
        original = stock.features2card[0](batch.start)
        reference = predict(stock, batch)
        for i, model in enumerate(models):
            packed = torch.cat((batch.start, extra * extra.new_tensor(MASK[i])), 1)
            torch.testing.assert_close(model.features2card[0](packed), original, rtol=2e-5, atol=2e-5)
            logits = predict(model.eval(), batch, extra, i)
            torch.testing.assert_close(logits, reference, rtol=2e-5, atol=2e-5)



def summarize(grade, values, mask):
    """Sufficient statistics per user and arm, including calibration bins."""
    b, g, c, p = (v[mask].astype(np.float64) for v in values)
    y = (grade[mask] > 1)
    buckets = np.minimum((10 * p).astype(int), 9)
    return np.r_[len(p), b.sum(), g.sum(), y.sum(), c[y].sum(),
                 np.bincount(buckets, weights=p-y, minlength=10)]


def report(rows):
    # Shape [user, arm, statistic]. Reuse one set of bootstrap draws for every contrast.
    rows = np.asarray(rows, np.float64)
    require(rows.shape == (TEST, 4, 15) and np.isfinite(rows).all(), "incomplete paired receipt")
    for col in (0, 3):
        require((rows[:, :, col] == rows[:, :1, col]).all(), "unmatched counts")
    v = rows.sum(axis=0)
    n = v[0, 0]
    if n == 0:
        return {"events": 0, "histories": 0}
    present = rows[:, 0, 0] > 0
    losses = rows[present, :, 1] / rows[present, :, 0]
    result = dict(events=int(n), histories=int(present.sum()), recalled=int(v[0, 3]), arms={})
    for i, name in enumerate(ARMS):
        result["arms"][name] = dict(logloss=v[i, 1]/n, mean_history=losses[:, i].mean(),
                                   grade=v[i, 2]/n, conditional=v[i, 4]/v[i, 3] if v[i, 3] else None,
                                   calibration=np.abs(v[i, 5:]).sum()/n, bias=v[i, 5:].sum()/n)
    return result


def verdict(rows):
    result = report(rows)
    require(result["histories"] == TEST and result["recalled"] > 0, "missing screen outcomes")
    a = result["arms"]["A"]
    sums = np.asarray(rows, np.float64)[:, :, 1]
    require((sums[:, 0] > 0).all(), "undefined reference loss")
    rng = np.random.default_rng(SEED)
    draws = sums[rng.integers(TEST, size=(10000, TEST))].sum(axis=1)
    for i, name in enumerate(ARMS):
        if i == 0:
            continue
        r = result["arms"][name]
        lo, hi = np.quantile(100 * (draws[:, i]/draws[:, 0] - 1), [0.05/6, 1 - 0.05/6])
        change = 100 * (r["logloss"]/a["logloss"] - 1)
        r.update(delta_pct=change, interval_pct=[lo, hi],
                 improved_histories=int((sums[:, i] < sums[:, 0]).sum()),
                 follow_up=bool(change <= -.05 and hi < 0 and r["calibration"] <= a["calibration"]
                                and r["grade"] < 1.005 * a["grade"]
                                and r["conditional"] < 1.01 * a["conditional"]))
    return result


def unique_notes(frame, cards):
    # Unknown notes use disjoint negative keys. Never pool missing identities or
    # depend on int32 truncation of historical placeholder values.
    known = cards.set_index("card_id")["note_id"].dropna().astype("int64")
    require(known.index.is_unique and (known >= 0).all(), "ambiguous note lookup")
    mapping = known.to_dict()
    frame["note_id"] = np.array([mapping.get(c, -1-int(c)) for c in frame.card_id], np.int64)


def read_prefix(base, uid):
    from rwkv import data_processing as dp, extra_inputs
    frame = dp.get_rwkv_data(base, uid).iloc[:LENGTH].copy()
    require(len(frame) == LENGTH and (frame.card_id >= 0).all(), "short or invalid prefix")
    unique_notes(frame, dp.read_user_metadata(base / "cards", uid))
    show, duration = (v[:LENGTH] for v in extra_inputs._time_frame(base, uid))
    require(np.array_equal(duration, frame.duration), "timing mismatch")
    ordered = np.r_[True, show[1:] >= np.maximum.accumulate(show + duration)[:-1]]
    return frame, ordered & (duration > 0) & (duration < 60000)


def screening_masks(extra, query, event, timing, warmup=WARMUP):
    x = extra[query].cpu().numpy()
    primary = event >= warmup
    # Prior lapse count is log1p-transformed. Threshold midway between counts 2 and 3.
    return dict(all=primary, strict_clock=primary & timing[event],
                difficult=primary & (x[:, 1] > math.log(3.5)),
                leech=primary & (x[:, 3] == 1), sibling=primary & (x[:, 4] > 0))


def run(folder, ticket):
    """Called only by factory_dispatch.execute after permit, queue and atomic start checks."""
    start = time.monotonic()
    require(__name__ == "factory_packet" and folder.name == "SM240-PAIR"
            and (folder/"admitted").read_text() == (folder/"executed").read_text() == ticket,
            "dispatcher binding")
    base, times, train, test = roster()
    torch = setup()
    os.environ["SM179_TIME_DATA"] = str(times)
    from rwkv.model import nvrtc
    nvrtc.register()
    nvrtc.set_max_timesteps(2 * LENGTH)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    evidence = paired(folder, base, train, test, "cuda", start)
    require(roster()[2:] == (train, test), "training source or membership changed")
    return evidence


def paired(folder, base, train, test, device, start):
    import torch
    require(len(train) == TRAIN and len(test) == TEST and len(set(train + test)) == TRAIN + TEST,
            "incomplete or overlapping histories")
    split = digest([train, test])
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    stock, models = make_models(device)
    optimizers = [torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.01) for m in models]
    training, scoring = np.zeros(4), np.zeros(4)
    train_labels, train_events = 0, 0
    counts = np.zeros(7, np.int64)
    readout = {}
    audit = hashlib.sha256()
    output = folder / "paired.jsonl"
    with output.open("x", encoding="utf-8") as log:
        for index, uid in enumerate(train + test):
            fitting = index < TRAIN
            require(time.monotonic() - start < 119*60, "screen timeout")
            frame, strict = read_prefix(base, uid)
            batch, extra, events, grades = pack(frame, uid, SEED + index)
            query = batch.labels[0, :, 6].bool()
            receipt = dict(index=index, phase="train" if fitting else "pilot", labels=len(events),
                           inputs=hashlib.sha256(batch.start.numpy().tobytes() + extra.numpy().tobytes()).hexdigest(),
                           outcomes=digest([uid, events.tolist(), grades.tolist()]))
            audit.update(receipt["outcomes"].encode())
            if fitting:
                train_labels += len(events)
                train_events += len(frame)
                counts += np.count_nonzero(extra[query].numpy(), axis=0)
                receipt["steps"] = {}
            else:
                masks = screening_masks(extra, query, events, strict, WARMUP)
                require(masks["all"].any(), "empty pilot history")
                receipt["metrics"] = {name: [] for name in masks}
            batch, extra = batch.to(device), extra.to(device)
            grade = torch.tensor(grades, device=device, dtype=torch.long)
            if index == 0:
                compare_start(stock, models, batch, extra)
            sync()
            for i, (name, model, opt) in enumerate(zip(ARMS, models, optimizers, strict=True)):
                before = time.monotonic()
                if fitting:
                    receipt["steps"][name] = step(model, batch, extra, grade, i, opt, SEED + index)
                else:
                    with torch.no_grad():
                        logits = predict(model.eval(), batch, extra, i)
                        require(torch.isfinite(logits).all(), "nonfinite scores")
                        values = [v.cpu().numpy() for v in losses(logits, grade)]
                    for key, mask in masks.items():
                        receipt["metrics"][key].append(summarize(grades, values, mask).tolist())
                sync()
                (training if fitting else scoring)[i] += time.monotonic() - before
            if index == TRAIN - 1:
                require((counts > 0).all(), "unobserved training features")
                for i, m in enumerate(models):
                    active = m.features2card[0].weight[:, 98:].detach().abs().sum(dim=0).ne(0)
                    require(np.array_equal(active.cpu().numpy(), MASK[i].astype(bool)), "mask drift")
                    require(all(torch.isfinite(p).all() for p in m.parameters()), "nonfinite parameters")
                    with (folder / f"arm-{list(ARMS)[i]}.pth").open("xb") as f:
                        torch.save(m.state_dict(), f)
            if not fitting:
                for key, values in receipt["metrics"].items():
                    readout.setdefault(key, []).append(values)
            log.write(json.dumps(receipt, allow_nan=False) + "\n")
            log.flush()
            if (index + 1) % 32 == 0:
                print(f"SM240 paired prefixes {index+1}/{TRAIN+TEST}", flush=True)
    require(train_events == TRAIN * LENGTH and len(readout["all"]) == TEST, "exposure")
    result = verdict(readout.pop("all"))
    seconds = time.monotonic() - start
    return dict(source=REV, pilot=split, device=device, outcomes=audit.hexdigest(), seed=SEED, arm_order=list(ARMS),
                checkpoints={name: hashlib.sha256((folder / f"arm-{name}.pth").read_bytes()).hexdigest()
                             for name in ARMS},
                train_events=train_events, train_labels=train_labels, training_seconds=training.tolist(),
                training_reviews_per_second=(train_events/training).tolist(),
                scoring_seconds=scoring.tolist(), total_seconds=seconds,
                shared_seconds=seconds-training.sum()-scoring.sum(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
                paired_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                training_feature_counts=counts.tolist(), primary=result,
                slices={key: report(rows) for key, rows in readout.items()})
