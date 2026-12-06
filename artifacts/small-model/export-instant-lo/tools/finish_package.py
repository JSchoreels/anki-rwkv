"""(export-instant-lo: the two labels-only Instant-Only models, SM204 arm I and SM205.)
Finish a next-family package after `small_model_export.py package` and the synthetic test vectors, as
artifacts/small-model/fork-rc/sm130_fork_package.py did for the 11-28 family: neutral names and "<workspace>" paths,
manifest "model", "evaluation" (from the experiment's result JSON), "use", "inputs" (show-time + session inputs +
leak-free), "testvectors", "files" re-hashed, WEIGHTS-NOTICE.md copied. Idempotent.

usage: python finish_package.py <package dir> <key>
"""
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

WT = Path("C:/Users/jonat/workspace/wt")
NOTICE = Path(os.environ.get("RC", "C:/Users/jonat/workspace/rc-instant-lo")) / "work/WEIGHTS-NOTICE.md"   # copy of the fork's file
FILES = ("architecture.json", "master.pth", "parity.json", "weights.f32.bin", "weights.int8.bin",
         "testvectors/user_900001.npz", "testvectors/user_900002.npz", "WEIGHTS-NOTICE.md")
SCORING = ("show-time inputs (e2s-query), leak-free (deleted cards: neighbour), the six session inputs on "
           "(SM179_INPUTS=session), int8 per-channel weights + int8 card/note state + int8 shift vectors (w8+s8hx8, "
           "REF) unless the set names the shipped state format (F6 = w8+lr2.16.4q6x8, T24 = w8+lr2.16.4q8x8), "
           "review-weighted LogLoss, paired user bootstrap 2,000 resamples, 95% intervals; value = 100 x (new / ref - 1) "
           "in %, negative = better")
TWO = ["curve", "instant", "rating"]
ONE = ["instant", "rating"]
INSTANT_ONLY = (" Its instant / rating head (p_imm, p_rating) is the product; its curve head was never trained, so "
                "never use p_curve, intervals or the 90% stability from it (the curve outputs in the test vectors only "
                "check the arithmetic).")
BOTH = " Its curve head (p_curve, intervals, S90) and its instant / rating head (p_imm, p_rating) are both the product."
LO = ("the same two-pass cool-down with hard labels only: no teacher (the show-time instant-only big model (SM99) "
      "teacher of the committed cool-down removed), session inputs on, same data stream, seed and steps")
TINY_ARCH = ("w64-c1-d2p1u1: the six-layer Tiny (streams card 1, deck 2, note 1, preset 1, user 1 layers, six "
             "interleaved layer steps) with 98 inputs; same card and note state as the six-layer Tiny (SM130)")
MODELS = {
    "sm204tio": dict(name="the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher "
                          "(SM204 arm I)", heads=ONE, size="Tiny", result=("sm204", "I", "io-lo_vs_sm189tio"),
                     replaces="sm189tio", arch=TINY_ARCH,
                     rule="instant-only model: the six-layer Tiny Instant-Only model with session inputs (SM183)'s "
                          "cool-down from its start checkpoint, rerun as " + LO + " (SM204 arm I, GO, D-1206-01)."
                          + INSTANT_ONLY + " In the Anki fork it is the next family's Tiny RWKV-Instant model, in "
                          "the place of the six-layer Tiny Instant-Only model with session inputs plus one extra pass "
                          "(SM189, sm189tio)."),
    "sm205sio": dict(name="the Small Instant-Only model with session inputs cooled down without the teacher (SM205)",
                     heads=ONE, size="Small", result=("sm205", "S", "io-lo_vs_sm197sio"), replaces="sm197sio",
                     arch="w64: the small model (5 streams, d_model 64) with 98 inputs; same state as Small",
                     rule="instant-only model: the Small Instant-Only model with session inputs (SM185)'s cool-down "
                          "from its start checkpoint, rerun as " + LO + " (SM205, GO, D-1206-02)." + INSTANT_ONLY +
                          " In the Anki fork it is the next family's Small RWKV-Instant model, in the place of the "
                          "Small Instant-Only model with session inputs plus one extra pass (SM197, sm197sio)."),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def neutral(text):
    text = re.sub(r"C:(?:\\\\|/)Users(?:\\\\|/)jonat(?:\\\\|/)workspace((?:(?:\\\\|/)[^\"\\\\/]+)*)",
                  lambda m: "<workspace>" + m.group(1).replace("\\\\", "/"), text)
    text = text.replace("/expertium/", "/run/").replace("expertium-iter53", "muon-iter53")
    text = text.replace('"expertium_catch_up"', '"catch_up"').replace('"expertium"', '"rwkv-small"')
    text = re.sub(r"expertium", "outside-research", text, flags=re.I)
    if "jonat" in text:
        raise SystemExit("a workspace path is left")
    return text


def r4(x):
    return round(float(x), 4)


def _sets(block):
    out = {}
    for name, st in block["sets"].items():
        h = st["instant"]
        out[name] = {"rule_users": st["rule_users"],
                     "instant": {"value": h["pct"], "ci": h["ci"], "new_logloss": h["arm_logloss"],
                                 "control_logloss": h["control_logloss"], "users_better": h["users_better"],
                                 "users_worse": h["users_worse"]}}
    return out


def evaluation(m):
    """SM204 / SM205 result JSON: the rule arm vs the committed cool-down (rule) and vs the key it replaces (report)."""
    exp, arm, versus = m["result"]
    d = json.loads((WT / exp / f"artifacts/small-model/{exp}/{exp}-result.json").read_text(encoding="utf-8"))
    a, r = d["rule"][arm], d["report_only"][versus]
    return {"scoring": SCORING, "source": f"anki-rwkv branch {exp}, artifacts/small-model/{exp}/RESULT.md and "
                                          f"{exp}-result.json (rule {arm}, report_only {versus})",
            "against": f"{a['control']} (the same cool-down with the teacher)",
            "rule": f"free change: GO when the instant change is <= {d['bar_instant']}% with the CI upper bound below 0 "
                    "on all three sets (732 set at REF, 732 set at the size's shipped format, decisive users at REF); "
                    "curve untrained (Instant-Only)",
            "verdict": a["verdict"], "pre_registered": True, "sets": _sets(a),
            "versus_replaced": {"key": m["replaces"], "against": r["control"], "report_only": True,
                                "sets": _sets(r)}}


def main(package, key):
    package = Path(package)
    m = MODELS[key]
    shutil.copy2(NOTICE, package / "WEIGHTS-NOTICE.md")
    parity = package / "parity.json"
    parity.write_text(neutral(parity.read_text(encoding="utf-8")), encoding="utf-8")
    man = json.loads(neutral((package / "manifest.json").read_text(encoding="utf-8")))
    spec = json.loads((package / "architecture.json").read_text(encoding="utf-8"))
    assert spec["card_features"] == 98 and spec.get("extra_inputs") == "session", key
    man.pop("evaluation", None)
    man["label"] = key
    man["model"] = m["name"]
    man["size"] = m["size"]
    man["evaluation"] = evaluation(m)
    man["use"] = {"heads": m["heads"], "rule": m["rule"], "architecture": m["arch"]}
    man["inputs"] = {
        "show_time_intervals": True,
        "rule": "trained with show-time intervals: the instant query row of review j and the curve query for review j "
                "use floor(max(elapsed_seconds_j - duration_j / 1000, 0)) seconds (previous answer to the moment "
                "review j is shown), its sin / cos, and the cumulative interval = the card's earlier answer-to-answer "
                "intervals + that show-time interval; update rows keep the answer-to-answer interval. The test vectors "
                "are built this way (testvectors/make_testvectors.py, the held-out scorer's --inputs e2s-query rows).",
        "session_inputs": "98 inputs (architecture.json card_features 98, extra_inputs \"session\"): the six session "
                          "columns of the training code's rwkv/extra_inputs.py (SM179_INPUTS=session) at input "
                          "indices 24..29 (sm179_gap, sm179_n10, sm179_n60, sm179_sess_min, sm179_sess_pos, "
                          "sm179_sess_again), from the show time (review id - duration, ms) and answer time of this "
                          "user's earlier reviews, z-scored with architecture.json inputs.session_scale; the same values "
                          "on a review's query row and update row; the card / note / deck / preset codes and the "
                          "calendar move to 30..97. Test vectors carry show_millis, duration_millis and ease per row.",
        "leak_free": "RWKV_DELETED_CARDS=neighbour: missing-ID flags (features 13-15) always 0",
    }
    man["testvectors"] = {"users": [900001, 900002],
                          "source": "synthetic users (no dataset data): scripts/synthetic_testvector_users.py (and its "
                                    "--show-time-layout copy for the show times), read through RWKV_TESTVECTOR_DATA "
                                    "and SM179_TIME_DATA; testvectors/check_testvectors.py PASS"}
    man["parity"] = json.loads(parity.read_text(encoding="utf-8"))
    man["files"] = {n: {"bytes": (package / n).stat().st_size, "sha256": sha256(package / n)} for n in FILES}
    text = json.dumps(man, indent=1, default=str)
    if re.search("expertium", text, re.I) or "jonat" in text:
        raise SystemExit("names left in the manifest")
    (package / "manifest.json").write_text(text, encoding="utf-8")
    print(f"[finish] {package}: {m['name']}, verdict {man['evaluation']['verdict']}, {len(man['files'])} files hashed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
