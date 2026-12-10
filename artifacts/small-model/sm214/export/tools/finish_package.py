"""(SM214 export: the SM209 arm X2 Tiny two-head, key sm209tth; copy of export-instant-lo/tools/finish_package.py with
the sm209tth entry and an evaluation reader for sm209-result.json rule x2, seed a alone.)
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
NOTICE = Path(os.environ.get("RC", "C:/Users/jonat/workspace/rc-sm214")) / "work/WEIGHTS-NOTICE.md"   # copy of the fork's file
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
    "sm209tth": dict(name="the six-layer Tiny two-head model with session inputs, session-aware teacher and a "
                          "curve-weighted extra pass (SM207 arm T, SM209 arm X2)", heads=TWO, size="Tiny",
                     result=("sm209", "x2", "a", "x2_vs_sm197tth"), replaces="sm197tth", arch=TINY_ARCH,
                     rule="two-head model: the six-layer Tiny two-head model with session inputs cooled down with the "
                          "session-aware teacher, the Big two-head model with session inputs (SM187) (SM207 arm T, seed "
                          "2025), then SM197's extra pass (5,500 user passes, 2,750 steps, seed 2025, hard labels, no "
                          "teacher, session inputs on) with the curve loss weighted 2 (SM209 arm X2, seed a; GO, "
                          "D-1209-03, D-1210-01)." + BOTH + " In the Anki fork it is the next family's Tiny two-head "
                          "model, in the place of the six-layer Tiny two-head model with session inputs plus one extra "
                          "pass (SM197, sm197tth)."),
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


def _sets2(block):
    """sm209-result.json sets: both heads (two-head model)."""
    out = {}
    for name, st in block.items():
        out[name] = {"rule_users": st["rule_users"], "seeds": st.get("seeds")}
        for head in ("instant", "curve"):
            h = st[head]
            out[name][head] = {"value": h["pct"], "ci": h["ci"], "new_logloss": h["arm_logloss"],
                               "control_logloss": h["control_logloss"], "users_better": h["users_better"],
                               "users_worse": h["users_worse"]}
    return out


def evaluation(m):
    """SM209 result JSON: arm X2 seed a alone vs the matched retrained control c1 (rule), and the two-seed arm vs the key
    it replaces (report only)."""
    exp, arm, seed, versus = m["result"]
    d = json.loads((WT / exp / f"artifacts/small-model/{exp}/{exp}-result.json").read_text(encoding="utf-8"))
    a, r = d["rule"][arm], d["report_only"][versus]
    return {"scoring": SCORING, "source": f"anki-rwkv branch {exp}, artifacts/small-model/{exp}/RESULT.md and "
                                          f"{exp}-result.json (rule {arm} seed_alone {seed}, report_only {versus}); "
                                          "export choice and answer-time head: branch sm214, RESULT.md",
            "against": f"{a['control']} (control {d['control']}; scores within 0.0003% of {m['replaces']})",
            "rule": f"free change: GO when one head changes by <= {d['gain_bar']}% with the CI upper bound below 0 on "
                    "all three sets (732 set at REF, 732 set at T24, decisive users at REF) and the other head is no "
                    f"worse (change <= +{d['other_head_limit'][0]}%, CI upper bound <= +{d['other_head_limit'][1]}%); "
                    "the arm passed with two seeds and each seed passed alone; this package is seed a",
            "verdict": a["verdict"], "pre_registered": True, "seed": seed,
            "sets": _sets2(a["seed_alone"][seed]),
            "versus_replaced": {"key": m["replaces"], "against": r["control"], "report_only": True,
                                "arm": r["arm"], "sets": _sets2(r["sets"])}}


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
