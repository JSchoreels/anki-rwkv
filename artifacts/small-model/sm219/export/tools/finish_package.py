"""(SM219 export: the SM217 recall-weighted Tiny pair, keys sm217tth (two-head, SM217 seed b of arm thk2) and sm217tio
(Instant-Only, SM217 seed b of arm tk0); copy of sm214/export/tools/finish_package.py (itself export-instant-lo's) with
the two entries and an evaluation reader for sm217-result.json members_seed_b + ensemble_seed_b.)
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
NOTICE = Path(os.environ.get("RC", "C:/Users/jonat/workspace/rc-sm219")) / "work/WEIGHTS-NOTICE.md"   # copy of the fork's file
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
KPASS = ("SM216's recall-weighted instant loss BCE(recall) + K x CE(grade | pass) (the binary recall LogLoss of p_imm plus "
         "K times the 4-class grade cross-entropy given a pass)")
MODELS = {
    "sm217tth": dict(name="the six-layer Tiny two-head model with session inputs, session-aware teacher, a curve-weighted "
                          "extra pass and a recall-weighted extra pass at K 0.2 (SM209 arm X2, SM217 thk2 seed 2026)",
                     heads=TWO, size="Tiny", result=("sm217", "thk2b", "two-head"), replaces="sm209tth", arch=TINY_ARCH,
                     rule="two-head model: the next family's Tiny two-head model (SM209 arm X2, sm209tth) plus one more "
                          "extra pass (5,500 user passes, 2,750 steps, seed 2026, hard labels, no teacher, session inputs "
                          "on, curve loss weighted 2) with the instant loss replaced by " + KPASS + " at K 0.2 (SM217 "
                          "arm thk2, seed b; GO seed-checked as a pair with sm217tio)." + BOTH + " In the Anki fork it is "
                          "the next family's Tiny two-head model, in the place of sm209tth."),
    "sm217tio": dict(name="the six-layer Tiny Instant-Only model with session inputs cooled down without the teacher "
                          "and a binary-recall-loss extra pass, K 0 (SM204 arm I, SM217 tk0 seed 2026)",
                     heads=ONE, size="Tiny", result=("sm217", "tk0b", "Instant-Only"), replaces="sm204tio",
                     arch=TINY_ARCH,
                     rule="instant-only model: the next family's Tiny Instant-Only model (SM204 arm I, sm204tio) plus "
                          "one extra pass (5,500 user passes, 2,750 steps, seed 2026, hard labels, no teacher, session "
                          "inputs on) with the instant loss replaced by " + KPASS + " at K 0, i.e. the binary recall "
                          "LogLoss only (SM217 arm tk0, seed b; GO seed-checked as a pair with sm217tth). The grade "
                          "split given a pass is no longer trained directly (accepted cost: grade given pass +0.42%, "
                          "4-class CE +0.17% vs sm204tio, inside the guards)." + INSTANT_ONLY + " In the Anki fork it is "
                          "the next family's Tiny RWKV-Instant model, in the place of sm204tio."),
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


def _sets(block, curve=None):
    """sm217-result.json sets (732_ref, 732_t24, decisive_ref): instant (+ curve for the two-head) vs the replaced key."""
    out = {}
    for name, st in block.items():
        heads = {"instant": st}
        if curve is not None:
            heads["curve"] = curve[name]
        out[name] = {"rule_users": st["rule_users"]}
        for head, h in heads.items():
            out[name][head] = {"value": h["pct"], "ci": h["ci"], "new_logloss": h["arm_logloss"],
                               "control_logloss": h["control_logloss"], "users_better": h["users_better"],
                               "users_worse": h["users_worse"]}
        if "grade_given_pass" in st:
            out[name]["rating_ce4"] = st["rating_ce4"]
            out[name]["grade_given_pass"] = st["grade_given_pass"]
    return out


def evaluation(m):
    """SM217 result JSON: the seed-b member vs the key it replaces (members_seed_b) and the seed-b pair vs the shipped
    Tiny instant ensemble (ensemble_seed_b); the export checks are SM219's (sm219-verdict.json)."""
    exp, tag, kind = m["result"]
    d = json.loads((WT / exp / f"artifacts/small-model/{exp}/{exp}-result.json").read_text(encoding="utf-8"))
    a = d["members_seed_b"][tag]
    pair = d["ensemble_seed_b"]["pairs"]["tk0b + thk2b"]
    rule = d["rule"]
    if kind == "two-head":
        member_rule = (f"two-head member valid: curve vs {m['replaces']} <= +{rule['curve'][0]}% (point) and CI upper "
                       f"<= +{rule['curve'][1]}% on all three sets, instant no worse than {m['replaces']}")
    else:
        member_rule = (f"Instant-Only member valid: instant gain <= {rule['gain']}% with the CI upper bound below 0 on "
                       f"all three sets vs {m['replaces']}")
    return {"scoring": SCORING,
            "source": f"anki-rwkv branch {exp}, artifacts/small-model/{exp}/RESULT.md and {exp}-result.json "
                      f"(members_seed_b {tag}, ensemble_seed_b tk0b + thk2b); export checks (answer-time head, "
                      "recalibration, member re-check, ensemble weight): branch sm219, RESULT.md and sm219-verdict.json",
            "against": f"{m['replaces']} (the shipped key it replaces)",
            "rule": f"free change, judged on the Tiny instant ensemble: GO when the pair's ensemble (logit average, "
                    f"weight {rule['weight']} on the Instant-Only) changes by <= {rule['gain']}% with the CI upper bound "
                    f"below 0 vs the shipped pair (sm204tio + sm209tth) on the 732 set at T24, both members valid "
                    f"({member_rule}; guards 4-class CE <= +{rule['guard_ce4_pct']}%, grade given pass <= "
                    f"+{rule['guard_grade_given_pass_pct']}%); seed-checked with a second seed (this package is seed b, "
                    "seed 2026)",
            "verdict": d["verdict"], "pre_registered": True, "seed": 2026, "member_verdict": a["verdict"],
            "guards": a["guards"],
            "sets": _sets(a["vs_shipped"], a.get("curve_vs_shipped")),
            "versus_replaced": {"key": m["replaces"], "report_only": False, "note": "the sets above are vs this key"},
            "ensemble": {"pair": "sm217tio + sm217tth", "vs_shipped_ensemble": pair["vs_shipped_ensemble"],
                         "vs_its_instant_only_alone": pair["vs_its_io_alone"], "weight": rule["weight"],
                         "users": d["ensemble_seed_b"]["users"], "set": "732 set at T24"}}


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
