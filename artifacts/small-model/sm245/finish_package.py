"""Finish the packages sm242io / sm243io after small_model_export.py package and the synthetic vectors, with the helpers of the SM219 export."""
import importlib.util, json, re, sys
from pathlib import Path
H = Path(__file__).resolve().parent; RC = Path("C:/Users/jonat/workspace/rc-sm245")
spec = importlib.util.spec_from_file_location("f", "C:/Users/jonat/workspace/wt/sm219/artifacts/small-model/sm219/export/tools/finish_package.py"); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
key = sys.argv[1]; P = RC / "models" / key; S = H.parent
load = lambda p: json.loads((S / p).read_text(encoding="utf-8"))
R4 = lambda v: [round(float(x), 4) for x in v]
K = ("instant loss = binary recall LogLoss + 0.2 x grade cross-entropy given a pass (K 0.2), two-pass 32k Muon cool-down on 8,000 filtered public histories (training exclusion "
     "DQ08), hard labels, no teacher, seed 2026, show-time inputs, the six session inputs masked to 0 in training and removed from the exported input layer (92 inputs).")
ONLY = " Its instant / rating head (p_imm, p_rating) is the product; its curve head was never trained and must not schedule."
if key == "sm242io":
    a, b, d = load("sm242/score/readout.json"), load("sm242/score-b/readout.json"), load("sm242/gpu/readout-decisive.json")
    m = dict(name="the Small Instant-Only model without session inputs, 20% grade weight (SM242)", size="Small", replaces="sm113", arch="w64: the small model, 92 inputs; same architecture, size and state as the longer Small Instant-Only model (SM113)",
             rule="instant-only model: " + K + ONLY + " In the Anki fork it is the Small RWKV-Instant model, in the place of sm113.")
    ev = {"against": "the longer Small Instant-Only model (sm113)", "state": "w8+lr2.16.4q6x8 (F6) on 723 users; w8+s8hx8 (REF) on the 761-user set",
          "question_time_723": R4(a["question"]["vs_app"]), "previous_answer_723": R4(a["previous"]["vs_app"]), "question_time_761": d["mix-app"]["logloss"],
          "second_seed_question_time_723": R4(b["question"]["vs_app"]), "second_seed_previous_answer_723": R4(b["previous"]["vs_app"]),
          "vs_full_grade_weight_control": {"question_time_723": R4(a["question"]["vs_control"]), "four_grade": R4(a["four_grade"]), "grade_given_pass": R4(a["grade_given_pass"])}}
else:
    a, p, q = load("sm243/score/readout.json"), load("sm243/gpu/readout-pair.json"), load("sm243/gpu/readout-pair-b.json")
    m = dict(name="the six-layer Tiny Instant-Only model without session inputs, 20% grade weight (SM243)", size="Tiny", replaces="sm130io", arch="w64-c1-d2p1u1: the six-layer Tiny, 92 inputs; same architecture, size and state as sm130io",
             rule="instant-only model: " + K + ONLY + " In the Anki fork it is the Tiny RWKV-Instant model, in the place of sm130io, blended with sm130th on the logit.")
    ev = {"against": "the pair sm130io (weight 0.69) + sm130th", "state": "w8+lr2.16.4q8x8 (T24)", "pair_question_time_723": p["new_pair"], "second_seed_pair_question_time_723": q["new_pair"], "alone_vs_sm130io_question_time_723": R4(a["question"]["vs_app"]),
          "vs_full_grade_weight_control": {"question_time_723": R4(a["question"]["vs_control"]), "four_grade": R4(a["four_grade"]), "grade_given_pass": R4(a["grade_given_pass"])}}
    g = S / "sm243/gpu/readout-gaps.json"
    if g.exists(): G = json.loads(g.read_text()); ev.update(pair_previous_answer_723=G["previous"]["change"], pair_question_time_761=G["wide"]["change"])
parity = P / "parity.json"; parity.write_text(F.neutral(parity.read_text(encoding="utf-8")), encoding="utf-8")
man = json.loads(F.neutral((P / "manifest.json").read_text(encoding="utf-8"))); arch = json.loads((P / "architecture.json").read_text(encoding="utf-8")); assert arch["card_features"] == 92 and not arch.get("extra_inputs"), arch.get("extra_inputs")
man.update(label=key, model=m["name"], size=m["size"])
man["evaluation"] = {"scoring": "instant LogLoss, show-time inputs, leak-free, review-weighted, 100 x (new / ref - 1) in %, [value, 95% CI low, high], paired user bootstrap, 10,000 resamples; public histories reused for model selection", "verdict": "GO, confirmed on a second seed", **ev}
man["use"] = {"heads": ["instant", "rating"], "rule": m["rule"], "architecture": m["arch"]}
man["inputs"] = {"show_time_intervals": True, "rule": "trained with show-time intervals: the instant query row of review j uses floor(max(elapsed_seconds_j - duration_j / 1000, 0)) seconds (previous answer to the moment review j is shown); update rows keep the answer-to-answer interval.",
                 "leak_free": "RWKV_DELETED_CARDS=neighbour: missing-ID flags (features 13-15) always 0", "session_inputs": False}
src = json.loads((H / "masters/sources.json").read_text())[key]; man["checkpoint_source"] = {"training_checkpoint_sha256": src, "conversion": "session columns 24-29 (all zero) removed from features2card.0.weight, every other tensor unchanged (branch sm234-read, sm245/convert.py)"}
man["testvectors"] = {"users": [900001, 900002], "source": "synthetic users (no dataset data), read through RWKV_TESTVECTOR_DATA; testvectors/check_testvectors.py PASS"}
man["parity"] = json.loads(parity.read_text(encoding="utf-8"))
import shutil; shutil.copy2("C:/Users/jonat/workspace/rc-sm219/work/WEIGHTS-NOTICE.md", P / "WEIGHTS-NOTICE.md")
man["files"] = {n: {"bytes": (P / n).stat().st_size, "sha256": F.sha256(P / n)} for n in F.FILES}
t = F.neutral(json.dumps(man, indent=1, default=str)); assert not re.search("expertium|jonat", t, re.I); (P / "manifest.json").write_text(t, encoding="utf-8"); print("finished", key, man["evaluation"]["verdict"])
