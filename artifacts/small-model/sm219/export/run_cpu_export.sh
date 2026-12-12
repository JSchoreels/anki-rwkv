#!/bin/bash
# SM219 export (D-1208-02 procedure, precedent SM214 / D-1210-03): CPU export of the SM217 recall-weighted Tiny pair,
# keys sm217tth (two-head, SM217 seed b of arm thk2, replaces sm209tth) and sm217tio (Instant-Only, SM217 seed b of arm
# tk0, replaces sm204tio); a copy of sm214/export/run_cpu_export.sh with the two keys (= export-instant-lo's steps):
#   1 package (export + fp32/int8 parity vs PyTorch on 3 held-out users + manifest)   scripts/small_model_export.py
#   2 canonical hand-written files (reference/, testvectors/check_*.py, make_testvectors.py, WEIGHTS-NOTICE.md)
#                                                                                       anki-rwkv main release/package/sources.py
#   3 synthetic test vectors (users 900001 / 900002 only) + the fork fixture <key>-vectors.json.gz
#   4 low-rank fixture <key>-lowrank-vectors.json.gz at the size's shipped state format (Tiny: t24)
#   5 check_testvectors.py (recurrent + parallel NumPy forms)
#   6 finish_package.py (neutral manifest, evaluation from sm217-result.json members_seed_b + ensemble_seed_b)
# Runs in the SM219 run tree wt/sm219-run (sm214-run lineage + the sm217tth / sm217tio entries); tools to_fixture.py and
# make_lowrank_vectors.py are export-instant-lo's, unchanged. No GPU (CUDA_VISIBLE_DEVICES empty).
# Output: $RC/models/<key>, $RC/fixtures, $RC/logs.   usage: bash run_cpu_export.sh [key ...]
set -u
WT=C:/Users/jonat/workspace/wt/sm219-run
RC=${RC:-C:/Users/jonat/workspace/rc-sm219}
E=$WT/artifacts/small-model/export-instant-lo   # to_fixture.py, make_lowrank_vectors.py (unchanged)
F=C:/Users/jonat/workspace/wt/sm219/artifacts/small-model/sm219/export/tools   # finish_package.py (sm217tth, sm217tio)
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
SOURCES=C:/Users/jonat/workspace/anki-rwkv/release/package/sources.py   # read only (main checkout)
FORKTOOLS=C:/Users/jonat/workspace/wt/fork-sm217/qt/tools         # read only
W=C:/Users/jonat/workspace/wt
export RC CUDA_VISIBLE_DEVICES= SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour PYTORCH_JIT=0 RWKV_NO_JIT=1
cd "$WT" || exit 1
declare -A ARCH=([sm217tth]=w64-c1-d2p1u1 [sm217tio]=w64-c1-d2p1u1)
declare -A PROFILE=([sm217tth]=next-w64 [sm217tio]=next-w64)
declare -A FMT=([sm217tth]=t24 [sm217tio]=t24)
declare -A CKPT=([sm217tth]=$W/sm217/work/sm217-train/sm217-thk2b/master.pth [sm217tio]=$W/sm217/work/sm217-train/sm217-tk0b/master.pth)
declare -A SHA=([sm217tth]=33f946e2c2b4982826d941223ca5706f7577de57f5550e8b11ffff780343c4d6 [sm217tio]=fb453127053689ce4dce00df5c7fcb1ab14ea84f2848b1746377eebe8e2d8beb)
KEYS=${*:-"sm217tth sm217tio"}
for key in $KEYS; do
  L=$RC/logs/$key; M=$RC/models/$key
  echo "=== $key $(date +%T)"
  got=$(sha256sum "${CKPT[$key]}" | cut -d' ' -f1)
  [ "$got" = "${SHA[$key]}" ] || { echo "STOP: $key checkpoint sha256 $got != ${SHA[$key]}"; exit 1; }
  if [ ! -f "$M/manifest.json" ]; then
    $PY -X utf8 scripts/small_model_export.py package --checkpoint "${CKPT[$key]}" --arch "${ARCH[$key]}" --label $key \
      --out "$M" > "$L-package.log" 2>&1 || { echo "STOP: $key package failed (see $L-package.log)"; exit 1; }
  fi
  grep '\[package\]' "$L-package.log"
  $PY -X utf8 "$SOURCES" install --profile "${PROFILE[$key]}" "$M" > "$L-install.log" 2>&1 || { echo "STOP: install"; exit 1; }
  ( export RWKV_TESTVECTOR_DATA=$RC/work/synth SM179_TIME_DATA=$RC/work/synth-time
    $PY -X utf8 "$M/testvectors/make_testvectors.py" "$M" "$M/testvectors" 900001 900002 2>&1 | grep -v "Warning\|np.exp" \
      > "$L-make_testvectors.log"; [ "${PIPESTATUS[0]}" = 0 ] || exit 1
    $PY -X utf8 "$E/tools/to_fixture.py" "$M" "$RC/fixtures/$key-vectors.json.gz" --limit 500 > "$L-to_fixture.log" 2>&1 ) \
    || { echo "STOP: $key test vectors / fixture failed (see $L-make_testvectors.log, $L-to_fixture.log)"; exit 1; }
  tail -2 "$L-make_testvectors.log"; tail -1 "$L-to_fixture.log"
  ( export SM179_TIME_DATA=$RC/work/synth-time
    $PY -X utf8 "$E/tools/make_lowrank_vectors.py" "$M" "$RC/work/synth" "$RC/fixtures/$key-lowrank-vectors.json.gz" 500 \
      "${FMT[$key]}" "$FORKTOOLS" 900001 900002 2>&1 | grep -v "Warning\|np.exp" > "$L-lowrank.log"; exit "${PIPESTATUS[0]}" ) \
    || { echo "STOP: $key low-rank fixture failed (see $L-lowrank.log)"; exit 1; }
  tail -2 "$L-lowrank.log"
  ( $PY -X utf8 "$M/testvectors/check_testvectors.py" 2>&1 | grep -v "Warning\|np.exp" > "$M/testvectors/check_testvectors.log"; exit "${PIPESTATUS[0]}" ) \
    || { echo "STOP: $key check_testvectors failed"; exit 1; }
  tail -1 "$M/testvectors/check_testvectors.log"
  $PY -X utf8 "$F/finish_package.py" "$M" $key || { echo "STOP: $key finish failed"; exit 1; }
  $PY -X utf8 "$SOURCES" check --profile "${PROFILE[$key]}" "$M" | tail -1
done
echo "EXPORT DONE $(date +%T)"
