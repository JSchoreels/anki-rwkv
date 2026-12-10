#!/bin/bash
# SM214 export (D-1209-03, D-1210-01): CPU export of the SM209 arm X2 Tiny two-head (seed a), key sm209tth, exactly the
# steps of export-instant-lo/run_cpu_export.sh (the D-1208-02 procedure, = rc-next-family/EXPORT.md):
#   1 package (export + fp32/int8 parity vs PyTorch on 3 held-out users + manifest)   scripts/small_model_export.py
#   2 canonical hand-written files (reference/, testvectors/check_*.py, make_testvectors.py, WEIGHTS-NOTICE.md)
#                                                                                       anki-rwkv main release/package/sources.py
#   3 synthetic test vectors (users 900001 / 900002 only) + the fork fixture <key>-vectors.json.gz
#   4 low-rank fixture <key>-lowrank-vectors.json.gz at the size's shipped state format (Tiny: t24)
#   5 check_testvectors.py (recurrent + parallel NumPy forms)
#   6 finish_package.py (neutral manifest, evaluation from sm209-result.json rule x2 seed a)
# Runs in the SM214 run tree wt/sm214-run (export-instant-lo lineage + the sm209tth entry); tools to_fixture.py and
# make_lowrank_vectors.py are export-instant-lo's, unchanged. No GPU (CUDA_VISIBLE_DEVICES empty).
# Output: $RC/models/<key>, $RC/fixtures, $RC/logs.   usage: bash run_cpu_export.sh [key]
set -u
WT=C:/Users/jonat/workspace/wt/sm214-run
RC=${RC:-C:/Users/jonat/workspace/rc-sm214}
E=$WT/artifacts/small-model/export-instant-lo   # to_fixture.py, make_lowrank_vectors.py (unchanged)
F=C:/Users/jonat/workspace/wt/sm214/artifacts/small-model/sm214/export/tools   # finish_package.py (sm209tth)
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
SOURCES=C:/Users/jonat/workspace/anki-rwkv/release/package/sources.py   # read only (main checkout)
FORKTOOLS=C:/Users/jonat/workspace/wt/fork-sm209tth/qt/tools         # read only
W=C:/Users/jonat/workspace/wt
export RC CUDA_VISIBLE_DEVICES= SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour PYTORCH_JIT=0 RWKV_NO_JIT=1
cd "$WT" || exit 1
declare -A ARCH=([sm209tth]=w64-c1-d2p1u1)
declare -A PROFILE=([sm209tth]=next-w64)
declare -A FMT=([sm209tth]=t24)
declare -A CKPT=([sm209tth]=$W/sm209/work/sm209-train/sm209-x2/master.pth)
declare -A SHA=([sm209tth]=ec767ed658ed2a50ea134c85e36481c08291452569309e80e3f2985411f2bc33)
KEYS=${*:-"sm209tth"}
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
