#!/bin/bash
# CPU export of the two labels-only Instant-Only models of the next family (D-1206-01, D-1206-02), exactly the steps of
# rc-next-family/EXPORT.md (2026-12-03) for sm189tio / sm197sio:
#   1 package (export + fp32/int8 parity vs PyTorch on 3 held-out users + manifest)   scripts/small_model_export.py
#   2 canonical hand-written files (reference/, testvectors/check_*.py, make_testvectors.py, WEIGHTS-NOTICE.md)
#                                                                                       anki-rwkv main release/package/sources.py
#   3 synthetic test vectors (users 900001 / 900002 only) + the fork fixture <key>-vectors.json.gz
#   4 low-rank fixture <key>-lowrank-vectors.json.gz at the size's shipped state format
#   5 check_testvectors.py (recurrent + parallel NumPy forms)
#   6 finish_package.py (neutral manifest, evaluation from sm204 / sm205 result JSON)
# No GPU (CUDA_VISIBLE_DEVICES empty). Output: $RC/models/<key>, $RC/fixtures, $RC/logs.
# usage: bash run_cpu_export.sh [key ...]      (default: both)
set -u
WT=C:/Users/jonat/workspace/wt/export-instant-lo
RC=${RC:-C:/Users/jonat/workspace/rc-instant-lo}
E=$WT/artifacts/small-model/export-instant-lo
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
SOURCES=C:/Users/jonat/workspace/anki-rwkv/release/package/sources.py   # read only (main checkout)
FORKTOOLS=C:/Users/jonat/workspace/wt/fork-next-family/qt/tools         # read only
W=C:/Users/jonat/workspace/wt
export RC CUDA_VISIBLE_DEVICES= SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour PYTORCH_JIT=0 RWKV_NO_JIT=1
cd "$WT" || exit 1
declare -A ARCH=([sm204tio]=w64-c1-d2p1u1 [sm205sio]=w64)
declare -A PROFILE=([sm204tio]=next-w64 [sm205sio]=next-w64)
declare -A FMT=([sm204tio]=t24 [sm205sio]=t24_q6)
declare -A CKPT=([sm204tio]=$W/sm179-run/artifacts/small-model/sm204-io-lo-p2/expertium/E89-F65e-F77a/master.pth
                 [sm205sio]=$W/sm179-run/artifacts/small-model/sm205-io-lo-p2/expertium/E89-F65e-F77a/master.pth)
declare -A SHA=([sm204tio]=2e2d8b16d2c2b60b478714d0bbeb78dca5556c916bec90adb8a4d7da6b8ce080
                [sm205sio]=27311904cfaf1418a7d024848c8ae6c51036b72ead9544661691f0e0d9b19487)
KEYS=${*:-"sm204tio sm205sio"}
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
  $PY -X utf8 "$E/tools/finish_package.py" "$M" $key || { echo "STOP: $key finish failed"; exit 1; }
  $PY -X utf8 "$SOURCES" check --profile "${PROFILE[$key]}" "$M" | tail -1
done
echo "EXPORT DONE $(date +%T)"
