#!/bin/bash
# CPU export of sm242io and sm243io (92 inputs), steps as SM219's run_cpu_export.sh without the session inputs. usage: export.sh <key>
set -u
W=C:/Users/jonat/workspace/wt; WT=$W/sm245-run; RC=C:/Users/jonat/workspace/rc-sm245; PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe; H=$W/sm234-read/artifacts/small-model/sm245
SOURCES=C:/Users/jonat/workspace/anki-rwkv/release/package/sources.py; key=$1; case $key in sm242io) ARCH=w64;; sm243io) ARCH=w64-c1-d2p1u1;; *) exit 1;; esac
unset SM179_INPUTS; export CUDA_VISIBLE_DEVICES= RWKV_DELETED_CARDS=neighbour PYTORCH_JIT=0 RWKV_NO_JIT=1 OMP_NUM_THREADS=3
mkdir -p $RC/logs $RC/models $RC/fixtures; M=$RC/models/$key; L=$RC/logs/$key; cd $WT || exit 1
[ -f $M/manifest.json ] || $PY -X utf8 scripts/small_model_export.py package --checkpoint $H/masters/$key.pth --arch $ARCH --label $key --out $M > $L-package.log 2>&1 || { echo "STOP package"; tail -5 $L-package.log; exit 1; }
grep '\[package\]' $L-package.log | tail -3
$PY -X utf8 $SOURCES install --profile 2026-11-28-w64 $M > $L-install.log 2>&1 || { echo STOP install; tail -3 $L-install.log; exit 1; }
export RWKV_TESTVECTOR_DATA=C:/Users/jonat/workspace/rc-sm219/work/synth
$PY -X utf8 $M/testvectors/make_testvectors.py $M $M/testvectors 900001 900002 > $L-vectors.log 2>&1 || { echo STOP vectors; tail -5 $L-vectors.log; exit 1; }
$PY -X utf8 $M/testvectors/check_testvectors.py > $L-check.log 2>&1 || { echo STOP check; tail -5 $L-check.log; exit 1; }; tail -1 $L-check.log
$PY -X utf8 $H/finish_package.py $key || exit 1
