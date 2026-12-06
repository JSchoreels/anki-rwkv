#!/bin/bash
# CPU scoring of the 100 ensemble training users (users-wfit.json = SM160's), the next-family Tiny two-head (sm197tth,
# tag tth-ctl) and the labels-only Tiny Instant-Only (sm204tio, tag io-lo), T24, with the per-review dump; 3 parallel
# chunks; then the weight fit (ens_report.py fit -> wfit-T24.json). Same scorer flags as rc-next-family/work/ens/
# run_wfit_cpu.sh (which fitted 0.72 for the sm189tio pair), run from the export-instant-lo tree (7b7a86c7 lineage, the
# same scorer code as wt/sm195-run), --device cpu. Outputs (dataset-derived dumps) in $S, outside the repo.
WT=C:/Users/jonat/workspace/wt/export-instant-lo
SRC=$WT/artifacts/small-model/export-instant-lo/ens
S=${ENS_DIR:-C:/Users/jonat/workspace/rc-instant-lo/work/ens}
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
TTH=C:/Users/jonat/workspace/wt/sm197/work/sm197-train/sm197-tth-ctl/master.pth
ILO=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm204-io-lo-p2/expertium/E89-F65e-F77a/master.pth
mkdir -p $S/dump
cd $WT || exit 1
for i in 0 1 2; do
  ( env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE \
      CUDA_VISIBLE_DEVICES= SM179_INPUTS=session PYTORCH_JIT=0 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 $PY -X utf8 scripts/small_model_heldout.py \
      --device cpu --pool 1500 --users-file $SRC/users-wfit-$i.json \
      --model tth-ctl=expertium:w64-c1-d2p1u1:$TTH --model io-lo=expertium:w64-c1-d2p1u1:$ILO \
      --only tth-ctl/w8+lr2.16.4q8x8 --only io-lo/w8+lr2.16.4q8x8 --inputs e2s-query --split-existing \
      --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000 --time-limit 30000 \
      --dump $S/dump/wfit --out $S/rows-wfit-$i.jsonl > $S/wfit-$i.out 2>&1; echo "exit $?" >> $S/wfit-$i.out ) &
done
wait
cat $S/rows-wfit-0.jsonl $S/rows-wfit-1.jsonl $S/rows-wfit-2.jsonl > $S/rows-wfit.jsonl
ENS_DIR=$S $PY -X utf8 $SRC/ens_report.py fit > $S/fit.out 2>&1; echo "fit exit $?" >> $S/fit.out
touch $S/WFIT-DONE
