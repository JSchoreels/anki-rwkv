#!/usr/bin/env bash
# One extra continued-training pass on the next-family candidates (SM197): every GPU step, then the CPU read-out
# (design.md). SM195's launcher pattern, SM195's run tree (wt/sm195-run, read-only). One detached launcher; every GPU
# step is one scripts/r01_queue.py ticket (owner sm197, claim gpu, cap 0.8; scorer retry passes 0.92 for memory only),
# purpose prefix "One extra pass on the next-family candidates (SM197): ".
#
#   DRYRUN=1 bash launch-sm197-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm197-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm197/artifacts/small-model/sm197/gpu/STOP  (no new ticket starts; a running
#         training finishes its ticket (45-80 min, no snapshots); a stopped or failed training restarts from scratch)
# Log patterns: done "SM197 DONE", stopped or failed "SM197 STOP" (cause on an earlier line starting "STOP:").
# Arms (ARMS, default "sio tth tio"): sio = Small Instant-Only with session inputs (SM185) + one pass (decides);
# tth = six-layer Tiny two-head with session inputs (SM183) + one pass (decides, if the budget allows); tio = the start
# side of six-layer Tiny Instant-Only with session inputs (SM183) on the decisive users (completes Part 1).
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL (480 = the 8 h hard stop), else STOP.
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window.
# Do not edit scripts/ expertium/ rwkv/ of the run tree (wt/sm195-run) while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm195-run
RUN_COMMIT=${RUN_COMMIT_OVERRIDE:-7b7a86c7}
S=C:/Users/jonat/workspace/wt/sm197/artifacts/small-model/sm197
G=$S/gpu
W=C:/Users/jonat/workspace/wt/sm197/work
TR=$W/sm197-train
BLOCK=$R/artifacts/small-model/sm135/sm135_block.py
SC=$R/scripts/small_model_heldout.py
TRAIN=$R/scripts/sm195_train.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
RS=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model
BASE_SIO=$RS/sm185-io-ses-p2/expertium/$TRACK/master.pth
BASE_SIO_SHA=aa6e61ce67d07358337c98496d0ab68aa9e40acb11534de4c03242bdef8990b8
BASE_TTH=$RS/sm183-th-ses-p2/expertium/$TRACK/master.pth
BASE_TTH_SHA=39e59bb35ac528187c902b426da6ae7045e7efd8b192bcddb01bd5a1f83f1326
BASE_TIO=$RS/sm183-io-ses-p2/expertium/$TRACK/master.pth
BASE_TIO_SHA=8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19
SMALL=w64
TINY=w64-c1-d2p1u1
REF=w8+s8hx8
F6=w8+lr2.16.4q6x8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
LOG=$G/launch-sm197-gpu.log
MINF=$G/gpu-minutes.jsonl
P="One extra pass on the next-family candidates (SM197): "
DRYRUN=${DRYRUN:-0}
ARMS=${ARMS:-sio tth tio}
BUDGET_TOTAL=${BUDGET_TOTAL:-480}
mkdir -p "$G" "$TR"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm197-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM197 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
used_minutes() { "$PY" -X utf8 -c "
import json, sys
try:
    print(round(sum(json.loads(l)['minutes'] for l in open(sys.argv[1]) if l.strip())))
except FileNotFoundError:
    print(0)" "$MINF" | tr -d '\r'; }
note_minutes() {
  local t0; t0=$(cat "$2" 2>/dev/null | tr -d '\r'); [ -n "$t0" ] || return 0
  "$PY" -X utf8 -c "import json, sys, time; print(json.dumps({'what': sys.argv[1], 'start': int(sys.argv[2]), 'minutes': round((time.time() - int(sys.argv[2])) / 60, 1)}))" "$1" "$t0" >> "$MINF"
  rm -f "$2"
}
wait_free() {  # wait_free MINUTES: until no quiet window is on or starts within MINUTES
  local b
  while true; do
    stopped && { log "STOP file present"; return 1; }
    b=$(block)
    case "$b" in NOW*) log "quiet window on ($b); waiting"; sleep 300; continue;; esac
    [ "${b#NEXT }" -ge $(( $1 + 5 )) ] && return 0
    log "next quiet window in ${b#NEXT } min (< $1 + 5 min needed); waiting"; sleep 300
  done
}
budget_ok() {  # budget_ok MINUTES: the minutes used + MINUTES fit in BUDGET_TOTAL
  [ "$DRYRUN" = 1 ] && return 0
  [ $(( $(used_minutes) + $1 )) -le "$BUDGET_TOTAL" ]
}
q() {  # q MINUTES PURPOSE -- CMD...: one queue ticket; the command records its own start time
  local minutes=$1 purpose=$2; shift 3
  wait_free "$minutes" || return 1
  budget_ok "$minutes" || { log "STOP: GPU budget: $(used_minutes) of $BUDGET_TOTAL minutes used, $minutes more expected for: $purpose"; return 1; }
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner sm197 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm197/launch-sm197-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
train() {  # train NAME ARCH BASE LOSS MAXREV MINUTES: one ticket (no snapshots: a failed or stopped run restarts)
  local name=$1 arch=$2 base=$3 loss=$4 maxrev=$5 minutes=$6
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  [ -n "$maxrev" ] || { log "STOP: no review cap for $name (the smoke writes gpu/max-reviews-tth)"; return 1; }
  q "$minutes" "train $name ($arch, loss $loss, session inputs, SM189's recipe without writers, 5,000 gate users, max $maxrev reviews)" -- \
    bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $TRAIN --arm ctl --arch $arch --loss $loss --source user_id:0 --base $base --out $TR/$name --max-reviews $maxrev --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
  [ "$DRYRUN" = 1 ] && return 0
  [ "$(status_of "$name")" = complete ] || { log "STOP: $name did not complete (see $G/train-$name.out)"; return 1; }
  cp "$TR/$name/result.json" "$G/train-$name-result.json"
  log "$name complete: $(tail -1 "$G/train-$name.out" | tr -d '\r' | cut -c1-240)"
}
users_for() {  # users_for ROWS LABEL: users with a benchmark row of that label
  "$PY" -X utf8 -c "
import json, sys
n = set()
try:
    for r in map(json.loads, open(sys.argv[1], encoding='utf-8')):
        if 'benchmark' in r and r['label'] == sys.argv[2]: n.add(r['user_id'])
except FileNotFoundError:
    pass
print(len(n))" "$1" "$2" | tr -d '\r'
}
score() {  # score SET TAG ARCH PTH LABEL MINUTES: one model per ticket; retry passes for memory
  local set=$1 tag=$2 arch=$3 pth=$4 label=$5 minutes=$6 cap=0.8 pass n prev=-1 pool users rows target
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm197-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm197-rows-732.jsonl; target=723;;
  esac
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label (session inputs) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$arch:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}
run_arm() {
  case "$1" in
    sio)
      train sm197-sio-ctl $SMALL "$BASE_SIO" instant 40960 80 || return 1
      local M=$TR/sm197-sio-ctl/master.pth
      score 732 sio-ctl $SMALL "$M" $REF 20 || return 1
      score decisive sio-ctl $SMALL "$M" $REF 25 || return 1
      score 732 sio-ctl $SMALL "$M" $F6 25 || return 1
      score 732 start-sm185-io $SMALL "$BASE_SIO" $F6 25 || return 1;;
    tth)
      local cap; cap=$(cat "$G/max-reviews-tth" 2>/dev/null | tr -d '\r'); [ "$DRYRUN" = 1 ] && cap=${cap:-81920}
      train sm197-tth-ctl $TINY "$BASE_TTH" both "$cap" 60 || return 1
      local M=$TR/sm197-tth-ctl/master.pth
      score 732 tth-ctl $TINY "$M" $REF 15 || return 1
      score decisive tth-ctl $TINY "$M" $REF 22 || return 1
      score 732 tth-ctl $TINY "$M" $T24 18 || return 1;;
    tio)
      score decisive start-sm183-io $TINY "$BASE_TIO" $REF 22 || return 1;;
  esac
  log "arm $1 done; GPU minutes so far $(used_minutes)"
}

log "launch (DRYRUN=$DRYRUN, ARMS=$ARMS, BUDGET_TOTAL=$BUDGET_TOTAL)"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$RUN_COMMIT" ] || die "run tree HEAD is not $RUN_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm197_gpu_check.py sm197_report.py sm197_part1.py launch-sm197-gpu.sh users-decisive.json design.md)" ] || die "sm197 files have uncommitted edits"
[ "$(sha256sum "$BASE_SIO" | cut -c1-64)" = "$BASE_SIO_SHA" ] || die "Small Instant-Only with session inputs (SM185) changed"
[ "$(sha256sum "$BASE_TTH" | cut -c1-64)" = "$BASE_TTH_SHA" ] || die "six-layer Tiny two-head with session inputs (SM183) changed"
[ "$(sha256sum "$BASE_TIO" | cut -c1-64)" = "$BASE_TIO_SHA" ] || die "six-layer Tiny Instant-Only with session inputs (SM183) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RUN_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. GPU smoke: training memory and path of both new controls, the scorer reproduces the committed starting rows
if [ ! -e "$G/smoke-ok" ]; then
  q 15 "GPU smoke (training memory of both controls on the longest gate user, committed starting rows reproduced)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm197_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm197.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi
# 2. the arms (a budget stop on tth or tio ends the GPU part but still runs the read-out)
for a in $ARMS; do
  if ! run_arm "$a"; then
    [ "$a" = sio ] && die "arm sio"
    stopped && die "STOP file"
    log "arm $a not finished (budget or failure); read-out with what is there"
    break
  fi
done
# 3. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm197_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep -m4 '^\*\*' "$S/sm197-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM197 DONE"
