#!/usr/bin/env bash
# Six-bit Tiny states (SM225). Evaluate frozen checkpoints, no training or selection.
set -u
# Run from the main checkout under Git Bash. Preserve original queue paths.
MAIN=$(pwd -W) || exit 1
[ -f "$MAIN/scripts/r01_queue.py" ] || exit 1
export SM225_MAIN="$MAIN"
WT=${MAIN%/*}/wt
TRACK_ROOT=$(cd "$(dirname "$0")/../../.." && pwd -W) || exit 1
TREES=${TRACK_ROOT%/sm225/anki-rwkv}
PY=$MAIN/.venv/Scripts/python.exe
QUEUE=$MAIN/scripts/r01_queue.py
R2=$WT/sm195-run          # extra pass + scorer run tree (SM197's)
R2_COMMIT=7b7a86c7
S=$TRACK_ROOT/artifacts/small-model/sm225
G=$S/gpu
DUMP=$TRACK_ROOT/work/sm225-dump/e732   # per-review dumps (dataset-derived: never committed)
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
USERS732=$WT/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
TINY=w64-c1-d2p1u1
REF=w8+s8hx8
F6=w8+lr2.16.4q6x8
EDGES=0,1,3,5,9,16,32,128,300,1000
TTH=$WT/sm217/work/sm217-train/sm217-thk2b/master.pth    # shipped Tiny two-head (sm217tth)
TTH_SHA=33f946e2c2b4982826d941223ca5706f7577de57f5550e8b11ffff780343c4d6
LOG=$G/launch-sm225-gpu.log
MINF=$G/gpu-minutes.jsonl

TIO=$TREES/sm223/anki-rwkv/work/sm223-train/sm223-rk2x/master.pth
P="Six-bit Tiny states (SM225): "
BUDGET_TOTAL=60
DRYRUN=${DRYRUN:-0}
mkdir -p "$G" "$DUMP"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm225-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm225 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM225 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ] || [ -e $MAIN/artifacts/factory-page/codex/PAUSE ]; }
used_minutes() { "$PY" -X utf8 -c "
import json, sys
try:
    import math; print(math.ceil(sum(json.loads(l)['minutes'] for l in open(sys.argv[1]) if l.strip())))
except FileNotFoundError:
    print(0)" "$MINF" | tr -d '\r'; }
note_minutes() {  # note_minutes WHAT T0_FILE: GPU minutes from the ticket's own start (written by the command) to now
  local t0; t0=$(cat "$2" 2>/dev/null | tr -d '\r'); [ -n "$t0" ] || return 0
  "$PY" -X utf8 -c "import json, sys, time; print(json.dumps({'what': sys.argv[1], 'start': int(sys.argv[2]), 'minutes': (time.time() - int(sys.argv[2])) / 60}))" "$1" "$t0" >> "$MINF"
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
  [ $(( $(used_minutes) + $1 )) -le "$BUDGET_TOTAL" ] && return 0
  log "GPU budget: $(used_minutes) of $BUDGET_TOTAL minutes used, $1 more expected"; return 1
}
q() {  # q MINUTES PURPOSE -- CMD...: one queue ticket; the command records its own start time
  local minutes=$1 purpose=$2; shift 3
  wait_free "$minutes" || return 1
  budget_ok "$minutes" || { log "STOP: GPU budget"; return 1; }
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner sm225 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm225/launch-sm225-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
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

score() {
  local tag=$1 pth=$2 label=$F6 minutes=20 set=732 pool=732 users=$USERS732 rows=$G/sm225-rows-732.jsonl cap=0.8 pass n prev=-1 target=723 dump="--dump $DUMP"
  for pass in 1; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label (session inputs) on the $set set${dump:+ with dump}, pass $pass, cap $cap" -- bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $WT/sm152/artifacts/small-model/sm152/users-smoke.json --model $tag=expertium:$TINY:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES $dump --time-limit 120 --out $rows && $PY -B -X utf8 $S/sm225_report.py parity $tag && cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$TINY:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES $dump --time-limit 1440 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target)"
    cap=0.92
  done

    [ "$DRYRUN" = 1 ] || [ "$(users_for "$rows" "$tag/$label@e2s-query")" = 723 ]
}
unset SM179_TIME_DATA GPU_R01_SHARED_DATA_PATH GPU_BATCH1_DATA_PATH SM216_RUN_TREE RWKV_NO_JIT EXPERTIUM_END_TO_START SM11_INPUTS
log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
stopped && die "pause or stop"
"$PY" -B -X utf8 "$S/sm225_report.py" check >> "$LOG" 2>&1 || die "input preflight"
score rk2x "$TIO" || die "Instant-Only parity or coverage"
score thk2b "$TTH" || die "two-head parity or coverage"
[ "$DRYRUN" = 1 ] && { log "DRYRUN OK"; exit 0; }
budget_ok 0 || die "budget"
"$PY" -B -X utf8 "$S/sm225_report.py" report >> "$G/report.out" 2>&1 || die "readout"
log "GPU minutes used: $(used_minutes)"
log "SM225 DONE"
