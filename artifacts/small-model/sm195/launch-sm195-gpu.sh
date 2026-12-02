#!/usr/bin/env bash
# Top-down write-back on Small (SM195): every GPU step, then the CPU read-out (design.md). SM189's launcher with the
# Small sources. One detached launcher; every GPU step is one scripts/r01_queue.py ticket (owner sm195, claim gpu, cap
# 0.8; scorer retry passes 0.92 for memory only), purpose prefix "Top-down write-back on Small (SM195): ".
#
#   DRYRUN=1 bash launch-sm195-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm195-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm195/artifacts/small-model/sm195/gpu/STOP  (no new ticket starts; a running
#         training is not interrupted (1-3 h, no snapshots); a stopped or failed training restarts from scratch)
# Log patterns: done "SM195 DONE", stopped or failed "SM195 STOP" (cause on an earlier line starting "STOP:").
# Arms (ARMS, default "th io"): th = Small two-head with session inputs (SM185) + write-back vs its matched control
# (decides); io = Small Instant-Only with session inputs (SM185) + write-back vs its matched control, started only if the
# GPU minutes used so far + IO_EST fit in BUDGET_TOTAL (default 600 = the 10 h hard stop of the brief).
# Every ticket also needs (used minutes + its expected minutes) <= BUDGET_TOTAL, else STOP.
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window.
# Do not edit scripts/ expertium/ rwkv/ of the run tree (wt/sm195-run) while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm195-run
RUN_COMMIT=${RUN_COMMIT_OVERRIDE:-7b7a86c7}
S=C:/Users/jonat/workspace/wt/sm195/artifacts/small-model/sm195
G=$S/gpu
W=C:/Users/jonat/workspace/wt/sm195/work
TR=$W/sm195-train
DUMP=$W/sm195-dump
BLOCK=$R/artifacts/small-model/sm135/sm135_block.py
SC=$R/scripts/small_model_heldout.py
TRAIN=$R/scripts/sm195_train.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
ARCH=w64
SOURCE=user_id:2
BASE_TH=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm185-th-ses-p2/expertium/$TRACK/master.pth
BASE_TH_SHA=9504350c0baba2e72ce837c85ec5e979f71e429c134a9462cd70a2c97be0f656
BASE_IO=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm185-io-ses-p2/expertium/$TRACK/master.pth
BASE_IO_SHA=aa6e61ce67d07358337c98496d0ab68aa9e40acb11534de4c03242bdef8990b8
REF=w8+s8hx8
F6=w8+lr2.16.4q6x8
EDGES=0,1,3,5,9,16,32,128,300,1000
LOG=$G/launch-sm195-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Top-down write-back on Small (SM195): "
DRYRUN=${DRYRUN:-0}
ARMS=${ARMS:-th io}
BUDGET_TOTAL=${BUDGET_TOTAL:-600}
IO_EST=${IO_EST:-420}      # the Instant-Only arm: two trainings + six scorings (design.md "Budget")
mkdir -p "$G" "$TR" "$DUMP"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm195-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM195 STOP"; exit 1; }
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
  "$PY" "$QUEUE" run --owner sm195 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm195/launch-sm195-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
train() {  # train NAME ARM BASE LOSS MINUTES: one ticket (no snapshots: a failed or stopped run restarts from scratch)
  local name=$1 arm=$2 base=$3 loss=$4 minutes=$5 maxrev
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  maxrev=$(cat "$G/max-reviews" 2>/dev/null | tr -d '\r')
  [ "$DRYRUN" = 1 ] && maxrev=${maxrev:-40960}
  [ -n "$maxrev" ] || { log "STOP: no gpu/max-reviews (the smoke writes it)"; return 1; }
  q "$minutes" "train $name ($arm, loss $loss, session inputs, SM189's recipe, 5,000 gate users, max $maxrev reviews)" -- \
    bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $TRAIN --arch $ARCH --loss $loss --source $SOURCE --arm $arm --base $base --out $TR/$name --max-reviews $maxrev --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
  [ "$DRYRUN" = 1 ] && return 0
  [ "$(status_of "$name")" = complete ] || { log "STOP: $name did not complete (see $G/train-$name.out)"; return 1; }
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
score() {  # score SET TAG LABEL WRITERS MINUTES: one model per ticket; dumps (all scope) for REF; retry passes
  local set=$1 tag=$2 label=$3 wr=$4 minutes=$5 cap=0.8 pass n prev=-1 pool users rows target extra="" pth
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm195-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm195-rows-732.jsonl; target=723;;
  esac
  pth=$TR/sm195-$tag/master.pth
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  [ -n "$wr" ] && extra="SM189_WRITERS=$wr SM189_PICARD=3 SM189_SOURCE=$SOURCE"
  local dumpflags=""
  [ "$label" = "$REF" ] && dumpflags="--dump $DUMP/$set --dump-scope all"
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label (session inputs${wr:+, writers K=3 from $SOURCE}) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS SM179_INPUTS=session $extra PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$ARCH:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES $dumpflags --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}
run_arm() {  # run_arm th|io: control + write-back training, then REF 732 / REF decisive / F6 732 for both models
  local a=$1 base loss tctl twb
  case "$a" in
    th) base=$BASE_TH; loss=both; tctl=85; twb=175;;
    io) base=$BASE_IO; loss=instant; tctl=80; twb=165;;
  esac
  train sm195-$a-ctl ctl "$base" $loss $tctl || return 1
  train sm195-$a-wb wb "$base" $loss $twb || return 1
  local WB=$TR/sm195-$a-wb/writers.pth
  score 732 $a-ctl $REF "" 20 || return 1
  score 732 $a-wb $REF "$WB" 45 || return 1
  score decisive $a-ctl $REF "" 25 || return 1
  score decisive $a-wb $REF "$WB" 50 || return 1
  score 732 $a-ctl $F6 "" 25 || return 1
  score 732 $a-wb $F6 "$WB" 90 || return 1
  log "arm $a scored; GPU minutes so far $(used_minutes)"
}

log "launch (DRYRUN=$DRYRUN, ARMS=$ARMS, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm195.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$RUN_COMMIT" ] || die "run tree HEAD is not $RUN_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm195_check.py sm195_gpu_check.py sm195_report.py launch-sm195-gpu.sh users-decisive.json design.md)" ] || die "sm195 files have uncommitted edits"
[ "$(sha256sum "$BASE_TH" | cut -c1-64)" = "$BASE_TH_SHA" ] || die "Small two-head with session inputs (SM185) changed"
[ "$(sha256sum "$BASE_IO" | cut -c1-64)" = "$BASE_IO_SHA" ] || die "Small Instant-Only with session inputs (SM185) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RUN_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. GPU smoke: kernel, training memory (-> gpu/max-reviews) and speed, scorer hook on both heads, control reproduces SM185
if [ ! -e "$G/smoke-ok" ]; then
  q 15 "GPU smoke (NVRTC long-T, write-back training memory and speed, scorer hook on both heads, SM185 rows reproduced)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm195_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm195.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi
# 2. the arms
for a in $ARMS; do
  if [ "$a" = io ] && [ "$DRYRUN" != 1 ] && ! budget_ok "$IO_EST"; then
    log "arm io skipped: $(used_minutes) GPU minutes used, + $IO_EST expected > $BUDGET_TOTAL; a follow-up (ARMS=io, see HANDOFF.md)"
    continue
  fi
  run_arm "$a" || die "arm $a"
done
# 3. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm195_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep -m2 '^\*\*' "$S/sm195-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM195 DONE"
