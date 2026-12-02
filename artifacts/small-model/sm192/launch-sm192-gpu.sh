#!/usr/bin/env bash
# ID-leak audit (SM192): every GPU step, then the CPU read-out (design.md). One detached launcher; it first waits for
# the seed-noise check (SM191) to finish ("SM191 DONE" or "SM191 STOP" in its log, polled every 5 minutes), then runs
# each GPU step as one scripts/r01_queue.py ticket (owner sm192, claim gpu, cap 0.8; retry passes 0.92 for memory
# only), purpose prefix "ID-leak audit (SM192): ". Scoring only, existing checkpoint, no training.
#
#   DRYRUN=1 bash launch-sm192-gpu.sh     (prints the tickets, runs nothing, does not wait for SM191)
#   bash launch-sm192-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm192/artifacts/small-model/sm192/gpu/STOP  (no new ticket starts)
# Log patterns: done "SM192 DONE", stopped or failed "SM192 STOP" (cause on an earlier line starting "STOP:").
# Order: GPU smoke; training users T, I; 732 set T, I; training users N; then report-only A on both sets; read-out.
# Budget: BUDGET_TOTAL GPU minutes (default 150 = 2.5 h hard stop): no ticket starts beyond it.
# Never edits the run tree (wt/sm189-run, SM189's 37b5561b, used read-only by SM191 too).
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm189-run
RUN_COMMIT=37b5561b
S=C:/Users/jonat/workspace/wt/sm192/artifacts/small-model/sm192
G=$S/gpu
BLOCK=$R/artifacts/small-model/sm135/sm135_block.py
SC=$R/scripts/small_model_heldout.py
WRAP=$S/sm192_codes.py
CK=C:/Users/jonat/workspace/wt/sm189/work/sm189-train/sm189-b-ctl/master.pth
CK_SHA=e0816e5a752c880193ad2e3aa46c6022d3862fefaec387838f7caa45a9bf80b0
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSTRAIN=$S/users-train-765.json
LABELS=C:/Users/jonat/workspace/wt/sm187/work/label-db-decisive-big
LOG191=C:/Users/jonat/workspace/wt/sm191/artifacts/small-model/sm191/gpu/launch-sm191-gpu.log
REF=w8+s8hx8
EDGES=0,1,3,5,9,16,32,128,300,1000
LOG=$G/launch-sm192-gpu.log
MINF=$G/gpu-minutes.jsonl
P="ID-leak audit (SM192): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-150}
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm192-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM192 STOP"; exit 1; }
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
    stopped && return 1
    b=$(block)
    case "$b" in NOW*) log "quiet window on ($b); waiting"; sleep 300; continue;; esac
    [ "${b#NEXT }" -ge $(( $1 + 5 )) ] && return 0
    log "next quiet window in ${b#NEXT } min (< $1 + 5 min needed); waiting"; sleep 300
  done
}
budget_ok() {
  [ "$DRYRUN" = 1 ] && return 0
  [ $(( $(used_minutes) + $1 )) -le "$BUDGET_TOTAL" ]
}
q() {  # q MINUTES PURPOSE -- CMD...: one queue ticket; the command records its own start time
  local minutes=$1 purpose=$2; shift 3
  stopped && { log "STOP: gpu/STOP present before: $purpose"; return 1; }
  wait_free "$minutes" || { log "STOP: gpu/STOP present while waiting for: $purpose"; return 1; }
  budget_ok "$minutes" || { log "STOP: GPU budget ($(used_minutes) of $BUDGET_TOTAL minutes used, $minutes more expected) before: $purpose"; return 1; }
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner sm192 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm192/launch-sm192-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
users_for() {  # users_for ROWS LABEL: users with a benchmark (or nonfinite) row of that label
  "$PY" -X utf8 -c "
import json, sys
n = set()
try:
    for r in map(json.loads, open(sys.argv[1], encoding='utf-8')):
        if ('benchmark' in r or 'nonfinite' in r) and r['label'] == sys.argv[2]: n.add(r['user_id'])
except FileNotFoundError:
    pass
print(len(n))" "$1" "$2" | tr -d '\r'
}
score() {  # score SET MODE MINUTES: MODE T/I/A = wrapper (train/redraw/all codes), N = the stock scorer
  local set=$1 mode=$2 minutes=$3 cap=0.8 pass n prev=-1 pool users rows target xl="" script codes tag
  case "$set" in
    732) pool=732; users=$USERS732; rows=$G/sm192-rows-732.jsonl; target=723;;
    train) pool=2225; users=$USERSTRAIN; rows=$G/sm192-rows-train.jsonl; target=765; xl="HELDOUT_EXTRA_LABEL_DB=$LABELS";;
  esac
  case "$mode" in
    T) codes=train;; I) codes=redraw;; A) codes=all;; N) codes="";;
  esac
  tag=b-ctl-$mode
  if [ -n "$codes" ]; then script="$WRAP"; xl="$xl SM192_CODES=$codes"; else script="$SC"; fi
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$REF@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring b-ctl with codes $mode ($codes) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_PICARD -u SM189_SOURCE -u SM189_WRITER_WEIGHTS -u SM192_CODES -u HELDOUT_EXTRA_LABEL_DB SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $xl $PY -X utf8 $script --pool $pool --users-file $users --model $tag=expertium:w64-c1-d2p1u1:$CK --only $tag/$REF --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag ($set): $(users_for "$rows" "$tag/$REF@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}

log "launch (DRYRUN=$DRYRUN)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm192.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$RUN_COMMIT" ] || die "run tree HEAD is not $RUN_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm192_codes.py sm192_check.py sm192_gpu_smoke.py sm192_report.py launch-sm192-gpu.sh users-train-765.json design.md check-cpu-sm192.json)" ] || die "sm192 files have uncommitted edits"
[ "$(sha256sum "$CK" | cut -c1-64)" = "$CK_SHA" ] || die "SM189 b-ctl checkpoint changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RUN_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 0. wait for the seed-noise check (SM191): its log must show SM191 DONE or SM191 STOP
if [ "$DRYRUN" != 1 ]; then
  said=0
  until grep -qE 'SM191 (DONE|STOP)' "$LOG191" 2>/dev/null; do
    stopped && die "gpu/STOP present while waiting for SM191"
    [ $said = 1 ] || { log "waiting for SM191 DONE / STOP (polling every 5 min)"; said=1; }
    sleep 300
  done
  log "SM191 finished: $(grep -E 'SM191 (DONE|STOP)' "$LOG191" | tail -1 | tr -d '\r')"
fi

# 1. GPU smoke: the wrapper's torch mode reproduces SM189's b-ctl rows on 3 users; train / redraw rows finite, different
if [ ! -e "$G/smoke-ok" ]; then
  q 5 "GPU smoke (wrapper torch codes reproduce SM189's b-ctl rows on 3 users; train / redraw codes on 1 user)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm192_gpu_smoke.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm192.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-300)"; }
fi
# 2. the pre-registered comparison (T vs I on both sets), then context N, then report-only A
score train T 14 || die "scoring train T"
score train I 14 || die "scoring train I"
score 732 T 13 || die "scoring 732 T"
score 732 I 13 || die "scoring 732 I"
score train N 13 || die "scoring train N"
score train A 14 || log "train A not scored (report only; budget or failure): going on"
score 732 A 13 || log "732 A not scored (report only; budget or failure): going on"
# 3. read-out (also after a STOP during the report-only steps)
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm192_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep -m1 '^\*\*' "$S/sm192-result.md" 2>/dev/null | tr -d '\r')"
fi
log "GPU minutes used: $(used_minutes)"
stopped && die "gpu/STOP present (report-only steps may be missing; the report ran)"
log "SM192 DONE"
