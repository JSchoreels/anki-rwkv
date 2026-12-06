#!/usr/bin/env bash
# Does Big read the review type (SM206): every GPU step, then the CPU read-out (design.md). One detached launcher;
# it first WAITS until the Small Instant-Only labels-only cool-down (SM205) has ended ("SM205 DONE" / "SM205 STOP" in
# its log) and the factory idle check says IDLE (sm206_wait.py: scripts/factory_idle_check.py without the waiting
# SM206 / SM207 launchers themselves), then runs every GPU step as one scripts/r01_queue.py ticket (owner sm206, claim
# gpu, cap 0.8; scorer retry passes at 0.92 for memory only), purpose prefix "Does Big read the review type (SM206): ".
#
#   DRYRUN=1 bash launch-sm206-gpu.sh     (prints the tickets, runs nothing, no waiting)
#   bash launch-sm206-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm206/artifacts/small-model/sm206/gpu/STOP  (no new ticket starts)
# Log patterns: done "SM206 DONE", stopped or failed "SM206 STOP" (cause on an earlier line starting "STOP:");
# "SM206 gate passed" when the waiting ends. The SM207 launcher waits for "SM206 DONE|STOP".
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL (120; SM207 has 1,980: 2,100 together).
# Do not edit scripts/ expertium/ rwkv/ of wt/sm206-run while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm206-run           # scorer tree: wt/sm187-run 05c20ad5 + the opt-in SM206_ZERO_INPUTS
R_COMMIT=b4522fe9
S=C:/Users/jonat/workspace/wt/sm206/artifacts/small-model/sm206
G=$S/gpu
BLOCK=C:/Users/jonat/workspace/wt/sm195-run/artifacts/small-model/sm135/sm135_block.py
SC=$R/scripts/small_model_heldout.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
RS=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model
REF=w8+s8hx8
EDGES=0,1,3,5,9,16,32,128,300,1000
M187=$RS/sm187-big-ses/expertium/big-showtime/master.pth
M187_SHA=88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e
M188=$RS/sm188-big-ses-e2/expertium/big-inst/master.pth
M188_SHA=2f8d94eac043a87c38dd3cfe4535a8f654f1401c47c658d841ad2e58bb82ccc4
LOG=$G/launch-sm206-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Does Big read the review type (SM206): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-120}
TARGET=716    # the 732 set's 723 fit users minus the 7 longest, which do not fit in GPU memory with Big (SM187, SM188)
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm206-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm206 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM206 STOP"; exit 1; }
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
wait_free() {
  local b
  while true; do
    stopped && { log "STOP file present"; return 1; }
    b=$(block)
    case "$b" in NOW*) log "quiet window on ($b); waiting"; sleep 300; continue;; esac
    [ "${b#NEXT }" -ge $(( $1 + 5 )) ] && return 0
    log "next quiet window in ${b#NEXT } min (< $1 + 5 min needed); waiting"; sleep 300
  done
}
budget_ok() {
  [ "$DRYRUN" = 1 ] && return 0
  [ $(( $(used_minutes) + $1 )) -le "$BUDGET_TOTAL" ] && return 0
  log "STOP: GPU budget: $(used_minutes) of $BUDGET_TOTAL minutes used, $1 more expected"; return 1
}
q() {  # q MINUTES PURPOSE -- CMD...
  local minutes=$1 purpose=$2; shift 3
  wait_free "$minutes" || return 1
  budget_ok "$minutes" || return 1
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner sm206 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm206/launch-sm206-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
users_for() {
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
score() {  # score TAG PTH MINUTES: the model with input 22 zeroed, REF, fork::, session inputs, the 732 set
  local tag=$1 pth=$2 minutes=$3 cap=0.8 pass n prev=-1 rows=$G/sm206-rows-732.jsonl
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$REF@e2s-query")
    [ "$n" -ge "$TARGET" ] && break
    [ "$n" = "$prev" ] && { log "$tag: no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag (input 22 zeroed, REF, fork::, session inputs) on the 732 set, pass $pass, cap $cap" -- bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u HELDOUT_EXTRA_LABEL_DB SM179_INPUTS=session SM206_ZERO_INPUTS=22 PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool 732 --users-file $USERS732 --model $tag=fork::$pth --only $tag/$REF --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 5400 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag: $(users_for "$rows" "$tag/$REF@e2s-query") users scored (target $TARGET)"
    cap=0.92
  done
  return 0
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm206.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree $R has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$R_COMMIT" ] || die "run tree $R HEAD is not $R_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm206_check.py sm206_gpu_check.py sm206_report.py sm206_wait.py launch-sm206-gpu.sh design.md)" ] || die "sm206 files have uncommitted edits"
[ "$(sha256sum "$M187" | cut -c1-64)" = "$M187_SHA" ] || die "Big with session inputs (SM187) changed"
[ "$(sha256sum "$M188" | cut -c1-64)" = "$M188_SHA" ] || die "Big Instant-Only with session inputs (SM188) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $R_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 0. wait for SM205 to end and the factory to be idle (no GPU work before)
if [ "$DRYRUN" != 1 ]; then
  said=0
  until "$PY" -X utf8 "$S/sm206_wait.py" ended; do
    stopped && die "STOP file present while waiting for SM205"
    [ $said = 0 ] && { log "waiting for SM205 to end (SM205 DONE / SM205 STOP in its log)"; said=1; }
    sleep 300
  done
  log "SM205 has ended: $(grep -E 'SM205 (DONE|STOP)' C:/Users/jonat/workspace/wt/sm205/artifacts/small-model/sm205/gpu/launch-sm205-gpu.log | tail -1 | tr -d '\r')"
  said=0
  until v=$("$PY" -X utf8 "$S/sm206_wait.py" idle | head -1 | tr -d '\r'); [ "${v%% *}" = IDLE ]; do
    stopped && die "STOP file present while waiting for the idle check"
    [ $said = 0 ] && { log "waiting for the idle check to say IDLE: $v"; said=1; }
    sleep 300
  done
  log "SM206 gate passed: $v"
fi
# 1. GPU smoke: wt/sm206-run, switch unset, reproduces SM187's and SM188's committed rows (3 users, REF)
if [ ! -e "$G/smoke-ok" ]; then
  q 10 "GPU smoke (the switch unset reproduces SM187's and SM188's committed rows, REF, 3 users)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm206_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm206.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi
# 2. the two Big models with input 22 zeroed, the 732 set at REF
score sm187z22 "$M187" 20 || die "scoring sm187z22"
score sm188z22 "$M188" 20 || die "scoring sm188z22"
# 3. read-out (CPU)
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm206_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 complete, 2 pending): $(grep '^| Big' "$S/sm206-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM206 DONE"
