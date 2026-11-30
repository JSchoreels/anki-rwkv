#!/usr/bin/env bash
# Best models on one LogLoss scale (best-rescore): score on the 732 set, in the newer setup of SM183 / SM185 / SM187
# (REF w8+s8hx8@e2s-query, same flags, same users file), the models of interest that have no row there yet:
#   Small Instant-Only (SM113), the show-time instant-only big model (SM99), the shipped big model (fork RWKV),
#   the big model (1 leak-free epoch) (SM72). No dumps (AUC is not needed).
# Low priority: nothing is enqueued before the Big cool-down with session inputs (SM187) has finished its training, and
# then only once SM187 is DONE / STOPPED or the GPU queue was seen empty (nothing running, nothing waiting) twice 90 s
# apart. Every GPU step is one scripts/r01_queue.py ticket (owner best-rescore, claim gpu, cap 0.8; 0.92 only for the
# scorer's memory retry passes), purpose prefix "Best models on one scale (best-rescore): ".
# Scorer tree: wt/best-rescore-run, a detached worktree at 3709e917 (= SM187's scorer tree wt/sm187-run; for w8+s8hx8
# with SM179_INPUTS unset it equals the run tree cd220759 that SM183 / SM185 scored with). Never edit it while this runs.
#
#   DRYRUN=1 bash launch-best-rescore-gpu.sh   (prints the tickets, waits for nothing, runs nothing)
#   bash launch-best-rescore-gpu.sh            (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/best-rescore/artifacts/small-model/best-rescore/gpu/STOP
# Log patterns: done "BEST DONE", stopped or failed "BEST STOP" (cause on an earlier line starting "STOP:").
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
SR=C:/Users/jonat/workspace/wt/best-rescore-run
SCORE_COMMIT=3709e917
S=C:/Users/jonat/workspace/wt/best-rescore/artifacts/small-model/best-rescore
G=$S/gpu
SC=$SR/scripts/small_model_heldout.py
BLOCK=$SR/artifacts/small-model/sm135/sm135_block.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
ROWS=$G/best-rows-732.jsonl
SM187LOG=C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187/gpu/launch-sm187-gpu.log
EDGES=0,1,3,5,9,16,32,128,300,1000
SCORE_FLAGS="--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES"
LOG=$G/launch-best-rescore-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Best models on one scale (best-rescore): "
DRYRUN=${DRYRUN:-0}
# tag | spec kind | checkpoint | sha256 | expected minutes per pass | plain name
M_SM113=C:/Users/jonat/workspace/wt/sm113/artifacts/small-model/sm113-inst-e35st-st-dec2ep32k-t99-p2/expertium/E89-F65e-F77a/master.pth
M_SM99=C:/Users/jonat/workspace/wt/sm99/artifacts/small-model/sm99-big-inst-e2/expertium/big-inst/master.pth
M_FORK=C:/Users/jonat/workspace/wt/best-rescore/work/fork-shipped-big/RWKV_trained_on_5000_10000.pth
M_SM72=C:/Users/jonat/workspace/wt/sm72/artifacts/small-model/sm72-big-leakfree-1ep/expertium/big-leakfree-1ep/master.pth
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-best-rescore-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "BEST STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
note_minutes() {  # note_minutes WHAT T0_FILE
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
q() {  # q MINUTES PURPOSE -- CMD...
  local minutes=$1 purpose=$2; shift 3
  wait_free "$minutes" || return 1
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner best-rescore --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher best-rescore/launch-best-rescore-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
users_for() {  # users_for LABEL: users with a benchmark row of that label in $ROWS
  "$PY" -X utf8 -c "
import json, sys
n = set()
try:
    for raw in open(sys.argv[1], 'rb'):
        try:
            r = json.loads(raw.decode('utf-8', errors='replace'))
        except ValueError:
            continue
        if 'benchmark' in r and r.get('label') == sys.argv[2]: n.add(r['user_id'])
except FileNotFoundError:
    pass
print(len(n))" "$ROWS" "$1" | tr -d '\r'
}
score() {  # score TAG SPEC_PREFIX PTH MINUTES: passes at cap 0.8, then 0.92 (memory only, same numerics)
  local tag=$1 kind=$2 pth=$3 minutes=$4 cap=0.8 pass n prev=-1 tl=4200 target=723
  [ "$kind" = "fork::" ] && tl=7200
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$tag/w8+s8hx8@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag: no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag (REF w8+s8hx8, show-time inputs) on the 732 set, pass $pass, cap $cap" -- bash -c "cd $SR && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM179_INPUTS PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool 732 --users-file $USERS732 --model $tag=$kind$pth --only $tag/w8+s8hx8 $SCORE_FLAGS --time-limit $tl --out $ROWS" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag: $(users_for "$tag/w8+s8hx8@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}
queue_idle() { local s; s=$("$PY" "$QUEUE" status 2>/dev/null | tr -d '\r'); echo "$s" | grep -q 'running: none' && echo "$s" | grep -q 'waiting: none'; }
sha() { sha256sum "$1" | cut -c1-64; }

# 0. provenance and inputs
[ "$(git -C "$SR" rev-parse --short=8 HEAD | tr -d '\r')" = "$SCORE_COMMIT" ] || die "scorer tree HEAD is not $SCORE_COMMIT"
[ -z "$(git -C "$SR" status --porcelain -- rwkv scripts expertium)" ] || die "scorer tree has source edits"
[ "$DRYRUN" = 1 ] || [ -z "$(git -C "$S" status --porcelain -- launch-best-rescore-gpu.sh best_table.py)" ] || die "best-rescore files have uncommitted edits"
[ "$(sha "$M_SM113")" = e4574e2aa8b2cfe6360dbd86f2a75b71d23ea81677b00ffcc9c3abce6b4cb736 ] || die "the Small Instant-Only (SM113) release master changed"
[ "$(sha "$M_SM99")" = c49e45d698194da033caa1231f598f875922a4a2a3e921714a3fd433d37e5768 ] || die "the show-time instant-only big model (SM99) master changed"
[ "$(sha "$M_SM72")" = ac7f0d8a96cbc086eb17307ee13c67cf8e4a68e9b3d70dd5657eaa9957d9d240 ] || die "the big model (1 leak-free epoch) (SM72) master changed"
[ "$(sha "$M_FORK")" = 8fb7fea081b38623ffc0d84ed18303cf5d62b42b9105e91112264a34286beeeb ] || die "the shipped big model (fork RWKV) file is missing or differs (re-extract it, see HANDOFF.md)"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), scorer tree $SCORE_COMMIT, checkpoints verified"

# 1. low priority: wait for the SM187 training to end, then for SM187 DONE / STOP or an empty queue (twice, 90 s apart)
if [ "$DRYRUN" != 1 ]; then
  until grep -qE 'sm187-big-ses complete|sm187-big-ctl complete|SM187 (DONE|STOP)' "$SM187LOG"; do
    stopped && die "STOP file while waiting for the SM187 training"
    sleep 300
  done
  log "the SM187 training has ended; waiting for SM187 DONE / STOP or an empty queue"
  while ! grep -qE 'SM187 (DONE|STOP)' "$SM187LOG"; do
    stopped && die "STOP file while waiting behind SM187"
    if queue_idle; then sleep 90; queue_idle && { log "queue empty twice 90 s apart: starting"; break; }; fi
    sleep 120
  done
fi

# 2. scoring, the small model first
score sm113-io-release "expertium:w64:" "$M_SM113" 15 || die "scoring Small Instant-Only (SM113)"
score sm99-big-inst-e2 "fork::" "$M_SM99" 25 || die "scoring the show-time instant-only big model (SM99)"
score fork-shipped-big "fork::" "$M_FORK" 25 || die "scoring the shipped big model (fork RWKV)"
score big-leakfree-1ep "fork::" "$M_SM72" 25 || die "scoring the big model (1 leak-free epoch) (SM72)"

# 3. the table (CPU, seconds); exit 2 = a row is still pending (e.g. SM187 not done)
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && "$PY" -X utf8 best_table.py ) > "$G/table.out" 2>&1
  log "table exit $? (0 complete, 2 pending): $(tail -1 "$G/table.out" | tr -d '\r')"
fi
log "BEST DONE"
